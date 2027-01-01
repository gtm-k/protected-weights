"""Bounded standalone Magnitude decoder; no quantlab, torch or fitter imports.

External runtime: Python3.11 and NumPy. The byte-identical contract is loaded by
file path only after its frozen digest is checked. The caller names the source
profile; the command line takes its name (``hf32_contract.PROFILES``).
"""
from __future__ import annotations

import hashlib
import importlib.util
import math
import shutil
import struct
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, BinaryIO

import numpy as np
from numpy.typing import NDArray

CONTRACT_SHA256 = "74f667085250a19d6a3066f972fea3c2caee544685e01e31e238eec48d2c8ce0"


def _load_contract() -> ModuleType:
    path = Path(__file__).resolve().with_name("hf32_contract.py")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != CONTRACT_SHA256:
        raise ValueError("contract freeze mismatch")
    spec = importlib.util.spec_from_file_location("_hf32_contract_" + CONTRACT_SHA256, path)
    if spec is None or spec.loader is None:
        raise ValueError("contract unavailable")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    exec(compile(raw, str(path), "exec"), module.__dict__)
    return module


if TYPE_CHECKING:
    from quantlab import hf32_contract as C
else:
    C = _load_contract()

ContractError = C.HF32Error
U16 = NDArray[np.uint16]
COEFFICIENTS = np.array([
    -1.0, -float.fromhex("0x1.5555555555555p-1"), -float.fromhex("0x1.5555555555555p-2"),
    0.0, float.fromhex("0x1.5555555555555p-2"), float.fromhex("0x1.5555555555555p-1"), 1.0,
], dtype=np.float64)


def round_words(values: NDArray[np.float64]) -> U16:
    with np.errstate(over="ignore", invalid="ignore"):
        bits = values.astype(np.float32).view(np.uint32)
        return ((bits + np.uint32(32767) + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def _regular(path: Path) -> None:
    # This also rejects links/reparse points on every ancestor.
    for parent in (path, *path.parents):
        info = parent.lstat()
        if info.st_mode & 0o170000 == 0o120000 or getattr(info, "st_file_attributes", 0) & 0x400:
            raise C.HF32Error(check=C.Check.PAYLOAD)
    if not path.is_file() or path.stat().st_nlink != 1:
        raise C.HF32Error(check=C.Check.PAYLOAD)


class PayloadReader:
    """Exact-span Safetensors reader; every individual read is <=1MiB."""

    def __init__(self, path: Path, entry: C.TensorEntry | dict[str, object]) -> None:
        if isinstance(entry, dict):
            entry = C.parse_tensor_entry(entry, arm=C.Arm.MAGNITUDE, files={path.name,
                path.parent.name + "/" + path.name})
        self.path, self.entry = path, entry
        _regular(path)
        maximum = (C.MAX_UNTOUCHED_PAYLOAD_BYTES if entry.role is None
                   else C.MAX_TARGET_PAYLOAD_BYTES)
        if path.stat().st_size > maximum:
            raise C.HF32Error(C.ErrorCode.RESOURCE_CAP, check=C.Check.PAYLOAD)
        self.stream: BinaryIO = path.open("rb")
        try:
            raw = self.stream.read(8)
            if len(raw) != 8:
                raise C.HF32Error(check=C.Check.PAYLOAD)
            length = struct.unpack("<Q", raw)[0]
            if not 0 < length <= C.MAX_PAYLOAD_HEADER_BYTES:
                raise C.HF32Error(check=C.Check.PAYLOAD)
            header = C.read_json(self.stream.read(length), limit=C.MAX_PAYLOAD_HEADER_BYTES)
            self.base = 8 + length
            numel = math.prod(entry.shape)
            if entry.role is None:
                specs = {"words": ("BF16", list(entry.shape), numel * 2)}
            else:
                lengths = dict(entry.stream_lengths)
                specs = {
                    "codes": ("U8", [(lengths["codes"] * 3 + 7) // 8],
                              (lengths["codes"] * 3 + 7) // 8),
                    "mask": ("U8", [(numel + 7) // 8], (numel + 7) // 8),
                    "protected": ("U16", [entry.protected_count], entry.protected_count * 2),
                    "scales": ("F32", [entry.group_count], entry.group_count * 4),
                    "coefficients": ("F64", [7], 56),
                }
            if set(header) != set(specs):
                raise C.HF32Error(check=C.Check.PAYLOAD)
            self.spans: dict[str, tuple[int, int]] = {}
            self.lengths: dict[str, int] = {}
            for name, (dtype, shape, nbytes) in specs.items():
                row = C.object_fields(header[name], {"dtype", "shape", "data_offsets"})
                dimensions = [C.uint(v) for v in C.sequence(row["shape"], 8)]
                offsets = [C.uint(v) for v in C.sequence(row["data_offsets"], 2)]
                if (row["dtype"] != dtype or dimensions != shape or len(offsets) != 2
                        or offsets[1] - offsets[0] != nbytes):
                    raise C.HF32Error(check=C.Check.PAYLOAD)
                self.spans[name] = (offsets[0], offsets[1])
                self.lengths[name] = nbytes
            cursor = 0
            for start, stop in sorted(self.spans.values()):
                if start != cursor or stop < start:
                    raise C.HF32Error(check=C.Check.PAYLOAD)
                cursor = stop
            if self.base + cursor != path.stat().st_size:
                raise C.HF32Error(check=C.Check.PAYLOAD)
            if entry.role is not None:
                if self.read("coefficients", 0, 56) != COEFFICIENTS.astype("<f8").tobytes():
                    raise C.HF32Error(check=C.Check.PAYLOAD)
                self._padding("codes", dict(entry.stream_lengths)["codes"] * 3)
                self._padding("mask", numel)
        except BaseException:
            self.stream.close()
            raise

    def __enter__(self) -> PayloadReader:
        return self

    def __exit__(self, *args: object) -> None:
        self.stream.close()

    def read(self, name: str, offset: int, count: int) -> bytes:
        if (type(offset) is not int or type(count) is not int or offset < 0 or count < 0
                or count > C.BLOCK_BYTES or offset + count > self.lengths[name]):
            raise C.HF32Error(check=C.Check.PAYLOAD)
        self.stream.seek(self.base + self.spans[name][0] + offset)
        raw = self.stream.read(count)
        if len(raw) != count:
            raise C.HF32Error(check=C.Check.PAYLOAD)
        return raw

    def _padding(self, name: str, bits: int) -> None:
        if bits % 8 and self.read(name, self.lengths[name] - 1, 1)[0] >> (bits % 8):
            raise C.HF32Error(check=C.Check.PAYLOAD)

    def packed(self, name: str, offset: int, count: int, width: int) -> NDArray[np.uint8]:
        if (type(width) is not int or {"mask": 1, "codes": 3}.get(name) != width
                or name not in dict(self.entry.stream_lengths)):
            raise C.HF32Error(check=C.Check.PAYLOAD)
        C.uint(offset)
        C.uint(count)
        if offset + count > dict(self.entry.stream_lengths)[name]:
            raise C.HF32Error(check=C.Check.PAYLOAD)
        bits = offset * width
        end = bits + count * width
        raw = self.read(name, bits // 8, (end + 7) // 8 - bits // 8)
        unpacked = np.unpackbits(np.frombuffer(raw, dtype=np.uint8), bitorder="little")
        selected = unpacked[bits % 8:bits % 8 + count * width]
        symbols = np.zeros(count, dtype=np.uint8)
        for bit in range(width):
            symbols |= (selected[bit::width] << bit).astype(np.uint8)
        if width == 3 and np.any(symbols == 7):
            raise C.HF32Error(check=C.Check.PAYLOAD)
        return symbols

    def blocks(self, rows: int = 8) -> Iterator[bytes]:
        if not 0 < C.uint(rows, 8):
            raise C.HF32Error(check=C.Check.PAYLOAD)
        entry = self.entry
        if entry.role is None:
            for start in range(0, self.lengths["words"], C.BLOCK_BYTES):
                raw = self.read("words", start, min(C.BLOCK_BYTES, self.lengths["words"] - start))
                C.finite_bf16(raw)
                yield raw
            return
        codes_at = exact_at = 0
        group_width = entry.shape[1] // 128
        for start in range(0, entry.shape[0], rows):
            count = min(rows, entry.shape[0] - start) * entry.shape[1]
            mask = self.packed("mask", start * entry.shape[1], count, 1).astype(np.bool_)
            protected = int(np.count_nonzero(mask))
            eligible = count - protected
            codes = self.packed("codes", codes_at, eligible, 3)
            scales = np.frombuffer(self.read("scales", start * group_width * 4,
                                            count // 128 * 4), dtype="<f4")
            if np.any(scales <= 0) or not np.isfinite(scales).all():
                raise C.HF32Error(check=C.Check.PAYLOAD)
            levels = round_words(scales.astype(np.float64)[:, None] * COEFFICIENTS)
            if np.any((levels & 0x7F80) == 0x7F80):
                raise C.HF32Error(check=C.Check.PAYLOAD)
            # Degenerate groups have canonical scale1 and code3 for every eligible value.
            grouped_mask = mask.reshape(-1, 128)
            empty = grouped_mask.all(axis=1)
            if np.any(scales[empty] != 1):
                raise C.HF32Error(check=C.Check.PAYLOAD)
            full_codes = np.full(count, 3, dtype=np.uint8)
            full_codes[~mask] = codes
            words = np.take_along_axis(levels, full_codes.reshape(-1, 128), axis=1).reshape(-1)
            exact = np.frombuffer(self.read("protected", exact_at * 2, protected * 2), dtype="<u2")
            words[mask] = exact
            raw = words.astype("<u2").tobytes()
            C.finite_bf16(raw)
            codes_at += eligible
            exact_at += protected
            yield raw
        if codes_at != dict(entry.stream_lengths)["codes"] or exact_at != entry.protected_count:
            raise C.HF32Error(check=C.Check.PAYLOAD)


def package_manifest(package: Path, *, profile: C.Profile) -> C.PackageManifest:
    _regular(package / "manifest.json")
    with (package / "manifest.json").open("rb") as stream:
        raw = stream.read(C.MAX_MANIFEST_BYTES + 1)
    manifest = C.parse_package_manifest(
        raw, expected_contract_sha256=CONTRACT_SHA256, expected_source_pin=profile.revision,
        profile=profile)
    if manifest.arm is not C.Arm.MAGNITUDE:
        raise C.HF32Error(check=C.Check.PACKAGE)
    before = C.inventory_regular_files(
        package, expected_paths={f.path for f in manifest.files} | {"manifest.json"})
    if tuple(row for row in before if row.path != "manifest.json") != manifest.files:
        raise C.HF32Error(check=C.Check.PACKAGE)
    files = {row.path: row for row in manifest.files}
    for name in ("hf32_contract.py", "hf32_decoder.py", "diagnostics.json"):
        if name not in files:
            raise C.HF32Error(check=C.Check.PACKAGE)
    if files["hf32_contract.py"].sha256 != CONTRACT_SHA256:
        raise C.HF32Error(check=C.Check.PACKAGE)
    if files["hf32_decoder.py"].sha256 != hashlib.sha256(Path(__file__).read_bytes()).hexdigest():
        raise C.HF32Error(check=C.Check.PACKAGE)
    return manifest


def dense_header(name: str, shape: tuple[int, ...]) -> bytes:
    encoded = C.canonical_json({name: {"dtype": "BF16", "shape": list(shape),
        "data_offsets": [0, math.prod(shape) * 2]}}).rstrip(b"\n")
    encoded += b" " * (-len(encoded) % 8)
    if len(encoded) > C.MAX_PAYLOAD_HEADER_BYTES:
        raise C.HF32Error(check=C.Check.PAYLOAD)
    return struct.pack("<Q", len(encoded)) + encoded


def decode(package: Path, dense: Path, expected_anchor: str, *, profile: C.Profile) -> str:
    """Write bounded per-tensor dense shards, returning the verified state anchor.

    The caller binds the decoder/build hash and provides the exhaustive source
    replay anchor and the source profile. No root receipt is inferred from this
    decoder alone.
    """
    C.digest(expected_anchor)
    if dense.resolve().is_relative_to(package.resolve()):
        raise C.HF32Error(check=C.Check.PACKAGE)
    manifest = package_manifest(package, profile=profile)
    if manifest.decoded_anchor != expected_anchor:
        raise C.HF32Error(check=C.Check.RECONSTRUCTION)
    before = C.inventory_regular_files(package)
    dense.mkdir(parents=True, exist_ok=False)
    paths: list[tuple[C.TensorEntry, Path]] = []
    for tensor_index, entry in enumerate(manifest.tensors):
        path = dense / f"{tensor_index:03d}.safetensors"
        checksum = hashlib.sha256()
        with PayloadReader(package / entry.payloads[0], entry) as reader, path.open("xb") as output:
            output.write(dense_header(entry.name, entry.shape))
            for block in reader.blocks():
                output.write(block)
                checksum.update(block)
        if checksum.hexdigest() != entry.decoded_sha256:
            raise C.HF32Error(check=C.Check.RECONSTRUCTION, tensor_name=entry.name)
        paths.append((entry, path))

    def records() -> Iterator[tuple[str, tuple[int, ...], Iterator[bytes]]]:
        for entry, path in paths:
            def blocks(p: Path = path) -> Iterator[bytes]:
                with p.open("rb") as stream:
                    size = struct.unpack("<Q", stream.read(8))[0]
                    stream.seek(8 + size)
                    while raw := stream.read(C.BLOCK_BYTES):
                        yield raw
            yield entry.name, entry.shape, blocks()
    anchor = C.streamed_state_anchor(records())
    if anchor != expected_anchor or C.inventory_regular_files(package) != before:
        raise C.HF32Error(check=C.Check.RECONSTRUCTION)
    # Count actual dense files, including the nonrecursive index.
    index = {"metadata": {"total_size": sum(math.prod(t.shape) * 2 for t in manifest.tensors)},
             "weight_map": {t.name: p.name for t, p in paths}}
    (dense / "model.safetensors.index.json").write_bytes(C.canonical_json(index))
    payloads = {entry.payloads[0] for entry in manifest.tensors}
    assets = tuple(row for row in manifest.files if row.path not in payloads
                   and row.path not in {"hf32_contract.py", "hf32_decoder.py", "diagnostics.json"})
    for asset in assets:
        output_path = dense / asset.path
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with (package / asset.path).open("rb") as input_stream, output_path.open("xb") as output:
            shutil.copyfileobj(input_stream, output, length=C.BLOCK_BYTES)
    dense_files = {row.path: row for row in C.inventory_regular_files(dense)}
    if any(dense_files[asset.path] != asset for asset in assets):
        raise C.HF32Error(check=C.Check.RECONSTRUCTION)
    if C.inventory_regular_files(package) != before:
        raise C.HF32Error(check=C.Check.RECONSTRUCTION)
    return anchor


def main() -> None:
    """``hf32_decoder.py <package> <dense> <anchor> <profile name>``."""
    if len(sys.argv) != 5:
        raise SystemExit(2)
    try:
        anchor = decode(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3],
                        profile=C.profile_named(sys.argv[4]))
        print(C.canonical_json({"state_anchor": anchor}).decode(), end="")
    except BaseException as error:
        if isinstance(error, KeyboardInterrupt | SystemExit):
            raise
        if type(error) is C.HF32Error:
            # Package coordinates are untrusted. Retain only the closed failure fields.
            error = C.HF32Error(error.code, check=error.check, stage=error.stage)
        print(C.canonical_json(C.safe_error_record(error)).decode(), end="")
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
