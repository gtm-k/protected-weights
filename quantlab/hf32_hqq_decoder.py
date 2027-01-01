"""Counted standalone HQQ decoder (4 or 8 bits); run by file path with the pinned sidecar.

The common torch/NumPy/Safetensors runtime is external. HQQ and its Python
dependencies must come from the hash-verified package vendor directory. The bit
width comes from the arm of the hash-bound manifest (``hqq4`` or ``hqq8``).
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import math
import os
import shutil
import struct
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Protocol, cast

import torch
from safetensors.torch import load_file, save_file

if TYPE_CHECKING:
    from quantlab.hf32_contract import PackageManifest, Profile

CONTRACT_SHA256 = "74f667085250a19d6a3066f972fea3c2caee544685e01e31e238eec48d2c8ce0"
HQQ_KEYS = {
    "nbits",
    "group_size",
    "shape",
    "scale",
    "zero",
    "axis",
    "packing",
    "unpack_view_dtype",
    "view_as_float",
    "compute_dtype",
}
# Native packing per supported bit width (vendored hqq/core/quantize.py bit_to_packing and
# bitpack.py): 4-bit packs two codes per uint8, 8-bit one code per uint8.
PACKING = {4: "4bit_u8", 8: "8bit_u8"}


def load_contract(path: Path, expected_sha256: str) -> ModuleType:
    """Bind the actual sidecar bytes before executing it, without quantlab."""
    raw = path.read_bytes()
    if path.is_symlink() or hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("contract hash")
    spec = importlib.util.spec_from_file_location("_hf32_hqq_contract", path)
    if spec is None or spec.loader is None:
        raise ValueError("contract loader")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    exec(compile(raw, str(path), "exec"), module.__dict__)
    return module


C = load_contract(Path(__file__).with_name("hf32_contract.py"), CONTRACT_SHA256)


def fail(check: str = "payload") -> None:
    raise C.HF32Error(check=C.Check(check))


def packing_name(nbits: int) -> str:
    """The native packing of a supported bit width; any other value fails."""
    if type(nbits) is not int or nbits not in PACKING:
        fail()
    return PACKING[nbits]


def packed_count(count: int, nbits: int) -> int:
    """Packed uint8 elements for ``count`` codes: ``count // 2`` at 4 bits, ``count`` at 8."""
    packing_name(nbits)
    return count // 2 if nbits == 4 else count


def raw_blocks(tensor: torch.Tensor) -> Iterator[bytes]:
    raw = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
    for offset in range(0, len(raw), C.BLOCK_BYTES):
        yield raw[offset : offset + C.BLOCK_BYTES].tobytes()


def raw_hash(tensor: torch.Tensor) -> str:
    checksum = hashlib.sha256()
    for block in raw_blocks(tensor):
        checksum.update(block)
    return checksum.hexdigest()


def validate_metadata(raw: bytes, shape: tuple[int, ...], *, nbits: int) -> dict[str, object]:
    """Native HQQ metadata of one target at the expected bit width ``nbits`` (4 or 8)."""
    packing = packing_name(nbits)
    meta =cast(dict[str, object], C.object_fields(C.read_json(raw, limit=16384), HQQ_KEYS))
    if C.canonical_json(meta) != raw:
        fail()
    for key, value in (("nbits", nbits), ("group_size", 128), ("axis", 1)):
        if type(meta[key]) is not int or meta[key] != value:
            fail()
    if (
        type(meta["shape"]) is not list
        or len(shape) != 2
        or any(type(d) is not int or d <= 0 for d in cast(list[object], meta["shape"]))
        or tuple(cast(list[int], meta["shape"])) != shape
        or shape[1] % 128
        or math.prod(shape) % 256
    ):
        fail()
    for key, expected_value in (
        ("scale", "float16"),
        ("zero", "float16"),
        ("packing", packing),
        ("unpack_view_dtype", "uint8"),
        ("compute_dtype", "float32"),
    ):
        if type(meta[key]) is not str or meta[key] != expected_value:
            fail()
    if meta["view_as_float"] is not False:
        fail()
    return meta


def validate_arrays(data: dict[str, torch.Tensor], shape: tuple[int, ...], *, nbits: int) -> None:
    if len(shape) != 2 or any(type(d) is not int or d <= 0 for d in shape):
        fail()
    count = math.prod(shape)
    if (
        set(data) != {"packed", "scale", "zero"}
        or count % 256
        or shape[1] % 128
        or packed_count(count, nbits) + count // 128 * 8 + 8 + C.MAX_PAYLOAD_HEADER_BYTES
        > C.MAX_TARGET_PAYLOAD_BYTES
    ):
        fail()
    groups = count // 128
    for name, dtype, dimensions in (
        ("packed", torch.uint8, (packed_count(groups, nbits), 128)),
        ("scale", torch.float16, (groups, 1)),
        ("zero", torch.float16, (groups, 1)),
    ):
        if data[name].dtype != dtype or tuple(data[name].shape) != dimensions:
            fail()
        if name != "packed" and not torch.isfinite(data[name]).all():
            fail()
    if not torch.all(data["scale"] > 0):
        fail()


def payload_header(
    path: Path,
    *,
    shape: tuple[int, ...],
    name: str | None = None,
    meta_sha256: str | None = None,
    nbits: int | None = None,
) -> dict[str, object] | None:
    """Check native layouts and byte spans before Safetensors allocates arrays.

    A target payload (``name`` is None) needs its bit width ``nbits``; an untouched one
    (``name`` given) has none.
    """
    with path.open("rb") as handle:
        prefix = handle.read(8)
        if len(prefix) != 8:
            fail()
        size = struct.unpack("<Q", prefix)[0]
        if not 0 < size <= C.MAX_PAYLOAD_HEADER_BYTES:
            fail()
        header = cast(
            dict[str, object], C.read_json(handle.read(size), limit=C.MAX_PAYLOAD_HEADER_BYTES)
        )
    meta = None
    expected: dict[str, tuple[str, tuple[int, ...], int]]
    if name is None:
        values = C.object_fields(header.pop("__metadata__", None), {"hqq_meta"})
        if type(values["hqq_meta"]) is not str:
            fail()
        encoded = values["hqq_meta"].encode("utf-8")
        if hashlib.sha256(encoded).hexdigest() != meta_sha256:
            fail()
        width = cast(int, nbits)
        meta = validate_metadata(encoded, shape, nbits=width)
        groups = math.prod(shape) // 128
        expected = {
            "packed": ("U8", (packed_count(groups, width), 128), 1),
            "scale": ("F16", (groups, 1), 2),
            "zero": ("F16", (groups, 1), 2),
        }
    else:
        expected = {name: ("BF16", shape, 2)}
    if set(header) != set(expected):
        fail()
    spans = []
    for key, (dtype, dimensions, width) in expected.items():
        row = C.object_fields(header[key], {"dtype", "shape", "data_offsets"})
        actual_shape = tuple(C.uint(v) for v in C.sequence(row["shape"], 8))
        offsets = C.sequence(row["data_offsets"], 2)
        if len(offsets) != 2 or row["dtype"] != dtype or actual_shape != dimensions:
            fail()
        start, stop = (C.uint(v) for v in offsets)
        if stop - start != math.prod(dimensions) * width:
            fail()
        spans.append((start, stop))
    end = 0
    for start, stop in sorted(spans):
        if start != end:
            fail()
        end = stop
    if 8 + size + end != path.stat().st_size:
        fail()
    return meta


def manifest_nbits(manifest: PackageManifest) -> int:
    """The bit width of a parsed HQQ manifest's arm; any other arm fails."""
    nbits = C.HQQ_NBITS.get(manifest.arm)
    if nbits is None:
        fail("package")
    return cast(int, nbits)


def verify_package(
    root: Path, *, expected_source_pin: str, expected_manifest_sha256: str, profile: Profile
) -> PackageManifest:
    path = root / "manifest.json"
    if not 0 < path.stat().st_size <= C.MAX_MANIFEST_BYTES:
        fail("package")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != C.digest(expected_manifest_sha256):
        fail("package")
    actual = C.inventory_regular_files(root)
    manifest = cast(
        "PackageManifest",
        C.parse_package_manifest(
            raw,
            expected_contract_sha256=CONTRACT_SHA256,
            expected_source_pin=expected_source_pin,
            profile=profile,
        ),
    )
    nbits = manifest_nbits(manifest)
    expected = [(r.path, r.nbytes, r.sha256) for r in manifest.files]
    observed = [(r.path, r.nbytes, r.sha256) for r in actual if r.path != "manifest.json"]
    if observed != expected:
        fail("package")
    by_name = {row.path: row for row in manifest.files}
    for name, source in (
        ("hf32_contract.py", Path(str(C.__file__))),
        ("hf32_hqq_decoder.py", Path(__file__)),
    ):
        if (
            name not in by_name
            or hashlib.sha256(source.read_bytes()).hexdigest() != by_name[name].sha256
        ):
            fail("package")
    for tensor in manifest.tensors:
        payload_header(
            root / tensor.payloads[0],
            shape=tensor.shape,
            name=tensor.name if tensor.role is None else None,
            meta_sha256=tensor.hqq_meta_sha256,
            nbits=None if tensor.role is None else nbits,
        )
        expected_lengths = (
            {"words": math.prod(tensor.shape)}
            if tensor.role is None
            else {
                "packed": packed_count(math.prod(tensor.shape), nbits),
                "scale": math.prod(tensor.shape) // 128,
                "zero": math.prod(tensor.shape) // 128,
            }
        )
        if dict(tensor.stream_lengths) != expected_lengths:
            fail("package")
    return manifest


class Dequantizer(Protocol):
    def dequantize(self, packed: torch.Tensor, meta: dict[str, object]) -> torch.Tensor: ...


@contextmanager
def vendor_quantizer(root: Path) -> Iterator[Dequantizer]:
    vendor = (root / "vendor").resolve()
    if any(name.split(".")[0] in {"hqq", "termcolor", "einops"} for name in sys.modules):
        fail("runtime")
    previous_bytecode = sys.dont_write_bytecode
    previous_aten = sys.modules.get("hqq_aten")
    sys.dont_write_bytecode = True
    sys.modules["hqq_aten"] = None  # type: ignore[assignment]
    sys.path.insert(0, str(vendor))
    os.environ.setdefault("USERNAME", "quantlab-worker")
    try:
        module = importlib.import_module("hqq.core.quantize")
        for name in ("hqq", "hqq.core.quantize", "termcolor", "einops"):
            imported = importlib.import_module(name)
            if not Path(str(imported.__file__)).resolve().is_relative_to(vendor):
                fail("runtime")
        yield cast(Dequantizer, module.Quantizer)
    finally:
        sys.path.remove(str(vendor))
        sys.dont_write_bytecode = previous_bytecode
        for name in list(sys.modules):
            if name.split(".")[0] in {"hqq", "termcolor", "einops"}:
                del sys.modules[name]
        if previous_aten is None:
            sys.modules.pop("hqq_aten", None)
        else:
            sys.modules["hqq_aten"] = previous_aten


def decode_native(
    data: dict[str, torch.Tensor],
    metadata: dict[str, object],
    quantizer: Dequantizer,
    *,
    nbits: int,
) -> torch.Tensor:
    shape = tuple(cast(list[int], metadata["shape"]))
    validate_metadata(C.canonical_json(metadata), shape, nbits=nbits)
    validate_arrays(data, shape, nbits=nbits)
    if not torch.cuda.is_available():
        fail("runtime")
    meta = dict(
        metadata,
        scale=data["scale"].to("cuda:0"),
        zero=data["zero"].to("cuda:0"),
        compute_dtype=torch.float32,
        unpack_view_dtype=torch.uint8,
    )
    result = quantizer.dequantize(data["packed"].to("cuda:0"), meta)
    if (
        result.dtype != torch.float32
        or tuple(result.shape) != shape
        or not torch.isfinite(result).all()
    ):
        fail("reconstruction")
    return result.to(device="cpu", dtype=torch.bfloat16)


def dense_blocks(path: Path, name: str, shape: tuple[int, ...]) -> Iterator[bytes]:
    payload_header(path, shape=shape, name=name)
    with path.open("rb") as handle:
        size = struct.unpack("<Q", handle.read(8))[0]
        handle.seek(8 + size)
        for raw in iter(lambda: handle.read(C.BLOCK_BYTES), b""):
            C.finite_bf16(raw)
            yield raw


def decode(
    root: Path,
    dense: Path,
    expected_anchor: str,
    *,
    expected_source_pin: str,
    expected_manifest_sha256: str,
    profile: Profile,
) -> dict[str, object]:
    manifest = verify_package(
        root,
        expected_source_pin=expected_source_pin,
        expected_manifest_sha256=expected_manifest_sha256,
        profile=profile,
    )
    if C.digest(expected_anchor) != manifest.decoded_anchor:
        fail("state_anchor")
    nbits = manifest_nbits(manifest)
    resolved = dense.resolve()
    if resolved.is_relative_to(root.resolve()) or root.resolve().is_relative_to(resolved):
        fail("package")
    dense.mkdir(parents=True, exist_ok=False)
    with vendor_quantizer(root) as quantizer:
        for index, tensor in enumerate(manifest.tensors):
            path = root / tensor.payloads[0]
            target = dense / f"{index:04d}.safetensors"
            if tensor.role is None:
                checksum = hashlib.sha256()
                for raw in dense_blocks(path, tensor.name, tensor.shape):
                    checksum.update(raw)
                if checksum.hexdigest() != tensor.source_sha256:
                    fail("reconstruction")
                shutil.copyfile(path, target)
            else:
                meta = payload_header(
                    path, shape=tensor.shape, meta_sha256=tensor.hqq_meta_sha256, nbits=nbits
                )
                assert meta is not None
                arrays = load_file(str(path), device="cpu")
                output = decode_native(arrays, meta, quantizer, nbits=nbits)
                if raw_hash(output) != tensor.decoded_sha256:
                    fail("reconstruction")
                save_file({tensor.name: output}, str(target))
                del output, arrays
    anchor = C.streamed_state_anchor(
        (
            tensor.name,
            tensor.shape,
            dense_blocks(dense / f"{index:04d}.safetensors", tensor.name, tensor.shape),
        )
        for index, tensor in enumerate(manifest.tensors)
    )
    if anchor != expected_anchor:
        fail("state_anchor")
    verify_package(
        root,
        expected_source_pin=expected_source_pin,
        expected_manifest_sha256=expected_manifest_sha256,
        profile=profile,
    )
    return {"state_anchor": anchor, "files": len(manifest.tensors)}


def main() -> None:
    import socket

    def denied(*args: object, **kwargs: object) -> None:
        raise OSError("Network disabled")

    socket.socket.connect = denied  # type: ignore[method-assign]
    socket.create_connection = denied  # type: ignore[assignment]
    sys.dont_write_bytecode = True
    root, dense, anchor, pin, manifest_sha, profile_name = sys.argv[1:7]
    result = decode(
        Path(root),
        Path(dense),
        anchor,
        expected_source_pin=pin,
        expected_manifest_sha256=manifest_sha,
        profile=C.profile_named(profile_name),
    )
    print(C.canonical_json(result).decode("utf-8"), end="")


if __name__ == "__main__":
    main()
