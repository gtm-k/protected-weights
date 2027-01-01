"""Standalone bounded decoder. No project imports or source checkpoint are required."""

from __future__ import annotations

import hashlib
import json
import math
import stat
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, cast

import numpy as np
import torch
from numpy.typing import NDArray

TRUSTED_INVENTORY_SHA256 = "ffa622919918271f7ea0dd759fe845f6ee729fdc2e86ab967f85a3baabf0944d"
ASSETS = (
    "config.json",
    "generation_config.json",
    "merges.txt",
    "tokenizer_config.json",
    "tokenizer.json",
    "vocab.json",
)
PACKAGE_FILES = frozenset(
    (*ASSETS, "source-inventory.json", "decoder.py", "payload.bin", "untouched.safetensors")
)


class DecodeError(Exception):
    """Local typed error bridge: validated code/section/indices plus raw local detail."""

    def __init__(self, reason: str, *, indices: tuple[int, ...] = ()) -> None:
        self.code = "INTEGRITY"
        self.section = "decode"
        self.indices = indices
        self.reason = reason
        super().__init__(reason)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def canonical_json(value: object, *, newline: bool = True) -> bytes:
    return (
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        )
        + ("\n" if newline else "")
    ).encode("utf-8")


def _obj(value: object, keys: set[str] | None = None) -> dict[str, object]:
    if not isinstance(value, dict) or not all(type(k) is str for k in value):
        raise DecodeError("object schema")
    result = cast(dict[str, object], value)
    if keys is not None and set(result) != keys:
        raise DecodeError("unknown or missing keys")
    return result


def _list(value: object) -> list[object]:
    if not isinstance(value, list):
        raise DecodeError("list schema")
    return cast(list[object], value)


def _int(value: object, maximum: int = 2**63 - 1) -> int:
    if type(value) is not int or not 0 <= value <= maximum:
        raise DecodeError("integer bound")
    return value


def _sha(value: object) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(c not in "0123456789abcdef" for c in value)
    ):
        raise DecodeError("sha256 schema")
    return value


def _pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise DecodeError("duplicate JSON key")
        result[key] = value
    return result


def read_json(raw: bytes, limit: int) -> dict[str, object]:
    if len(raw) > limit or raw.startswith(b"\xef\xbb\xbf"):
        raise DecodeError("bounded UTF8 JSON")
    try:
        parsed: object = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_pairs,
            parse_constant=lambda x: (_ for _ in ()).throw(DecodeError("nonfinite JSON")),
        )
        return _obj(parsed)
    except (UnicodeError, ValueError, RecursionError) as error:
        raise DecodeError("invalid JSON") from error


@dataclass(frozen=True)
class FixtureAuthority:
    """Private in-process tests explicitly pin synthetic inventory bytes and SHA."""

    raw: bytes
    sha256: str

    def __post_init__(self) -> None:
        if (
            _sha(self.sha256) == TRUSTED_INVENTORY_SHA256
            or hashlib.sha256(self.raw).hexdigest() != self.sha256
        ):
            raise DecodeError("fixture authority pin")


@dataclass(frozen=True)
class TensorInfo:
    name: str
    shape: tuple[int, ...]
    numel: int
    sha256: str
    target: bool


@dataclass(frozen=True)
class Inventory:
    raw: bytes
    sha256: str
    source_sha256: str
    source_bytes: int
    tensors: tuple[TensorInfo, ...]


def parse_inventory(raw: bytes, trusted_sha: str) -> Inventory:
    if hashlib.sha256(raw).hexdigest() != trusted_sha:
        raise DecodeError("inventory hash")
    obj = _obj(
        read_json(raw, 1024 * 1024),
        {
            "schema_version",
            "model_id",
            "revision",
            "source_file",
            "source_sha256",
            "source_bytes",
            "tensors",
        },
    )
    if (
        obj["schema_version"] != 1
        or type(obj["schema_version"]) is not int
        or obj["source_file"] != "model.safetensors"
    ):
        raise DecodeError("inventory schema")
    if (
        obj["model_id"] != "Qwen/Qwen3-0.6B"
        or obj["revision"] != "c1899de289a04d12100db370d81485cdf75e47ca"
    ):
        raise DecodeError("inventory model")
    tensors = []
    previous = ""
    for item in _list(obj["tensors"]):
        row = _obj(item, {"name", "shape", "dtype", "numel", "nbytes", "sha256", "target"})
        name = row["name"]
        if not isinstance(name, str) or not name or len(name) > 256 or name <= previous:
            raise DecodeError("inventory names/order")
        previous = name
        dims = tuple(_int(x, 2**31 - 1) for x in _list(row["shape"]))
        if len(dims) > 8 or any(x == 0 for x in dims):
            raise DecodeError("inventory dimensions")
        numel = math.prod(dims)
        if (
            numel != _int(row["numel"])
            or 2 * numel != _int(row["nbytes"])
            or row["dtype"] != "BF16"
        ):
            raise DecodeError("inventory dtype/count")
        if type(row["target"]) is not bool or (row["target"] and len(dims) != 2):
            raise DecodeError("inventory target shape")
        tensors.append(TensorInfo(name, dims, numel, _sha(row["sha256"]), row["target"]))
    if not tensors or len(tensors) > 1024:
        raise DecodeError("inventory tensor bound")
    return Inventory(
        raw, trusted_sha, _sha(obj["source_sha256"]), _int(obj["source_bytes"]), tuple(tensors)
    )


@dataclass(frozen=True)
class Span:
    offset: int
    nbytes: int


@dataclass(frozen=True)
class Target:
    info: TensorInfo
    groups: int
    eligible: int
    protected: int
    mask: Span
    exact: Span
    codes: Span
    scales: Span


@dataclass(frozen=True)
class Package:
    path: Path
    inventory: Inventory
    manifest: dict[str, object]
    targets: tuple[Target, ...]
    untouched: dict[str, tuple[int, int]]


def _span(value: object, offset: int, nbytes: int) -> Span:
    obj = _obj(value, {"offset", "nbytes"})
    if _int(obj["offset"]) != offset or _int(obj["nbytes"]) != nbytes:
        raise DecodeError("span/count/coverage")
    return Span(offset, nbytes)


def _read_span(stream: BinaryIO, span: Span) -> bytes:
    stream.seek(span.offset)
    raw = stream.read(span.nbytes)
    if len(raw) != span.nbytes:
        raise DecodeError("truncated payload")
    return raw


def unpack_bits(raw: bytes, count: int, width: int) -> NDArray[np.uint8]:
    if len(raw) != (count * width + 7) // 8:
        raise DecodeError("bitstream length")
    if count * width % 8 and raw[-1] >> (count * width % 8):
        raise DecodeError("nonzero padding")
    result = np.empty(count, dtype=np.uint8)
    data = np.frombuffer(raw + b"\0", dtype=np.uint8)
    for start in range(0, count, 1024 * 1024):
        indices = np.arange(start, min(start + 1024 * 1024, count), dtype=np.int64) * width
        vals = data[indices // 8].astype(np.uint16) | (
            data[indices // 8 + 1].astype(np.uint16) << 8
        )
        result[start : start + len(indices)] = (vals >> (indices % 8)) & ((1 << width) - 1)
    if width == 3 and np.any(result == 7):
        raise DecodeError("reserved symbol7")
    return result


def safetensor_spans(
    path: Path, expected: tuple[TensorInfo, ...], *, check_hash: bool
) -> dict[str, tuple[int, int]]:
    with path.open("rb") as stream:
        prefix = stream.read(8)
        if len(prefix) != 8:
            raise DecodeError("safetensors header")
        length = struct.unpack("<Q", prefix)[0]
        if length > 1024 * 1024:
            raise DecodeError("safetensors header bound")
        header = read_json(stream.read(length), 1024 * 1024)
        if "__metadata__" in header:
            metadata = _obj(header.pop("__metadata__"))
            if not all(isinstance(value, str) for value in metadata.values()):
                raise DecodeError("safetensors metadata")
        if set(header) != {x.name for x in expected}:
            raise DecodeError("untouched names")
        spans: dict[str, tuple[int, int]] = {}
        ordered = []
        for info in expected:
            row = _obj(header[info.name], {"dtype", "shape", "data_offsets"})
            if (
                row["dtype"] != "BF16"
                or tuple(_int(x, 2**31 - 1) for x in _list(row["shape"])) != info.shape
            ):
                raise DecodeError("safetensors dtype/shape")
            pair = _list(row["data_offsets"])
            if len(pair) != 2:
                raise DecodeError("safetensors offsets")
            start, end = (_int(x) for x in pair)
            if end - start != info.numel * 2:
                raise DecodeError("safetensors length")
            spans[info.name] = (8 + length + start, info.numel * 2)
            ordered.append((start, end))
            if check_hash:
                stream.seek(8 + length + start)
                h = hashlib.sha256()
                remaining = info.numel * 2
                while remaining:
                    block = stream.read(min(remaining, 1024 * 1024))
                    if not block:
                        raise DecodeError("safetensors truncated")
                    h.update(block)
                    remaining -= len(block)
                if h.hexdigest() != info.sha256:
                    raise DecodeError("untouched tensor hash " + info.name)
                stream.seek(8 + length + start)
                remaining = info.numel * 2
                while remaining:
                    raw = stream.read(min(remaining, 1024 * 1024))
                    raw_words = np.frombuffer(raw, dtype="<u2")
                    if np.any((raw_words & 0x7F80) == 0x7F80):
                        raise DecodeError("nonfinite safetensors")
                    remaining -= len(raw)
        end = 0
        for start, stop in sorted(ordered):
            if start != end or stop < start:
                raise DecodeError("safetensors coverage/alias")
            end = stop
        if 8 + length + end != path.stat().st_size:
            raise DecodeError("safetensors extra bytes")
    return spans


def is_link(path: Path) -> bool:
    try:
        attributes = getattr(path.lstat(), "st_file_attributes", 0)
    except OSError:
        return path.is_symlink()
    return path.is_symlink() or bool(attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def _check_reconstruction(
    mask: NDArray[np.uint8], symbols: NDArray[np.uint8], scales: NDArray[np.float32]
) -> None:
    # Validate every reconstructed eligible value before any torch tensor is made.
    rows, width = mask.shape
    groups = (width + 127) // 128
    cursor = 0
    for row in range(rows):
        for column in range(0, width, 128):
            count = int(np.count_nonzero(mask[row, column : column + 128] == 0))
            q = symbols[cursor : cursor + count].astype(np.int64) - 3
            cursor += count
            with np.errstate(over="ignore", invalid="ignore"):
                raw = (
                    (q.astype(np.float64) * float(scales[row * groups + column // 128]))
                    .astype(np.float32)
                    .view(np.uint32)
                )
                decoded = ((raw + np.uint32(32767) + ((raw >> 16) & 1)) >> 16).astype(np.uint16)
            if np.any((decoded & 0x7F80) == 0x7F80):
                raise DecodeError("nonfinite reconstruction", indices=(row, column // 128))


def _inspect_package(package_dir: Path, authority: FixtureAuthority | None) -> Package:
    try:
        if is_link(package_dir) or not package_dir.is_dir():
            raise DecodeError("package directory/link")
        entries = list(package_dir.iterdir())
        if {x.name for x in entries} != PACKAGE_FILES | {"manifest.json"}:
            raise DecodeError("extra/missing file")
        if any(is_link(x) or not x.is_file() for x in entries):
            raise DecodeError("path/symlink")
        inventory_path = package_dir / "source-inventory.json"
        if inventory_path.stat().st_size > 1024 * 1024:
            raise DecodeError("inventory bound")
        trusted = TRUSTED_INVENTORY_SHA256 if authority is None else authority.sha256
        inventory = parse_inventory(inventory_path.read_bytes(), trusted)
        path = package_dir / "manifest.json"
        if path.stat().st_size > 8 * 1024 * 1024:
            raise DecodeError("manifest bound")
        obj = _obj(
            read_json(path.read_bytes(), 8 * 1024 * 1024),
            {
                "schema_version",
                "codec_version",
                "selector",
                "source_sha256",
                "inventory_sha256",
                "group_size",
                "cast_path",
                "files",
                "tensors",
            },
        )
        if (
            type(obj["schema_version"]) is not int
            or obj["schema_version"] != 1
            or obj["codec_version"] != "primefib-v1"
            or obj["selector"] not in ("prime", "fibonacci", "union")
            or obj["group_size"] != 128
            or type(obj["group_size"]) is not int
            or obj["cast_path"] != "f64-f32-bf16-rne"
        ):
            raise DecodeError("manifest configuration")
        if obj["source_sha256"] != inventory.source_sha256 or obj["inventory_sha256"] != trusted:
            raise DecodeError("manifest authority hashes")
        names = []
        for value in _list(obj["files"]):
            row = _obj(value, {"path", "nbytes", "sha256"})
            name = row["path"]
            if not isinstance(name, str) or name not in PACKAGE_FILES:
                raise DecodeError("basename allowlist path")
            names.append(name)
            file = package_dir / name
            if file.stat().st_size != _int(row["nbytes"]) or sha256_file(file) != _sha(
                row["sha256"]
            ):
                raise DecodeError("file hash/length " + name)
        if names != sorted(PACKAGE_FILES):
            raise DecodeError("file inventory names/order")
        targets = []
        infos = tuple(x for x in inventory.tensors if x.target)
        rows = _list(obj["tensors"])
        if len(rows) != len(infos):
            raise DecodeError("target records count")
        offset = 0
        with (package_dir / "payload.bin").open("rb") as stream:
            for value, info in zip(rows, infos, strict=True):
                row = _obj(
                    value,
                    {
                        "name",
                        "shape",
                        "dtype",
                        "numel",
                        "rows",
                        "width",
                        "groups",
                        "eligible_count",
                        "protected_count",
                        "mask",
                        "exact",
                        "codes",
                        "scales",
                    },
                )
                r, w = info.shape
                groups = r * ((w + 127) // 128)
                if (
                    row["name"] != info.name
                    or tuple(_int(x, 2**31 - 1) for x in _list(row["shape"])) != info.shape
                    or row["dtype"] != "BF16"
                    or _int(row["numel"]) != info.numel
                    or _int(row["rows"]) != r
                    or _int(row["width"]) != w
                    or _int(row["groups"]) != groups
                ):
                    raise DecodeError("target shape/name/dtype/count")
                mask = _span(row["mask"], offset, (info.numel + 7) // 8)
                bits = unpack_bits(_read_span(stream, mask), info.numel, 1)
                protected = int(np.count_nonzero(bits))
                eligible = info.numel - protected
                if (
                    _int(row["protected_count"]) != protected
                    or _int(row["eligible_count"]) != eligible
                ):
                    raise DecodeError("mask popcount/count")
                offset += mask.nbytes
                exact = _span(row["exact"], offset, protected * 2)
                exact_words = np.frombuffer(_read_span(stream, exact), dtype="<u2")
                if np.any((exact_words & 0x7F80) == 0x7F80):
                    raise DecodeError("nonfinite exact")
                offset += exact.nbytes
                codes = _span(row["codes"], offset, (eligible * 3 + 7) // 8)
                code_values = unpack_bits(_read_span(stream, codes), eligible, 3)
                offset += codes.nbytes
                scales = _span(row["scales"], offset, groups * 4)
                values = np.frombuffer(_read_span(stream, scales), dtype="<f4")
                if np.any(~np.isfinite(values)) or np.any(values <= 0):
                    raise DecodeError("invalid scale")
                matrix_mask = bits.reshape(r, w)
                for start in range(0, w, 128):
                    count = np.count_nonzero(matrix_mask[:, start : start + 128] == 0, axis=1)
                    selected = values.reshape(r, -1)[:, start // 128]
                    if np.any(selected[count == 0] != np.float32(1)):
                        raise DecodeError("noncanonical no-eligible scale")
                _check_reconstruction(matrix_mask, code_values, values)
                offset += scales.nbytes
                targets.append(
                    Target(info, groups, eligible, protected, mask, exact, codes, scales)
                )
        if offset != (package_dir / "payload.bin").stat().st_size:
            raise DecodeError("payload coverage/extra bytes")
        untouched = safetensor_spans(
            package_dir / "untouched.safetensors",
            tuple(x for x in inventory.tensors if not x.target),
            check_hash=True,
        )
        return Package(package_dir, inventory, obj, tuple(targets), untouched)
    except DecodeError:
        raise
    except (OSError, ValueError, TypeError, OverflowError) as error:
        raise DecodeError("package read/schema") from error


def inspect_package(package_dir: Path) -> Package:
    """Inspect a production package against the embedded trusted inventory pin."""
    return _inspect_package(package_dir, None)


def _inspect_fixture(package_dir: Path, authority: FixtureAuthority) -> Package:
    """Private synthetic inspection with explicitly pinned fixture bytes."""
    return _inspect_package(package_dir, authority)


def _decode_checked(package: Package) -> dict[str, torch.Tensor]:
    result: dict[str, torch.Tensor] = {}
    with (package.path / "untouched.safetensors").open("rb") as stream:
        for info in package.inventory.tensors:
            if info.target:
                continue
            offset, count = package.untouched[info.name]
            stream.seek(offset)
            words = np.frombuffer(stream.read(count), dtype="<i2").copy().reshape(info.shape)
            result[info.name] = torch.from_numpy(words).view(torch.bfloat16)
    with (package.path / "payload.bin").open("rb") as stream:
        for record in package.targets:
            info = record.info
            mask = unpack_bits(_read_span(stream, record.mask), info.numel, 1).astype(bool)
            exact = np.frombuffer(_read_span(stream, record.exact), dtype="<u2")
            symbols = unpack_bits(_read_span(stream, record.codes), record.eligible, 3)
            scales = np.frombuffer(_read_span(stream, record.scales), dtype="<f4")
            words = np.empty(info.numel, dtype=np.uint16)
            words[mask] = exact
            rows, width = info.shape
            mask_rows = mask.reshape(rows, width)
            matrix = words.reshape(rows, width)
            cursor = 0
            for row in range(rows):
                for column in range(0, width, 128):
                    eligible = ~mask_rows[row, column : column + 128]
                    n = int(np.count_nonzero(eligible))
                    q = symbols[cursor : cursor + n].astype(np.int64) - 3
                    cursor += n
                    scale = float(scales[row * ((width + 127) // 128) + column // 128])
                    raw = (q.astype(np.float64) * scale).astype(np.float32).view(np.uint32)
                    decoded = ((raw + np.uint32(32767) + ((raw >> 16) & 1)) >> 16).astype(np.uint16)
                    if np.any((decoded & 0x7F80) == 0x7F80):
                        raise DecodeError("nonfinite reconstruction", indices=(row, column // 128))
                    matrix[row, column : column + 128][eligible] = decoded
            result[info.name] = torch.from_numpy(words.view(np.int16).reshape(info.shape)).view(
                torch.bfloat16
            )
    return result


def decode_checkpoint(package_dir: Path) -> dict[str, torch.Tensor]:
    return _decode_checked(inspect_package(package_dir))


def _decode_fixture(package_dir: Path, authority: FixtureAuthority) -> dict[str, torch.Tensor]:
    return _decode_checked(_inspect_fixture(package_dir, authority))
