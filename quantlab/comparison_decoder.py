"""Standalone comparison decoder; only the common base runtime is external.

Usage: python -B comparison_decoder.py PACKAGE OUTPUT.safetensors EVIDENCE.json
HQQ requires cuda:0. Random uses CPU FP64 -> FP32 -> BF16 arithmetic.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import socket
import struct
import sys
from pathlib import Path
from typing import NoReturn, cast

import numpy as np
import torch
from numpy.typing import NDArray
from safetensors.torch import load_file, save_file

Record = dict[str, object]
DTYPES = {
    "float16": torch.float16,
    "float32": torch.float32,
    "int32": torch.int32,
    "uint8": torch.uint8,
}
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


def canonical(value: object) -> bytes:
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def obj(value: object) -> Record:
    if not isinstance(value, dict) or any(type(key) is not str for key in value):
        raise ValueError("JSON object required")
    return cast(Record, value)


def inventory_files(root: Path, *, manifest: bool = True) -> dict[str, Record]:
    result = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError("linked package file")
        if path.is_file() and (manifest or path.name != "manifest.json"):
            result[path.relative_to(root).as_posix()] = {
                "bytes": path.stat().st_size,
                "sha256": file_hash(path),
            }
    return result


def unpack(raw: NDArray[np.uint8], count: int, width: int) -> NDArray[np.uint8]:
    if width not in (1, 3) or count < 0 or raw.ndim != 1 or raw.dtype != np.uint8:
        raise ValueError("packed stream schema")
    bits = np.unpackbits(raw, bitorder="little")
    if len(raw) != (count * width + 7) // 8 or bits[count * width :].any():
        raise ValueError("packed stream padding")
    symbols: NDArray[np.uint8] = np.sum(
        bits[: count * width].reshape(count, width) << np.arange(width), axis=1
    ).astype(np.uint8)
    if width == 3 and np.any(symbols == 7):
        raise ValueError("reserved signed code")
    return symbols


def bf16_words(values: NDArray[np.float64]) -> NDArray[np.uint16]:
    with np.errstate(over="ignore", invalid="ignore"):
        raw = values.astype(np.float32).view(np.uint32)
        return ((raw + np.uint32(0x7FFF) + ((raw >> 16) & 1)) >> 16).astype(np.uint16)


def random_decode(tensors: dict[str, torch.Tensor], shape: tuple[int, ...]) -> torch.Tensor:
    if len(shape) != 2 or min(shape) < 1 or set(tensors) != {"mask", "exact", "codes", "scales"}:
        raise ValueError("random payload schema")
    rows, width = shape
    count = rows * width
    if (
        tensors["mask"].dtype != torch.uint8
        or tensors["codes"].dtype != torch.uint8
        or tensors["exact"].dtype != torch.uint16
        or tensors["scales"].dtype != torch.float32
    ):
        raise ValueError("random payload dtypes")
    mask = unpack(tensors["mask"].numpy(), count, 1).astype(np.bool_)
    exact = tensors["exact"].numpy()
    if exact.ndim != 1 or len(exact) != int(mask.sum()):
        raise ValueError("selected count")
    codes = unpack(tensors["codes"].numpy(), int((~mask).sum()), 3).astype(np.int64) - 3
    scales = tensors["scales"].numpy()
    groups = (width + 127) // 128
    if scales.shape != (rows * groups,) or not np.isfinite(scales).all() or np.any(scales <= 0):
        raise ValueError("scale schema")
    # Avoid a full FP64 model temporary; one row has an independent row-local map.
    output = np.empty(count, dtype=np.uint16)
    exact_offset = code_offset = 0
    for row in range(rows):
        section = slice(row * width, (row + 1) * width)
        selected = mask[section]
        n = int(selected.sum())
        output[section][selected] = exact[exact_offset : exact_offset + n]
        row_codes = np.zeros(width, dtype=np.int64)
        row_codes[~selected] = codes[code_offset : code_offset + width - n]
        scale = np.repeat(scales[row * groups : (row + 1) * groups], 128)[:width].astype(np.float64)
        output[section][~selected] = bf16_words(row_codes.astype(np.float64) * scale)[~selected]
        exact_offset += n
        code_offset += width - n
    result = torch.from_numpy(output.reshape(shape)).view(torch.bfloat16)
    if not torch.isfinite(result).all():
        raise ValueError("nonfinite reconstruction")
    return result


def vendor_modules(root: Path) -> Record:
    vendor = (root / "vendor").resolve()
    sys.path.insert(0, str(vendor))
    os.environ.setdefault("USERNAME", "quantlab-worker")
    paths: Record = {}
    for name in ("hqq", "termcolor", "einops"):
        module = importlib.import_module(name)
        path = Path(str(module.__file__)).resolve()
        if not path.is_relative_to(vendor):
            raise ValueError("module is outside bundled vendor: " + name)
        paths[name] = str(path)
    return paths


def hqq_decode(tensors: dict[str, torch.Tensor], metadata: Record, device: str) -> torch.Tensor:
    if set(metadata) != HQQ_KEYS or set(tensors) != {"packed", "scale", "zero"}:
        raise ValueError("HQQ metadata keys")
    nbits = metadata["nbits"]
    if (
        nbits not in (3, 4)
        or metadata["axis"] != 1
        or metadata["group_size"] != 128
        or metadata["view_as_float"] is not False
        or metadata["compute_dtype"] != "float32"
    ):
        raise ValueError("HQQ fixed settings")
    if metadata["packing"] != ("3bit_32" if nbits == 3 else "4bit_u8"):
        raise ValueError("HQQ packing")
    for field in ("scale", "zero"):
        if (
            metadata[field] not in ("float16", "float32")
            or tensors[field].dtype != DTYPES[str(metadata[field])]
        ):
            raise ValueError("HQQ native metadata dtype")
        if not torch.isfinite(tensors[field]).all():
            raise ValueError("HQQ metadata nonfinite")
    if tensors["packed"].dtype != (torch.int32 if nbits == 3 else torch.uint8):
        raise ValueError("HQQ packed dtype")
    quantizer = importlib.import_module("hqq.core.quantize").Quantizer
    meta = dict(metadata)
    meta.update(
        scale=tensors["scale"].to(device),
        zero=tensors["zero"].to(device),
        compute_dtype=torch.float32,
        unpack_view_dtype=DTYPES[str(metadata["unpack_view_dtype"])],
    )
    result = cast(torch.Tensor, quantizer.dequantize(tensors["packed"].to(device), meta))
    if result.dtype != torch.float32 or not torch.isfinite(result).all():
        raise ValueError("HQQ FP32 reconstruction")
    return result.to(dtype=torch.bfloat16, device="cpu")


def raw_hash(tensor: torch.Tensor) -> str:
    return hashlib.sha256(
        tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
    ).hexdigest()


def state_hash(state: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name in sorted(state, key=lambda x: x.encode("utf-8")):
        tensor = state[name].detach().cpu().contiguous()
        if tensor.dtype != torch.bfloat16 or not torch.isfinite(tensor).all():
            raise ValueError("BF16 finite state required")
        raw = tensor.reshape(-1).view(torch.uint8).numpy().tobytes()
        label = name.encode("utf-8")
        digest.update(struct.pack("<I", len(label)) + label + struct.pack("<I", 4) + b"BF16")
        digest.update(struct.pack("<I", tensor.ndim))
        for dim in tensor.shape:
            digest.update(struct.pack("<Q", dim))
        digest.update(struct.pack("<Q", len(raw)) + raw)
    return digest.hexdigest()


def decode_package(root: Path, *, progress: object = None) -> dict[str, torch.Tensor]:
    before = inventory_files(root)
    manifest = obj(json.loads((root / "manifest.json").read_text(encoding="utf-8")))
    if manifest["format"] != "comparison-v1" or manifest["files"] != inventory_files(
        root, manifest=False
    ):
        raise ValueError("package inventory mismatch")
    arm = manifest["arm"]
    if arm not in ("hqq3", "hqq4", "random3-seed2129"):
        raise ValueError("arm schema")
    if arm != "random3-seed2129":
        vendor_modules(root)
    entries = obj(manifest["tensors"])
    state: dict[str, torch.Tensor] = {}
    for index, (name, value) in enumerate(entries.items()):
        row = obj(value)
        shape = tuple(cast(list[int], row["shape"]))
        relative = str(row["file"])
        path = (root / relative).resolve()
        if not path.is_relative_to(root.resolve()) or relative not in cast(
            dict[str, object], manifest["files"]
        ):
            raise ValueError("payload path")
        data = load_file(str(path), device="cpu")
        if row["target"] is True:
            tensor = (
                random_decode(data, shape)
                if arm == "random3-seed2129"
                else hqq_decode(data, obj(row["metadata"]), "cuda:0")
            )
        else:
            tensor = data[name]
            if raw_hash(tensor) != row["source_sha256"]:
                raise ValueError("untouched bits")
        if (
            tuple(tensor.shape) != shape
            or tensor.dtype != torch.bfloat16
            or not torch.isfinite(tensor).all()
            or raw_hash(tensor) != row["decoded_sha256"]
        ):
            raise ValueError("decoded shape/dtype/finite/bits")
        state[name] = tensor
        if callable(progress):
            progress(index + 1, len(entries), "decode")
    if state_hash(state) != manifest["state_sha256"] or inventory_files(root) != before:
        raise ValueError("state anchor or package mutation")
    return state


def main() -> None:
    def denied(*args: object, **kwargs: object) -> NoReturn:
        raise OSError("Network disabled")

    socket.socket = denied  # type: ignore[misc, assignment]  # Process-local offline guard.
    socket.create_connection = denied
    sys.dont_write_bytecode = True
    package, output, evidence = map(Path, sys.argv[1:4])
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(output.parent / "torchinductor-cache"))
    before = inventory_files(package)
    state = decode_package(package)
    save_file(state, str(output))
    paths = {
        name: str(getattr(sys.modules[name], "__file__", ""))
        for name in ("hqq", "termcolor", "einops")
        if name in sys.modules
    }
    Path(evidence).write_bytes(
        canonical(
            {
                "state_sha256": state_hash(state),
                "module_paths": paths,
                "package_unchanged": inventory_files(package) == before,
            }
        )
    )


if __name__ == "__main__":
    main()
