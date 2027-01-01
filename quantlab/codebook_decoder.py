"""Counted standalone BF16 codebook decoder; imports no quantlab or fitter.

Python3.11, torch2.8.0, NumPy2.2.6 and Safetensors are external fixed runtime.
Usage: python -I -B codebook_decoder.py PACKAGE DENSE EVIDENCE EXPECTED_STATE_SHA256
"""
from __future__ import annotations

import hashlib
import json
import socket
import struct
import sys
from collections.abc import Callable
from pathlib import Path
from typing import NoReturn, cast

import numpy as np
import torch
from numpy.typing import NDArray
from safetensors.torch import load_file, save_file

Record = dict[str, object]
Progress = Callable[[int, int, str], None]
ARMS = ("uniform3-fit10", "golden3-fit10", "prime-uniform3-fit10", "prime-golden3-fit10")
MAGNITUDE_ARM = "magnitude-uniform3-fit10"
SUPPORTED_ARMS = (*ARMS, MAGNITUDE_ARM)


def mask_mode(arm: str) -> str:
    if arm not in SUPPORTED_ARMS:
        raise ValueError("supported codebook arm required")
    return "magnitude" if arm == MAGNITUDE_ARM else (
        "prime" if arm.startswith("prime-") else "implicit-none")


ASSETS = ("config.json", "generation_config.json", "merges.txt",
          "tokenizer_config.json", "tokenizer.json", "vocab.json")


def canonical(value: object) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def obj(value: object) -> Record:
    if not isinstance(value, dict) or any(type(key) is not str for key in value):
        raise ValueError("JSON object required")
    return cast(Record, value)


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def inventory_files(root: Path, *, manifest: bool = True) -> dict[str, Record]:
    result = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError("linked package file")
        if path.is_file() and (manifest or path != root / "manifest.json"):
            result[path.relative_to(root).as_posix()] = {
                "bytes": path.stat().st_size, "sha256": file_hash(path)}
    return result


def table(ruler: str) -> NDArray[np.float64]:
    if ruler == "uniform":
        a, b = float.fromhex("0x1.5555555555555p-2"), float.fromhex("0x1.5555555555555p-1")
    elif ruler == "golden":
        a, b = float.fromhex("0x1.8722191a02d61p-2"), float.fromhex("0x1.3c6ef372fe94fp-1")
    else:
        raise ValueError("codebook ruler")
    return np.array([-1.0, -b, -a, 0.0, a, b, 1.0], dtype=np.float64)


def unpack(raw: NDArray[np.uint8], count: int, width: int) -> NDArray[np.uint8]:
    if width not in (1, 3) or count < 0 or raw.ndim != 1 or raw.dtype != np.uint8:
        raise ValueError("packed stream schema")
    if len(raw) != (count * width + 7) // 8:
        raise ValueError("packed stream length")
    bits = np.unpackbits(raw, bitorder="little")
    if bits[count * width:].any():
        raise ValueError("packed stream padding")
    symbols = np.zeros(count, dtype=np.uint8)
    for bit in range(width):
        symbols |= (bits[bit:count * width:width] << bit).astype(np.uint8)
    if width == 3 and np.any(symbols == 7):
        raise ValueError("reserved code7")
    return symbols


def bf16_words(values: NDArray[np.float64]) -> NDArray[np.uint16]:
    with np.errstate(over="ignore", invalid="ignore"):
        raw = values.astype(np.float32).view(np.uint32)
        return ((raw + np.uint32(0x7FFF) + ((raw >> 16) & 1)) >> 16).astype(np.uint16)


def raw_hash(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.detach().cpu().contiguous().reshape(-1)
                          .view(torch.uint8).numpy().tobytes()).hexdigest()


def state_hash(state: dict[str, torch.Tensor]) -> str:
    """Independent implementation of the canonical physical BF16 state framing."""
    digest = hashlib.sha256()
    for name in sorted(state, key=lambda label: label.encode("utf-8")):
        tensor = state[name].detach().cpu().contiguous()
        if tensor.dtype != torch.bfloat16 or not torch.isfinite(tensor).all():
            raise ValueError("finite BF16 state required")
        raw = tensor.reshape(-1).view(torch.uint8).numpy().tobytes()
        label = name.encode("utf-8")
        digest.update(struct.pack("<I", len(label)) + label + struct.pack("<I", 4) + b"BF16")
        digest.update(struct.pack("<I", tensor.ndim))
        for dimension in tensor.shape:
            digest.update(struct.pack("<Q", dimension))
        digest.update(struct.pack("<Q", len(raw)) + raw)
    return digest.hexdigest()


def read_package(root: Path) -> tuple[Record, dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    manifest = obj(json.loads((root / "manifest.json").read_text(encoding="utf-8")))
    if (manifest.get("format") != "codebook-fit10-v1" or manifest.get("arm") not in SUPPORTED_ARMS
            or manifest.get("files") != inventory_files(root, manifest=False)):
        raise ValueError("package inventory or format")
    files = obj(manifest["files"])
    roles = obj(manifest["file_roles"])
    if set(roles) != set(files) | {"manifest.json"}:
        raise ValueError("file role set")
    if (roles.get("targets.safetensors") != "target"
            or roles.get("untouched.safetensors") != "untouched"
            or any(role != "nonpayload" for name, role in roles.items()
                   if name not in ("targets.safetensors", "untouched.safetensors"))):
        raise ValueError("file roles")
    if not {"targets.safetensors", "untouched.safetensors", "codebook_decoder.py",
            "DECODE.txt", "source_inventory.json"} <= files.keys():
        raise ValueError("required package files")
    if not set(ASSETS) <= files.keys():
        raise ValueError("required config/tokenizer assets")
    payload = load_file(str(root / "targets.safetensors"), device="cpu")
    untouched = load_file(str(root / "untouched.safetensors"), device="cpu")
    ruler = "golden" if "golden" in str(manifest["arm"]) else "uniform"
    coeff = payload.get("codebook")
    expected = table(ruler)
    if (coeff is None or coeff.dtype != torch.float64 or coeff.shape != (7,)
            or coeff.numpy().tobytes() != expected.tobytes()
            or manifest.get("codebook_hex") != [float(x).hex() for x in expected]):
        raise ValueError("codebook binary64 words")
    if manifest.get("mask_mode") != mask_mode(str(manifest["arm"])):
        raise ValueError("mask mode")
    entries = obj(manifest["tensors"])
    expected_keys = {"codebook"}
    expected_untouched = set()
    prefixes = set()
    for name, value in entries.items():
        row = obj(value)
        shape = row.get("shape")
        if (not isinstance(shape, list) or not shape
                or any(type(dimension) is not int or dimension < 1 for dimension in shape)):
            raise ValueError("tensor shape")
        if row.get("target") is True:
            if len(shape) != 2 or cast(int, shape[1]) % 128:
                raise ValueError("full group matrix")
            prefix = str(row["prefix"])
            if prefix in prefixes:
                raise ValueError("duplicate target prefix")
            prefixes.add(prefix)
            expected_keys |= {prefix + ".codes", prefix + ".scales"}
            if manifest["mask_mode"] != "implicit-none":
                expected_keys |= {prefix + ".mask", prefix + ".exact"}
        elif row.get("target") is False:
            expected_untouched.add(name)
        else:
            raise ValueError("target flag")
    if set(payload) != expected_keys or set(untouched) != expected_untouched:
        raise ValueError("payload tensor key set")
    return manifest, payload, untouched


def target_decode(payload: dict[str, torch.Tensor], prefix: str, shape: tuple[int, ...],
                  prime: bool, coeff: NDArray[np.float64]) -> torch.Tensor:
    count = shape[0] * shape[1]
    groups = count // 128
    codes_tensor, scale_tensor = payload[prefix + ".codes"], payload[prefix + ".scales"]
    if codes_tensor.dtype != torch.uint8 or scale_tensor.dtype != torch.float32:
        raise ValueError("code/scale dtype")
    scales = scale_tensor.numpy()
    if scales.shape != (groups,) or np.any(scales <= 0) or not np.isfinite(scales).all():
        raise ValueError("positive finite FP32 scales")
    # Even unused levels must be finite, as required for every valid candidate.
    for start in range(0, groups, 1024):
        levels = bf16_words(scales[start:start + 1024].astype(np.float64)[:, None] * coeff)
        if np.any((levels & 0x7F80) == 0x7F80):
            raise ValueError("nonfinite scale levels")
    if prime:
        mask_tensor, exact_tensor = payload[prefix + ".mask"], payload[prefix + ".exact"]
        if mask_tensor.dtype != torch.uint8 or exact_tensor.dtype != torch.uint16:
            raise ValueError("mask/exact dtype")
        mask = unpack(mask_tensor.numpy(), count, 1).astype(np.bool_)
        exact = exact_tensor.numpy()
        if exact.shape != (int(np.count_nonzero(mask)),):
            raise ValueError("exact count")
    else:
        mask = np.zeros(count, dtype=np.bool_)
        exact = np.empty(0, dtype=np.uint16)
    codes = unpack(codes_tensor.numpy(), int(np.count_nonzero(~mask)), 3)
    output = np.empty(count, dtype=np.uint16)
    output[mask] = exact
    offset = 0
    for start in range(0, groups, 1024):
        end = min(start + 1024, groups)
        section = slice(start * 128, end * 128)
        selected = ~mask[section]
        n = int(np.count_nonzero(selected))
        full_codes = np.full((end - start) * 128, 3, dtype=np.uint8)
        full_codes[selected] = codes[offset:offset + n]
        products = coeff[full_codes.reshape(-1, 128)] * scales[start:end].astype(np.float64)[:, None]
        output[section][selected] = bf16_words(products).reshape(-1)[selected]
        offset += n
    result = torch.from_numpy(output.reshape(shape)).view(torch.bfloat16)
    if not torch.isfinite(result).all():
        raise ValueError("nonfinite decoded target")
    return result


def decode_package(root: Path, *, expected_anchor: str | None = None,
                   progress: Progress | None = None) -> dict[str, torch.Tensor]:
    before = inventory_files(root)
    manifest, payload, untouched = read_package(root)
    if expected_anchor is not None and expected_anchor != manifest["state_sha256"]:
        raise ValueError("independent expected anchor mismatch")
    entries = obj(manifest["tensors"])
    state = {}
    prime = manifest["mask_mode"] != "implicit-none"
    coeff = payload["codebook"].numpy()
    target_count = untouched_count = protected_count = 0
    for index, name in enumerate(sorted(entries, key=lambda label: label.encode("utf-8"))):
        row = obj(entries[name])
        shape = tuple(cast(list[int], row["shape"]))
        if row["target"] is True:
            tensor = target_decode(payload, str(row["prefix"]), shape, prime, coeff)
            target_count += tensor.numel()
            if prime:
                protected_count += payload[str(row["prefix"]) + ".exact"].numel()
        else:
            tensor = untouched[name]
            untouched_count += tensor.numel()
            if raw_hash(tensor) != row["source_sha256"]:
                raise ValueError("untouched raw bits")
        if (tensor.dtype != torch.bfloat16 or tuple(tensor.shape) != shape
                or not torch.isfinite(tensor).all() or raw_hash(tensor) != row["decoded_sha256"]):
            raise ValueError("decoded shape/dtype/bits")
        state[name] = tensor
        if progress:
            progress(index + 1, len(entries), "decode")
    if (target_count != manifest["target_elements"] or untouched_count != manifest["untouched_elements"]
            or protected_count != manifest["protected_elements"]):
        raise ValueError("element counts")
    if state_hash(state) != manifest["state_sha256"] or inventory_files(root) != before:
        raise ValueError("state anchor or package mutation")
    return state


def main() -> None:
    def denied(*args: object, **kwargs: object) -> NoReturn:
        raise OSError("Network disabled")
    socket.socket = denied  # type: ignore[misc, assignment]  # Process-local offline guard.
    socket.create_connection = denied
    sys.dont_write_bytecode = True
    if len(sys.argv) != 5:
        raise ValueError("PACKAGE DENSE EVIDENCE EXPECTED_STATE_SHA256 required")
    package, output, evidence = (Path(value).resolve() for value in sys.argv[1:4])
    if output == evidence:
        raise ValueError("distinct output and evidence paths required")
    for destination in (output, evidence):
        if destination.is_relative_to(package) or destination.exists():
            raise ValueError("exclusive output outside package required")
    anchor = sys.argv[4]
    if len(anchor) != 64 or any(c not in "0123456789abcdef" for c in anchor):
        raise ValueError("expected anchor schema")
    before = inventory_files(package)
    state = decode_package(package, expected_anchor=anchor)
    forbidden = sorted(name for name in sys.modules if name == "quantlab"
                       or name.startswith(("quantlab.", "hqq")))
    if forbidden:
        raise ValueError("forbidden decoder import")
    save_file(state, str(output))
    evidence.write_bytes(canonical({"state_sha256": state_hash(state),
                                    "dense_sha256": file_hash(output),
                                    "forbidden_modules": forbidden,
                                    "package_unchanged": inventory_files(package) == before}))


if __name__ == "__main__":
    main()
