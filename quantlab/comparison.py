"""Comparison package builder and independent random payload validation."""

from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import json
import os
import shutil
import sys
from collections.abc import Callable
from pathlib import Path
from typing import cast

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from quantlab.comparison_decoder import (
    Record,
    canonical,
    decode_package,
    file_hash,
    inventory_files,
    obj,
    raw_hash,
    state_hash,
    unpack,
)
from quantlab.comparison_numerics import RandomSelector
from quantlab.numerics import candidate, magnitude_levels, protection_mask, words_to_f64

ARMS = ("hqq3", "hqq4", "random3-seed2129")
PINS = {"hqq": "0.2.8.post1", "termcolor": "3.1.0", "einops": "0.8.1"}
Progress = Callable[[int, int, str], None]


def pack(symbols: np.ndarray[tuple[int, ...], np.dtype[np.uint8]], width: int) -> torch.Tensor:
    if width not in (1, 3) or np.any(symbols >= (1 << width)):
        raise ValueError("symbol bounds")
    bits = ((symbols.reshape(-1, 1) >> np.arange(width)) & 1).astype(np.uint8).reshape(-1)
    return torch.from_numpy(np.packbits(bits, bitorder="little"))


def bundle_vendor(dependencies: Path, package: Path) -> Record:
    files: Record = {}
    for name, version in PINS.items():
        source = dependencies / name
        distribution = importlib.metadata.PathDistribution(
            dependencies / f"{name}-{version}.dist-info"
        )
        if distribution.version != version or not source.is_dir():
            raise ValueError("pinned vendor distribution missing")
        for path in sorted(source.rglob("*")):
            if path.is_symlink():
                raise ValueError("vendor symlink")
            if not path.is_file() or "__pycache__" in path.parts or path.suffix == ".pyc":
                continue
            relative = Path("vendor") / name / path.relative_to(source)
            target = package / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
            files[relative.as_posix()] = {
                "bytes": target.stat().st_size,
                "sha256": file_hash(target),
            }
        notices = [
            path
            for path in (dependencies / f"{name}-{version}.dist-info").rglob("*")
            if path.is_file()
            and any(token in path.name.lower() for token in ("license", "copying", "notice"))
        ]
        if not notices:
            raise ValueError("vendor license missing: " + name)
        for index, path in enumerate(sorted(notices)):
            target = package / "vendor" / f"{name}-LICENSE-{index}.txt"
            shutil.copyfile(path, target)
            files[target.relative_to(package).as_posix()] = {
                "bytes": target.stat().st_size,
                "sha256": file_hash(target),
            }
    return {"versions": PINS, "files": files, "exclusions": ["__pycache__/", "*.pyc"]}


def hqq_quantize(
    tensor: torch.Tensor, bits: int, dependencies: Path
) -> tuple[dict[str, torch.Tensor], Record, torch.Tensor]:
    if bits not in (3, 4) or tensor.ndim != 2 or tensor.shape[1] % 128:
        raise ValueError("HQQ requires row width divisible by 128")
    sys.path.insert(0, str(dependencies.resolve()))
    os.environ.setdefault("USERNAME", "quantlab-worker")
    quantizer = importlib.import_module("hqq.core.quantize").Quantizer
    module = sys.modules["hqq"]
    if not Path(str(module.__file__)).resolve().is_relative_to(dependencies.resolve()):
        raise ValueError("unexpected encoder HQQ module")
    source = tensor.to(dtype=torch.float32, device="cuda:0")
    packed, meta = quantizer.quantize(
        source,
        nbits=bits,
        channel_wise=True,
        group_size=128,
        axis=1,
        optimize=True,
        round_zero=False,
        bitpack=True,
        view_as_float=False,
        compute_dtype=torch.float32,
        device="cuda:0",
    )
    meta["compute_dtype"] = torch.float32
    decoded = cast(torch.Tensor, quantizer.dequantize(packed, meta))
    if decoded.dtype != torch.float32 or not torch.isfinite(decoded).all():
        raise ValueError("HQQ nonfinite/FP32 decode")
    metadata: Record = {}
    for key, value in meta.items():
        if isinstance(value, torch.Tensor):
            if key not in ("scale", "zero"):
                raise ValueError("unexpected metadata tensor")
            metadata[key] = str(value.dtype).removeprefix("torch.")
        elif isinstance(value, torch.dtype):
            metadata[key] = str(value).removeprefix("torch.")
        elif isinstance(value, torch.Size):
            metadata[key] = list(value)
        elif value is None or type(value) in (str, bool, int, float):
            metadata[key] = value
        else:
            raise ValueError("nonprimitive HQQ metadata")
    payload = {
        "packed": packed.detach().cpu().contiguous(),
        "scale": meta["scale"].detach().cpu().contiguous(),
        "zero": meta["zero"].detach().cpu().contiguous(),
    }
    return payload, metadata, decoded.to(device="cpu", dtype=torch.bfloat16)


def build_package(
    state: dict[str, torch.Tensor],
    targets: set[str],
    package: Path,
    arm: str,
    *,
    assets: Path | None = None,
    dependencies: Path | None = None,
    chunk_rows: int = 32,
    progress: Progress | None = None,
) -> Record:
    if arm not in ARMS or chunk_rows < 1 or not targets or not targets <= state.keys():
        raise ValueError("comparison configuration")
    source_anchor = state_hash(state)
    if any(state[name].ndim != 2 for name in targets):
        raise ValueError("target must be matrix")
    if arm != ARMS[2] and (
        dependencies is None or any(state[name].shape[1] % 128 for name in targets)
    ):
        raise ValueError("HQQ dependencies/group shape")
    package.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(
        Path(__file__).with_name("comparison_decoder.py"), package / "comparison_decoder.py"
    )
    (package / "DECODE.txt").write_text(
        "Use Python 3.11, torch 2.8.0, NumPy 2.2.6, safetensors 0.6.2.\npython -B comparison_decoder.py PACKAGE OUTPUT.safetensors EVIDENCE.json\nHQQ uses cuda:0 and bundled source. Common runtime is external. No pickle.\n",
        encoding="utf-8",
    )
    if assets is not None:
        from quantlab.decoder import ASSETS

        for name in ASSETS:
            shutil.copyfile(assets / name, package / name)
    vendor: Record | None = None
    if dependencies is not None and arm != ARMS[2]:
        vendor = bundle_vendor(dependencies, package)
    selector = RandomSelector() if arm == ARMS[2] else None
    entries: Record = {}
    reconstructed: dict[str, torch.Tensor] = {}
    target_elements = untouched_elements = protected_elements = 0
    names = sorted(state, key=lambda name: name.encode("utf-8"))
    for index, name in enumerate(names):
        tensor = state[name].detach().cpu().contiguous()
        relative = f"tensor-{index:04d}.safetensors"
        metadata: Record = {}
        if name not in targets:
            payload = {name: tensor.clone()}
            output = tensor
            untouched_elements += tensor.numel()
        elif selector is not None:
            masks, exacts, codes, scales, outputs = [], [], [], [], []
            for offset in range(0, tensor.shape[0], chunk_rows):
                words = tensor[offset : offset + chunk_rows].view(torch.uint16).numpy()
                batch = selector.encode(words)
                masks.append(batch.mask.reshape(-1).astype(np.uint8))
                exacts.append(words[batch.mask])
                codes.append((batch.q[~batch.mask] + 3).astype(np.uint8))
                scales.append(batch.scales)
                outputs.append(torch.from_numpy(batch.words).view(torch.bfloat16))
            mask = np.concatenate(masks)
            payload = {
                "mask": pack(mask, 1),
                "exact": torch.from_numpy(np.concatenate(exacts)),
                "codes": pack(np.concatenate(codes), 3),
                "scales": torch.from_numpy(np.concatenate(scales)),
            }
            output = torch.cat(outputs)
            metadata = {
                "protected": int(mask.sum()),
                "mask_sha256": hashlib.sha256(pack(mask, 1).numpy().tobytes()).hexdigest(),
            }
            protected_elements += int(mask.sum())
        else:
            assert dependencies is not None
            payload, metadata, output = hqq_quantize(tensor, int(arm[-1]), dependencies)
        if name in targets:
            target_elements += tensor.numel()
        save_file(payload, str(package / relative))
        reconstructed[name] = output
        entries[name] = {
            "shape": list(tensor.shape),
            "target": name in targets,
            "file": relative,
            "metadata": metadata,
            "source_sha256": raw_hash(tensor),
            "decoded_sha256": raw_hash(output),
        }
        if progress:
            progress(index + 1, len(names), "codec")
    manifest: Record = {
        "format": "comparison-v1",
        "arm": arm,
        "source_sha256": source_anchor,
        "state_sha256": state_hash(reconstructed),
        "target_elements": target_elements,
        "untouched_elements": untouched_elements,
        "protected_elements": protected_elements,
        "tensors": entries,
        "vendor": vendor,
        "files": inventory_files(package, manifest=False),
    }
    (package / "manifest.json").write_bytes(canonical(manifest))
    return manifest


def package_size(package: Path) -> Record:
    files = inventory_files(package)
    payload = sum(
        cast(int, row["bytes"]) for name, row in files.items() if name.startswith("tensor-")
    )
    complete = sum(cast(int, row["bytes"]) for row in files.values())
    manifest = obj(json.loads((package / "manifest.json").read_text()))
    target_payload = sum(
        cast(int, files[str(obj(row)["file"])]["bytes"])
        for row in obj(manifest["tensors"]).values()
        if obj(row)["target"] is True
    )
    return {
        "payload_bytes": payload,
        "target_payload_bytes": target_payload,
        "untouched_payload_bytes": payload - target_payload,
        "decoder_vendor_asset_bytes": complete - payload,
        "complete_bytes": complete,
        "files": files,
    }


def validate_random_package(
    source: dict[str, torch.Tensor],
    targets: set[str],
    package: Path,
    progress: Progress | None = None,
) -> Record:
    """Independent per-group selector/search validation against reopened payloads."""
    if np.__version__ != "2.2.6":
        raise RuntimeError("NumPy 2.2.6 required")
    manifest = obj(json.loads((package / "manifest.json").read_text()))
    if manifest["arm"] != ARMS[2] or manifest["source_sha256"] != state_hash(source):
        raise ValueError("random source/arm")
    decoded = decode_package(package)
    entries = obj(manifest["tensors"])
    if (
        set(entries) != set(source)
        or {name for name, row in entries.items() if obj(row)["target"] is True} != targets
    ):
        raise ValueError("random target/key coverage")
    rng = np.random.Generator(np.random.PCG64(2129))
    groups = protected = 0
    for index, name in enumerate(sorted(targets, key=lambda value: value.encode("utf-8"))):
        tensor = source[name]
        row = obj(entries[name])
        data = load_file(str(package / str(row["file"])))
        mask = (
            unpack(data["mask"].numpy(), tensor.numel(), 1).astype(np.bool_).reshape(tensor.shape)
        )
        all_codes = unpack(data["codes"].numpy(), int((~mask).sum()), 3).astype(np.int64) - 3
        q = np.zeros(tensor.shape, dtype=np.int64)
        q[~mask] = all_codes
        original = tensor.view(torch.uint16).numpy()
        actual = decoded[name].view(torch.uint16).numpy()
        if not np.array_equal(data["exact"].numpy(), original[mask]):
            raise ValueError("selected raw BF16 bits")
        scale_index = 0
        for row_index in range(tensor.shape[0]):
            for start in range(0, tensor.shape[1], 128):
                section = slice(start, start + 128)
                words = original[row_index, section]
                values = words_to_f64(words)
                maximum = float(np.max(np.abs(values)))
                count = int(protection_mask(magnitude_levels(values, maximum), "prime").sum())
                selected = np.zeros(len(words), dtype=np.bool_)
                selected[rng.choice(len(words), size=count, replace=False)] = True
                if not np.array_equal(mask[row_index, section], selected):
                    raise ValueError("per-group selection/count mismatch")
                eligible = ~selected
                winner_scale = 1.0
                winner_q: np.ndarray[tuple[int, ...], np.dtype[np.int64]] = np.zeros(
                    len(words), dtype=np.int64
                )
                winner_words = words.copy()
                winner_words[eligible] = 0
                best = float("inf")
                if maximum and eligible.any():
                    for p in (2, 3, 5, 7):
                        trial = candidate(values, maximum, p)
                        errors = values[eligible] - words_to_f64(trial.words)[eligible]
                        sse = 0.0
                        for error in errors:
                            sse += float(error * error)
                        if sse < best:
                            best, winner_scale = sse, trial.scale
                            winner_q = trial.q
                            winner_words = np.where(selected, words, trial.words)
                winner_q[selected] = 0
                if (
                    data["scales"][scale_index].item() != winner_scale
                    or not np.array_equal(q[row_index, section], winner_q)
                    or not np.array_equal(actual[row_index, section], winner_words)
                ):
                    raise ValueError("independent scale/code/reconstruction mismatch")
                groups += 1
                protected += count
                scale_index += 1
        if progress:
            progress(index + 1, len(targets), "validation")
    return {"groups": groups, "protected_elements": protected, "per_group_validated": True}
