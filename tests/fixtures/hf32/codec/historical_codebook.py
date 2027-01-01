"""Fixed four-arm package builder and independently implemented exhaustive verifier.

Only serialization, bit streams and physical BF16 hashing are shared. The verifier
never imports or calls the fitter/assignment module, and replays all11 positions.
"""
from __future__ import annotations

import shutil
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

import numpy as np
import torch
from numpy.typing import NDArray
from safetensors.torch import save_file

from quantlab import state_digest
from quantlab.codebook_decoder import (
    ASSETS,
    MAGNITUDE_ARM,
    SUPPORTED_ARMS,
    canonical,
    file_hash,
    inventory_files,
    mask_mode,
    obj,
    raw_hash,
    read_package,
    unpack,
)
from quantlab.codec import BitWriter

Record = dict[str, object]
Progress = Callable[[int, int, str], None]
F64 = NDArray[np.float64]
U16 = NDArray[np.uint16]
BOOL = NDArray[np.bool_]


@dataclass
class _Statistics:
    groups: int = 0
    target: int = 0
    protected: int = 0
    no_eligible: int = 0
    all_zero: int = 0
    invalid: int = 0
    sse: float = 0.0
    histogram: list[int] = field(default_factory=lambda: [0] * 11)

    def add(self, mask: BOOL, sse: F64, best: NDArray[np.int64], invalid: BOOL,
            no_eligible: BOOL, all_zero: BOOL) -> None:
        self.groups += len(mask)
        self.target += mask.size
        self.protected += int(np.count_nonzero(mask))
        self.no_eligible += int(np.count_nonzero(no_eligible))
        self.all_zero += int(np.count_nonzero(all_zero))
        self.invalid += int(np.count_nonzero(invalid))
        for error, step in zip(sse, best, strict=True):
            self.sse = self.sse + float(error)
            if step >= 0:
                self.histogram[int(step)] += 1

    def record(self) -> Record:
        eligible = self.target - self.protected
        return {"groups": self.groups, "target_elements": self.target,
                "protected_elements": self.protected, "eligible_elements": eligible,
                "no_eligible_groups": self.no_eligible,
                "all_zero_eligible_groups": self.all_zero,
                "invalid_repeat_groups": self.invalid,
                "first_best_step_histogram": self.histogram.copy(),
                "eligible_sse": self.sse, "preserved_sse": 0.0,
                "eligible_mse": self.sse / eligible if eligible else None,
                "all_target_mse": self.sse / self.target if self.target else None}


def _configuration(source: dict[str, torch.Tensor], targets: set[str], chunk_rows: int) -> None:
    if chunk_rows < 1 or not targets or not targets <= source.keys():
        raise ValueError("codebook source/target/chunk configuration")
    for name, tensor in source.items():
        if (not isinstance(name, str) or not name or tensor.dtype != torch.bfloat16
                or tensor.layout != torch.strided or tensor.device.type == "meta"
                or not tensor.numel() or any(dimension < 1 for dimension in tensor.shape)):
            raise ValueError("physical BF16 source tensors required")
        if name in targets:
            if tensor.ndim != 2 or tensor.shape[1] % 128:
                raise ValueError("target matrix width must be divisible128")
            # Required before ANY mask/fit, and before exclusive package creation.
            for start in range(0, tensor.shape[0], chunk_rows):
                if not bool(torch.isfinite(tensor[start:start + chunk_rows]).all()):
                    raise ValueError("finite target BF16 required")


def build_package(source: dict[str, torch.Tensor], targets: set[str], package: Path,
                  arm: str, *, assets: Path,
                  source_inventory: Path | None = None, chunk_rows: int = 8,
                  progress: Progress | None = None) -> Record:
    """Exclusively create one immutable package; source is never modified.

    assets must supply all six fixed config/tokenizer files; source_inventory
    may supply the pinned original inventory verbatim. Synthetic calls generate
    an explicit inventory from their own physical source words instead.
    """
    if arm not in SUPPORTED_ARMS:
        raise ValueError("fixed codebook arm")
    _configuration(source, targets, chunk_rows)
    if any(not (assets / name).is_file() for name in ASSETS):
        raise ValueError("required config/tokenizer asset files")
    source_anchor = state_digest(source)
    from quantlab.codebook_numerics import coefficients, fit_groups

    ruler, prime = ("golden" if "golden" in arm else "uniform"), arm.startswith("prime-")
    selected = mask_mode(arm) != "implicit-none"
    coeff = coefficients(ruler)
    package.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(Path(__file__).with_name("codebook_decoder.py"), package / "codebook_decoder.py")
    (package / "DECODE.txt").write_text(
        "External runtime: Python3.11, torch2.8.0, NumPy2.2.6, safetensors. No pickle.\n"
        "python -I -B codebook_decoder.py PACKAGE DENSE.safetensors EVIDENCE.json "
        "EXPECTED_STATE_SHA256\nExpected anchor comes from exhaustive independent source validation.\n",
        encoding="utf-8")
    for name in ASSETS:
        shutil.copyfile(assets / name, package / name)
    payload = {"codebook": torch.from_numpy(coeff)}
    untouched: dict[str, torch.Tensor] = {}
    expected: dict[str, torch.Tensor] = {}
    entries: Record = {}
    source_rows: Record = {}
    statistics = _Statistics()
    target_index = untouched_count = 0
    names = sorted(source, key=lambda label: label.encode("utf-8"))
    for index, name in enumerate(names):
        tensor = source[name].detach().cpu().contiguous()
        row: Record = {"shape": list(tensor.shape), "target": name in targets,
                       "source_sha256": raw_hash(tensor)}
        source_rows[name] = {"shape": list(tensor.shape), "dtype": "BF16",
                             "sha256": row["source_sha256"]}
        if name not in targets:
            untouched[name] = tensor.clone()
            expected[name] = tensor
            untouched_count += tensor.numel()
        else:
            prefix = f"t{target_index:04d}"
            target_index += 1
            row["prefix"] = prefix
            code_writer = BitWriter(3)
            mask_writer = BitWriter(1)
            exacts: list[U16] = []
            scales: list[NDArray[np.float32]] = []
            output = np.empty(tuple(tensor.shape), dtype=np.uint16)
            for start in range(0, tensor.shape[0], chunk_rows):
                words = tensor[start:start + chunk_rows].view(torch.uint16).numpy()
                batch = fit_groups(words.reshape(-1, 128), ruler, prime=prime,
                                   selection="magnitude" if arm == MAGNITUDE_ARM else None)
                code_writer.extend(batch.codes[~batch.mask])
                if selected:
                    mask_writer.extend(batch.mask.reshape(-1).astype(np.uint8))
                    exacts.append(words.reshape(-1, 128)[batch.mask].copy())
                scales.append(batch.scales)
                output[start:start + len(words)] = batch.words.reshape(words.shape)
                statistics.add(batch.mask, batch.sse, batch.best_steps, batch.invalid_repeats,
                               batch.no_eligible, batch.all_zero)
                if progress:
                    progress(start + len(words), tensor.shape[0], "fit:" + name)
            payload[prefix + ".codes"] = torch.from_numpy(
                np.frombuffer(code_writer.finish(), dtype=np.uint8).copy())
            payload[prefix + ".scales"] = torch.from_numpy(np.concatenate(scales))
            if selected:
                payload[prefix + ".mask"] = torch.from_numpy(
                    np.frombuffer(mask_writer.finish(), dtype=np.uint8).copy())
                payload[prefix + ".exact"] = torch.from_numpy(np.concatenate(exacts))
                row["protected_elements"] = payload[prefix + ".exact"].numel()
            else:
                row["protected_elements"] = 0
            expected[name] = torch.from_numpy(output).view(torch.bfloat16)
        row["decoded_sha256"] = raw_hash(expected[name])
        entries[name] = row
        if progress:
            progress(index + 1, len(names), "package")
    save_file(payload, str(package / "targets.safetensors"))
    save_file(untouched, str(package / "untouched.safetensors"))
    if source_inventory is None:
        (package / "source_inventory.json").write_bytes(canonical(
            {"source_sha256": source_anchor, "tensors": source_rows}))
    else:
        shutil.copyfile(source_inventory, package / "source_inventory.json")
    files = inventory_files(package, manifest=False)
    roles = {name: "nonpayload" for name in files}
    roles.update({"targets.safetensors": "target", "untouched.safetensors": "untouched",
                  "manifest.json": "nonpayload"})
    manifest: Record = {"format": "codebook-fit10-v1", "arm": arm,
                        "mask_mode": mask_mode(arm),
                        "group_size": 128, "updates": 10,
                        "codebook_hex": [float(value).hex() for value in coeff],
                        "source_sha256": source_anchor, "state_sha256": state_digest(expected),
                        "target_elements": statistics.target, "untouched_elements": untouched_count,
                        "protected_elements": statistics.protected,
                        "diagnostics": statistics.record(), "tensors": entries,
                        "files": files, "file_roles": roles}
    (package / "manifest.json").write_bytes(canonical(manifest))
    if state_digest(source) != source_anchor:
        raise ValueError("source changed during package creation")
    return manifest


def package_size(package: Path) -> Record:
    """Actual physical file bytes, including all Safetensors headers and assets."""
    manifest, payload, _ = read_package(package)
    files = inventory_files(package)
    roles = obj(manifest["file_roles"])
    target = sum(cast(int, files[name]["bytes"]) for name in files if roles[name] == "target")
    untouched = sum(cast(int, files[name]["bytes"]) for name in files
                    if roles[name] == "untouched")
    complete = sum(cast(int, row["bytes"]) for row in files.values())
    return {"target_payload_bytes": target, "untouched_payload_bytes": untouched,
            "payload_bytes": target + untouched, "nonpayload_bytes": complete - target - untouched,
            "decoder_vendor_asset_bytes": complete - target - untouched,
            "complete_bytes": complete, "files": files,
            "decoder_file_bytes": files["codebook_decoder.py"]["bytes"],
            "manifest_file_bytes": files["manifest.json"]["bytes"],
            "packed_mask_stream_bytes": sum(t.numel() * t.element_size() for name, t in payload.items()
                                             if name.endswith(".mask"))}


def _verify_coefficients(ruler: str) -> F64:
    # Independent literal source; do not call encoder or decoder table functions.
    positive = ([float.fromhex("0x1.5555555555555p-2"),
                 float.fromhex("0x1.5555555555555p-1"), 1.0] if ruler == "uniform" else
                [float.fromhex("0x1.8722191a02d61p-2"),
                 float.fromhex("0x1.3c6ef372fe94fp-1"), 1.0])
    return np.array([-positive[2], -positive[1], -positive[0], 0.0, *positive], dtype=np.float64)


def _verify_expand(words: U16) -> F64:
    return np.left_shift(words.astype(np.uint32), 16).view(np.float32).astype(np.float64)


def _verify_round(values: F64) -> U16:
    with np.errstate(invalid="ignore", over="ignore"):
        bits = values.astype(np.float32).view(np.uint32)
        bias = np.uint32(32767) + np.bitwise_and(np.right_shift(bits, 16), 1)
        result: U16 = np.right_shift(bits + bias, 16).astype(np.uint16)
        return result


@dataclass
class _Checked:
    mask: BOOL
    codes: NDArray[np.uint8]
    words: U16
    scales: NDArray[np.float32]
    sse: F64
    best_steps: NDArray[np.int64]
    invalid_repeats: BOOL
    no_eligible: BOOL
    all_zero: BOOL


def _verify_fit(original: U16, coeff: F64, prime: bool, *,
                selection: str | None = None) -> _Checked:
    """Exhaustive separate implementation, including eleven-candidate selection.

    Nearest decisions exhaust all7 rounded levels using an ordered distance axis.
    FP64 accumulation explicitly visits each eligible original index in order.
    """
    if selection not in (None, "magnitude") or (prime and selection is not None):
        raise ValueError("closed verification selection required")
    source = _verify_expand(original)
    if not np.isfinite(source).all():
        raise ValueError("finite source required")
    maxima = np.max(np.abs(source), axis=1)
    labels = np.zeros(original.shape, dtype=np.int64)
    nonzero = maxima != 0
    labels[nonzero] = np.minimum(127, np.floor(
        np.abs(source[nonzero]) / (maxima[nonzero, None] / 127.0) + 0.5)).astype(np.int64)
    prime_labels = np.array([number for number in range(2, 128)
                             if all(number % d for d in range(2, int(number ** 0.5) + 1))])
    protected = np.isin(labels, prime_labels) if prime or selection == "magnitude" else np.zeros_like(original, dtype=np.bool_)
    if selection == "magnitude":
        counts = np.count_nonzero(protected, axis=1)
        # Independent ranking: lexicographic keys (negative magnitude,index),
        # then inverse permutation; encoder uses stable argsort/scatter instead.
        order = np.lexsort((np.broadcast_to(np.arange(128), source.shape), -np.abs(source)), axis=1)
        ranks = np.argsort(order, axis=1)
        protected = ranks < counts[:, None]
    active = ~protected
    no_eligible: BOOL = np.asarray(~active.any(axis=1), dtype=np.bool_)
    initial = np.max(np.where(active, np.abs(source), 0.0), axis=1)
    all_zero = ~no_eligible & (initial == 0)
    ordinary = ~(no_eligible | all_zero)
    current = np.where(ordinary, initial, 1).astype(np.float32)
    saved_scale = current.copy()
    saved_error = np.where(ordinary, np.inf, 0.0)
    saved_codes = np.full(original.shape, 3, dtype=np.uint8)
    saved_words = original.copy()
    saved_words[active] = 0
    saved_step = np.full(len(original), -1, dtype=np.int64)
    repeated = np.zeros(len(original), dtype=np.bool_)
    priority = np.array([3, 2, 4, 1, 5, 0, 6], dtype=np.int64)
    for position in range(11):
        level_words = _verify_round(np.multiply(current.astype(np.float64)[:, None], coeff))
        levels = _verify_expand(level_words)
        distances = np.abs(source[:, :, None] - levels[:, None, priority])
        codes = priority[np.argmin(distances, axis=2)].astype(np.uint8)
        codes[~active] = 3
        reconstructed = np.take_along_axis(level_words, codes.astype(np.int64), axis=1)
        delta = np.subtract(source, _verify_expand(reconstructed))
        squared = np.multiply(delta, delta)
        error = np.zeros(len(original), dtype=np.float64)
        for index in range(128):
            included = active[:, index]
            error[included] = np.add(error[included], squared[included, index])
        improved = ordinary & (error < saved_error)
        saved_error[improved] = error[improved]
        saved_scale[improved] = current[improved]
        saved_codes[improved] = codes[improved]
        saved_words[improved] = np.where(protected[improved], original[improved],
                                         reconstructed[improved])
        saved_step[improved] = position
        if position == 10:
            continue
        numerator = np.zeros(len(original), dtype=np.float64)
        denominator = np.zeros(len(original), dtype=np.float64)
        for index in range(128):
            included = active[:, index]
            c = coeff[codes[included, index]]
            products = np.multiply(source[included, index], c)
            squares = np.multiply(c, c)
            numerator[included] = np.add(numerator[included], products)
            denominator[included] = np.add(denominator[included], squares)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            update = np.divide(numerator, denominator).astype(np.float32)
        with np.errstate(over="ignore", invalid="ignore"):
            update_words = _verify_round(np.multiply(update.astype(np.float64)[:, None], coeff))
        valid = ((denominator > 0) & np.isfinite(update) & (update > 0)
                 & np.isfinite(_verify_expand(update_words)).all(axis=1))
        repeated |= ordinary & ~valid
        replace = ordinary & valid
        current[replace] = update[replace]
    return _Checked(protected, saved_codes, saved_words, saved_scale, saved_error, saved_step,
                    repeated, no_eligible, all_zero)


def validate_package(source: dict[str, torch.Tensor], targets: set[str], package: Path, *,
                     assets: Path, chunk_rows: int = 8,
                     progress: Progress | None = None) -> Record:
    """Reopen every serialized stream and independently replay every group's fit.

    Returns the canonical expected full-state anchor INCLUDING eligible words,
    for a subsequent fresh standalone process. It never uses decoder output.
    All six counted assets must match the caller's expected source asset bytes.
    """
    _configuration(source, targets, chunk_rows)
    before = inventory_files(package)
    manifest, payload, untouched = read_package(package)
    files = obj(manifest["files"])
    for name in ASSETS:
        expected_asset = assets / name
        if not expected_asset.is_file():
            raise ValueError("required config/tokenizer asset files")
        if files[name] != {"bytes": expected_asset.stat().st_size,
                           "sha256": file_hash(expected_asset)}:
            raise ValueError("config/tokenizer asset mismatch")
    entries = obj(manifest["tensors"])
    if (set(entries) != set(source) or manifest["source_sha256"] != state_digest(source)
            or manifest.get("group_size") != 128 or manifest.get("updates") != 10
            or {name for name, value in entries.items() if obj(value)["target"] is True} != targets):
        raise ValueError("source inventory/target/protocol mismatch")
    prime = manifest["mask_mode"] == "prime"
    selected = manifest["mask_mode"] != "implicit-none"
    coeff = _verify_coefficients("golden" if "golden" in str(manifest["arm"]) else "uniform")
    if payload["codebook"].numpy().tobytes() != coeff.tobytes():
        raise ValueError("independent codebook words")
    expected: dict[str, torch.Tensor] = {}
    statistics = _Statistics()
    untouched_count = 0
    for tensor_index, name in enumerate(sorted(source, key=lambda label: label.encode("utf-8"))):
        tensor = source[name].detach().cpu().contiguous()
        row = obj(entries[name])
        if row["shape"] != list(tensor.shape) or row["source_sha256"] != raw_hash(tensor):
            raise ValueError("source tensor metadata")
        if name not in targets:
            value = untouched[name]
            if (value.dtype != torch.bfloat16 or value.shape != tensor.shape
                    or not torch.equal(value.view(torch.int16), tensor.view(torch.int16))):
                raise ValueError("untouched raw words")
            expected[name] = value
            untouched_count += tensor.numel()
        else:
            prefix = str(row["prefix"])
            count = tensor.numel()
            code_tensor, scale_tensor = payload[prefix + ".codes"], payload[prefix + ".scales"]
            if code_tensor.dtype != torch.uint8 or scale_tensor.dtype != torch.float32:
                raise ValueError("code/scale dtype")
            scales = scale_tensor.numpy()
            if scales.shape != (count // 128,):
                raise ValueError("scale shape")
            if selected:
                mask_tensor, exact_tensor = payload[prefix + ".mask"], payload[prefix + ".exact"]
                if mask_tensor.dtype != torch.uint8 or exact_tensor.dtype != torch.uint16:
                    raise ValueError("mask/exact dtype")
                mask = unpack(mask_tensor.numpy(), count, 1).astype(np.bool_).reshape(-1, 128)
                exact = exact_tensor.numpy()
                if (exact.shape != (int(np.count_nonzero(mask)),)
                        or row["protected_elements"] != len(exact)):
                    raise ValueError("exact protected count")
            else:
                mask = np.zeros((count // 128, 128), dtype=np.bool_)
                exact = np.empty(0, dtype=np.uint16)
                if row["protected_elements"] != 0:
                    raise ValueError("implicit-none protected count")
            codes = unpack(code_tensor.numpy(), int(np.count_nonzero(~mask)), 3)
            code_offset = exact_offset = 0
            output = np.empty(tuple(tensor.shape), dtype=np.uint16)
            groups_per_row = tensor.shape[1] // 128
            for start in range(0, tensor.shape[0], chunk_rows):
                original = tensor[start:start + chunk_rows].view(torch.uint16).numpy()
                checked = _verify_fit(original.reshape(-1, 128), coeff, prime,
                                      selection="magnitude" if manifest["mask_mode"] == "magnitude" else None)
                group_start = start * groups_per_row
                group_end = group_start + len(checked.scales)
                stored_mask = mask[group_start:group_end]
                n = int(np.count_nonzero(~stored_mask))
                p = int(np.count_nonzero(stored_mask))
                if (not np.array_equal(stored_mask, checked.mask)
                        or not np.array_equal(codes[code_offset:code_offset + n],
                                              checked.codes[~checked.mask])
                        or scales[group_start:group_end].tobytes() != checked.scales.tobytes()
                        or not np.array_equal(exact[exact_offset:exact_offset + p],
                                              original.reshape(-1, 128)[checked.mask])):
                    raise ValueError("selected-fit/mask/exact mismatch")
                # Reconstruct ALL expected words FROM VERIFIED SERIALIZED streams.
                full_codes = np.full(checked.mask.shape, 3, dtype=np.uint8)
                full_codes[~stored_mask] = codes[code_offset:code_offset + n]
                products = np.multiply(coeff[full_codes],
                                       scales[group_start:group_end].astype(np.float64)[:, None])
                rebuilt = _verify_round(products)
                rebuilt[stored_mask] = exact[exact_offset:exact_offset + p]
                if not np.array_equal(rebuilt, checked.words):
                    raise ValueError("independent reconstructed words")
                output[start:start + len(original)] = rebuilt.reshape(original.shape)
                statistics.add(checked.mask, checked.sse, checked.best_steps,
                               checked.invalid_repeats, checked.no_eligible, checked.all_zero)
                code_offset += n
                exact_offset += p
                if progress:
                    progress(start + len(original), tensor.shape[0], "validate:" + name)
            expected[name] = torch.from_numpy(output).view(torch.bfloat16)
        if raw_hash(expected[name]) != row["decoded_sha256"]:
            raise ValueError("expected decoded tensor anchor")
        if progress:
            progress(tensor_index + 1, len(source), "validation")
    anchor = state_digest(expected)
    if (anchor != manifest["state_sha256"] or statistics.record() != manifest["diagnostics"]
            or statistics.target != manifest["target_elements"]
            or statistics.protected != manifest["protected_elements"]
            or untouched_count != manifest["untouched_elements"] or inventory_files(package) != before):
        raise ValueError("expected full-state anchor/diagnostics/counts/package changed")
    return {"expected_state_sha256": anchor, "target_elements": statistics.target,
            "untouched_elements": untouched_count, "protected_elements": statistics.protected,
            "diagnostics": statistics.record(), "sizes": package_size(package)}
