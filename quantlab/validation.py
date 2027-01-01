"""Independent all-position mask, scale, code and BF16 reconstruction checks."""

from __future__ import annotations

import math
import struct
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path
from typing import cast

import numpy as np
import torch
from numpy.typing import NDArray

from quantlab import ErrorCode, ErrorSection, PilotError, state_digest
from quantlab.decoder import (
    DecodeError,
    FixtureAuthority,
    _inspect_fixture,
    inspect_package,
    safetensor_spans,
    sha256_file,
)

# This module deliberately imports no encoder/numerics labelling, scale or packing code.
F64 = NDArray[np.float64]
U16 = NDArray[np.uint16]
I64 = NDArray[np.int64]


def _float(words: U16) -> F64:
    result: F64 = (words.astype(np.uint32) * np.uint32(65536)).view(np.float32).astype(np.float64)
    return result


def _round_words(values: F64) -> U16:
    with np.errstate(over="ignore", invalid="ignore"):
        bits = values.astype(np.float32).view(np.uint32)
    high, low = bits >> 16, bits & 65535
    result: U16 = (high + ((low > 32768) | ((low == 32768) & ((high & 1) != 0)))).astype(np.uint16)
    return result


def _bits(raw: bytes, count: int, width: int) -> NDArray[np.uint8]:
    data = np.unpackbits(np.frombuffer(raw, dtype=np.uint8), bitorder="little")[: count * width]
    result: NDArray[np.uint8] = np.sum(
        data.reshape(count, width).astype(np.uint16) * (1 << np.arange(width)), axis=1
    ).astype(np.uint8)
    return result


def _sets(selector: str) -> set[int]:
    primes = {n for n in range(2, 128) if not any(n % d == 0 for d in range(2, math.isqrt(n) + 1))}
    fib = set()
    a, b = 1, 2
    while a <= 89:
        fib.add(a)
        a, b = b, a + b
    return {"prime": primes, "fibonacci": fib, "union": primes.union(fib)}[selector]


def _independent(words: U16, selector: str) -> dict[str, object]:
    rows, width = words.shape
    gpr = (width + 127) // 128
    padded = np.zeros((rows, gpr * 128), dtype=np.uint16)
    padded[:, :width] = words
    source_words = padded.reshape(-1, 128)
    values = _float(source_words)
    if not np.isfinite(values).all():
        raise PilotError(ErrorCode.NONFINITE, ErrorSection.VALIDATION)
    lengths = np.tile(np.minimum(128, width - 128 * np.arange(gpr)), rows)
    valid = np.arange(128) < lengths[:, None]
    maximum = np.max(np.abs(values), axis=1)
    spacing = maximum / np.float64(127)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.divide(
            np.abs(values), spacing[:, None], out=np.zeros_like(values), where=spacing[:, None] != 0
        )
    levels = np.clip(np.floor(ratio + np.float64(0.5)), 0, 127).astype(np.int64)
    mask = np.isin(levels, sorted(_sets(selector))) & valid
    eligible = valid & ~mask
    no_eligible = ~eligible.any(axis=1)
    active = ~no_eligible & (maximum != 0)
    best = np.where(active, np.inf, 0.0)
    scale = np.ones(len(values), dtype=np.float32)
    chosen = np.zeros(len(values), dtype=np.int64)
    q = np.zeros_like(levels)
    raw = np.zeros_like(values)
    reconstructed = source_words.copy()
    reconstructed[eligible] = 0
    tied = np.zeros(len(values), dtype=np.bool_)
    for p in (2, 3, 5, 7):
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            stored = (maximum / np.float64(p)).astype(np.float32)
            safe = np.where(
                active & (stored > 0) & np.isfinite(stored), stored, np.float32(1)
            ).astype(np.float64)
            rounded = np.floor(np.abs(values) / safe[:, None] + np.float64(0.5))
            codes = (np.copysign(np.minimum(rounded, 3), values)).astype(np.int64)
            trial = _round_words(codes.astype(np.float64) * safe[:, None])
            decoded = _float(trial)
            square = np.where(eligible, np.square(values - decoded), 0.0)
            # Left-to-right recurrence, not np.sum's pairwise reduction.
            total = np.add.accumulate(square, axis=1, dtype=np.float64)[:, -1]
        feasible = active & (stored > 0) & np.isfinite(stored) & np.isfinite(total)
        feasible &= np.all(~eligible | np.isfinite(decoded), axis=1)
        equal, lower = feasible & (total == best), feasible & (total < best)
        tied[lower] = False
        tied[equal] = True
        best[lower], scale[lower], chosen[lower] = total[lower], stored[lower], p
        q[lower], raw[lower] = codes[lower], rounded[lower]
        reconstructed[lower] = np.where(mask[lower], source_words[lower], trial[lower])
    if not np.isfinite(best).all():
        raise PilotError(ErrorCode.NUMERIC_INVALID, ErrorSection.VALIDATION)
    q[~eligible] = 0
    return {
        "source": values,
        "source_words": source_words,
        "valid": valid,
        "levels": levels,
        "mask": mask,
        "eligible": eligible,
        "maximum": maximum,
        "scales": scale,
        "chosen": chosen,
        "q": q,
        "raw": raw,
        "words": reconstructed,
        "sse": best,
        "ties": tied,
    }


def _scalar_word(value: float) -> int:
    bits = cast(int, struct.unpack("<I", struct.pack("<f", value))[0])
    high, tail = bits >> 16, bits & 65535
    return high + int(tail > 32768 or (tail == 32768 and high & 1))


def _sample_indices(groups: int) -> list[int]:
    return sorted({0, groups // 2, groups - 1})


def _scalar_group(
    words: U16, selector: str
) -> tuple[list[bool], float, list[int], list[int], float]:
    values = [
        cast(float, struct.unpack("<f", struct.pack("<I", int(word) << 16))[0]) for word in words
    ]
    a = max(abs(value) for value in values)
    levels = [
        0 if a == 0 else min(127, max(0, math.floor(abs(value) / (a / 127.0) + 0.5)))
        for value in values
    ]
    mask = [level in _sets(selector) for level in levels]
    eligible = [i for i, protect in enumerate(mask) if not protect]
    if not eligible or a == 0:
        return (
            mask,
            1.0,
            [0] * len(eligible),
            [int(words[i]) if mask[i] else 0 for i in range(len(words))],
            0.0,
        )
    best = math.inf
    selected: tuple[list[bool], float, list[int], list[int], float] | None = None
    for p in (2, 3, 5, 7):
        scale = cast(float, struct.unpack("<f", struct.pack("<f", a / p))[0])
        if scale <= 0 or not math.isfinite(scale):
            continue
        # Exact rationals anchor source/scale without changing FP64 operation order.
        assert Fraction(scale).denominator & (Fraction(scale).denominator - 1) == 0
        codes = [
            int(math.copysign(min(3, math.floor(abs(values[i]) / scale + 0.5)), values[i]))
            for i in eligible
        ]
        try:
            decoded = [_scalar_word(float(code) * scale) for code in codes]
        except OverflowError:
            continue
        if any(word & 0x7F80 == 0x7F80 for word in decoded):
            continue
        result = [int(word) for word in words]
        total = 0.0
        for i, word in zip(eligible, decoded, strict=True):
            result[i] = word
            value = cast(float, struct.unpack("<f", struct.pack("<I", word << 16))[0])
            error = values[i] - value
            total += error * error
        if total < best:
            best, selected = total, (mask, scale, codes, result, total)
    if selected is None:
        raise PilotError(ErrorCode.NUMERIC_INVALID, ErrorSection.VALIDATION)
    return selected


def _accumulate(initial: float, values: F64) -> float:
    result = initial
    # np.add.accumulate is an explicit source-order recurrence seeded by prior chunks.
    if values.size:
        result = float(np.add.accumulate(np.r_[initial, values.reshape(-1)], dtype=np.float64)[-1])
    return result


class _AuditDiagnostics:
    def __init__(self) -> None:
        names = (
            "groups",
            "all_zero_groups",
            "all_eligible_zero_groups",
            "no_eligible_groups",
            "max_level_protected_groups",
            "scale_tie_groups",
            "clipped_count",
            "clipped_max_count",
            "eligible_zero_count",
            "new_zero_count",
            "negative_zero_to_positive_count",
        )
        self.count = {key: 0 for key in names}
        self.by_p = {
            str(p): {"groups": 0, "eligible_count": 0, "eligible_zero_count": 0, "clipped_count": 0}
            for p in (2, 3, 5, 7)
        }
        self.levels: list[dict[str, object]] = [
            {
                "level": i,
                "source_count": 0,
                "protected_count": 0,
                "eligible_count": 0,
                "sse": 0.0,
                "counterfactual_avoided_sse": 0.0,
                "counterfactual_excluded_count": 0,
            }
            for i in range(128)
        ]
        self.matrices: list[dict[str, object]] = []
        self.maximum_ratio: float | None = None
        self.matrix: dict[str, object] = {}
        self.norm = 0.0

    def begin(self, name: str) -> None:
        self.matrix = {
            "name": name,
            "source_count": 0,
            "protected_count": 0,
            "eligible_count": 0,
            "sse": 0.0,
        }
        self.norm = 0.0

    def update(self, data: dict[str, object]) -> None:
        v = cast(F64, data["source"])
        w = cast(U16, data["source_words"])
        out = cast(U16, data["words"])
        valid = cast(NDArray[np.bool_], data["valid"])
        protected = cast(NDArray[np.bool_], data["mask"])
        eligible = cast(NDArray[np.bool_], data["eligible"])
        levels = cast(I64, data["levels"])
        maximum = cast(F64, data["maximum"])
        scales = cast(NDArray[np.float32], data["scales"])
        p = cast(I64, data["chosen"])
        raw = cast(F64, data["raw"])
        no: NDArray[np.bool_] = np.asarray(~eligible.any(axis=1))
        zero = eligible & ((out & 32767) == 0)
        clipped = eligible & (raw > 3)
        changes = {
            "groups": len(v),
            "all_zero_groups": np.count_nonzero(maximum == 0),
            "all_eligible_zero_groups": np.count_nonzero(
                ~no & ~np.any(eligible & (v != 0), axis=1)
            ),
            "no_eligible_groups": np.count_nonzero(no),
            "max_level_protected_groups": np.count_nonzero(
                np.any(protected & (levels == 127), axis=1)
            ),
            "scale_tie_groups": np.count_nonzero(cast(NDArray[np.bool_], data["ties"])),
            "clipped_count": np.count_nonzero(clipped),
            "clipped_max_count": np.count_nonzero(clipped & (np.abs(v) == maximum[:, None])),
            "eligible_zero_count": np.count_nonzero(zero),
            "new_zero_count": np.count_nonzero(zero & (v != 0)),
            "negative_zero_to_positive_count": np.count_nonzero(
                eligible & (w == 32768) & (out == 0)
            ),
        }
        for key, value in changes.items():
            self.count[key] += int(value)
        if clipped.any():
            ratio_max = float(np.max((np.abs(v) / scales[:, None].astype(np.float64))[clipped]))
            self.maximum_ratio = (
                ratio_max if self.maximum_ratio is None else max(self.maximum_ratio, ratio_max)
            )
        for key, p_record in self.by_p.items():
            selected = p == int(key)
            p_record["groups"] += int(np.count_nonzero(selected))
            p_record["eligible_count"] += int(np.count_nonzero(eligible[selected]))
            p_record["eligible_zero_count"] += int(np.count_nonzero(zero[selected]))
            p_record["clipped_count"] += int(np.count_nonzero(clipped[selected]))
        for key, selected in [
            ("source_count", valid),
            ("protected_count", protected),
            ("eligible_count", eligible),
        ]:
            self.matrix[key] = cast(int, self.matrix[key]) + int(np.count_nonzero(selected))
        self.matrix["sse"] = _accumulate(cast(float, self.matrix["sse"]), cast(F64, data["sse"]))
        self.norm = _accumulate(self.norm, v[valid] ** 2)
        error = np.where(eligible, np.square(v - _float(out)), 0.0)
        with np.errstate(over="ignore", invalid="ignore"):
            rounded = np.floor(np.abs(v) / scales[:, None].astype(np.float64) + 0.5)
            trial = _round_words(
                np.copysign(np.minimum(3, rounded), v) * scales[:, None].astype(np.float64)
            )
            counter_value = _float(trial)
        active = protected & ~no[:, None]
        if not np.isfinite(counter_value[active]).all():
            raise PilotError(ErrorCode.NUMERIC_INVALID, ErrorSection.VALIDATION)
        counter = np.where(active, np.square(v - counter_value), 0.0)
        group_error = np.zeros((len(v), 128), dtype=np.float64)
        group_counter = np.zeros_like(group_error)
        gi = np.repeat(np.arange(len(v)), 128)
        np.add.at(group_error, (gi, levels.reshape(-1)), error.reshape(-1))
        np.add.at(group_counter, (gi, levels.reshape(-1)), counter.reshape(-1))
        hists = [
            np.bincount(levels[mask], minlength=128)
            for mask in (valid, protected, eligible, protected & no[:, None])
        ]
        for level, record in enumerate(self.levels):
            for key, histogram in zip(
                (
                    "source_count",
                    "protected_count",
                    "eligible_count",
                    "counterfactual_excluded_count",
                ),
                hists,
                strict=True,
            ):
                record[key] = cast(int, record[key]) + int(histogram[level])
            record["sse"] = _accumulate(cast(float, record["sse"]), group_error[:, level])
            record["counterfactual_avoided_sse"] = _accumulate(
                cast(float, record["counterfactual_avoided_sse"]), group_counter[:, level]
            )

    def end(self) -> None:
        self.matrix["relative_frobenius_error"] = (
            math.sqrt(cast(float, self.matrix["sse"])) / math.sqrt(self.norm) if self.norm else None
        )
        self.matrix["relative_frobenius_reason"] = None if self.norm else "ZERO_DENOMINATOR"
        self.matrices.append(self.matrix)

    def result(self) -> dict[str, object]:
        for record in self.levels:
            if (
                record["protected_count"]
                and record["protected_count"] == record["counterfactual_excluded_count"]
            ):
                record["counterfactual_avoided_sse"] = None
        return {
            **self.count,
            "max_clipped_ratio": self.maximum_ratio,
            "chosen_p_counts": {p: values["groups"] for p, values in self.by_p.items()},
            "by_p": self.by_p,
            "levels": self.levels,
            "matrices": self.matrices,
        }


def diagnostics_match(first: object, second: object) -> bool:
    if type(first) is not type(second):
        return False
    if isinstance(first, float) and isinstance(second, float):
        return (
            math.isfinite(first)
            and math.isfinite(second)
            and math.isclose(first, second, abs_tol=1e-12, rel_tol=1e-10)
        )
    if isinstance(first, dict) and isinstance(second, dict):
        return set(first) == set(second) and all(
            diagnostics_match(first[k], second[k]) for k in first
        )
    if isinstance(first, list) and isinstance(second, list):
        return len(first) == len(second) and all(
            diagnostics_match(a, b) for a, b in zip(first, second, strict=True)
        )
    return bool(first == second)


def _read(path: Path, offset: int, count: int) -> bytes:
    with path.open("rb") as stream:
        stream.seek(offset)
        raw = stream.read(count)
    if len(raw) != count:
        raise PilotError(ErrorCode.INTEGRITY, ErrorSection.VALIDATION)
    return raw


def _integrity(
    reason: str, *, tensor: str | None = None, group: int | None = None, stream: str | None = None
) -> PilotError:
    """Attach local failure detail; safe summaries read only fixed PilotError fields."""
    error = PilotError(
        ErrorCode.INTEGRITY, ErrorSection.VALIDATION, indices=() if group is None else (group,)
    )
    fields = [reason]
    if tensor is not None:
        fields.append("tensor=" + tensor)
    if group is not None:
        fields.append("group=" + str(group))
    if stream is not None:
        fields.append("stream=" + stream)
    error.add_note("; ".join(fields))
    return error


def _position_group(position: int, width: int, groups_per_row: int) -> int:
    return (position // width) * groups_per_row + (position % width) // 128


def _validate(
    source_dir: Path, package_dir: Path, authority: FixtureAuthority | None,
    progress: Callable[[int, int, str], None] | None = None,
) -> dict[str, object]:
    try:
        package = (
            inspect_package(package_dir) if authority is None else _inspect_fixture(package_dir, authority)
        )
        source = source_dir / "model.safetensors"
        if (
            source_dir.is_symlink()
            or source.is_symlink()
            or source.stat().st_size != package.inventory.source_bytes
            or sha256_file(source) != package.inventory.source_sha256
        ):
            raise _integrity("source checkpoint hash/length", stream="source")
        spans = safetensor_spans(source, package.inventory.tensors, check_hash=True)
        selector = cast(str, package.manifest["selector"])
        diag = _AuditDiagnostics()
        completed = 0
        total = len(package.inventory.tensors)
        untouched_checked = 0
        verified_state: dict[str, torch.Tensor] = {}
        for info in package.inventory.tensors:
            if not info.target:
                raw = _read(source, *spans[info.name])
                copied = _read(package_dir / "untouched.safetensors", *package.untouched[info.name])
                if raw != copied:
                    raise _integrity("untouched word mismatch", tensor=info.name, stream="untouched")
                # Verified source/package equality preserves every physical entry and raw zero sign.
                untouched_words = np.frombuffer(raw, dtype="<i2").copy().reshape(info.shape)
                verified_state[info.name] = torch.from_numpy(untouched_words).view(torch.bfloat16)
                untouched_checked += info.numel
                completed += 1
                if progress is not None:
                    progress(completed, total, "validation")
        for record in package.targets:
            info = record.info
            source_words = np.memmap(
                source, mode="r", offset=spans[info.name][0], dtype="<u2", shape=info.shape
            )
            payload = package_dir / "payload.bin"
            mask = (
                _bits(_read(payload, record.mask.offset, record.mask.nbytes), info.numel, 1)
                .astype(bool)
                .reshape(info.shape)
            )
            symbols = _bits(
                _read(payload, record.codes.offset, record.codes.nbytes), record.eligible, 3
            )
            exact = np.frombuffer(
                _read(payload, record.exact.offset, record.exact.nbytes), dtype="<u2"
            )
            scales = np.frombuffer(
                _read(payload, record.scales.offset, record.scales.nbytes), dtype="<f4"
            )
            rows, width = info.shape
            verified_words = np.empty(info.shape, dtype=np.uint16)
            gpr = (width + 127) // 128
            exact_cursor = symbol_cursor = 0
            diag.begin(info.name)
            samples = set(_sample_indices(record.groups))
            for start in range(0, rows, 256):
                words = np.asarray(source_words[start : start + 256])
                independent = _independent(words, selector)
                valid = cast(NDArray[np.bool_], independent["valid"])
                expected_mask = cast(NDArray[np.bool_], independent["mask"])
                selected = expected_mask[valid]
                actual_mask = mask[start : start + len(words)].reshape(-1)
                if not np.array_equal(selected, actual_mask):
                    position = int(np.flatnonzero(selected != actual_mask)[0])
                    group = start * gpr + _position_group(position, width, gpr)
                    raise _integrity("mask mismatch", tensor=info.name, group=group, stream="mask")
                count_exact = int(np.count_nonzero(selected))
                count_codes = selected.size - count_exact
                original = cast(U16, independent["source_words"])[valid]
                q = cast(I64, independent["q"])[valid][~selected]
                stored = scales[start * gpr : (start + len(words)) * gpr]
                expected_scales = cast(NDArray[np.float32], independent["scales"])
                if not np.array_equal(stored.view(np.uint32), expected_scales.view(np.uint32)):
                    local = int(np.flatnonzero(stored.view(np.uint32) != expected_scales.view(np.uint32))[0])
                    raise _integrity("scale mismatch", tensor=info.name, group=start * gpr + local, stream="scales")
                stored_symbols = symbols[symbol_cursor : symbol_cursor + count_codes]
                if not np.array_equal(q + 3, stored_symbols):
                    mismatch = int(np.flatnonzero(q + 3 != stored_symbols)[0])
                    local = int(np.flatnonzero(valid & ~expected_mask)[mismatch]) // 128
                    raise _integrity("code mismatch", tensor=info.name, group=start * gpr + local, stream="codes")
                stored_exact = exact[exact_cursor : exact_cursor + count_exact]
                if not np.array_equal(original[selected], stored_exact):
                    mismatch = int(np.flatnonzero(original[selected] != stored_exact)[0])
                    local = int(np.flatnonzero(expected_mask)[mismatch]) // 128
                    raise _integrity("protected word mismatch", tensor=info.name, group=start * gpr + local, stream="exact")
                # Reconstruct package symbols separately from the scale-search result.
                filled = np.zeros(expected_mask.shape, dtype=np.int64)
                filled[valid & ~expected_mask] = (
                    symbols[symbol_cursor : symbol_cursor + count_codes].astype(np.int64) - 3
                )
                actual = _round_words(
                    filled.astype(np.float64) * stored[:, None].astype(np.float64)
                )
                actual[expected_mask] = exact[exact_cursor : exact_cursor + count_exact]
                independent_words = cast(U16, independent["words"])
                if not np.array_equal(actual[valid], independent_words[valid]):
                    position = int(np.flatnonzero(actual[valid] != independent_words[valid])[0])
                    group = start * gpr + _position_group(position, width, gpr)
                    raise _integrity("reconstruction mismatch", tensor=info.name, group=group, stream="reconstruction")
                group_words = cast(U16, independent["source_words"])
                for local in range(len(group_words)):
                    if start * gpr + local not in samples:
                        continue
                    length = min(128, width - (local % gpr) * 128)
                    smask, sscale, sq, sout, ssse = _scalar_group(
                        group_words[local, :length], selector
                    )
                    expected_q = cast(I64, independent["q"])[local, :length][
                        ~expected_mask[local, :length]
                    ]
                    if (
                        smask != expected_mask[local, :length].tolist()
                        or struct.pack("<f", sscale) != struct.pack("<f", stored[local])
                        or sq != expected_q.tolist()
                        or sout != actual[local, :length].tolist()
                        or struct.pack("<d", ssse)
                        != struct.pack("<d", cast(F64, independent["sse"])[local])
                    ):
                        raise _integrity("scalar oracle mismatch", tensor=info.name, group=start * gpr + local, stream="scalar")
                # Authority comes from the independent oracle, after all stream/scalar comparisons.
                verified_words[start : start + len(words)] = independent_words[valid].reshape(len(words), width)
                diag.update(independent)
                exact_cursor += count_exact
                symbol_cursor += count_codes
            diag.end()
            verified_state[info.name] = torch.from_numpy(verified_words.view(np.int16)).view(torch.bfloat16)
            del source_words
            completed += 1
            if progress is not None:
                progress(completed, total, "validation")
        for file in (
            package.manifest["files"] if isinstance(package.manifest["files"], list) else []
        ):
            row = cast(dict[str, object], file)
            name = cast(str, row["path"])
            if name in (
                "config.json",
                "generation_config.json",
                "merges.txt",
                "tokenizer_config.json",
                "tokenizer.json",
                "vocab.json",
            ):
                original_asset = source_dir / name
                if original_asset.is_symlink() or sha256_file(original_asset) != row["sha256"]:
                    raise _integrity("source asset mismatch", stream=name)
        diagnostics = diag.result()
        return {
            "schema_version": 1,
            "selector": selector,
            "source_sha256": package.inventory.source_sha256,
            "groups_checked": sum(x.groups for x in package.targets),
            "weights_checked": sum(x.info.numel for x in package.targets),
            "protected_checked": sum(x.protected for x in package.targets),
            "eligible_checked": sum(x.eligible for x in package.targets),
            "untouched_checked": untouched_checked,
            "negative_zero_changes": diagnostics["negative_zero_to_positive_count"],
            "valid": True,
            "error_code": None,
            "verified_diagnostics": diagnostics,
            "decoded_state_sha256": state_digest(verified_state),
        }
    except DecodeError as error:
        failure = PilotError(ErrorCode.INTEGRITY, ErrorSection.VALIDATION, indices=error.indices)
        failure.add_note("container/source inspection: " + error.reason)
        raise failure from error
    except (OSError, ValueError, TypeError, OverflowError) as error:
        raise PilotError(ErrorCode.INTEGRITY, ErrorSection.VALIDATION) from error


def validate_checkpoint(source_dir: Path, package_dir: Path, *,
    progress: Callable[[int, int, str], None] | None = None,
) -> dict[str, object]:
    return _validate(source_dir, package_dir, None, progress)


def _validate_fixture(
    source_dir: Path, package_dir: Path, authority: FixtureAuthority, *,
    progress: Callable[[int, int, str], None] | None = None,
) -> dict[str, object]:
    return _validate(source_dir, package_dir, authority, progress)
