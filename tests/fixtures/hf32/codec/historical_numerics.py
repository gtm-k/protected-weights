"""Normative FP64 tagging, stored-FP32 scale search and BF16 double rounding."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from quantlab import ErrorCode, ErrorSection, PilotError

F64 = NDArray[np.float64]
U16 = NDArray[np.uint16]
I64 = NDArray[np.int64]
BOOL = NDArray[np.bool_]
P_GRID = (2, 3, 5, 7)
PRIMES = frozenset(x for x in range(2, 128) if all(x % d for d in range(2, int(x**0.5) + 1)))
FIBONACCI = frozenset((1, 2, 3, 5, 8, 13, 21, 34, 55, 89))


def words_to_f64(words: U16) -> F64:
    return (words.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def f64_to_bf16(values: F64) -> U16:
    with np.errstate(over="ignore", invalid="ignore"):
        raw = values.astype(np.float32).view(np.uint32)
        rounded = (raw + np.uint32(0x7FFF) + ((raw >> 16) & 1)) >> 16
    return rounded.astype(np.uint16)


def magnitude_levels(values: F64, maximum: float | F64) -> I64:
    a = np.asarray(maximum, dtype=np.float64)
    spacing = a / 127.0
    with np.errstate(divide="ignore", invalid="ignore"):
        ratios = np.divide(np.abs(values), spacing, out=np.zeros_like(values), where=spacing != 0)
    result: I64 = np.clip(np.floor(ratios + 0.5), 0, 127).astype(np.int64)
    return result


def protection_mask(levels: I64, selector: str) -> BOOL:
    selected = {"prime": PRIMES, "fibonacci": FIBONACCI, "union": PRIMES | FIBONACCI}
    if selector not in selected:
        raise PilotError(ErrorCode.CONFIG, ErrorSection.CODEC)
    return np.isin(levels, list(selected[selector]))


def sequential_sse(errors: F64) -> F64:
    """Each row is accumulated left to right; zero padding changes no additions."""
    return np.cumsum(errors * errors, axis=-1, dtype=np.float64)[..., -1]


@dataclass
class Candidate:
    scale: float
    q: I64
    words: U16


def candidate(values: F64, maximum: float, p: int) -> Candidate:
    if p not in P_GRID or not np.isfinite(values).all() or not np.isfinite(maximum):
        raise PilotError(ErrorCode.NUMERIC_INVALID, ErrorSection.CODEC)
    scale = float(np.float32(maximum / p))
    if scale <= 0 or not np.isfinite(scale):
        raise PilotError(ErrorCode.NUMERIC_INVALID, ErrorSection.CODEC)
    q = (np.sign(values) * np.minimum(3, np.floor(np.abs(values) / scale + 0.5))).astype(np.int64)
    words = f64_to_bf16(q.astype(np.float64) * scale)
    if not np.isfinite(words_to_f64(words)).all():
        raise PilotError(ErrorCode.NUMERIC_INVALID, ErrorSection.CODEC)
    return Candidate(scale, q, words)


@dataclass
class GroupBatch:
    source: F64
    original_words: U16
    lengths: I64
    levels: I64
    mask: BOOL
    scales: NDArray[np.float32]
    chosen_p: I64
    ties: BOOL
    q: I64
    words: U16
    raw_magnitude: F64
    sse: F64
    maximum: F64


def quantize_rows(words: U16, selector: str) -> GroupBatch:
    if words.ndim != 2 or words.shape[0] < 1 or words.shape[1] < 1:
        raise PilotError(ErrorCode.CONFIG, ErrorSection.CODEC)
    rows, width = words.shape
    groups_per_row = (width + 127) // 128
    padded = np.zeros((rows, groups_per_row * 128), dtype=np.uint16)
    padded[:, :width] = words
    original = padded.reshape(-1, 128)
    values = words_to_f64(original)
    if not np.isfinite(values).all():
        raise PilotError(ErrorCode.NONFINITE, ErrorSection.CODEC)
    lengths = np.tile(np.minimum(128, width - np.arange(groups_per_row) * 128), rows)
    valid = np.arange(128)[None, :] < lengths[:, None]
    maximum = np.max(np.abs(values), axis=1)
    levels = magnitude_levels(values, maximum[:, None])
    protected = protection_mask(levels, selector) & valid
    eligible = valid & ~protected
    no_eligible = ~eligible.any(axis=1)
    no_search = no_eligible | (maximum == 0)
    scales = np.ones(len(values), dtype=np.float32)
    chosen = np.zeros(len(values), dtype=np.int64)
    best_sse = np.where(no_search, 0.0, np.inf)
    ties = np.zeros(len(values), dtype=np.bool_)
    q = np.zeros_like(levels)
    output = original.copy()
    output[eligible] = 0
    raw_magnitude = np.zeros_like(values)
    for p in P_GRID:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            stored = (maximum / p).astype(np.float32)
            safe = np.where(no_search | (stored <= 0) | ~np.isfinite(stored), 1.0, stored).astype(
                np.float64
            )
            raw = np.floor(np.abs(values) / safe[:, None] + 0.5)
            trial_q = (np.sign(values) * np.minimum(3, raw)).astype(np.int64)
            trial_words = f64_to_bf16(trial_q.astype(np.float64) * safe[:, None])
            reconstructed = words_to_f64(trial_words)
            errors = np.where(eligible, values - reconstructed, 0.0)
            sse = sequential_sse(errors)
        valid_candidate = (stored > 0) & np.isfinite(stored) & np.isfinite(sse)
        valid_candidate &= np.all(np.isfinite(np.where(eligible, reconstructed, 0.0)), axis=1)
        valid_candidate &= ~no_search
        equal = valid_candidate & (sse == best_sse)
        better = valid_candidate & (sse < best_sse)
        ties[better] = False
        ties[equal] = True
        best_sse[better] = sse[better]
        scales[better] = stored[better]
        chosen[better] = p
        q[better] = trial_q[better]
        raw_magnitude[better] = raw[better]
        output[better] = np.where(protected[better], original[better], trial_words[better])
    if np.any(~np.isfinite(best_sse)):
        bad = int(np.flatnonzero(~np.isfinite(best_sse))[0])
        raise PilotError(ErrorCode.NUMERIC_INVALID, ErrorSection.CODEC, indices=(bad,))
    q[~eligible] = 0
    return GroupBatch(
        values,
        original,
        lengths,
        levels,
        protected,
        scales,
        chosen,
        ties,
        q,
        output,
        raw_magnitude,
        best_sse,
        maximum,
    )
