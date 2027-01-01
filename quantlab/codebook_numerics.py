"""Fixed normalized codebooks and the prescribed ten-update local BF16 fitter.

Vectorization is across groups. Normative sums visit eligible positions in order;
products and additions are separate NumPy operations, never dot/reduce/FMA.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from quantlab.numerics import f64_to_bf16, magnitude_levels, protection_mask, words_to_f64

F64 = NDArray[np.float64]
U16 = NDArray[np.uint16]
U8 = NDArray[np.uint8]
BOOL = NDArray[np.bool_]
PRIORITY = (3, 2, 4, 1, 5, 0, 6)


def coefficients(ruler: str) -> F64:
    if ruler == "uniform":
        small, medium = "0x1.5555555555555p-2", "0x1.5555555555555p-1"
    elif ruler == "golden":
        small, medium = "0x1.8722191a02d61p-2", "0x1.3c6ef372fe94fp-1"
    else:
        raise ValueError("codebook ruler")
    a, b = float.fromhex(small), float.fromhex(medium)
    return np.array([-1.0, -b, -a, 0.0, a, b, 1.0], dtype=np.float64)


def _ordered(values: F64, eligible: BOOL) -> F64:
    total: F64 = np.zeros(values.shape[0], dtype=np.float64)
    for column in range(values.shape[1]):
        total = np.where(eligible[:, column], total + values[:, column], total)
    return total


def _levels(scales: NDArray[np.float32], coeff: F64) -> tuple[U16, F64]:
    with np.errstate(over="ignore", invalid="ignore"):
        products = scales.astype(np.float64)[:, None] * coeff[None, :]
    words = f64_to_bf16(products)
    return words, words_to_f64(words)


def assign_codes(values: F64, eligible: BOOL, scales: NDArray[np.float32],
                 coeff: F64) -> tuple[U8, U16]:
    """Nearest actual BF16 value; strict comparison preserves the fixed tie order."""
    level_words, levels = _levels(scales, coeff)
    codes = np.full(values.shape, 3, dtype=np.uint8)
    distance = np.full(values.shape, np.inf, dtype=np.float64)
    for code in PRIORITY:
        trial = np.abs(values - levels[:, code, None])
        better = eligible & (trial < distance)
        codes[better] = code
        distance[better] = trial[better]
    words = np.take_along_axis(level_words, codes.astype(np.int64), axis=1)
    return codes, words


@dataclass
class FitBatch:
    mask: BOOL
    codes: U8
    words: U16
    scales: NDArray[np.float32]
    sse: F64
    best_steps: NDArray[np.int64]
    invalid_repeats: BOOL
    no_eligible: BOOL
    all_zero: BOOL
    candidate_scales: NDArray[np.float32]
    candidate_sse: F64


def fit_groups(words: U16, ruler: str, *, prime: bool = False,
               selection: str | None = None) -> FitBatch:
    """Fit full row-local groups of128, scoring exactly eleven candidate positions."""
    if words.dtype != np.uint16 or words.ndim != 2 or words.shape[1] != 128:
        raise ValueError("full128-word groups required")
    values = words_to_f64(words)
    if not np.isfinite(values).all():
        raise ValueError("finite target words required")
    if selection not in (None, "magnitude") or (prime and selection is not None):
        raise ValueError("closed protection selection required")
    coeff = coefficients(ruler)
    maximum = np.max(np.abs(values), axis=1)
    mask = (protection_mask(magnitude_levels(values, maximum[:, None]), "prime")
            if prime or selection == "magnitude" else np.zeros(words.shape, dtype=np.bool_))
    if selection == "magnitude":
        counts = np.count_nonzero(mask, axis=1)
        # Stable descending sort keeps smaller original indices first on ties.
        order = np.argsort(-np.abs(values), axis=1, kind="stable")
        mask = np.zeros(words.shape, dtype=np.bool_)
        rows, ranks = np.nonzero(np.arange(128)[None, :] < counts[:, None])
        mask[rows, order[rows, ranks]] = True
    eligible = ~mask
    no_eligible: BOOL = np.asarray(~eligible.any(axis=1), dtype=np.bool_)
    eligible_max = np.max(np.where(eligible, np.abs(values), 0.0), axis=1)
    all_zero = ~no_eligible & (eligible_max == 0)
    ordinary = ~(no_eligible | all_zero)
    scales = np.where(ordinary, eligible_max, 1.0).astype(np.float32)
    best_scales = scales.copy()
    best_sse = np.where(ordinary, np.inf, 0.0)
    best_steps = np.full(len(words), -1, dtype=np.int64)
    best_codes = np.full(words.shape, 3, dtype=np.uint8)
    best_words = words.copy()
    best_words[eligible] = 0
    invalid = np.zeros(len(words), dtype=np.bool_)
    trace_scales = np.empty((11, len(words)), dtype=np.float32)
    trace_sse = np.empty((11, len(words)), dtype=np.float64)
    for step in range(11):
        codes, trial_words = assign_codes(values, eligible, scales, coeff)
        reconstructed = words_to_f64(trial_words)
        errors = values - reconstructed
        squares = errors * errors
        sse = _ordered(squares, eligible)
        sse[~ordinary] = 0.0
        trace_scales[step], trace_sse[step] = scales, sse
        better = ordinary & (sse < best_sse)
        best_sse[better], best_scales[better], best_steps[better] = (
            sse[better], scales[better], step)
        best_codes[better] = codes[better]
        best_words[better] = np.where(mask[better], words[better], trial_words[better])
        if step == 10:
            break
        assigned = coeff[codes]
        numerator = _ordered(values * assigned, eligible)
        denominator = _ordered(assigned * assigned, eligible)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            proposed = (numerator / denominator).astype(np.float32)
        _, next_levels = _levels(proposed, coeff)
        valid = ((denominator != 0) & (proposed > 0) & np.isfinite(proposed)
                 & np.isfinite(next_levels).all(axis=1))
        invalid |= ordinary & ~valid
        scales = np.where(ordinary & valid, proposed, scales).astype(np.float32)
    return FitBatch(mask, best_codes, best_words, best_scales, best_sse, best_steps,
                    invalid, no_eligible, all_zero, trace_scales, trace_sse)
