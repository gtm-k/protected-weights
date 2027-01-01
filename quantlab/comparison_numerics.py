"""Fixed PCG64 matched-count selection and Prime-compatible arithmetic."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from quantlab.numerics import P_GRID, f64_to_bf16, magnitude_levels, protection_mask, words_to_f64


@dataclass
class RandomBatch:
    mask: NDArray[np.bool_]
    scales: NDArray[np.float32]
    q: NDArray[np.int64]
    words: NDArray[np.uint16]


class RandomSelector:
    """One stream per checkpoint; encode calls must follow UTF8/row/group order."""

    def __init__(self) -> None:
        if np.__version__ != "2.2.6":
            raise RuntimeError("NumPy 2.2.6 required")
        self.rng = np.random.Generator(np.random.PCG64(2129))

    def encode(self, words: NDArray[np.uint16]) -> RandomBatch:
        if words.ndim != 2 or min(words.shape) < 1 or words.dtype != np.uint16:
            raise ValueError("nonempty BF16 rows required")
        rows, width = words.shape
        groups = (width + 127) // 128
        padded = np.zeros((rows, groups * 128), dtype=np.uint16)
        padded[:, :width] = words
        original = padded.reshape(-1, 128)
        values = words_to_f64(original)
        if not np.isfinite(values).all():
            raise ValueError("nonfinite input")
        lengths = np.tile(np.minimum(128, width - np.arange(groups) * 128), rows)
        valid = np.arange(128)[None, :] < lengths[:, None]
        maximum = np.max(np.abs(values), axis=1)
        prime = protection_mask(magnitude_levels(values, maximum[:, None]), "prime") & valid
        mask = np.zeros_like(valid)
        for group, length in enumerate(lengths):
            selected = self.rng.choice(int(length), size=int(prime[group].sum()), replace=False)
            mask[group, selected] = True
        eligible = valid & ~mask
        inactive = ~eligible.any(axis=1) | (maximum == 0)
        best = np.where(inactive, 0.0, np.inf)
        scales = np.ones(len(values), dtype=np.float32)
        q = np.zeros_like(values, dtype=np.int64)
        output = np.where(mask, original, 0).astype(np.uint16)
        for p in P_GRID:
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                stored = (maximum / p).astype(np.float32)
                safe = np.where(
                    inactive | (stored <= 0) | ~np.isfinite(stored), 1.0, stored
                ).astype(np.float64)
                trial = (
                    np.sign(values) * np.minimum(3, np.floor(np.abs(values) / safe[:, None] + 0.5))
                ).astype(np.int64)
                decoded = f64_to_bf16(trial.astype(np.float64) * safe[:, None])
                finite = np.isfinite(words_to_f64(decoded))
                errors = np.where(eligible, values - words_to_f64(decoded), 0.0)
                sse = np.cumsum(errors * errors, axis=1, dtype=np.float64)[:, -1]
            better = (
                ~inactive
                & (stored > 0)
                & np.isfinite(stored)
                & np.isfinite(sse)
                & np.all(~eligible | finite, axis=1)
                & (sse < best)
            )
            scales[better], best[better] = stored[better], sse[better]
            q[better] = trial[better]
            output[better] = np.where(mask[better], original[better], decoded[better])
        if not np.isfinite(best).all():
            raise ValueError("no finite scale candidate")
        q[~eligible] = 0

        def rows_only(array: NDArray[np.uint16]) -> NDArray[np.uint16]:
            return array.reshape(rows, -1)[:, :width].copy()

        return RandomBatch(
            mask.reshape(rows, -1)[:, :width].copy(),
            scales,
            q.reshape(rows, -1)[:, :width].copy(),
            rows_only(output),
        )
