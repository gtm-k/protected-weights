"""Independent scalar oracles for the fixed eleven-position BF16 fitter."""
from __future__ import annotations

import math
import struct

import numpy as np
import pytest
import torch
from numpy.typing import NDArray


def scalar_word(value: float) -> int:
    try:
        raw = struct.unpack("<I", struct.pack("<f", value))[0]
    except OverflowError:
        raw = 0x7F800000 if value > 0 else 0xFF800000
    return int(((raw + 0x7FFF + ((raw >> 16) & 1)) >> 16) & 0xFFFF)


def scalar_value(word: int) -> float:
    return float(struct.unpack("<f", struct.pack("<I", word << 16))[0])


def scalar_fit(words: list[int], ruler: str, prime: bool) -> dict[str, object]:
    small, medium = (
        (float.fromhex("0x1.5555555555555p-2"), float.fromhex("0x1.5555555555555p-1"))
        if ruler == "uniform" else
        (float.fromhex("0x1.8722191a02d61p-2"), float.fromhex("0x1.3c6ef372fe94fp-1"))
    )
    coeff = [-1.0, -medium, -small, 0.0, small, medium, 1.0]
    values = [scalar_value(w) for w in words]
    maximum = max(abs(v) for v in values)
    labels = [min(127, math.floor(abs(v) / (maximum / 127) + 0.5)) if maximum else 0
              for v in values]
    mask = [prime and label >= 2 and all(label % d for d in range(2, math.isqrt(label) + 1))
            for label in labels]
    eligible = [i for i in range(128) if not mask[i]]
    if not eligible or all(values[i] == 0 for i in eligible):
        return {"scale": 1.0, "codes": [3] * 128, "sse": 0.0, "step": -1,
                "mask": mask, "trace_scales": [1.0] * 11, "trace_sse": [0.0] * 11,
                "invalid": False}
    scale = float(np.float32(max(abs(values[i]) for i in eligible)))
    best = math.inf
    selected_scale, selected_codes, selected_step = scale, [3] * 128, -1
    trace_scales, trace_sse = [], []
    invalid = False
    for step in range(11):
        levels = [scalar_value(scalar_word(c * scale)) for c in coeff]
        codes = [3] * 128
        error = 0.0
        for i in eligible:
            codes[i] = min([3, 2, 4, 1, 5, 0, 6], key=lambda j: abs(values[i] - levels[j]))
            delta = values[i] - levels[codes[i]]
            error = error + delta * delta
        trace_scales.append(scale)
        trace_sse.append(error)
        if error < best:
            best, selected_scale, selected_codes, selected_step = error, scale, codes, step
        if step != 10:
            numerator = denominator = 0.0
            for i in eligible:
                c = coeff[codes[i]]
                numerator = numerator + values[i] * c
                denominator = denominator + c * c
            with np.errstate(over="ignore", invalid="ignore"):
                proposed = float(np.float32(numerator / denominator)) if denominator else 0.0
            if proposed > 0 and math.isfinite(proposed) and all(
                math.isfinite(scalar_value(scalar_word(c * proposed))) for c in coeff
            ):
                scale = proposed
            else:
                invalid = True
    return {"scale": selected_scale, "codes": selected_codes, "sse": best,
            "step": selected_step, "mask": mask, "trace_scales": trace_scales,
            "trace_sse": trace_sse, "invalid": invalid}


@pytest.mark.parametrize("ruler", ["uniform", "golden"])
@pytest.mark.parametrize("prime", [False, True])
def test_all_eleven_positions_match_independent_scalar_oracle(ruler: str, prime: bool) -> None:
    from quantlab.codebook_numerics import fit_groups

    rng = np.random.default_rng(2129)
    source = torch.from_numpy(rng.normal(size=(4, 128)).astype(np.float32)).bfloat16()
    source[0, :4] = torch.tensor([0.0, -0.0, 1.0, -1.0], dtype=torch.bfloat16)
    words = source.view(torch.uint16).numpy()
    result = fit_groups(words, ruler, prime=prime)
    for row in range(4):
        oracle = scalar_fit(words[row].tolist(), ruler, prime)
        assert result.scales[row] == oracle["scale"]
        assert result.codes[row].tolist() == oracle["codes"]
        assert result.mask[row].tolist() == oracle["mask"]
        assert result.sse[row] == oracle["sse"]
        assert result.best_steps[row] == oracle["step"]
        assert result.candidate_scales[:, row].tolist() == oracle["trace_scales"]
        assert result.candidate_sse[:, row].tolist() == oracle["trace_sse"]
        assert bool(result.invalid_repeats[row]) == oracle["invalid"]


def test_degenerate_counters_signed_zero_and_first_strict_best() -> None:
    from quantlab.codebook_numerics import fit_groups

    words = np.zeros((3, 128), dtype=np.uint16)
    words[0, 0] = 0x8000
    words[1, :] = 0x3F80
    words[2, 0] = 0x3F80
    batch = fit_groups(words, "uniform", prime=True)
    assert batch.no_eligible.tolist() == [False, True, False]
    assert batch.all_zero.tolist() == [True, False, True]
    assert batch.best_steps.tolist() == [-1, -1, -1]
    assert batch.scales.tolist() == [1.0, 1.0, 1.0]
    assert batch.words[0, 0] == 0
    ordinary = fit_groups(np.full((1, 128), 0x3F80, dtype=np.uint16), "golden")
    assert ordinary.best_steps.tolist() == [0]
    assert ordinary.candidate_sse[:, 0].tolist() == [0.0] * 11


def test_nearest_ties_underflow_and_extremes_use_actual_bf16() -> None:
    from quantlab.codebook_numerics import assign_codes, coefficients, fit_groups

    coeff = coefficients("uniform")
    levels = [scalar_value(scalar_word(float(c))) for c in coeff]
    values = np.array([[(levels[3] + levels[4]) / 2, (levels[0] + levels[1]) / 2]],
                      dtype=np.float64)
    codes, _ = assign_codes(values, np.ones_like(values, dtype=np.bool_),
                            np.array([1], dtype=np.float32), coeff)
    assert codes.tolist() == [[3, 1]]
    codes, _ = assign_codes(np.zeros((1, 2), dtype=np.float64),
                            np.ones((1, 2), dtype=np.bool_),
                            np.array([np.nextafter(np.float32(0), np.float32(1))]), coeff)
    assert codes.tolist() == [[3, 3]]
    for word in (1, 0x007F, 0x0080, 0x7F7F):
        words = np.full((1, 128), word, dtype=np.uint16)
        out = fit_groups(words, "golden")
        assert out.words.tolist() == words.tolist()
        assert out.best_steps.tolist() == [0]


@pytest.mark.parametrize("word", [0x7F80, 0xFF80, 0x7FC1])
def test_nonfinite_is_rejected_before_mask_or_fit(word: int) -> None:
    from quantlab.codebook_numerics import fit_groups

    words: NDArray[np.uint16] = np.zeros((1, 128), dtype=np.uint16)
    words[0, 0] = word
    with pytest.raises(ValueError, match="finite"):
        fit_groups(words, "uniform", prime=True)

@pytest.mark.parametrize("ruler", ["uniform", "golden"])
def test_invalid_nonfinite_level_update_repeats_current_all_ten_times(ruler: str) -> None:
    from quantlab.codebook_numerics import fit_groups

    words = np.array([[0x7F7F] + [0x7F4C] * 127], dtype=np.uint16)
    batch = fit_groups(words, ruler)
    oracle = scalar_fit(words[0].tolist(), ruler, False)
    assert batch.invalid_repeats.tolist() == [True]
    assert oracle["invalid"] is True
    assert batch.best_steps.tolist() == [0]
    assert batch.candidate_scales[:, 0].tolist() == [scalar_value(0x7F7F)] * 11
    assert batch.candidate_sse[:, 0].tolist() == oracle["trace_sse"]
    assert batch.codes[0].tolist() == oracle["codes"]
