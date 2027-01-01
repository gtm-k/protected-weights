"""External synthetic bit goldens and independent scalar arithmetic."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import math
import struct
from fractions import Fraction
from pathlib import Path
from types import ModuleType
from typing import cast

import numpy as np
import pytest

GOLDENS = Path("C:/Users/gowth/Documents/quantization/artifacts/fixtures/BOUNDARY-GOLDENS.json")


def golden() -> dict[str, object]:
    raw = GOLDENS.read_bytes()
    assert (
        hashlib.sha256(raw).hexdigest()
        == "12bde23b00f08787a7a8d71d8e9f3ebc7252ebd015f3a62940ee03e9610b182a"
    )
    return cast(dict[str, object], json.loads(raw))


def api() -> ModuleType:
    assert importlib.util.find_spec("quantlab.numerics") is not None, "numerical API missing"
    return importlib.import_module("quantlab.numerics")


def bf(word: str) -> float:
    return cast(float, struct.unpack(">f", bytes.fromhex(word + "0000"))[0])


def scalar_word(value: float) -> int:
    # Python struct performs the first RNE; exact Fraction checks the BF16 tie.
    raw = cast(int, struct.unpack(">I", struct.pack(">f", value))[0])
    lower, tail = raw >> 16, raw & 65535
    return lower + int(tail > 32768 or (tail == 32768 and lower & 1))


def test_external_candidate_goldens_and_scalar_oracle() -> None:
    rows = cast(list[dict[str, object]], golden()["candidate_cases"])
    for row in rows:
        a, w, p = bf(str(row["A_bf16"])), bf(str(row["w_bf16"])), int(str(row["p"]))
        spacing = a / 127.0
        level = min(127, max(0, math.floor(abs(w) / spacing + 0.5)))
        scale = struct.unpack(">f", struct.pack(">f", a / p))[0]
        magnitude = min(3, math.floor(abs(w) / scale + 0.5))
        q = -magnitude if w < 0 else magnitude
        word = scalar_word(float(q) * scale)
        assert level == row["level"]
        assert struct.pack(">f", scale).hex() == row["scale_fp32"]
        assert q == row["q"] and word == int(str(row["output_bf16"]), 16)
        # Fraction anchors exact source and stored scale, without replacing FP64 tagging.
        assert Fraction(w).denominator & (Fraction(w).denominator - 1) == 0
        assert api().magnitude_levels(np.array([w]), a).tolist() == [row["level"]]
        candidate = api().candidate(np.array([w]), a, p)
        assert int(candidate.words[0]) == word and int(candidate.q[0]) == q
        assert struct.pack(">f", candidate.scale).hex() == row["scale_fp32"]


def test_double_rounding_midpoint_goldens() -> None:
    for row in cast(list[dict[str, object]], golden()["cast_cases"]):
        value = int(str(row["numerator"])) / int(str(row["denominator"]))
        assert int(api().f64_to_bf16(np.array([value]))[0]) == int(str(row["f32_then_bf16"]), 16)
        assert scalar_word(value) == int(str(row["f32_then_bf16"]), 16)
        assert row["f32_then_bf16"] != row["direct_bf16"]


def test_group_goldens_masks_scales_codes_and_exact_sse() -> None:
    for row in cast(list[dict[str, object]], golden()["group_cases"]):
        words = np.array(
            [int(str(x), 16) for x in cast(list[str], row["source_bf16"])], dtype=np.uint16
        )
        result = api().quantize_rows(words.reshape(1, -1), str(row["selector"]))
        n = len(words)
        assert result.levels.reshape(-1)[:n].tolist() == row["levels"]
        mask = result.mask.reshape(-1)[:n]
        assert np.packbits(mask, bitorder="little").tobytes().hex() == row["mask_hex"]
        assert result.chosen_p[0] == (0 if row["chosen_p"] is None else row["chosen_p"])
        assert struct.pack(">f", result.scales[0]).hex() == row["scale_fp32"]
        assert result.q.reshape(-1)[:n][~mask].tolist() == row["eligible_q"]
        assert result.words.reshape(-1)[:n].tolist() == [
            int(str(x), 16) for x in cast(list[str], row["decoded_bf16"])
        ]
        if "sequential_sse_fp64" in row:
            assert struct.pack(">d", result.sse[0]).hex() == row["sequential_sse_fp64"]


def test_levels_clamp_and_all_128_set_memberships() -> None:
    assert api().magnitude_levels(np.array([-2.0, 0.0, 2.0]), 1.0).tolist() == [127, 0, 127]
    levels = np.arange(128)
    prime = {x for x in range(2, 128) if all(x % d for d in range(2, math.isqrt(x) + 1))}
    fib = {1, 2, 3, 5, 8, 13, 21, 34, 55, 89}
    for selector, selected in [("prime", prime), ("fibonacci", fib), ("union", prime | fib)]:
        assert api().protection_mask(levels, selector).tolist() == [
            x in selected for x in range(128)
        ]


def test_groups_reset_at_each_row() -> None:
    words = np.array([[0x3F80, 0x3F00, 0], [0x4000, 0x3F00, 0]], dtype=np.uint16)
    result = api().quantize_rows(words, "prime")
    assert result.lengths.tolist() == [3, 3]
    assert result.mask[:, :3].tolist() == [[True, False, False], [True, False, False]]
    assert result.chosen_p.tolist() == [2, 7]
    assert struct.pack(">f", result.scales[1]).hex() == "3e924925"


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_nonfinite_is_visible(bad: float) -> None:
    from quantlab import PilotError

    with pytest.raises(PilotError):
        api().candidate(np.array([bad]), 1.0, 2)



def test_exact_127_eligible_sequential_sse_bits() -> None:
    errors = np.array([[1.0] + [math.ldexp(181, -34)] * 126], dtype=np.float64)
    assert struct.pack('>d', api().sequential_sse(errors)[0]).hex() == '3ff0000000000000'
    # This anchors the ACTUAL NumPy pairwise mutant's distinct literal bits.
    assert struct.pack('>d', np.asarray(np.sum(errors * errors, axis=-1, dtype=np.float64))[0]).hex() == '3ff0000000000034'
