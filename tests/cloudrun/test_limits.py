"""``cloudrun.limits``: registered limits and every boundary fixture (PLAN.md P6, P10a)."""

from __future__ import annotations

import ast
import math

import pytest

from cloudrun import limits
from cloudrun.limits import (
    INCOMPLETE,
    OUTSIDE,
    WITHIN,
    ArmResult,
    LimitInputError,
    arc_within,
    classify,
    hqq8_plausibility,
    ppl_ratio,
    ppl_within,
    reduction_within,
)
from tests.cloudrun.support import PACKAGE_ROOT

ABOVE_105 = 1.0500000000000002


def test_registered_values() -> None:
    assert limits.PPL_RATIO_MAX == 1.05
    assert limits.ARC_CHANGE_MIN_PP == -2
    assert limits.REDUCTION_MIN_EXCLUSIVE_BYTES == 0
    assert limits.HQQ8_PPL_RATIO_MAX == 1.02
    assert limits.HQQ8_ARC_CHANGE_MIN_PP == -1


def test_the_value_above_105_is_the_next_float64() -> None:
    assert ABOVE_105 == math.nextafter(1.05, 2.0)


@pytest.mark.parametrize(
    ("ppl", "original", "within"),
    [(1.05, 1.0, True), (ABOVE_105, 1.0, False), (21.0, 20.0, True), (1.0, 1.0, True)],
)
def test_ppl_ratio_boundary_at_float64(ppl: float, original: float, within: bool) -> None:
    ratio = ppl_ratio(ppl, original)
    assert ppl_within(ratio) is within


def test_ppl_ratio_exactly_105_and_one_ulp_above() -> None:
    assert ppl_within(1.05) is True
    assert ppl_within(ABOVE_105) is False


@pytest.mark.parametrize(
    ("difference", "n", "within"),
    [(-47, 2376, True), (-48, 2376, False), (-50, 2500, True), (-51, 2500, False), (0, 2376, True)],
)
def test_arc_change_boundary_on_integers(difference: int, n: int, within: bool) -> None:
    original = 1500
    assert arc_within(original + difference, original, n) is within


def test_arc_arithmetic_is_integer_only() -> None:
    # -47 / 2376 = -1.978 pp and -48 / 2376 = -2.020 pp; the integer test needs no division.
    assert (-47) * 100 >= -2 * 2376 and not (-48) * 100 >= -2 * 2376
    with pytest.raises(LimitInputError, match="correct must be a non-negative int"):
        arc_within(1400.0, 1450, 2376)
    with pytest.raises(LimitInputError, match="n must be a non-negative int"):
        arc_within(1400, 1450, True)
    with pytest.raises(LimitInputError, match="n must be positive"):
        arc_within(0, 0, 0)
    with pytest.raises(LimitInputError, match="a correct count exceeds n"):
        arc_within(2377, 1450, 2376)


@pytest.mark.parametrize(
    ("original", "arm", "within"), [(100, 100, False), (100, 99, True), (100, 101, False)]
)
def test_reduction_needs_more_than_zero_bytes(original: int, arm: int, within: bool) -> None:
    assert reduction_within(original, arm) is within


@pytest.mark.parametrize(
    ("ppl", "correct", "within"),
    [(1.02, 1500 - 23, True), (1.02, 1500 - 24, False), (1.0200000000000002, 1500, False)],
)
def test_hqq8_plausibility_at_n_2376(ppl: float, correct: int, within: bool) -> None:
    assert hqq8_plausibility(ppl, 1.0, correct, 1500, 2376).plausible is within


@pytest.mark.parametrize(("difference", "within"), [(-25, True), (-26, False)])
def test_hqq8_plausibility_exactly_minus_one_pp(difference: int, within: bool) -> None:
    # At n = 2,500 exactly -1.0 pp is -25 items.
    result = hqq8_plausibility(1.02, 1.0, 1500 + difference, 1500, 2500)
    assert result.plausible is within
    assert result.ppl_within is True and result.arc_within is within


def test_hqq8_plausibility_exactly_102_passes() -> None:
    result = hqq8_plausibility(1.02, 1.0, 1500, 1500, 2376)
    assert (result.plausible, result.ppl_ratio) == (True, 1.02)


def test_classify_within_outside_incomplete() -> None:
    original = ArmResult(ppl=20.0, correct_norm=1500, package_bytes=1000)
    assert classify(ArmResult(21.0, 1453, 999), original, 2376).label == WITHIN
    assert classify(ArmResult(21.0, 1452, 999), original, 2376).label == OUTSIDE
    assert classify(ArmResult(21.0, 1500, 1000), original, 2376).label == OUTSIDE
    assert classify(ArmResult(21.000000000000004, 1500, 999), original, 2376).label == OUTSIDE
    assert classify(ArmResult(None, 1500, 999), original, 2376).label == INCOMPLETE
    assert classify(ArmResult(21.0, 1500, 999), original, None).label == INCOMPLETE
    assert classify(ArmResult(21.0, 1500, 999), ArmResult(20.0, None, 1000), 2376).label == (
        INCOMPLETE
    )


def test_classify_reports_each_check() -> None:
    result = classify(ArmResult(21.0, 1452, 999), ArmResult(20.0, 1500, 1000), 2376)
    assert (result.ppl_ratio, result.ppl_within, result.arc_within, result.reduction_within) == (
        1.05,
        True,
        False,
        True,
    )


@pytest.mark.parametrize("value", [0.0, -1.0, math.inf, math.nan, 1, True, "1.0"])
def test_ppl_inputs_are_finite_positive_floats(value: object) -> None:
    with pytest.raises(LimitInputError, match="ppl must be a finite positive float"):
        ppl_ratio(value, 1.0)


def test_limits_imports_only_the_standard_library() -> None:
    tree = ast.parse((PACKAGE_ROOT / "limits.py").read_text(encoding="utf-8"))
    modules = {
        alias.name.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    } | {
        (node.module or "").split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
    }
    assert modules <= {"__future__", "math", "dataclasses"}
