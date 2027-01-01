"""Registered limits and the WITHIN / OUTSIDE / INCOMPLETE classification (PLAN.md P6, P10a).

The limits are fixed here before any 32B score exists; this file ships in the code archive, so
the A3 tag freezes it. P10a's aggregate imports it and never restates a limit.

- PPL ratio (arm PPL / its scale's Original PPL) <= 1.05, computed and compared in float64.
- ARC change >= -2.00 percentage points, compared on integers only:
  ``(correct_arm - correct_original) * 100 >= -2 * n``. At n = 2,376, -47 is WITHIN and -48 is
  OUTSIDE; at n = 2,500, -50 is WITHIN.
- Package reduction > 0 bytes (Original bytes minus arm bytes).
- HQQ8 plausibility bound (decision log "HQQ8"): PPL ratio <= 1.02 and ARC change >= -1.0 pp,
  with the same arithmetic. A breach stops reporting of HQQ8 and goes to the science review.

All limits are inclusive. A missing value makes the arm INCOMPLETE, never WITHIN. Imports only
the standard library.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

WITHIN = "WITHIN"
OUTSIDE = "OUTSIDE"
INCOMPLETE = "INCOMPLETE"

PPL_RATIO_MAX = 1.05
ARC_CHANGE_MIN_PP = -2
REDUCTION_MIN_EXCLUSIVE_BYTES = 0
HQQ8_PPL_RATIO_MAX = 1.02
# The HQQ8 ARC bound is -1.0 pp: ARC_CHANGE * 100 >= -1 * n.
HQQ8_ARC_CHANGE_MIN_PP = -1


class LimitInputError(ValueError):
    """A value given to a limit check has the wrong type or range."""


def _count(name: str, value: object) -> int:
    if type(value) is not int or value < 0:
        raise LimitInputError(f"{name} must be a non-negative int, not {value!r}")
    return value


def _ppl(name: str, value: object) -> float:
    if type(value) is not float or not math.isfinite(value) or value <= 0:
        raise LimitInputError(f"{name} must be a finite positive float, not {value!r}")
    return value


def ppl_ratio(ppl: object, original_ppl: object) -> float:
    """Arm PPL over Original PPL, one float64 division."""
    return _ppl("ppl", ppl) / _ppl("original_ppl", original_ppl)


def ppl_within(ratio: float, maximum: float = PPL_RATIO_MAX) -> bool:
    if type(ratio) is not float or not math.isfinite(ratio):
        raise LimitInputError(f"ratio must be a finite float, not {ratio!r}")
    return ratio <= maximum


def arc_within(
    correct: object, original_correct: object, n: object, minimum_pp: int = ARC_CHANGE_MIN_PP
) -> bool:
    """``(correct - original_correct) * 100 >= minimum_pp * n``, on integers only."""
    items = _count("n", n)
    if items == 0:
        raise LimitInputError("n must be positive")
    arm, original = _count("correct", correct), _count("original_correct", original_correct)
    if arm > items or original > items:
        raise LimitInputError("a correct count exceeds n")
    if type(minimum_pp) is not int:
        raise LimitInputError("minimum_pp must be an int")
    return (arm - original) * 100 >= minimum_pp * items


def reduction_within(original_bytes: object, arm_bytes: object) -> bool:
    """The arm's package must be smaller than Original's: reduction > 0 bytes."""
    return (
        _count("original_bytes", original_bytes) - _count("arm_bytes", arm_bytes)
        > REDUCTION_MIN_EXCLUSIVE_BYTES
    )


@dataclass(frozen=True)
class ArmResult:
    """One arm at one scale, beside that scale's Original. ``None`` means not available."""

    ppl: float | None
    correct_norm: int | None
    package_bytes: int | None


@dataclass(frozen=True)
class Classification:
    label: str
    ppl_ratio: float | None
    ppl_within: bool | None
    arc_within: bool | None
    reduction_within: bool | None


def classify(arm: ArmResult, original: ArmResult, n: int | None) -> Classification:
    """WITHIN only if all three limits hold; any missing value gives INCOMPLETE."""
    values = (
        arm.ppl,
        arm.correct_norm,
        arm.package_bytes,
        original.ppl,
        original.correct_norm,
        original.package_bytes,
        n,
    )
    if any(value is None for value in values):
        return Classification(INCOMPLETE, None, None, None, None)
    ratio = ppl_ratio(arm.ppl, original.ppl)
    checks = (
        ppl_within(ratio),
        arc_within(arm.correct_norm, original.correct_norm, n),
        reduction_within(original.package_bytes, arm.package_bytes),
    )
    return Classification(WITHIN if all(checks) else OUTSIDE, ratio, *checks)


@dataclass(frozen=True)
class Plausibility:
    plausible: bool
    ppl_ratio: float
    ppl_within: bool
    arc_within: bool


def hqq8_plausibility(
    ppl: float, original_ppl: float, correct_norm: int, original_correct_norm: int, n: int
) -> Plausibility:
    """The registered HQQ8 bound: PPL ratio <= 1.02 and ARC change >= -1.0 pp (inclusive)."""
    ratio = ppl_ratio(ppl, original_ppl)
    ppl_ok = ppl_within(ratio, HQQ8_PPL_RATIO_MAX)
    arc_ok = arc_within(correct_norm, original_correct_norm, n, HQQ8_ARC_CHANGE_MIN_PP)
    return Plausibility(ppl_ok and arc_ok, ratio, ppl_ok, arc_ok)
