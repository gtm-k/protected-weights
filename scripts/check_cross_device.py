"""Apply owner decisions D10 and D11 to a P8b step 8 cross-device report.

Run as ``python -m scripts.check_cross_device --report <report> --l1-parity <parity-v3.json> --out <new file>``.

``cloudrun.parity.compare_cross_device`` applies the limit first registered for step 8, at most 4
ARC disagreements, and its report keeps that result. That limit failed on the first real
measurement (HQQ4: 105 of 2,376 items changed on identical weights, across GPU models, with PPL
about 0.0101% apart). The comparer ships in the job archive, and L2 requires one archive, so the
amended rule lives here, outside the archive, and reads the comparer's numbers.

The result file this writes is step 8's gating record; the comparer's exit code is not.

Exit 0: the amended rule passes. Exit 1: it stops for the owner. Exit 2: refused, because the input
cannot be trusted or the output exists. A refusal is never read as a pass or as a rule stop.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from cloudrun import arms, limits
from cloudrun.parity import PPL_RELATIVE_TOLERANCE, within_tolerance
from quantlab import hf32_contract as C

Record = dict[str, Any]
REPORT_FORMAT = "cloudrun-cross-device-v1"
L1_PARITY_FORMAT = "cloudrun-parity-v3"
RESULT_FORMAT = "cloudrun-cross-device-d11-v1"
PROFILE = "qwen3-0.6b"
ARC_ITEMS = 2376
# Each arm against L1, raw and normalized. A fixed engineering allowance, not a statistical bound.
ARC_COUNT_MAX = 24
# Each other arm's normalized difference from Original, against L1: the quantity limits.py reads.
# It cannot see a shift common to all arms, so the per-arm limit stays beside it.
ARC_DELTA_MOVE_MAX = 24
# A net count cannot see flips that cancel, so this coarse ceiling bounds them: 10% of the items.
ARC_ITEMS_CHANGED_MAX = 237
# Limits this rule replaced. Each arm's result at each is recorded, not gated (D11).
DESIGN_TEXT_COUNT_MAX = 4
REGISTERED_ITEMS_CHANGED_MAX = 4
D10_COUNT_MAX = 12
# Across devices only these may differ. Every other fingerprint field must be equal to L1's.
ENVIRONMENT_MAY_DIFFER = frozenset({"device", "driver", "flavor"})
# Bit-exact across devices: HQQ encodes run in float32 on the GPU, so their anchors are only reported.
HARD_ANCHOR_ARMS = ("original", "magnitude")
HQQ_ARMS = ("hqq4", "hqq8")
OTHER_ARMS = tuple(arm for arm in arms.ARMS if arm != "original")
LATER_PPL_FLOOR = 0.0001


class CrossDeviceRefused(ValueError):
    """The report is not one this rule can judge."""


def _field(row: object, key: str) -> Any:
    if not isinstance(row, Mapping) or key not in row:
        raise CrossDeviceRefused(f"missing field {key}")
    return row[key]


def _flag(row: object, key: str) -> bool:
    value = _field(row, key)
    if type(value) is not bool:
        raise CrossDeviceRefused(f"{key} is not a boolean")
    return value


def _count(row: object, key: str) -> int:
    value = _field(row, key)
    if type(value) is not int:
        raise CrossDeviceRefused(f"{key} is not an integer")
    return value


def _relative(row: object, key: str) -> float:
    value = _field(row, key)
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise CrossDeviceRefused(f"{key} is not a finite non-negative number")
    return float(value)


def _ppl(row: object, key: str) -> float:
    value = _field(row, key)
    if type(value) is not float or not math.isfinite(value) or value <= 0:
        raise CrossDeviceRefused(f"{key} is not a finite positive float")
    return value


def _arm_row(row: object) -> Record:
    relative = _relative(row, "ppl_rel_diff")
    raw, norm = _count(row, "arc_raw_count_diff"), _count(row, "arc_count_diff")
    changed = _field(row, "arc_disagreements")
    if not isinstance(changed, list):
        raise CrossDeviceRefused("arc_disagreements is not a list")
    largest = max(abs(raw), abs(norm))
    return {
        "ppl_l1": _ppl(row, "ppl_l1"),
        "ppl_l2": _ppl(row, "ppl_l2"),
        "ppl_rel_diff": relative,
        "arc_raw_count_diff": raw,
        "arc_count_diff": norm,
        "arc_items_changed": len(changed),
        "within_rule": within_tolerance(relative, largest, PPL_RELATIVE_TOLERANCE, ARC_COUNT_MAX),
        "within_item_ceiling": len(changed) <= ARC_ITEMS_CHANGED_MAX,
        "earlier_limits": {"design_text_count_4": largest <= DESIGN_TEXT_COUNT_MAX,
                           "registered_items_changed_4": len(changed) <= REGISTERED_ITEMS_CHANGED_MAX,
                           "d10_count_12": largest <= D10_COUNT_MAX},
        "inputs_equal": _flag(_field(row, "protocol"), "equal")
        and _flag(_field(row, "l2_original_protocol"), "equal"),
        "anchor_equal": _flag(row, "anchor_equal"),
    }


def read_l1_parity(raw: bytes, report: Mapping[str, Any]) -> dict[str, Record]:
    """The L1 receipt the report names, by hash: each arm's correct count and PPL."""
    if hashlib.sha256(raw).hexdigest() != _field(report, "l1_parity_sha256"):
        raise CrossDeviceRefused("the L1 parity file is not the one the report names")
    parity = json.loads(raw)
    if _field(parity, "format") != L1_PARITY_FORMAT:
        raise CrossDeviceRefused("not an L1 parity report")
    if _field(parity, "profile") != _field(report, "profile"):
        raise CrossDeviceRefused("the L1 parity profile differs from the report's")
    rows = _field(parity, "arms")
    return {arm: {"correct_norm_count": _count(_field(rows, arm), "correct_norm_count"),
                  "ppl": _ppl(_field(rows, arm), "ppl_new")} for arm in arms.ARMS}


def _class_on_ppl_and_arc(ratio: float, correct: int, original_correct: int) -> str:
    """The package limit is left out: encodes are compared by anchor, and bytes are not in the report."""
    within = limits.ppl_within(ratio) and limits.arc_within(correct, original_correct, ARC_ITEMS)
    return limits.WITHIN if within else limits.OUTSIDE


def _delta_rows(results: Mapping[str, Record], l1: Mapping[str, Record]) -> dict[str, Record]:
    """How each other arm's difference from Original moved across devices. Classes do not gate."""
    base = results["original"]
    rows: dict[str, Record] = {}
    for arm in OTHER_ARMS:
        row = results[arm]
        if row["ppl_l1"] != l1[arm]["ppl"] or base["ppl_l1"] != l1["original"]["ppl"]:
            raise CrossDeviceRefused("the report's L1 PPL differs from the L1 parity file")
        move = row["arc_count_diff"] - base["arc_count_diff"]
        ratio_l1, ratio_l2 = row["ppl_l1"] / base["ppl_l1"], row["ppl_l2"] / base["ppl_l2"]
        correct_l1, original_l1 = l1[arm]["correct_norm_count"], l1["original"]["correct_norm_count"]
        correct_l2 = correct_l1 + row["arc_count_diff"]
        original_l2 = original_l1 + base["arc_count_diff"]
        try:
            class_l1 = _class_on_ppl_and_arc(ratio_l1, correct_l1, original_l1)
            class_l2 = _class_on_ppl_and_arc(ratio_l2, correct_l2, original_l2)
        except limits.LimitInputError as error:
            raise CrossDeviceRefused(str(error)) from error
        rows[arm] = {
            "arc_delta_l1": correct_l1 - original_l1,
            "arc_delta_l2": correct_l2 - original_l2,
            "arc_delta_move": move,
            "arc_raw_delta_move": row["arc_raw_count_diff"] - base["arc_raw_count_diff"],
            "within_delta_limit": abs(move) <= ARC_DELTA_MOVE_MAX,
            "ppl_ratio_l1": ratio_l1,
            "ppl_ratio_l2": ratio_l2,
            "ppl_ratio_change": ratio_l2 - ratio_l1,
            "class_on_ppl_and_arc_l1": class_l1,
            "class_on_ppl_and_arc_l2": class_l2,
            "class_equal": class_l1 == class_l2,
        }
    return rows


def _environment_differences(report: Mapping[str, Any]) -> dict[str, list[str]]:
    """Fingerprint fields of each arm that differ between L1 and L2, beyond the allowed three."""
    prints = _field(report, "fingerprints")
    found: dict[str, list[str]] = {}
    for arm in arms.ARMS:
        old, new = _field(_field(prints, "l1"), arm), _field(_field(prints, "l2"), arm)
        if not isinstance(old, Mapping) or not isinstance(new, Mapping) or not old or not new:
            raise CrossDeviceRefused(f"{arm} has no fingerprint")
        extra = sorted(key for key in old.keys() | new.keys() if key not in ENVIRONMENT_MAY_DIFFER
                       and (key not in old or key not in new or old[key] != new[key]))
        if extra:
            found[arm] = extra
    return found


def evaluate(report: Mapping[str, Any], l1: Mapping[str, Record]) -> Record:
    """Every step 8 condition stands except the item limit, which the count and delta limits replace."""
    if _field(report, "format") != REPORT_FORMAT:
        raise CrossDeviceRefused("not a cross-device report")
    if _field(report, "profile") != PROFILE:
        raise CrossDeviceRefused("the limits are stated for the 2,376 items of the 0.6B profile")
    parity_receipt = _field(report, "l1_parity_sha256")
    if not isinstance(parity_receipt, str) or not parity_receipt:
        raise CrossDeviceRefused("l1_parity_sha256 is not a hash")
    rows = _field(report, "arms")
    if not isinstance(rows, Mapping) or set(rows) != set(arms.ARMS):
        raise CrossDeviceRefused("the report must hold exactly the four arms")
    results = {arm: _arm_row(rows[arm]) for arm in arms.ARMS}
    deltas = _delta_rows(results, l1)
    determinism = _field(report, "hqq_self_determinism")
    environment = _environment_differences(report)
    checks = {
        "hard_anchors": all(results[arm]["anchor_equal"] for arm in HARD_ANCHOR_ARMS),
        "hqq_self_determinism": all(_flag(_field(determinism, arm), "equal") for arm in HQQ_ARMS),
        "inputs_equal": all(row["inputs_equal"] for row in results.values()),
        "within_rule": all(row["within_rule"] for row in results.values()),
        "within_delta_limit": all(row["within_delta_limit"] for row in deltas.values()),
        "within_item_ceiling": all(row["within_item_ceiling"] for row in results.values()),
        "environment_equal": not environment,
        "hqq8_plausible": _flag(_field(report, "hqq8_plausibility"), "plausible"),
    }
    largest_ppl = max(row["ppl_rel_diff"] for row in results.values())
    largest_count = max(max(abs(row["arc_raw_count_diff"]), abs(row["arc_count_diff"]))
                        for row in results.values())
    largest_move = max(abs(row["arc_delta_move"]) for row in deltas.values())
    return {
        "format": RESULT_FORMAT,
        "profile": PROFILE,
        "l1_parity_sha256": parity_receipt,
        "rule": {"ppl_relative_tolerance": PPL_RELATIVE_TOLERANCE, "arc_count_max": ARC_COUNT_MAX,
                 "arc_delta_move_max": ARC_DELTA_MOVE_MAX,
                 "arc_items_changed_max": ARC_ITEMS_CHANGED_MAX,
                 "environment_may_differ": sorted(ENVIRONMENT_MAY_DIFFER)},
        "registered_rule": {"arc_disagreements_max": _count(report, "arc_disagreements_max"),
                            "stop": _flag(report, "stop")},
        "arms": results,
        "deltas": deltas,
        "environment_differences": environment,
        "checks": checks,
        "later_tolerances": {"ppl_relative": max(2 * largest_ppl, LATER_PPL_FLOOR),
                             "arc_count": max(2 * largest_count, ARC_COUNT_MAX),
                             "arc_delta_move": max(2 * largest_move, ARC_DELTA_MOVE_MAX),
                             "arc_items_changed_max": ARC_ITEMS_CHANGED_MAX,
                             "environment_may_differ": sorted(ENVIRONMENT_MAY_DIFFER)},
        "stop": not all(checks.values()),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m scripts.check_cross_device", description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--l1-parity", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="new file; never overwritten")
    args = parser.parse_args(argv)
    try:
        raw = args.report.read_bytes()
        report = json.loads(raw)
        result = evaluate(report, read_l1_parity(args.l1_parity.read_bytes(), report))
        result["report_sha256"] = hashlib.sha256(raw).hexdigest()
        result["rule_source_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        payload = C.canonical_json(result)
        with args.out.open("xb") as handle:
            handle.write(payload)
    except (CrossDeviceRefused, OSError, ValueError) as error:
        print(json.dumps({"refused": str(error)}, sort_keys=True))
        return 2
    print(json.dumps({"stop": result["stop"], "checks": result["checks"]}, sort_keys=True))
    return int(result["stop"])


if __name__ == "__main__":
    raise SystemExit(main())
