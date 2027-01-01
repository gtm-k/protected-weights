"""Owner decisions D10 and D11 for P8b step 8. Plain report fixtures; no file outside tmp_path is read."""

from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import pytest

from cloudrun import arms, limits, parity
from quantlab import hf32_contract as C
from scripts import check_cross_device as rule

FINGERPRINT = {
    "attention_implementation": "eager", "cuda": "12.8", "cuda_matmul_allow_tf32": False,
    "cudnn": 91002, "cudnn_allow_tf32": True, "deterministic_flags": {"a": True},
    "device": "laptop gpu", "driver": "1", "flavor": None, "model_dtype": "bfloat16",
    "placement": "cuda:0", "reference_hashes": {"a": "b"}, "torch": "2.8.0",
}
ALLOWED = {"device", "driver", "flavor"}
# Shaped on the real L1: deltas of +64, -198 and +11, with PPL ratios near 1.058, 1.33 and 0.9998.
L1 = {"original": {"correct_norm_count": 1323, "ppl": 18.1766},
      "magnitude": {"correct_norm_count": 1387, "ppl": 19.228288743536336},
      "hqq4": {"correct_norm_count": 1125, "ppl": 24.17},
      "hqq8": {"correct_norm_count": 1334, "ppl": 18.1724}}
L1_PARITY = {"format": "cloudrun-parity-v3", "profile": "qwen3-0.6b",
             "arms": {arm: {"correct_norm_count": row["correct_norm_count"], "ppl_new": row["ppl"]}
                      for arm, row in L1.items()}}
L1_PARITY_RAW = json.dumps(L1_PARITY).encode("utf-8")


def arm_row(arm: str, **changes: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "ppl_l1": L1[arm]["ppl"], "ppl_l2": L1[arm]["ppl"] * 1.0001, "ppl_rel_diff": 0.0001, "arc_raw_count_diff": -4, "arc_count_diff": 2,
        "arc_disagreements": ["item"] * 105, "anchor_equal": True,
        "protocol": {"equal": True}, "l2_original_protocol": {"equal": True},
    }
    return {**row, **changes}


@pytest.fixture
def report() -> dict[str, Any]:
    """Shaped as the real comparer writes it: the registered limit fails, so its ``stop`` is true."""
    cloud = {**FINGERPRINT, "device": "cloud gpu", "driver": "2", "flavor": "rtx-pro-6000"}
    return {
        "format": "cloudrun-cross-device-v1",
        "profile": "qwen3-0.6b",
        "l1_parity_sha256": hashlib.sha256(L1_PARITY_RAW).hexdigest(),
        "arms": {arm: arm_row(arm) for arm in arms.ARMS},
        "hqq_self_determinism": {"hqq4": {"equal": True}, "hqq8": {"equal": True}},
        "hqq8_plausibility": {"plausible": True},
        "fingerprints": {"l1": {arm: dict(FINGERPRINT) for arm in arms.ARMS},
                         "l2": {arm: dict(cloud) for arm in arms.ARMS}},
        "arc_disagreements_max": 4,
        "stop": True,
    }


def test_the_rule_is_pinned_to_literals() -> None:
    assert rule.ARC_COUNT_MAX == 24
    assert rule.ARC_DELTA_MOVE_MAX == 24
    assert rule.ARC_ITEMS_CHANGED_MAX == 237
    assert rule.ARC_ITEMS == 2376
    assert rule.PROFILE == C.QWEN3_06B.name
    assert (rule.DESIGN_TEXT_COUNT_MAX, rule.REGISTERED_ITEMS_CHANGED_MAX, rule.D10_COUNT_MAX) == (4, 4, 12)
    assert rule.OTHER_ARMS == tuple(arm for arm in arms.ARMS if arm != "original")
    assert rule.ENVIRONMENT_MAY_DIFFER == ALLOWED
    assert parity.PPL_RELATIVE_TOLERANCE == 0.001
    assert rule.HARD_ANCHOR_ARMS == ("original", "magnitude")
    assert set(rule.HARD_ANCHOR_ARMS) | set(rule.HQQ_ARMS) == set(arms.ARMS)


def test_the_measured_hqq4_result_passes_the_new_rule_and_keeps_the_registered_failure(
    report: dict[str, Any],
) -> None:
    result = rule.evaluate(report, L1)
    assert result["stop"] is False
    assert result["registered_rule"] == {"arc_disagreements_max": 4, "stop": True}
    assert result["arms"]["hqq4"]["arc_items_changed"] == 105
    assert not parity.within_tolerance(0.0001, 105, parity.PPL_RELATIVE_TOLERANCE,
                                       parity.ARC_DISAGREEMENTS_MAX)


@pytest.mark.parametrize("field", ["arc_raw_count_diff", "arc_count_diff"])
@pytest.mark.parametrize(("value", "stop"), [(24, False), (-24, False), (25, True), (-25, True)])
def test_the_count_limit_holds_at_its_boundary_for_raw_and_normalized(
    report: dict[str, Any], field: str, value: int, stop: bool,
) -> None:
    """All arms move together, so the delta limit stays out of this and only the per-arm limit can stop."""
    for row in report["arms"].values():
        row[field] = value
    assert rule.evaluate(report, L1)["stop"] is stop


@pytest.mark.parametrize("arm", arms.ARMS)
def test_the_count_limit_applies_to_every_arm(report: dict[str, Any], arm: str) -> None:
    report["arms"][arm]["arc_count_diff"] = 25
    result = rule.evaluate(report, L1)
    assert result["stop"] is True
    assert result["checks"]["within_rule"] is False
    assert result["arms"][arm]["within_rule"] is False


@pytest.mark.parametrize(("value", "stop"), [(0.001, False), (math.nextafter(0.001, 1.0), True), (0.0011, True)])
def test_the_ppl_limit_is_unchanged_and_holds_at_its_boundary(
    report: dict[str, Any], value: float, stop: bool,
) -> None:
    report["arms"]["original"]["ppl_rel_diff"] = value
    assert rule.evaluate(report, L1)["stop"] is stop


@pytest.mark.parametrize("arm", arms.ARMS)
def test_flips_that_cancel_are_bounded_by_the_item_ceiling(report: dict[str, Any], arm: str) -> None:
    """Net counts of zero: only the ceiling can see these."""
    report["arms"][arm].update(arc_raw_count_diff=0, arc_count_diff=0, arc_disagreements=["item"] * 237)
    assert rule.evaluate(report, L1)["stop"] is False
    report["arms"][arm]["arc_disagreements"] = ["item"] * 238
    result = rule.evaluate(report, L1)
    assert result["stop"] is True
    assert result["checks"]["within_item_ceiling"] is False
    assert result["checks"]["within_rule"] is True
    assert result["arms"][arm]["arc_items_changed"] == 238


@pytest.mark.parametrize("arm", ["original", "magnitude"])
def test_a_hard_anchor_difference_stops(report: dict[str, Any], arm: str) -> None:
    report["arms"][arm]["anchor_equal"] = False
    result = rule.evaluate(report, L1)
    assert result["stop"] is True
    assert result["checks"]["hard_anchors"] is False


@pytest.mark.parametrize("arm", ["hqq4", "hqq8"])
def test_an_hqq_anchor_difference_is_reported_not_gated(report: dict[str, Any], arm: str) -> None:
    report["arms"][arm]["anchor_equal"] = False
    result = rule.evaluate(report, L1)
    assert result["stop"] is False
    assert result["arms"][arm]["anchor_equal"] is False


@pytest.mark.parametrize("arm", ["hqq4", "hqq8"])
def test_hqq_self_determinism_still_stops(report: dict[str, Any], arm: str) -> None:
    report["hqq_self_determinism"][arm]["equal"] = False
    result = rule.evaluate(report, L1)
    assert result["stop"] is True
    assert result["checks"]["hqq_self_determinism"] is False


@pytest.mark.parametrize("arm", arms.ARMS)
@pytest.mark.parametrize("protocol", ["protocol", "l2_original_protocol"])
def test_unequal_inputs_still_stop(report: dict[str, Any], arm: str, protocol: str) -> None:
    report["arms"][arm][protocol]["equal"] = False
    result = rule.evaluate(report, L1)
    assert result["stop"] is True
    assert result["checks"]["inputs_equal"] is False


def test_hqq8_plausibility_still_stops(report: dict[str, Any]) -> None:
    report["hqq8_plausibility"]["plausible"] = False
    result = rule.evaluate(report, L1)
    assert result["stop"] is True
    assert result["checks"]["hqq8_plausible"] is False


@pytest.mark.parametrize("field", sorted(set(FINGERPRINT) - ALLOWED))
def test_any_environment_difference_but_the_device_stops(report: dict[str, Any], field: str) -> None:
    report["fingerprints"]["l2"]["magnitude"][field] = "something else"
    result = rule.evaluate(report, L1)
    assert result["stop"] is True
    assert result["checks"]["environment_equal"] is False
    assert result["environment_differences"] == {"magnitude": [field]}


@pytest.mark.parametrize("field", sorted(ALLOWED))
def test_the_device_driver_and_flavor_may_differ(report: dict[str, Any], field: str) -> None:
    assert report["fingerprints"]["l1"]["hqq8"][field] != report["fingerprints"]["l2"]["hqq8"][field]
    assert rule.evaluate(report, L1)["environment_differences"] == {}


@pytest.mark.parametrize("side", ["l1", "l2"])
def test_an_environment_field_on_one_side_only_stops(report: dict[str, Any], side: str) -> None:
    del report["fingerprints"][side]["hqq4"]["torch"]
    result = rule.evaluate(report, L1)
    assert result["stop"] is True
    assert result["environment_differences"] == {"hqq4": ["torch"]}


def later(ppl: float, count: int, move: int) -> dict[str, Any]:
    return {"ppl_relative": ppl, "arc_count": count, "arc_delta_move": move, "arc_items_changed_max": 237,
            "environment_may_differ": sorted(ALLOWED)}


def test_later_tolerances_never_fall_below_step_8s_limits(report: dict[str, Any]) -> None:
    """Twice the measured 4 items would be 8, tighter than the limit this rule just had to widen."""
    assert rule.evaluate(report, L1)["later_tolerances"] == later(0.0002, 24, 24)
    for row in report["arms"].values():
        row.update(ppl_rel_diff=0.0, arc_raw_count_diff=0, arc_count_diff=0)
    assert rule.evaluate(report, L1)["later_tolerances"] == later(0.0001, 24, 24)


def test_later_tolerances_are_twice_the_largest_measured_above_the_floors(report: dict[str, Any]) -> None:
    for row in report["arms"].values():
        row.update(arc_raw_count_diff=0, arc_count_diff=0)
    report["arms"]["magnitude"]["arc_count_diff"] = 20
    report["arms"]["hqq8"]["arc_raw_count_diff"] = -15
    report["arms"]["hqq4"]["ppl_rel_diff"] = 0.0005
    assert rule.evaluate(report, L1)["later_tolerances"] == later(0.001, 40, 40)


def test_the_later_delta_tolerance_reads_the_measured_move_not_the_count(report: dict[str, Any]) -> None:
    for row in report["arms"].values():
        row.update(arc_raw_count_diff=0, arc_count_diff=0)
    report["arms"]["hqq8"]["arc_count_diff"] = 15
    report["arms"]["original"]["arc_count_diff"] = -15
    tolerances = rule.evaluate(report, L1)["later_tolerances"]
    assert (tolerances["arc_count"], tolerances["arc_delta_move"]) == (30, 60)


@pytest.mark.parametrize("arm", rule.OTHER_ARMS)
@pytest.mark.parametrize(("own", "original", "stop"), [
    (12, -12, False), (-12, 12, False), (13, -12, True), (-13, 12, True), (24, 0, False), (0, 24, False),
])
def test_the_delta_limit_holds_at_its_boundary_in_both_directions(
    report: dict[str, Any], arm: str, own: int, original: int, stop: bool,
) -> None:
    for name, row in report["arms"].items():
        row["arc_count_diff"] = 0 if name != "original" else original
    report["arms"][arm]["arc_count_diff"] = own
    result = rule.evaluate(report, L1)
    assert result["checks"]["within_rule"] is True
    assert result["deltas"][arm]["arc_delta_move"] == own - original
    assert result["deltas"][arm]["within_delta_limit"] is (not stop)
    assert result["checks"]["within_delta_limit"] is (not stop)
    assert result["stop"] is stop


def test_the_delta_limit_reads_normalized_counts_and_only_reports_raw(report: dict[str, Any]) -> None:
    for row in report["arms"].values():
        row["arc_count_diff"] = 0
    report["arms"]["hqq4"]["arc_raw_count_diff"] = 20
    report["arms"]["original"]["arc_raw_count_diff"] = -20
    result = rule.evaluate(report, L1)
    assert result["deltas"]["hqq4"]["arc_raw_delta_move"] == 40
    assert result["deltas"]["hqq4"]["arc_delta_move"] == 0
    assert result["stop"] is False


def test_a_shift_common_to_all_arms_passes_the_delta_limit_and_stops_on_the_per_arm_limit(
    report: dict[str, Any],
) -> None:
    for row in report["arms"].values():
        row["arc_count_diff"] = 25
    result = rule.evaluate(report, L1)
    assert result["checks"]["within_delta_limit"] is True
    assert result["checks"]["within_rule"] is False
    assert result["stop"] is True


@pytest.mark.parametrize(("raw", "norm", "items", "design", "registered", "d10"), [
    (-4, 2, 105, True, False, True),
    (4, 0, 4, True, True, True),
    (0, 5, 4, False, True, True),
    (0, 0, 5, True, False, True),
    (12, -12, 0, False, True, True),
    (13, 0, 0, False, True, False),
    (0, -13, 0, False, True, False),
])
def test_each_arm_records_its_result_at_each_earlier_limit_without_gating_on_them(
    report: dict[str, Any], raw: int, norm: int, items: int, design: bool, registered: bool, d10: bool,
) -> None:
    for row in report["arms"].values():
        row.update(arc_raw_count_diff=raw, arc_count_diff=norm, arc_disagreements=["item"] * items)
    result = rule.evaluate(report, L1)
    assert result["arms"]["hqq8"]["earlier_limits"] == {
        "design_text_count_4": design, "registered_items_changed_4": registered, "d10_count_12": d10}
    assert result["stop"] is False


def test_classes_and_deltas_are_recorded_for_both_devices(report: dict[str, Any]) -> None:
    report["arms"]["hqq8"]["arc_count_diff"] = 3
    report["arms"]["original"]["arc_count_diff"] = -1
    deltas = rule.evaluate(report, L1)["deltas"]
    assert set(deltas) == {"magnitude", "hqq4", "hqq8"}
    assert (deltas["hqq8"]["arc_delta_l1"], deltas["hqq8"]["arc_delta_l2"]) == (11, 15)
    assert (deltas["magnitude"]["arc_delta_l1"], deltas["hqq4"]["arc_delta_l1"]) == (64, -198)
    assert deltas["magnitude"]["class_on_ppl_and_arc_l1"] == limits.OUTSIDE
    assert deltas["hqq4"]["class_on_ppl_and_arc_l2"] == limits.OUTSIDE
    assert deltas["hqq8"]["class_on_ppl_and_arc_l1"] == limits.WITHIN
    assert deltas["hqq8"]["ppl_ratio_l1"] == 18.1724 / 18.1766


def test_the_ppl_ratio_change_is_l2_minus_l1(report: dict[str, Any]) -> None:
    report["arms"]["hqq8"]["ppl_l2"] = 18.5
    report["arms"]["original"]["ppl_l2"] = 18.2
    row = rule.evaluate(report, L1)["deltas"]["hqq8"]
    assert row["ppl_ratio_l2"] == 18.5 / 18.2
    assert row["ppl_ratio_change"] == 18.5 / 18.2 - 18.1724 / 18.1766


def test_an_arc_class_flip_is_recorded_and_does_not_stop(report: dict[str, Any]) -> None:
    """-47 is WITHIN and -48 is OUTSIDE at 2,376 items. The class is a reported fact, not this gate."""
    near = {**L1, "hqq8": {**L1["hqq8"], "correct_norm_count": 1323 - 47}}
    report["arms"]["hqq8"]["arc_count_diff"] = -1
    report["arms"]["original"]["arc_count_diff"] = 0
    result = rule.evaluate(report, near)
    row = result["deltas"]["hqq8"]
    assert (row["arc_delta_l1"], row["arc_delta_l2"]) == (-47, -48)
    assert row["class_on_ppl_and_arc_l1"] == limits.WITHIN
    assert row["class_on_ppl_and_arc_l2"] == limits.OUTSIDE
    assert row["class_equal"] is False
    assert result["stop"] is False


def test_a_ppl_class_flip_is_recorded_and_does_not_stop(report: dict[str, Any]) -> None:
    report["arms"]["original"]["ppl_l2"] = 18.1766
    report["arms"]["hqq8"]["ppl_l2"] = 18.1766 * 1.06
    result = rule.evaluate(report, L1)
    assert result["deltas"]["hqq8"]["class_on_ppl_and_arc_l1"] == limits.WITHIN
    assert result["deltas"]["hqq8"]["class_on_ppl_and_arc_l2"] == limits.OUTSIDE
    assert result["stop"] is False


@pytest.mark.parametrize("arm", arms.ARMS)
def test_a_report_whose_l1_ppl_differs_from_the_receipt_is_refused(report: dict[str, Any], arm: str) -> None:
    report["arms"][arm]["ppl_l1"] = L1[arm]["ppl"] + 0.5
    with pytest.raises(rule.CrossDeviceRefused):
        rule.evaluate(report, L1)


@pytest.mark.parametrize("difference", [2000, -2000])
def test_a_count_outside_the_items_is_refused(report: dict[str, Any], difference: int) -> None:
    report["arms"]["hqq8"]["arc_count_diff"] = difference
    with pytest.raises(rule.CrossDeviceRefused):
        rule.evaluate(report, L1)


def test_the_l1_receipt_is_read_by_the_hash_the_report_names(report: dict[str, Any]) -> None:
    assert rule.read_l1_parity(L1_PARITY_RAW, report) == L1
    with pytest.raises(rule.CrossDeviceRefused, match="not the one the report names"):
        rule.read_l1_parity(L1_PARITY_RAW + b" ", report)


@pytest.mark.parametrize(("path", "value"), [
    (("format",), "cloudrun-parity-v2"),
    (("profile",), "qwen3-32b"),
    (("arms", "hqq4", "correct_norm_count"), 1125.0),
    (("arms", "hqq4", "correct_norm_count"), True),
    (("arms", "hqq4", "ppl_new"), "24.17"),
    (("arms", "hqq4", "ppl_new"), 24),
    (("arms", "hqq4", "ppl_new"), 0.0),
    (("arms", "hqq4", "ppl_new"), math.nan),
])
def test_an_l1_receipt_it_cannot_trust_is_refused(
    report: dict[str, Any], path: tuple[str, ...], value: object,
) -> None:
    parity_file = copy.deepcopy(L1_PARITY)
    target: Any = parity_file
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    raw = json.dumps(parity_file).encode("utf-8")
    report["l1_parity_sha256"] = hashlib.sha256(raw).hexdigest()
    with pytest.raises(rule.CrossDeviceRefused):
        rule.read_l1_parity(raw, report)


@pytest.mark.parametrize("path", [("format",), ("profile",), ("arms",), ("arms", "hqq8"),
                                  ("arms", "hqq8", "ppl_new"), ("arms", "original", "correct_norm_count")])
def test_an_l1_receipt_missing_a_field_is_refused(report: dict[str, Any], path: tuple[str, ...]) -> None:
    parity_file = copy.deepcopy(L1_PARITY)
    target: Any = parity_file
    for key in path[:-1]:
        target = target[key]
    del target[path[-1]]
    raw = json.dumps(parity_file).encode("utf-8")
    report["l1_parity_sha256"] = hashlib.sha256(raw).hexdigest()
    with pytest.raises(rule.CrossDeviceRefused):
        rule.read_l1_parity(raw, report)


@pytest.mark.parametrize(("path", "value"), [
    (("format",), "cloudrun-parity-v3"),
    (("profile",), "qwen3-32b"),
    (("l1_parity_sha256",), ""),
    (("l1_parity_sha256",), None),
    (("arms", "hqq4", "arc_count_diff"), True),
    (("arms", "hqq4", "arc_count_diff"), 2.0),
    (("arms", "hqq4", "arc_raw_count_diff"), None),
    (("arms", "hqq4", "ppl_rel_diff"), math.nan),
    (("arms", "hqq4", "ppl_rel_diff"), math.inf),
    (("arms", "hqq4", "ppl_rel_diff"), -0.0001),
    (("arms", "hqq4", "ppl_rel_diff"), "0.0001"),
    (("arms", "hqq4", "arc_disagreements"), 105),
    (("arms", "hqq4", "ppl_l1"), "24.17"),
    (("arms", "hqq4", "ppl_l2"), 0.0),
    (("arms", "hqq4", "ppl_l2"), math.nan),
    (("arms", "original", "ppl_l2"), 18),
    (("arms", "original", "anchor_equal"), 1),
    (("arms", "original", "protocol", "equal"), "true"),
    (("hqq_self_determinism", "hqq8", "equal"), None),
    (("hqq8_plausibility", "plausible"), 1),
    (("fingerprints", "l1", "hqq4"), {}),
    (("fingerprints", "l2", "hqq4"), "cloud gpu"),
    (("stop",), 1),
    (("arc_disagreements_max",), "4"),
])
def test_input_it_cannot_trust_is_refused(
    report: dict[str, Any], path: tuple[str, ...], value: object,
) -> None:
    target: Any = report
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(rule.CrossDeviceRefused):
        rule.evaluate(report, L1)


@pytest.mark.parametrize("path", [
    ("arms",), ("arms", "hqq8"), ("arms", "hqq8", "ppl_rel_diff"), ("arms", "hqq8", "protocol"),
    ("arms", "hqq8", "ppl_l1"), ("arms", "original", "ppl_l2"),
    ("hqq_self_determinism",), ("hqq_self_determinism", "hqq4"), ("hqq8_plausibility",),
    ("fingerprints",), ("fingerprints", "l1"), ("fingerprints", "l2", "magnitude"),
    ("profile",), ("l1_parity_sha256",),
])
def test_a_missing_field_is_refused_not_passed(report: dict[str, Any], path: tuple[str, ...]) -> None:
    target: Any = report
    for key in path[:-1]:
        target = target[key]
    del target[path[-1]]
    with pytest.raises(rule.CrossDeviceRefused):
        rule.evaluate(report, L1)


def test_an_extra_arm_is_refused(report: dict[str, Any]) -> None:
    report["arms"]["other"] = copy.deepcopy(report["arms"]["hqq4"])
    with pytest.raises(rule.CrossDeviceRefused):
        rule.evaluate(report, L1)


def write_report(path: Path, report: dict[str, Any]) -> bytes:
    raw = json.dumps(report).encode("utf-8")
    path.write_bytes(raw)
    (path.parent / "parity.json").write_bytes(L1_PARITY_RAW)
    return raw


def cli(source: Path, out: Path) -> int:
    return rule.main(["--report", str(source), "--l1-parity", str(source.parent / "parity.json"), "--out", str(out)])


def test_the_result_file_binds_the_exact_report_and_the_rule_that_judged_it(
    report: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    source, out = tmp_path / "report.json", tmp_path / "rule.json"
    raw = write_report(source, report)
    assert cli(source, out) == 0
    written = json.loads(out.read_bytes())
    assert written["stop"] is False
    assert written["format"] == "cloudrun-cross-device-d11-v1"
    assert written["deltas"]["hqq4"]["arc_delta_move"] == 0
    assert written["report_sha256"] == hashlib.sha256(raw).hexdigest()
    assert written["rule_source_sha256"] == hashlib.sha256(Path(rule.__file__).read_bytes()).hexdigest()
    assert written["l1_parity_sha256"] == hashlib.sha256(L1_PARITY_RAW).hexdigest()
    assert written["profile"] == "qwen3-0.6b"
    assert written["rule"] == {"ppl_relative_tolerance": 0.001, "arc_count_max": 24,
                               "arc_delta_move_max": 24, "arc_items_changed_max": 237,
                               "environment_may_differ": ["device", "driver", "flavor"]}
    assert json.loads(capsys.readouterr().out)["stop"] is False


def test_a_rule_stop_exits_1_and_still_writes_its_record(report: dict[str, Any], tmp_path: Path) -> None:
    source, out = tmp_path / "report.json", tmp_path / "stop.json"
    report["arms"]["hqq4"]["arc_count_diff"] = 25
    write_report(source, report)
    assert cli(source, out) == 1
    assert json.loads(out.read_bytes())["stop"] is True


def test_a_refusal_exits_2_and_writes_nothing(
    report: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    source, out = tmp_path / "report.json", tmp_path / "rule.json"
    report["format"] = "something else"
    write_report(source, report)
    assert cli(source, out) == 2
    assert not out.exists()
    assert json.loads(capsys.readouterr().out) == {"refused": "not a cross-device report"}
    source.write_bytes(b"not json")
    assert cli(source, out) == 2
    assert not out.exists()
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "parity.json").write_bytes(L1_PARITY_RAW)
    assert cli(tmp_path / "other" / "absent.json", out) == 2
    assert not out.exists()


def test_a_wrong_or_absent_l1_receipt_exits_2_and_writes_nothing(report: dict[str, Any], tmp_path: Path) -> None:
    source, out = tmp_path / "report.json", tmp_path / "rule.json"
    write_report(source, report)
    (tmp_path / "parity.json").write_bytes(L1_PARITY_RAW + b" ")
    assert cli(source, out) == 2
    assert not out.exists()
    (tmp_path / "parity.json").unlink()
    assert cli(source, out) == 2
    assert not out.exists()


def test_a_result_that_cannot_be_serialized_leaves_no_file(
    report: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refuse(_: object) -> bytes:
        raise ValueError("not canonical")

    monkeypatch.setattr(C, "canonical_json", refuse)
    source, out = tmp_path / "report.json", tmp_path / "rule.json"
    write_report(source, report)
    assert cli(source, out) == 2
    assert not out.exists()


def test_an_existing_result_file_is_never_overwritten(report: dict[str, Any], tmp_path: Path) -> None:
    source, out = tmp_path / "report.json", tmp_path / "rule.json"
    write_report(source, report)
    out.write_bytes(b"earlier record")
    assert cli(source, out) == 2
    assert out.read_bytes() == b"earlier record"
