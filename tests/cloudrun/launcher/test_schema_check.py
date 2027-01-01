"""Schema fixtures from the base writers on a synthetic tiny Qwen3 model, not study evidence."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, cast

import pytest

from cloudrun import arms
from cloudrun.launcher import pull
from cloudrun.launcher import schema_check as S

FIXTURES = Path(__file__).with_name("fixtures")


def score_fixture() -> dict[str, Any]:
    return cast(dict[str, Any], json.loads((FIXTURES / "score-summary.json").read_bytes()))


def test_current_score_writer_shape_is_accepted() -> None:
    row = score_fixture()
    S.check_score(row)
    assert set(row) == set(S.SCORE)
    pull.validate_bytes("score/score-summary.json", json.dumps(row).encode())


def test_exactly_one_missing_join_field_is_refused() -> None:
    row = score_fixture()
    S.check_score(row)
    del row["loaded_state_anchor"]
    with pytest.raises(S.SchemaRefused, match="missing fields: loaded_state_anchor$"):
        S.check_score(row)


@pytest.mark.parametrize("arm", ["original", "magnitude"])
def test_current_validation_writer_shapes_are_accepted(arm: str) -> None:
    raw = (FIXTURES / f"{arm}-validation.json").read_bytes()
    pull.validate_bytes("validation-summary.json", raw)


@pytest.mark.parametrize("key,value", [("n_items", True), ("loaded_state_anchor", "short"),
    ("model_revision", "main"), ("ppl", float("nan")), ("mode", "x" * 513)])
def test_scalar_hash_and_string_caps(key: str, value: object) -> None:
    row = score_fixture()
    row[key] = value
    with pytest.raises(S.SchemaRefused, match="invalid"):
        S.check_score(row)


def test_unknown_nested_key_is_refused() -> None:
    row = score_fixture()
    row["fingerprint"]["dataset_rows"] = []
    with pytest.raises(S.SchemaRefused, match="unknown keys"):
        S.check_score(row)


@pytest.mark.parametrize("name", ["encode-progress.jsonl", "failed-encode-progress.jsonl"])
@pytest.mark.parametrize("reason", [
    "/home/user/weights", "100% of x", "arbitrary safe words",
    "rss 900 bytes passed 85% of RAM (1000 bytes) extra",
    "prefix elapsed 101.0 s passed abort_after_projected_seconds 100",
    "projected finish 200.0 s passed abort_after_projected_seconds 100 after 10 of 100 units\n",
    "rss 900 bytes passed 86% of RAM (1000 bytes)",
    "elapsed 101 s passed abort_after_projected_seconds 100",
    "sampler two words", "sampler Bad.Class", "sampler ", "sampler 9Digit",
])
def test_watchdog_reason_refuses_free_text(name: str, reason: str) -> None:
    with pytest.raises(S.SchemaRefused, match="reason.*invalid"):
        pull.validate_bytes(name, json.dumps({"kind": "abort", "reason": reason}).encode() + b"\n")


@pytest.mark.parametrize("item_id", ["AKDE&ED_2008_4_3", "Mercury_417466", "NYSEDREGENTS_2015_4_28", "ACTAAP_2010_7_4"])
def test_real_arc_item_ids_pass(item_id: str) -> None:
    S.validate(item_id, "item-id", "item_id")


@pytest.mark.parametrize("item_id", ["<script>", "a/b", "a\\b", "x y", "", "a" * 129, "100%"])
def test_other_item_ids_are_refused(item_id: str) -> None:
    with pytest.raises(S.SchemaRefused, match="item_id.*invalid"):
        S.validate(item_id, "item-id", "item_id")


def test_an_ampersand_stays_refused_in_safe_fields() -> None:
    with pytest.raises(S.SchemaRefused, match="invalid safe"):
        S.validate("AKDE&ED", "safe", "tensor")


@pytest.mark.parametrize("name", ["encode-progress.jsonl", "failed-encode-progress.jsonl"])
def test_negative_progress_scratch_passes(name: str) -> None:
    # Real L1 Magnitude progress held -3076096: scratch is a change from the start level.
    row = {"scratch_bytes": -3076096}
    assert pull.validate_bytes(name, json.dumps(row).encode() + b"\n") == [row]


def test_negative_status_and_probe_scratch_pass() -> None:
    S.validate({"scratch_disk_bytes": -3076096}, S.STATUS, "status.jsonl")
    S.validate({"scratch_bytes": -3076096}, S.CONFIGURATION, "probe.json")


@pytest.mark.parametrize("name, field", [
    ("encode-progress.jsonl", "peak_rss_bytes"), ("encode-progress.jsonl", "done"),
    ("status.jsonl", "bytes_written"), ("status.jsonl", "process_peak_rss_bytes"),
])
def test_other_resource_counts_stay_non_negative(name: str, field: str) -> None:
    with pytest.raises(S.SchemaRefused, match=f"{field}.*invalid"):
        pull.validate_bytes(name, json.dumps({field: -1}).encode() + b"\n")


def test_real_plumbing_record_passes() -> None:
    # The record of the real rtx-pro-6000 plumbing job of 2026-11-01, from the bucket, unchanged.
    raw = (Path(__file__).parent / "fixtures" / "plumbing-gpu-real.json").read_bytes()
    pull.validate_bytes("plumbing/plumbing.json", raw)
    report = json.loads(raw)["checks"]["negative_writes"]["attempts"]["arc"]["report"]
    assert report["type"] == "OSError" and report["errno"] == 30


def test_write_probe_report_keys_are_the_writers() -> None:
    report = {"outcome": "error", "type": "OSError", "oserror": True, "errno": 30}
    S.validate(report, S.WRITE_REPORT, "report")
    with pytest.raises(S.SchemaRefused, match="unknown keys"):
        S.validate({**report, "error_type": "OSError"}, S.WRITE_REPORT, "report")


def test_watchdog_reason_is_nullable_and_other_safe_fields_stay_narrow() -> None:
    try:
        checked = pull.validate_bytes("encode-progress.jsonl", b'{"reason":null}\n')
    except S.SchemaRefused as error:
        pytest.fail(f"a null watchdog reason must pass: {error}")
    assert checked == [{"reason": None}]
    with pytest.raises(S.SchemaRefused, match="phase.*invalid"):
        pull.validate_bytes("encode-progress.jsonl", b'{"phase":"85%"}\n')


def l2_fixture(root: Path) -> list[Path]:
    for arm in arms.ARMS:
        validation = json.loads((FIXTURES / "original-validation.json").read_bytes())
        validation.update(profile="qwen3-0.6b", arm=arm, mode="final", run_id=f"encode-{arm}")
        row = score_fixture()
        row.update(arm=arm, mode="final", split="test", n_targets=299_077, n_items=2_376,
            max_targets=None, input_run_id=validation["run_id"],
            input_manifest_sha256=validation["manifest_sha256"],
            loaded_state_anchor=validation["validated_anchor"])
        row["nll"]["count"], row["items"]["count"] = 299_077, 2_376
        row["provenance"].update(source_sha="1" * 40, hub_commit_sha="2" * 40,
            archive_sha256="3" * 64, lock_sha256="4" * 64, image_digest="sha256:" + "5" * 64)
        folder = root / arm
        folder.mkdir(parents=True)
        (folder / "score-summary.json").write_text(json.dumps(row), encoding="utf-8")
        (folder / "validation-summary.json").write_text(json.dumps(validation), encoding="utf-8")
    return [root]


def test_l2_dry_run_checks_all_four_joins(tmp_path: Path) -> None:
    roots = l2_fixture(tmp_path)
    assert S.check_l2(roots) == 4
    path = tmp_path / "hqq4" / "validation-summary.json"
    row = json.loads(path.read_bytes())
    del row["manifest_sha256"]
    path.write_text(json.dumps(row), encoding="utf-8")
    with pytest.raises(S.SchemaRefused, match="missing fields: manifest_sha256$"):
        S.check_l2(roots)


def test_o11_names_are_explicit() -> None:
    assert {"publish-end.json", "failed-status.jsonl", "failed-encode-progress.jsonl",
            "failed-publish.json", "failed-probe.json", "probe.json", "publish.json",
            "plumbing/plumbing.json"} <= set(pull.PATHS)
    assert {"error_type", "error_code", "error_check", "error_tensor", "refusal_id"} <= set(S.STATUS)
    assert {"input_run_id", "input_manifest_sha256"} <= set(S.SCORE)
    assert "coefficients_bytes" in S.VALIDATION["stream_bytes"]  # type: ignore[operator]
    assert {"error_fields", "exit_code", "elapsed_seconds", "peak_rss_bytes",
            "peak_compared_memory_bytes", "scratch_bytes", "effective_ram_bytes", "memory_source"} <= set(S.CONFIGURATION)
    assert {"host_ram_bytes", "effective_ram_bytes", "source", "refusal_id", "killed_children",
            "raw_usage_bytes", "compared_memory_bytes", "dirty_writeback_bytes", "memory_stat"} <= set(S.PROGRESS)


def test_hqq8_reference_cannot_carry_32b_predictions() -> None:
    row = {"format": "cloudrun-hqq8-reference-v1", "profile": "qwen3-32b", "n_items": 0,
           "per_item_predictions": []}
    with pytest.raises(pull.PullRefused, match="0.6B"):
        pull.validate_bytes("hqq8-reference.json", json.dumps(row).encode())


def test_failure_receipt_schema_has_no_free_text_message() -> None:
    row = {"format": "cloudrun-publish-v1", "run_id": "failed", "files": [],
           "rehashed_from_mount": True}
    pull.validate_bytes("failed-publish.json", json.dumps(row).encode())
    bad = copy.deepcopy(row)
    bad["message"] = "raw error"
    with pytest.raises(S.SchemaRefused, match="unknown keys"):
        pull.validate_bytes("failed-publish.json", json.dumps(bad).encode())


def test_p10a_writer_output_passes_the_real_pull_validator(tmp_path: Path) -> None:
    from cloudrun.aggregate import canonical_json, sha256, write_aggregate

    body = {"source_sha": "1" * 40, "aggregate_revision": "2" * 64,
            "score_revision": "3" * 64, "scales": {"qwen3-32b": {
                "driver_drift": True, "drivers": [{"driver": "1.0"}, {"driver": "2.0"}],
                "arms": {"magnitude": {"classification": "OUTSIDE", "binding_state": "bound",
                    "target_elements": 100, "unique_parameters": 200,
                    "ppl_margin": -0.01, "arc_margin_numerator": -48, "arc_margin_pp": -0.02,
                    "arc_delta_count": -48, "reduction_percent": 28.7,
                    "fingerprint_sha256": "1" * 64,
                    "comparisons": {"g": 3, "l": 51, "n_items": 2376},
                    "plausibility": {"plausible": True, "ppl_ratio": 1.0}}}}}}
    record = {"format": "cloudrun-aggregate-v1", "sha256": sha256(canonical_json(body)),
              "body": body, "provenance": {"run_id": "aggregate-test"}}
    out = tmp_path / "aggregate.json"
    write_aggregate(out, record)
    pull.validate_bytes("aggregate.json", out.read_bytes())


@pytest.mark.parametrize("key", ["nll", "items", "raw_scores", "per_item_predictions", "dataset_rows"])
def test_aggregate_boundary_still_refuses_per_item_data(key: str) -> None:
    with pytest.raises(S.SchemaRefused, match="unknown keys"):
        pull.validate_bytes("aggregate.json", json.dumps({"format": "cloudrun-aggregate-v1", key: []}).encode())


@pytest.mark.parametrize("key", ["fingerprint", "field", "value"])
def test_removed_free_text_aggregate_keys_refuse(key: str) -> None:
    with pytest.raises(S.SchemaRefused, match="unknown keys"):
        S.comparison_tree({key: []})


@pytest.mark.parametrize("key", ["ppl_interval", "arc_interval"])
def test_aggregate_interval_exactly_two_values(key: str) -> None:
    S.comparison_tree({key: [1.0, 2.0]})
    for values in ([1.0], [1.0, 2.0, 3.0]):
        with pytest.raises(S.SchemaRefused, match="list length"):
            S.comparison_tree({key: values})


@pytest.mark.parametrize("value", ["not a hash", "1" * 63, "G" * 64])
def test_aggregate_fingerprint_is_a_hash(value: str) -> None:
    with pytest.raises(S.SchemaRefused, match="fingerprint_sha256.*invalid"):
        S.comparison_tree({"fingerprint_sha256": value})
