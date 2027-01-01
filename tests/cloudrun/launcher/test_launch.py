"""P8a stage specs, argument contract, overrides and paid-run refusal pairs."""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from cloudrun import arms, cli
from cloudrun.launcher import launch
from tests.cloudrun.launcher.test_launch_min import HUB_COMMIT, _ledger


def input_fixture(ledger: Path, spec: launch.JobSpec) -> tuple[str, ...]:
    if not spec.requires_input:
        return ()
    from cloudrun.launcher import pull
    run_id = "20261031T000000Z-12345678"
    upload = launch.read_uploads(ledger)[0]
    producer: dict[str, object] = {"run_id": run_id, "state": launch.SUBMITTED, "hf_job_id": "producer",
        "runs_bucket": "gtm-k/cloud32-v2-runs", "rate_microusd_per_minute": 167,
        "flavor": "cpu-basic"}
    path = launch.job_record_path(ledger, run_id)
    if path.exists():
        launch._replace_record(path, producer)
    else:
        launch._create_record(path, producer)
        launch.record_spend(ledger, run_id, duration_seconds=0, queue_latency_seconds=0, outcome="completed")
    binding: dict[str, object] = {"run_id": run_id, "hf_job_id": "producer", "arm": spec.arm,
        "profile": spec.profile, "mode": spec.mode, "archive_sha256": upload.archive_sha256,
        "summary_sha256": "a" * 64, "manifest_sha256": "b" * 64, "validated_anchor": "c" * 64,
        "manifest_nbytes": 1}
    binding["job_receipt"] = {key: binding[key] for key in (
        "run_id", "summary_sha256", "manifest_sha256", "manifest_nbytes", "validated_anchor")}
    binding["job_receipt"]["format"] = launch.OUTPUT_RECEIPT_FORMAT  # type: ignore[index]
    binding_file = pull.binding_path(ledger, run_id)
    if binding_file.exists():
        launch._replace_record(binding_file, binding)
    else:
        launch._create_record(binding_file, binding)
    return (run_id,)


def test_all_stage_specs_parse_the_p6_argument_contract(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path, credit=(100_000, 0))
    _, specs = launch.load_jobs()
    assert {"plumbing", "plumbing-gpu", "large-object", "aggregate", "l3-dev", "l3-original"} <= set(specs)
    for name, spec in specs.items():
        launch.append_jsonl(ledger / "device-moves.jsonl", {"flavor": "h200", "approved": True})
        checked = launch.preflight(name, revision=HUB_COMMIT, ledger_dir=ledger, timeout_seconds=None,
                                    input_runs=input_fixture(ledger, spec))
        plan = launch.plan_job(checked)
        compile(plan.command[3], "<resolved-job-command>", "exec")
        args = plan.record["args"]
        assert isinstance(args, list)
        if spec.kind == "aggregate":
            from cloudrun.aggregate import build_parser

            assert spec.entry == "cloudrun.aggregate" and spec.flavor == "cpu-basic"
            parsed_aggregate = build_parser().parse_args(args)
            assert parsed_aggregate.out.name == "aggregate.json"
            assert parsed_aggregate.run_id == plan.record["run_id"]
            assert len(parsed_aggregate.input_run) == len(checked.input_runs)
            continue
        parsed = cli.build_parser().parse_args(args)
        assert parsed.cgroup_root is not None
        if spec.kind in arms.STAGES:
            assert parsed.decode_timeout_seconds > 0
            assert spec.timeout_seconds > max(parsed.decode_timeout_seconds, parsed.abort_after_projected_seconds)
            assert parsed.profile in arms.PROFILES
            assert (parsed.mode == "final") == spec.final
            if spec.final:
                assert "--final" in args and parsed.allow_test == spec.profile
        else:
            assert "--decode-timeout-seconds" not in args


def test_overrides_are_resolved_and_recorded(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path, credit=(100_000, 0))
    record = launch.launch("l5-magnitude-encode", revision=HUB_COMMIT, ledger_dir=ledger,
        token_file=None, dry_run=True, timeout_seconds=20_000, abort_after=15_000,
        executor="process", workers=16)
    assert record["overrides"] == {"timeout_seconds": 20_000, "abort_after": 15_000,
                                   "executor": "process", "workers": 16}
    assert record["spend_bound"]["timeout_seconds"] == 20_000  # type: ignore[index]
    args = record["args"]
    assert isinstance(args, list)
    assert args[args.index("--workers") + 1] == "16"


@pytest.mark.parametrize("field,value,match", [("profile", "test-only", "profile"),
    ("mode", "dev", "dev"), ("final", False, "final")])
def test_job_spec_refusals(field: str, value: object, match: str) -> None:
    settings, specs = launch.load_jobs()
    row = dataclasses.asdict(specs["l2-hqq4-encode"])
    row[field] = value
    row["args"] = list(row["args"])
    row["mounts"] = [{**m, "read_only": True} for m in row["mounts"]]
    with pytest.raises(launch.LaunchRefused, match=match):
        launch._job_spec("l2-hqq4-encode", row, settings)


def test_price_accept_refuse_pair() -> None:
    _, specs = launch.load_jobs()
    spec = specs["l5-magnitude-encode"]
    class Hub:
        rate = spec.rate_microusd_per_minute
        def list_jobs_hardware(self) -> list[SimpleNamespace]:
            return [SimpleNamespace(name=spec.flavor, unit_label="minute", unit_cost_micro_usd=self.rate)]
    hub = Hub()
    launch.check_hardware_price(hub, spec)
    hub.rate += 1
    with pytest.raises(launch.LaunchRefused, match="price"):
        launch.check_hardware_price(hub, spec)


def test_only_one_secret_accept_refuse_pair() -> None:
    launch.check_secret_names(["HF_TOKEN"])
    with pytest.raises(launch.LaunchRefused, match="secret"):
        launch.check_secret_names(["HF_TOKEN", "SECOND"])


def test_aggregate_repeated_input_runs_are_read_only(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path, credit=(100_000, 0))
    spec = launch.load_jobs()[1]["aggregate"]
    first = input_fixture(ledger, spec)[0]
    second = "20261031T000001Z-87654321"
    producer = launch.read_job_record(launch.job_record_path(ledger, first))
    launch._create_record(launch.job_record_path(ledger, second), {**producer, "run_id": second})
    launch.record_spend(ledger, second, duration_seconds=0, queue_latency_seconds=0, outcome="completed")
    checked = launch.preflight("aggregate", revision=HUB_COMMIT, ledger_dir=ledger,
        timeout_seconds=None, input_runs=[first, second])
    plan = launch.plan_job(checked)
    assert len([m for m in plan.mounts if m.read_only]) == 2
    assert len([m for m in plan.mounts if not m.read_only]) == 1
    args = plan.record["args"]
    assert isinstance(args, list) and args.count("--input-run") == 2


def test_timeout_override_derives_decode_and_probe_bounds(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path, credit=(100_000, 0))
    checked = launch.preflight("l5-magnitude-encode", revision=HUB_COMMIT, ledger_dir=ledger,
        timeout_seconds=2000, abort_after=1500)
    assert checked.spec.decode_timeout_seconds == 1000
    probe = launch.preflight("probe-process-32", revision=HUB_COMMIT, ledger_dir=ledger,
        timeout_seconds=600)
    assert "process:32:400" in probe.spec.args


def test_upload_missing_protected_file_refuses_launch(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path, credit=(100_000, 0))
    record = launch.read_jsonl(ledger / launch.UPLOADS)[0]
    record["files"] = ["cloudrun/__init__.py"]
    (ledger / launch.UPLOADS).write_text(json.dumps(record) + "\n", encoding="utf-8")
    with pytest.raises(launch.LaunchRefused, match="protected"):
        launch.preflight("plumbing", revision=HUB_COMMIT, ledger_dir=ledger, timeout_seconds=None)


def test_probe_cap_accept_refuse_pair(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path, credit=(100_000, 0))
    launch.check_probe_cap(ledger, 300)
    with pytest.raises(launch.LaunchRefused, match="probe cap"):
        launch.check_probe_cap(ledger, 301)


def test_probe_cap_is_checked_again_at_claim(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ledger = _ledger(tmp_path, credit=(100_000, 0))
    checked = launch.preflight("probe-process-32", revision=HUB_COMMIT, ledger_dir=ledger, timeout_seconds=None)
    plan = launch.plan_job(checked)
    other = "20261031T000000Z-12345678"
    launch._create_record(launch.job_record_path(ledger, other), {"run_id": other,
        "hf_job_id": "other", "state": launch.SUBMITTED, "kind": "probe",
        "rate_microusd_per_minute": 600_000, "flavor": "cpu-performance"})
    launch.record_spend(ledger, other, duration_seconds=299, queue_latency_seconds=0, outcome="probe-result")
    monkeypatch.setattr(launch, "current_identity", lambda: {"pid": 0, "host": "fixture", "start": 0})
    with pytest.raises(launch.LaunchRefused, match="probe cap at claim"):
        launch.claim(ledger, plan)
    assert launch.read_job_record(launch.job_record_path(ledger, plan.run_id))["state"] == launch.NOT_SUBMITTED


def test_h200_move_accept_refuse_pair(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path, credit=(100_000, 0))
    _, specs = launch.load_jobs()
    spec = dataclasses.replace(specs["l3-original"], flavor="h200", rate_microusd_per_minute=83_333)
    with pytest.raises(launch.LaunchRefused, match="device move"):
        launch.check_device_move(ledger, spec)
    launch.append_jsonl(ledger / "device-moves.jsonl", {"flavor": "h200", "approved": True,
        "parity_passed": True, "budget_rechecked": True})
    launch.check_device_move(ledger, spec)


def test_failed_stage_can_relaunch_once(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path, credit=(100_000, 0))
    spec = launch.load_jobs()[1]["l2-hqq4-encode"]
    failed = "20261031T000000Z-12345678"
    record: dict[str, Any] = {"run_id": failed, "spec": spec.name, "state": "submitted",
                              "outcome": "failed", "relaunch_of": None}
    launch._create_record(launch.job_record_path(ledger, failed), record)
    launch.check_relaunch(ledger, spec, failed, True)
    launch._create_record(launch.job_record_path(ledger, "20261031T000001Z-87654321"),
                          {**record, "relaunch_of": failed})
    with pytest.raises(launch.LaunchRefused, match="relaunch"):
        launch.check_relaunch(ledger, spec, failed, True)


def historical_spend_without_outcome(ledger: Path, *, state: str = launch.SUBMITTED) -> str:
    """The supplied 2026-10-26 plumbing row shape; never reads the real ledger."""
    run_id = "20261026T164856Z-addafc25"
    launch._create_record(launch.job_record_path(ledger, run_id), {"run_id": run_id,
        "spec": "plumbing", "state": state, "hf_job_id": "historical-fixture",
        "flavor": "cpu-basic", "rate_microusd_per_minute": 167})
    if state == launch.SUBMITTED:
        launch.append_jsonl(ledger / launch.SPEND, {"utc": "2026-10-26T17:00:00Z",
            "run_id": run_id, "hf_job_id": "historical-fixture", "flavor": "cpu-basic",
            "rate_microusd_per_minute": 167, "duration_seconds": 60,
            "queue_latency_seconds": 5, "charge_cents": 1})
    return run_id


def test_historical_unknown_outcome_blocks_preflight_until_completed(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path, credit=(100_000, 0))
    run_id = historical_spend_without_outcome(ledger)
    with pytest.raises(launch.LaunchRefused, match=f"{run_id}.*outcome"):
        launch.preflight("plumbing", revision=HUB_COMMIT, ledger_dir=ledger, timeout_seconds=None)
    launch.append_jsonl(ledger / "outcomes.jsonl", {"run_id": run_id, "outcome": "completed"})
    assert launch.preflight("plumbing", revision=HUB_COMMIT, ledger_dir=ledger,
                            timeout_seconds=None).spec.name == "plumbing"


def test_unknown_outcome_is_checked_again_at_claim(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ledger = _ledger(tmp_path, credit=(100_000, 0))
    checked = launch.preflight("plumbing", revision=HUB_COMMIT, ledger_dir=ledger, timeout_seconds=None)
    plan = launch.plan_job(checked)
    run_id = historical_spend_without_outcome(ledger)
    monkeypatch.setattr(launch, "current_identity", lambda: {"pid": 0, "host": "fixture", "start": 0})
    with pytest.raises(launch.LaunchRefused, match=f"{run_id}.*outcome"):
        launch.claim(ledger, plan)
    assert launch.read_job_record(launch.job_record_path(ledger, plan.run_id))["state"] == launch.NOT_SUBMITTED


def test_unknown_outcome_of_another_spec_does_not_block(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path, credit=(100_000, 0))
    run_id = historical_spend_without_outcome(ledger)
    path = launch.job_record_path(ledger, run_id)
    launch._replace_record(path, {**launch.read_job_record(path), "spec": "plumbing-gpu"})
    try:
        checked = launch.preflight("plumbing", revision=HUB_COMMIT, ledger_dir=ledger, timeout_seconds=None)
    except launch.LaunchRefused as error:
        pytest.fail(f"a settled run of another spec must not block plumbing: {error}")
    assert checked.spec.name == "plumbing"


@pytest.mark.parametrize("boundary", ["preflight", "claim"])
def test_not_submitted_unknown_outcome_does_not_block(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, boundary: str,
) -> None:
    ledger = _ledger(tmp_path, credit=(100_000, 0))
    if boundary == "preflight":
        historical_spend_without_outcome(ledger, state=launch.NOT_SUBMITTED)
    try:
        checked = launch.preflight("plumbing", revision=HUB_COMMIT, ledger_dir=ledger, timeout_seconds=None)
        if boundary == "claim":
            historical_spend_without_outcome(ledger, state=launch.NOT_SUBMITTED)
            monkeypatch.setattr(launch, "current_identity", lambda: {"pid": 0, "host": "fixture", "start": 0})
            path, record = launch.claim(ledger, launch.plan_job(checked))
            assert launch.read_job_record(path)["state"] == record["state"] == launch.SUBMITTING
    except launch.LaunchRefused as error:
        pytest.fail(f"not_submitted must not block {boundary}: {error}")


@pytest.mark.parametrize("earlier,later,allowed", [
    ("failed", "completed", True), ("completed", "failed", False),
    ("completed", "timeout", False), ("completed", "cancelled", False),
])
def test_latest_outcome_row_replaces_earlier_one(
    tmp_path: Path, earlier: str, later: str, allowed: bool,
) -> None:
    ledger = _ledger(tmp_path, credit=(100_000, 0))
    run_id = historical_spend_without_outcome(ledger)
    for outcome in (earlier, later):
        launch.append_jsonl(ledger / "outcomes.jsonl", {"run_id": run_id, "outcome": outcome})
    if allowed:
        try:
            checked = launch.preflight("plumbing", revision=HUB_COMMIT, ledger_dir=ledger,
                                       timeout_seconds=None)
        except launch.LaunchRefused as error:
            pytest.fail(f"the latest completed outcome must replace the earlier failure: {error}")
        assert checked.spec.name == "plumbing"
    else:
        with pytest.raises(launch.LaunchRefused, match="failed stages require"):
            launch.preflight("plumbing", revision=HUB_COMMIT, ledger_dir=ledger, timeout_seconds=None)


def test_relaunch_limit_is_checked_again_at_claim(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ledger = _ledger(tmp_path, credit=(100_000, 0))
    first, second = "20261031T000000Z-12345678", "20261031T000001Z-87654321"
    base = {"spec": "l2-original-encode", "state": launch.SUBMITTED, "outcome": "failed",
            "rate_microusd_per_minute": 167, "flavor": "cpu-basic"}
    launch._create_record(launch.job_record_path(ledger, first), {**base, "run_id": first, "hf_job_id": "first"})
    launch.record_spend(ledger, first, duration_seconds=0, queue_latency_seconds=0, outcome="failed")
    checked = launch.preflight("l2-original-encode", revision=HUB_COMMIT, ledger_dir=ledger,
                               timeout_seconds=None, relaunch_of=first, ssh=True)
    plan = launch.plan_job(checked)
    launch._create_record(launch.job_record_path(ledger, second), {**base, "run_id": second,
        "hf_job_id": "second", "relaunch_of": first})
    launch.record_spend(ledger, second, duration_seconds=0, queue_latency_seconds=0, outcome="failed")
    monkeypatch.setattr(launch, "current_identity", lambda: {"pid": 0, "host": "fixture", "start": 0})
    with pytest.raises(launch.LaunchRefused, match="relaunch only once"):
        launch.claim(ledger, plan)


def test_probe_without_agreement_is_a_result_not_a_relaunch(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path, credit=(100_000, 0))
    run_id = "20261031T000000Z-12345678"
    spec = launch.load_jobs()[1]["probe-process-32"]
    launch._create_record(launch.job_record_path(ledger, run_id), {"run_id": run_id,
        "spec": spec.name, "kind": "probe", "state": launch.SUBMITTED, "outcome": "failed"})
    launch.append_jsonl(ledger / "outcomes.jsonl", {"run_id": run_id, "outcome": "probe-result"})
    launch.append_jsonl(ledger / "outcomes.jsonl", {"run_id": run_id, "outcome": "failed"})
    with pytest.raises(launch.LaunchRefused, match="not a relaunch case"):
        launch.check_relaunch(ledger, spec, run_id, True)


def test_input_binding_command_checks_both_small_files(tmp_path: Path) -> None:
    import hashlib
    import subprocess
    import sys
    summary, manifest = b"summary", b"manifest"
    root = tmp_path / "input"
    (root / "package").mkdir(parents=True)
    (root / "validation-summary.json").write_bytes(summary)
    (root / "package" / "manifest.json").write_bytes(manifest)
    binding = {"summary_sha256": hashlib.sha256(summary).hexdigest(),
        "manifest_sha256": hashlib.sha256(manifest).hexdigest(), "manifest_nbytes": len(manifest)}
    code = launch.input_verification_code([(str(root), binding)])
    good = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True)
    assert good.returncode == 0, good.stderr
    for name in ("validation-summary.json", "package/manifest.json"):
        path = root / name
        raw = path.read_bytes()
        path.write_bytes(raw + b"changed")
        bad = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True)
        assert bad.returncode != 0 and b"input binding" in bad.stderr
        path.write_bytes(raw)


def test_producer_emits_only_a_digest_receipt_after_success(tmp_path: Path) -> None:
    import hashlib
    import subprocess
    import sys
    manifest = b"manifest"
    summary = {"manifest_sha256": hashlib.sha256(manifest).hexdigest(),
               "manifest_nbytes": len(manifest), "validated_anchor": "a" * 64}
    (tmp_path / "package").mkdir()
    (tmp_path / "package" / "manifest.json").write_bytes(manifest)
    (tmp_path / "validation-summary.json").write_text(json.dumps(summary), encoding="utf-8")
    (tmp_path / "publish-end.json").write_text('{"ok":true}', encoding="utf-8")
    upload = launch.Upload("owner/code", "1" * 40, "2" * 40, "3" * 64)
    code = launch.output_receipt_code(str(tmp_path), "run", upload)
    done = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert done.stdout.startswith(launch.OUTPUT_RECEIPT_PREFIX)
    receipt = json.loads(done.stdout[len(launch.OUTPUT_RECEIPT_PREFIX):])
    assert receipt["manifest_sha256"] == summary["manifest_sha256"]
    assert receipt["source_sha"] == "2" * 40 and str(tmp_path) not in done.stdout
    (tmp_path / "failed-publish.json").write_text('{}', encoding="utf-8")
    failed = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
    assert failed.returncode == 0 and failed.stdout == ""


def test_score_help_has_no_launcher_sdk_requirement() -> None:
    import subprocess
    import sys
    code = "import sys; sys.modules['huggingface_hub']=None; from cloudrun.cli import main; main(['score','--help'])"
    done = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True)
    assert done.returncode == 0 and "--profile" in done.stdout
