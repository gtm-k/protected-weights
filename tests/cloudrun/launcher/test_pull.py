"""Laptop boundary fixtures, with no Hub access."""
from __future__ import annotations

import importlib.util
import json
import struct
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from cloudrun.launcher import launch, pull, schema_check

RUN = "20261031T000000Z-12345678"


def test_wrong_prefix_and_traversal_refused() -> None:
    for name in ("other/status.jsonl", "../status.jsonl", "score/../status.jsonl", "package/items.jsonl"):
        with pytest.raises(pull.PullRefused, match="allow-list|path"):
            pull.check_name(name)


def test_oversized_probe_refused() -> None:
    with pytest.raises(pull.PullRefused, match="size cap"):
        pull.validate_bytes("probe.json", b" " * (pull.JSON_CAP + 1))


def test_status_path_refused() -> None:
    from cloudrun import status
    row = dict.fromkeys(status.FIELDS)
    row.update(stage="encode", run_id=RUN, error_tensor="/home/user/weights")
    with pytest.raises(schema_check.SchemaRefused, match="string"):
        pull.validate_bytes("status.jsonl", json.dumps(row).encode() + b"\n")


def test_missing_join_field_refused() -> None:
    with pytest.raises(schema_check.SchemaRefused, match="missing.*loaded_state_anchor"):
        schema_check.check_score({"profile": "qwen3-0.6b"})


def test_32b_items_refused_before_transfer() -> None:
    with pytest.raises(pull.PullRefused, match="0.6B"):
        pull.check_exception_binding("score/arc/items.jsonl", {}, {"profile": "qwen3-32b"})


def npy(values: tuple[float, ...]) -> bytes:
    header = repr({"descr": "<f8", "fortran_order": False, "shape": (len(values),)}).encode()
    header += b" " * ((64 - (10 + len(header) + 1) % 64) % 64) + b"\n"
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header + struct.pack("<" + "d" * len(values), *values)


@pytest.mark.parametrize("change", ["hash", "dtype", "count", "profile", "spec-profile"])
def test_exception_binding_refuses_mismatch(change: str) -> None:
    import hashlib
    raw = npy((1.0, 2.0))
    summary: dict[str, Any] = {"profile": "qwen3-0.6b", "nll": {
        "path": "score/wikitext/nll.npy", "sha256": hashlib.sha256(raw).hexdigest(),
        "dtype": "<f8", "count": 2, "nbytes": len(raw)}}
    record = {"profile": "qwen3-0.6b"}
    if change == "profile":
        summary["profile"] = "qwen3-32b"
    elif change == "spec-profile":
        record["profile"] = "qwen3-32b"
    else:
        summary["nll"][{"hash": "sha256", "dtype": "dtype", "count": "count"}[change]] = {
            "hash": "0" * 64, "dtype": "float32", "count": 3}[change]
    with pytest.raises(pull.PullRefused, match="0.6B|binding|dtype|count|hash"):
        pull.check_exception_binding("score/wikitext/nll.npy", summary, record, raw)


def test_npy_format_without_numpy() -> None:
    assert pull.npy_count(npy((1.0, 2.0))) == 2
    with pytest.raises(pull.PullRefused, match="npy"):
        pull.npy_count(npy((1.0,))[:-1])


def test_local_symlink_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "status.jsonl"
    path.write_bytes(b"{}\n")
    monkeypatch.setattr(Path, "is_symlink", lambda self: self.name == "status.jsonl")
    with pytest.raises(pull.PullRefused, match="symlink"):
        pull.check_local_path(tmp_path, "status.jsonl")


class FakeHub:
    def __init__(self, files: dict[str, bytes]) -> None:
        self.files = files
        self.downloaded: list[str] = []
        self.logs: list[str] = []
        self.log_jobs: list[str] = []

    def fetch_job_logs(self, *, job_id: str, **kwargs: Any) -> list[str]:
        self.log_jobs.append(job_id)
        return self.logs

    def list_bucket_tree(self, bucket: str, **kwargs: Any) -> list[SimpleNamespace]:
        return [SimpleNamespace(type="file", path=f"cloud32-v2/{RUN}/{p}", size=len(raw), xet_hash="x")
                for p, raw in self.files.items()]

    def download_bucket_files(self, bucket: str, files: list[tuple[Any, Path]], **kwargs: Any) -> None:
        for entry, target in files:
            name = entry.path.split("/", 2)[2]
            self.downloaded.append(name)
            target.write_bytes(self.files[name])


@pytest.mark.parametrize("name", ["encode-progress.jsonl", "failed-encode-progress.jsonl"])
@pytest.mark.parametrize("limit", [100, 100.5], ids=["integer-limit", "decimal-limit"])
@pytest.mark.parametrize("form", ["rss", "cgroup", "elapsed", "projected"])
def test_watchdog_abort_writer_to_pull(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, limit: float, form: str,
) -> None:
    # FailurePublisher is annotation-only here; no publisher is supplied. Load the real
    # watchdog without publish's quantlab package import (which needs NumPy and Torch).
    publisher = SimpleNamespace(FailurePublisher=object)
    monkeypatch.setitem(sys.modules, "cloudrun.publish", publisher)
    monkeypatch.setitem(sys.modules, "numpy", None)
    spec = importlib.util.spec_from_file_location(
        "_launcher_watchdog_writer", Path(__file__).parents[3] / "cloudrun" / "watchdog.py")
    assert spec is not None and spec.loader is not None
    watchdog = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, watchdog)
    spec.loader.exec_module(watchdog)
    monkeypatch.setattr(watchdog, "memory_budget", lambda root: (1000, 1000, "host", None))
    writer_out = tmp_path / "writer"
    writer_out.mkdir()
    writer = watchdog.Watchdog(writer_out, total_units=100,
        abort_after_projected_seconds=limit, clock=lambda: 0.0, disk=lambda: 0,
        kill=lambda: 0, exit_process=lambda code: pytest.fail("watchdog exited the test"))
    writer.stop()  # A finished stage cancels the grace exit; no sampler/process is started.
    if form == "cgroup":
        writer.usage_path = tmp_path / "memory.current"
    writer.completed = 10 if form == "projected" else 0
    reason = writer.reason(900 if form in ("rss", "cgroup") else 0,
                           now=101.0 if form == "elapsed" else 20.0)
    assert reason is not None and reason.startswith(form), "real watchdog must reach the requested reason"
    writer.abort(reason)
    raw = (writer_out / "encode-progress.jsonl").read_bytes()
    row = json.loads(raw)
    assert row["reason"] == reason and row["killed_children"] == 0
    try:
        checked = pull.validate_bytes(name, raw)
    except schema_check.SchemaRefused as error:
        pytest.fail(f"watchdog {form} abort must pass the pull schema: {error}")
    assert checked == [row], "pull must preserve the complete watchdog abort record"
    ledger = tmp_path / "ledger"
    launch._create_record(launch.job_record_path(ledger, RUN), {"run_id": RUN,
        "hf_job_id": "failed-writer", "runs_bucket": "gtm-k/cloud32-v2-runs", "state": launch.SUBMITTED})
    hub = FakeHub({name: raw, "failed-publish.json": json.dumps({
        "format": "cloudrun-publish-v1", "run_id": RUN, "files": [],
        "rehashed_from_mount": True}).encode()})
    pull.pull_run(RUN, ledger_dir=ledger, out=tmp_path / "out",
                  work_dir=tmp_path / "transfer", hub=hub)
    assert (tmp_path / "out" / RUN / name).read_bytes() == raw
    assert launch.read_jsonl(ledger / "outcomes.jsonl")[-1]["outcome"] == "failed", \
        "pull must record the paid watchdog failure"


@pytest.mark.parametrize("name", ["encode-progress.jsonl", "failed-encode-progress.jsonl"])
def test_watchdog_sampler_abort_writer_to_pull(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str,
) -> None:
    # The fourth reason form: a sampler that fails reaches abort through the real _loop.
    monkeypatch.setitem(sys.modules, "cloudrun.publish", SimpleNamespace(FailurePublisher=object))
    monkeypatch.setitem(sys.modules, "numpy", None)
    spec = importlib.util.spec_from_file_location(
        "_launcher_watchdog_sampler", Path(__file__).parents[3] / "cloudrun" / "watchdog.py")
    assert spec is not None and spec.loader is not None
    watchdog = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, watchdog)
    spec.loader.exec_module(watchdog)
    monkeypatch.setattr(watchdog, "memory_budget", lambda root: (1000, 1000, "host", None))
    writer_out = tmp_path / "writer"
    writer_out.mkdir()
    writer = watchdog.Watchdog(writer_out, total_units=100,
        abort_after_projected_seconds=100, clock=lambda: 0.0, disk=lambda: 0,
        kill=lambda: 0, exit_process=lambda code: pytest.fail("watchdog exited the test"))
    writer.stop()  # A finished stage cancels the grace exit; no thread or process is started.

    def broken_sampler() -> None:
        raise watchdog.MemoryRefused("cgroup memory.stat is required")

    monkeypatch.setattr(writer, "_sample_loop", broken_sampler)
    with pytest.raises(watchdog.MemoryRefused):
        writer._loop()
    raw = (writer_out / "encode-progress.jsonl").read_bytes()
    row = json.loads(raw)
    assert row["reason"] == "sampler MemoryRefused" and row["refusal_id"] == "watchdog-sampler"
    try:
        checked = pull.validate_bytes(name, raw)
    except schema_check.SchemaRefused as error:
        pytest.fail(f"watchdog sampler abort must pass the pull schema: {error}")
    assert checked == [row], "pull must preserve the complete watchdog abort record"
    ledger = tmp_path / "ledger"
    launch._create_record(launch.job_record_path(ledger, RUN), {"run_id": RUN,
        "hf_job_id": "failed-writer", "runs_bucket": "gtm-k/cloud32-v2-runs", "state": launch.SUBMITTED})
    hub = FakeHub({name: raw, "failed-publish.json": json.dumps({
        "format": "cloudrun-publish-v1", "run_id": RUN, "files": [],
        "rehashed_from_mount": True}).encode()})
    pull.pull_run(RUN, ledger_dir=ledger, out=tmp_path / "out",
                  work_dir=tmp_path / "transfer", hub=hub)
    assert launch.read_jsonl(ledger / "outcomes.jsonl")[-1]["outcome"] == "failed", \
        "pull must record the paid watchdog failure"


def test_pull_and_inventory_use_only_allow_list(tmp_path: Path) -> None:
    hub = FakeHub({"status.jsonl": b"", "package/weights.bin": b"secret weights"})
    launch._create_record(launch.job_record_path(tmp_path / "ledger", RUN), {"run_id": RUN,
        "runs_bucket": "gtm-k/cloud32-v2-runs", "state": launch.SUBMITTED})
    rows = pull.inventory(hub)
    assert rows == [{"run_id": RUN, "nbytes": 14}]
    pull.pull_run(RUN, ledger_dir=tmp_path / "ledger", out=tmp_path / "out",
                  work_dir=tmp_path / "transfer", hub=hub, names=["status.jsonl"])
    assert hub.downloaded == ["status.jsonl"]
    assert (tmp_path / "out" / RUN / "status.jsonl").read_bytes() == b""


def producer_fixture(tmp_path: Path, *, failed: bool = False) -> tuple[Path, FakeHub]:
    from cloudrun import runtime, status
    from tests.cloudrun.launcher.test_launch_min import ARCHIVE_SHA, HUB_COMMIT, SOURCE_SHA, _ledger
    from tests.cloudrun.launcher.test_schema_check import FIXTURES
    ledger = _ledger(tmp_path, credit=(100_000, 0))
    record: dict[str, Any] = {"run_id": RUN, "hf_job_id": "producer", "state": launch.SUBMITTED,
        "spec": "l2-original-encode", "kind": "encode", "arm": "original", "profile": "qwen3-0.6b",
        "mode": "final", "runs_bucket": "gtm-k/cloud32-v2-runs", "archive_sha256": ARCHIVE_SHA,
        "source_sha": SOURCE_SHA, "hub_commit_sha": HUB_COMMIT, "lock_sha256": runtime.JOB_LOCK_SHA256,
        "image_digest": runtime.IMAGE_DIGEST, "flavor": "cpu-basic", "rate_microusd_per_minute": 167}
    launch._create_record(launch.job_record_path(ledger, RUN), record)
    summary = json.loads((FIXTURES / "original-validation.json").read_bytes())
    summary.update(run_id=RUN, profile=record["profile"], mode=record["mode"])
    summary["provenance"].update({k: record[k] for k in (
        "source_sha", "archive_sha256", "hub_commit_sha", "lock_sha256", "image_digest")})
    end = dict.fromkeys(status.FIELDS)
    end.update(stage="publish", arm="original", profile=record["profile"], mode=record["mode"], run_id=RUN, ok=True)
    files = {"validation-summary.json": json.dumps(summary).encode(), "publish-end.json": json.dumps(end).encode()}
    if failed:
        files["failed-publish.json"] = json.dumps({"format": "cloudrun-publish-v1", "run_id": RUN,
                                                  "files": [], "rehashed_from_mount": True}).encode()
    import hashlib
    hub = FakeHub(files)
    receipt = {key: record[key] for key in ("run_id", "source_sha", "archive_sha256", "hub_commit_sha")}
    receipt.update(format=launch.OUTPUT_RECEIPT_FORMAT,
        summary_sha256=hashlib.sha256(files["validation-summary.json"]).hexdigest(),
        **{key: summary[key] for key in ("manifest_sha256", "manifest_nbytes", "validated_anchor")})
    hub.logs = [launch.OUTPUT_RECEIPT_PREFIX + json.dumps(receipt)]
    return ledger, hub


def test_pull_pins_the_producer_before_a_dependent_launch(tmp_path: Path) -> None:
    from tests.cloudrun.launcher.test_launch_min import HUB_COMMIT
    ledger, hub = producer_fixture(tmp_path)
    pull.pull_run(RUN, ledger_dir=ledger, out=tmp_path / "out", work_dir=tmp_path / "transfer", hub=hub)
    binding = launch.read_job_record(pull.binding_path(ledger, RUN))
    assert binding["hf_job_id"] == "producer"
    assert hub.log_jobs == ["producer"]
    summary = json.loads(hub.files["validation-summary.json"])
    assert binding["manifest_sha256"] == summary["manifest_sha256"]
    launch.record_spend(ledger, RUN, duration_seconds=0, queue_latency_seconds=0, outcome="completed")
    checked = launch.preflight("l2-original-score", revision=HUB_COMMIT, ledger_dir=ledger,
                               timeout_seconds=None, input_runs=[RUN])
    assert checked.input_bindings == (binding,)
    summary["validated_anchor"] = "d" * 64
    hub.files["validation-summary.json"] = json.dumps(summary).encode()
    with pytest.raises(pull.PullRefused, match="authenticated producer receipt|changed after first acquisition"):
        pull.pull_run(RUN, ledger_dir=ledger, out=tmp_path / "changed", work_dir=tmp_path / "transfer2", hub=hub)


def test_missing_producer_log_receipt_refuses_before_transfer(tmp_path: Path) -> None:
    ledger, hub = producer_fixture(tmp_path)
    hub.logs = []
    with pytest.raises(pull.PullRefused, match="producer job log"):
        pull.pull_run(RUN, ledger_dir=ledger, out=tmp_path / "out", work_dir=tmp_path / "transfer", hub=hub)
    assert hub.downloaded == []


def test_failure_receipt_overrides_a_successful_terminal(tmp_path: Path) -> None:
    ledger, hub = producer_fixture(tmp_path, failed=True)
    pull.pull_run(RUN, ledger_dir=ledger, out=tmp_path / "out", work_dir=tmp_path / "transfer", hub=hub)
    assert not pull.binding_path(ledger, RUN).exists()
    assert launch.read_jsonl(ledger / "outcomes.jsonl")[-1]["outcome"] == "failed"
