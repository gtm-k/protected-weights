"""``cloudrun.probe``: slice, timing, truncation, the shared-tensor comparison and its fixtures.

The four required ``compare_executors`` fixtures are data-only. The real runs use the tiny Qwen3
snapshot of ``test_inputs.py`` (a test-only profile, so they call ``run_probe`` directly; the
command line refuses that profile). Windows runs at most 3 process workers (each imports torch).
"""

from __future__ import annotations

import ast
import hashlib
import json
import multiprocessing
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, cast

import psutil  # type: ignore[import-untyped]  # No stubs in the pinned job environment.
import pytest

from cloudrun import arms, cli, inputs, probe, runtime, stages, watchdog
from cloudrun.probe import Configuration, ProbeFailed, ProbeRefused
from quantlab import hf32_codec
from quantlab.hf32_contract import QWEN3_32B
from quantlab.hf32_source import load_input_pins
from tests.cloudrun.support import REPO_ROOT
from tests.cloudrun.test_inputs import TinyModel, write_tiny_qwen3

SHARED = ("t.a", "t.b", "t.c", "t.d")


def record(label: str, status: str, hashes: dict[str, str]) -> dict[str, object]:
    return {
        "label": label,
        "status": status,
        "shared_hashes": {name: {"payload_sha256": value, "decoded_sha256": value}
                          for name, value in hashes.items()},
    }


SAME = {name: "a" * 64 for name in SHARED}


# --------------------------------------------------------------------------- the four fixtures


def test_fewer_than_four_shared_tensors_is_refused() -> None:
    records = [record("process:32", probe.COMPLETE, SAME), record("thread:32", probe.COMPLETE,
                                                                    SAME)]
    with pytest.raises(ProbeRefused, match="at least 4 distinct shared tensors"):
        probe.compare_executors(records, SHARED[:3])
    with pytest.raises(ProbeRefused, match="at least 4 distinct shared tensors"):
        probe.compare_executors(records, (*SHARED[:3], SHARED[0]))


def test_a_hash_mismatch_is_refused() -> None:
    other = dict(SAME, **{"t.c": "b" * 64})
    records = [record("process:32", probe.COMPLETE, SAME),
               record("process:16", probe.COMPLETE, other)]
    with pytest.raises(ProbeRefused, match="shared-tensor hashes differ in configuration "
                                           "process:16"):
        probe.compare_executors(records, SHARED)


def test_shared_finished_one_differs_later_truncated_is_refused() -> None:
    other = dict(SAME, **{"t.d": "c" * 64})
    records = [record("process:32", probe.COMPLETE, SAME),
               record("thread:32", probe.TRUNCATED, other)]
    with pytest.raises(ProbeRefused, match="shared-tensor hashes differ in configuration "
                                           "thread:32"):
        probe.compare_executors(records, SHARED)


def test_truncated_before_the_shared_tensors_is_excluded_from_both() -> None:
    partial = {name: SAME[name] for name in SHARED[:3]}
    different_partial = {"t.a": "d" * 64}
    records = [
        record("process:32", probe.COMPLETE, SAME),
        record("process:16", probe.TRUNCATED, partial),
        record("thread:32", probe.TRUNCATED, different_partial),
        record("thread:16", probe.COMPLETE, SAME),
    ]
    result = probe.compare_executors(records, SHARED)
    assert result["compared"] == ["process:32", "thread:16"]
    assert result["excluded"] == ["process:16", "thread:32"]
    assert result["cost_candidates"] == ["process:32", "thread:16"]
    assert result["agreement"] is True


def test_truncated_after_the_shared_tensors_is_compared_but_never_a_cost_candidate() -> None:
    records = [record("process:32", probe.COMPLETE, SAME),
               record("thread:32", probe.TRUNCATED, SAME)]
    result = probe.compare_executors(records, SHARED)
    assert result["compared"] == ["process:32", "thread:32"]
    assert result["cost_candidates"] == ["process:32"]


def test_one_finished_configuration_is_no_agreement() -> None:
    result = probe.compare_executors([record("process:32", probe.COMPLETE, SAME)], SHARED)
    assert result["agreement"] is False


# --------------------------------------------------------------------------- slices and order


def test_stratified_targets_start_at_the_anchor_depths() -> None:
    order = probe.stratified_targets(QWEN3_32B)
    layers = []
    for name in order:
        layer = int(name.split(".")[2])
        if layer not in layers:
            layers.append(layer)
    assert layers[:10] == [0, 16, 32, 48, 63, 1, 15, 17, 31, 33]
    assert len(order) == 64 * 7 and len(set(order)) == len(order)
    first = order[:7]
    assert {name.rsplit(".", 2)[-2] for name in first} >= {"q_proj", "down_proj"}
    assert probe.stratified_targets(QWEN3_32B, exclude=order[:3])[0] == order[3]


@pytest.fixture
def tiny(tmp_path: Path) -> TinyModel:
    return write_tiny_qwen3(tmp_path / "model")


def tiny_source(tiny: TinyModel) -> Any:
    return inputs.resolve_model(tiny.model_dir, tiny.profile, tiny.pins_path).source


def targets(tiny: TinyModel) -> list[str]:
    return [name for name, spec in tiny.profile.tensor_specs().items() if spec.role is not None]


def test_probe_slice_keeps_the_source_identity(tiny: TinyModel) -> None:
    source = tiny_source(tiny)
    names = targets(tiny)[:4]
    part = probe.probe_slice(source, list(reversed(names)))
    assert [t.name for t in part.tensors] == sorted(names, key=str.encode)
    assert (part.snapshot, part.revision, part.files, part.state_anchor) == (
        source.snapshot, source.revision, source.files, source.state_anchor)
    with pytest.raises(ProbeRefused, match="tensors not in the source: x.weight"):
        probe.probe_slice(source, ["x.weight"])
    with pytest.raises(ProbeRefused, match="a tensor is named twice"):
        probe.probe_slice(source, [names[0], names[0]])


@pytest.mark.parametrize(
    ("text", "parsed"),
    [("process:32:1800", Configuration("process", 32, 1800.0)),
     ("thread:16:90.5", Configuration("thread", 16, 90.5))],
)
def test_configuration_parsing(text: str, parsed: Configuration) -> None:
    assert probe.parse_configuration(text) == parsed


@pytest.mark.parametrize("text", ["fiber:2:10", "process:0:10", "process:33:10", "process:2",
                                  "process:2:0", "process:2:inf", "process:x:10"])
def test_configuration_refusals(text: str) -> None:
    with pytest.raises(ProbeRefused, match="--configuration"):
        probe.parse_configuration(text)


# --------------------------------------------------------------------------- real runs


def _no_package_anywhere(root: Path) -> None:
    assert not [p for p in root.rglob("*") if p.name in ("package", "manifest.json")]


def test_a_real_probe_times_both_executors_and_agrees(tiny: TinyModel, tmp_path: Path) -> None:
    out = tmp_path / "probe-out"
    names = targets(tiny)
    result = probe.run_probe(
        profile=tiny.profile, model=tiny.model_dir, out=out, model_pins=tiny.pins_path,
        configurations=[Configuration("thread", 1, 600.0), Configuration("process", 3, 600.0)],
        shared=names[:4], run_id="probe-run",
    )
    assert json.loads((out / arms.PROBE_FILE).read_bytes()) == json.loads(json.dumps(result))
    _no_package_anywhere(out)
    assert not (out / probe.WORK_DIR).exists()
    thread, process = cast(list[dict[str, Any]], result["configurations"])
    assert (thread["status"], process["status"]) == (probe.COMPLETE, probe.COMPLETE)
    assert thread["shared_hashes"] == process["shared_hashes"]
    assert len(thread["shared_hashes"]) == 4
    assert len(process["tensors"]) == 4 + 2  # 2 x 3 workers, 4 of them shared
    comparison = cast(dict[str, Any], result["comparison"])
    assert comparison["agreement"] is True and comparison["cost_candidates"] == [
        "thread:1", "process:3"]
    for config in (thread, process):
        assert set(config["worker_seconds_per_million"]) == {"encode", "validate"}
        assert config["worker_seconds_per_million"]["encode"]["0"] > 0
        assert config["wall_seconds_per_million"]["validate"] > 0
        assert config["peak_rss_bytes"] > 0
        assert len(config["untouched_copy"]) == 1
        assert config["untouched_copy"][0]["seconds"] > 0
        assert [w["phase"] for w in config["warmup"]][:2] == ["encode-shared", "validate-shared"]
    workers = {pid for w in process["warmup"] for pid in w["per_worker_seconds"]}
    assert len(workers) >= 2

    # The probe times the production path: its payloads equal encode_magnitude's.
    package = tmp_path / "package"
    source = tiny_source(tiny)
    hf32_codec.encode_magnitude(source, package, profile=tiny.profile,
                                pins=load_input_pins(tiny.profile, tiny.pins_path))
    manifest = json.loads((package / "manifest.json").read_bytes())
    payload = {entry["name"]: (package / entry["payloads"][0]) for entry in manifest["tensors"]}
    decoded = {entry["name"]: entry["decoded_sha256"] for entry in manifest["tensors"]}
    for row in process["tensors"]:
        assert row["payload_sha256"] == hashlib.sha256(payload[row["name"]].read_bytes()).hexdigest()
        assert row["decoded_sha256"] == decoded[row["name"]]


def test_a_configuration_stopped_by_its_limit_is_truncated_and_excluded(
        tiny: TinyModel, tmp_path: Path) -> None:
    out = tmp_path / "probe-out"
    with pytest.raises(ProbeFailed, match="executor agreement"):
        probe.run_probe(
            profile=tiny.profile, model=tiny.model_dir, out=out, model_pins=tiny.pins_path,
            configurations=[Configuration("process", 2, 0.01), Configuration("thread", 1, 600.0)],
            shared=targets(tiny)[:4], grace_seconds=60.0,
        )
    result = json.loads((out / arms.PROBE_FILE).read_bytes())
    stopped, finished = cast(list[dict[str, Any]], result["configurations"])
    assert stopped["status"] == probe.TRUNCATED and stopped["exit_code"] == probe.TRUNCATED_EXIT_CODE
    assert finished["status"] == probe.COMPLETE
    comparison = cast(dict[str, Any], result["comparison"])
    assert comparison["excluded"] == ["process:2"] and comparison["cost_candidates"] == ["thread:1"]
    _no_package_anywhere(out)


def test_a_failing_configuration_is_recorded_then_fails_the_probe(
        tiny: TinyModel, tmp_path: Path) -> None:
    source = tiny_source(tiny)
    names = targets(tiny)
    shared = probe.probe_slice(source, names[:4])
    weights = tiny.model_dir / "model.safetensors"
    raw = bytearray(weights.read_bytes())
    tensor = shared.tensors[0]
    raw[tensor.offset + 2] ^= 0x01  # a tensor byte changes after the audit
    weights.write_bytes(bytes(raw))
    record = probe.run_configuration(Configuration("thread", 1, 600.0), tiny.profile,
                                     load_input_pins(tiny.profile, tiny.pins_path), shared, None,
                                     tmp_path / "work")
    assert record["status"] == probe.FAILED and record["exit_code"] == 1
    assert record["shared_hashes"] == {}


def test_too_few_extra_tensors_is_refused(tiny: TinyModel, tmp_path: Path) -> None:
    with pytest.raises(ProbeRefused, match="process:4 needs 4 extra tensors"):
        probe.run_probe(profile=tiny.profile, model=tiny.model_dir, out=tmp_path / "out",
                        model_pins=tiny.pins_path,
                        configurations=[Configuration("process", 4, 60.0)],
                        shared=targets(tiny)[:4])


def test_probe_needs_four_shared_tensors_before_any_work(tiny: TinyModel, tmp_path: Path) -> None:
    with pytest.raises(ProbeRefused, match="at least 4 distinct shared tensors"):
        probe.run_probe(profile=tiny.profile, model=tiny.model_dir, out=tmp_path / "out",
                        model_pins=tiny.pins_path,
                        configurations=[Configuration("thread", 1, 60.0)],
                        shared=targets(tiny)[:3])
    lines = (tmp_path / "out" / "status.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["ok"] for line in lines] == [None, False]


def test_probe_failed_after_writing_probe_json(tiny: TinyModel, tmp_path: Path,
                                               monkeypatch: pytest.MonkeyPatch) -> None:
    def failed(*args: object, **kwargs: object) -> dict[str, object]:
        work = args[5]
        assert isinstance(work, Path)
        work.mkdir(parents=True)
        return {"label": "thread:1", "status": probe.FAILED, "shared_hashes": {}}

    monkeypatch.setattr(probe, "run_configuration", failed)
    out = tmp_path / "out"
    with pytest.raises(ProbeFailed, match="configurations failed: thread:1"):
        probe.run_probe(profile=tiny.profile, model=tiny.model_dir, out=out,
                        model_pins=tiny.pins_path,
                        configurations=[Configuration("thread", 1, 60.0)],
                        shared=targets(tiny)[:4])
    assert json.loads((out / arms.PROBE_FILE).read_bytes())["configurations"][0]["status"] == (
        probe.FAILED)


# --------------------------------------------------------------------------- isolation


def test_probe_never_calls_the_package_writers() -> None:
    tree = ast.parse((REPO_ROOT / "cloudrun" / "probe.py").read_text(encoding="utf-8"))
    names = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)} | {
        node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    assert not names & {"encode_magnitude", "validate_magnitude", "_fold", "encode_hqq",
                        "validate_hqq", "publish"}
    assert {"_encode_tensor", "_validate_tensor", "_run"} <= names


def test_the_command_line_offers_registered_profiles_only(
        capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(
            ["probe", "--arm", "magnitude", "--profile", "test-tiny-qwen3", "--inputs", "model=m",
             "--out", str(tmp_path / "out"), "--configuration", "process:32:60", "--shared", *SHARED])
    assert "invalid choice: 'test-tiny-qwen3'" in capsys.readouterr().err


def test_run_command_maps_the_arguments(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    seen: list[dict[str, object]] = []

    def capture(**kwargs: object) -> dict[str, object]:
        seen.append(kwargs)
        return {}

    monkeypatch.setattr(probe, "run_probe", capture)
    args = cli.build_parser().parse_args(
        ["probe", "--arm", "magnitude", "--profile", "qwen3-32b", "--inputs", "model=m",
         "--out", str(tmp_path / "out"), "--configuration", "process:32:600", "--configuration", "thread:16:300",
         "--shared", *SHARED, "--run-id", "r", "--cgroup-root", str(tmp_path / "cgroup")])
    assert probe.run_command(args) == 0
    [call] = seen
    assert call["profile"] is QWEN3_32B and call["model"] == Path("m")
    assert call["configurations"] == [Configuration("process", 32, 600.0),
                                      Configuration("thread", 16, 300.0)]
    assert call["shared"] == list(SHARED) and call["extra"] == [] and call["run_id"] == "r"
    assert call["cgroup_root"] == tmp_path / "cgroup"
    bad = cli.build_parser().parse_args(
        ["probe", "--arm", "magnitude", "--profile", "qwen3-32b", "--inputs", "model=m",
         "reference=r", "--out", str(tmp_path / "out"), "--configuration", "thread:1:60", "--shared", *SHARED])
    with pytest.raises(ProbeRefused, match="takes --inputs model=<dir> only"):
        probe.run_command(bad)


def test_probe_entry_checks_the_registered_profile(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import dataclasses

    monkeypatch.setattr(probe, "profile_named", lambda name: dataclasses.replace(QWEN3_32B))
    args = cli.build_parser().parse_args(
        ["probe", "--arm", "magnitude", "--profile", "qwen3-32b", "--inputs", "model=m",
         "--out", str(tmp_path / "out"), "--configuration", "thread:1:60", "--shared", *SHARED])
    with pytest.raises(stages.StageRefused, match="is not a registered profile object"):
        probe.run_command(args)


@pytest.mark.parametrize("fault", ["missing-bootstrap", "malformed-bootstrap", "inputs"])
def test_probe_preparation_refusals_publish_status(tmp_path: Path, fault: str) -> None:
    out, mount = tmp_path / "out", tmp_path / "mount"
    mount.mkdir()
    args = [sys.executable, "-m", "cloudrun", "probe", "--arm", "magnitude", "--profile",
            "qwen3-0.6b", "--inputs", "malformed" if fault == "inputs" else "model=m",
            "--out", str(out), "--publish-to", str(mount), "--configuration", "thread:1:60",
            "--shared", *SHARED]
    if "bootstrap" in fault:
        path = tmp_path / "bootstrap.json"
        if fault == "malformed-bootstrap":
            path.write_text("{", encoding="utf-8")
        args += ["--bootstrap-record", str(path)]
    else:
        path = tmp_path / "bootstrap.json"
        path.write_text(json.dumps(dict.fromkeys(runtime.BOOTSTRAP_RECORD_KEYS)))
        args += ["--bootstrap-record", str(path)]
    run = subprocess.run(args, capture_output=True, text=True, check=False, timeout=60)
    assert run.returncode == 1, run.stdout + run.stderr
    assert (mount / "failed-status.jsonl").is_file(), "probe refusals must publish an end record"
    lines = [json.loads(line) for line in (mount / "failed-status.jsonl").read_text().splitlines()]
    assert [line["ok"] for line in lines] == [None, False]
    expected = {"missing-bootstrap": ("FileNotFoundError", None),
                "malformed-bootstrap": ("JSONDecodeError", None),
                "inputs": ("StageRefused", "inputs-syntax")}
    assert (lines[-1]["error_type"], lines[-1]["refusal_id"]) == expected[fault], (
        "probe preparation must report the named fault")


def test_incomplete_timing_record_is_not_read(tmp_path: Path) -> None:
    folder = tmp_path / "shared" / "timings"
    folder.mkdir(parents=True)
    (folder / "encode-shared-000.json.tmp").write_text('{"name":')
    assert probe._timing_records(tmp_path) == []


def test_atomic_timing_commit_survives_interrupted_write(tmp_path: Path,
                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    def interrupted(*args: object) -> None:
        raise TimeoutError("timeout during a record write")
    monkeypatch.setattr(os, "fsync", interrupted)
    target = tmp_path / "timing.json"
    with pytest.raises(TimeoutError, match="timeout during a record write"):
        probe.atomic_record(target, {"name": "tensor"})
    assert not target.exists()
    assert target.with_name(target.name + ".tmp").exists()


def _finished_configuration(*args: Any, **kwargs: Any) -> dict[str, object]:
    args[5].mkdir(parents=True)
    shared = args[3]
    return record(args[0].label, probe.COMPLETE, {tensor.name: "a" * 64
                                               for tensor in shared.tensors})


def test_no_agreement_is_nonzero_and_publishes_probe_evidence(
    tiny: TinyModel, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(probe, "run_configuration", _finished_configuration)
    out, mount = tmp_path / "out", tmp_path / "mount"
    mount.mkdir()
    with pytest.raises(ProbeFailed, match="executor agreement") as error:
        probe.run_probe(profile=tiny.profile, model=tiny.model_dir, out=out,
                        model_pins=tiny.pins_path, configurations=[Configuration("thread", 1, 60)],
                        shared=targets(tiny)[:4], publish_to=mount)
    assert error.value.refusal_id == "probe-no-agreement", "no agreement has a distinct refusal"
    assert json.loads((mount / "failed-probe.json").read_bytes())["comparison"]["agreement"] is False
    assert json.loads((mount / "failed-status.jsonl").read_text().splitlines()[-1])["ok"] is False
    assert (out / "probe-configuration-00.json").is_file()
    receipt = json.loads((mount / arms.FAILURE_RECORD).read_bytes())
    row = next(row for row in receipt["files"] if row["path"] == arms.FAILED_PROBE_FILE)
    raw = (mount / arms.FAILED_PROBE_FILE).read_bytes()
    assert raw == (out / arms.PROBE_FILE).read_bytes(), "failed probe bytes are unchanged"
    assert row["sha256"] == hashlib.sha256(raw).hexdigest(), "failed probe is receipt-bound"


def test_default_selection_measures_copy_outside_two_n_projections(
    tiny: TinyModel, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[tuple[int, int]] = []
    def capture(*args: Any, **kwargs: Any) -> dict[str, object]:
        projections = len(args[3].tensors) + (len(args[4].tensors) if args[4] else 0)
        copies = kwargs["untouched"].tensors
        assert all(tensor.role is None for tensor in copies)
        seen.append((projections, len(copies)))
        return _finished_configuration(*args, **kwargs)
    monkeypatch.setattr(probe, "run_configuration", capture)
    probe.run_probe(profile=tiny.profile, model=tiny.model_dir, out=tmp_path / "out",
                    model_pins=tiny.pins_path,
                    configurations=[Configuration("thread", 3, 60), Configuration("thread", 1, 60)],
                    shared=targets(tiny)[:4])
    assert seen == [(6, 1), (4, 1)]


def test_each_configuration_is_committed_before_the_next_starts(
    tiny: TinyModel, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    out = tmp_path / "out"
    calls: list[str] = []
    def configuration(*args: Any, **kwargs: Any) -> dict[str, object]:
        if calls:
            first = json.loads((out / "probe-configuration-00.json").read_bytes())
            partial = json.loads((out / arms.PROBE_FILE).read_bytes())
            assert partial["configurations"] == [first], "completed configurations must survive"
        calls.append(args[0].label)
        return _finished_configuration(*args, **kwargs)
    monkeypatch.setattr(probe, "run_configuration", configuration)
    probe.run_probe(profile=tiny.profile, model=tiny.model_dir, out=out,
                    model_pins=tiny.pins_path, shared=targets(tiny)[:4],
                    configurations=[Configuration("thread", 1, 60), Configuration("thread", 2, 60)])
    assert calls == ["thread:1", "thread:2"]


def test_untouched_copy_is_excluded_from_projection_costs(tiny: TinyModel, tmp_path: Path) -> None:
    source = probe.probe_slice(tiny_source(tiny), targets(tiny)[:4])
    for number, part, role, seconds, numel in [(0, "shared", "q_proj", 2.0, 10),
                                               (1, "copy", None, 100.0, 20)]:
        folder = tmp_path / part / "timings"
        folder.mkdir(parents=True)
        phase = "encode-" + part
        probe.atomic_record(tmp_path / f"run-{number:02d}.json", {"phase": phase, "start_wall": 0})
        probe.atomic_record(folder / "task.json", dict(phase=phase, name=source.tensors[0].name,
            seconds=seconds, numel=numel, role=role, start_wall=0, end_wall=seconds, pid=1,
            payload_sha256="a" * 64, decoded_sha256="b" * 64))
    result = probe.summarize(tmp_path, Configuration("thread", 1, 60), probe.COMPLETE, source)
    assert result["wall_seconds_per_million"]["encode"] == 200_000.0  # type: ignore[index]
    assert len(result["tensors"]) == 1  # type: ignore[arg-type]
    assert result["untouched_copy"][0]["seconds"] == 100  # type: ignore[index]


def test_process_tree_stop_has_one_bounded_wait(tmp_path: Path,
                                              monkeypatch: pytest.MonkeyPatch) -> None:
    class Member:
        pid = 123
        info = {"status": psutil.STATUS_RUNNING}
        def is_running(self) -> bool:
            return True
        def kill(self) -> None:
            time.sleep(0.8)
    member = Member()
    monkeypatch.setattr(probe, "process_members", lambda root: [member])
    monkeypatch.setattr(psutil, "wait_procs", lambda members, timeout: ([], members))
    monkeypatch.setattr(psutil, "process_iter", lambda *args, **kwargs: iter([member]))
    begin = time.monotonic()
    with pytest.raises(ProbeFailed, match="did not stop within the grace budget"):
        probe.stop_process_tree(123, timeout=0.05)
    assert time.monotonic() - begin < 0.5, "tree-stop wait must honor its shared deadline"


def test_probe_success_publishes_exclusively(tiny: TinyModel, tmp_path: Path,
                                            monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(probe, "run_configuration", _finished_configuration)
    mount = tmp_path / "mount"
    mount.mkdir()
    kwargs: dict[str, Any] = dict(profile=tiny.profile, model=tiny.model_dir,
        model_pins=tiny.pins_path,
        configurations=[Configuration("thread", 1, 60), Configuration("thread", 2, 60)],
        shared=targets(tiny)[:4], publish_to=mount)
    probe.run_probe(out=tmp_path / "out", **kwargs)
    assert json.loads((mount / "publish-end.json").read_bytes())["ok"] is True
    original = (mount / "probe.json").read_bytes()
    with pytest.raises(FileExistsError):
        probe.run_probe(out=tmp_path / "again", **kwargs)
    assert (mount / "probe.json").read_bytes() == original


def test_parent_fallback_kills_a_surviving_grandchild(tmp_path: Path) -> None:
    pidfile = tmp_path / "grandchild.pid"
    program = ("import subprocess,sys,time; from pathlib import Path; "
               "p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(120)']); "
               "Path(sys.argv[1]).write_text(str(p.pid)); time.sleep(120)")
    parent = subprocess.Popen([sys.executable, "-c", program, str(pidfile)])
    try:
        deadline = time.monotonic() + 20
        while not pidfile.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert pidfile.exists()
        child = psutil.Process(int(pidfile.read_text()))
        probe.stop_process_tree(parent.pid, timeout=5)
        parent.wait(timeout=5)
        assert not child.is_running() or child.status() == psutil.STATUS_ZOMBIE
    finally:
        if parent.poll() is None:
            parent.kill()
            parent.wait(timeout=5)
        if pidfile.exists() and psutil.pid_exists(int(pidfile.read_text())):
            from contextlib import suppress
            surviving = psutil.Process(int(pidfile.read_text()))
            with suppress(psutil.NoSuchProcess):
                descendants = surviving.children(recursive=True)
                for member in reversed([surviving, *descendants]):
                    with suppress(psutil.NoSuchProcess):
                        member.kill()
                psutil.wait_procs([surviving, *descendants], timeout=5)


@pytest.mark.parametrize("known_direct", [False, True], ids=["root-only", "known-direct"])
def test_tree_stop_leaves_direct_child_wait_to_its_owner(
    known_direct: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    parent = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    children = [parent]
    if known_direct:
        # A retained member may now be a direct child (for example after reparenting).
        # Both handles here belong to the test; neither may be reaped by psutil.
        children.append(subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"]))
    waited: list[int] = []
    actual_wait = psutil.wait_procs
    def observe(members: list[Any], **kwargs: Any) -> Any:
        waited.extend(p.pid for p in members)
        return actual_wait(members, **kwargs)
    monkeypatch.setattr(psutil, "wait_procs", observe)
    try:
        probe.stop_process_tree(parent.pid, timeout=5,
                                known=[psutil.Process(p.pid) for p in children[1:]])
        codes = [p.wait(timeout=5) for p in children]
        assert not set(waited).intersection(p.pid for p in children), "psutil must never wait on a direct child"
        assert all(code != 0 for code in codes), "the owner's Popen must retain the killed child's return code"
    finally:
        for child in children:
            if child.poll() is None:
                child.kill()
                child.wait(timeout=5)


def test_tree_stop_preserves_multiprocessing_child_exit() -> None:
    from multiprocessing.connection import wait as wait_for_exit

    child = multiprocessing.get_context("spawn").Process(target=time.sleep, args=(120,))
    child.start()
    try:
        probe.stop_process_tree(cast(int, child.pid), timeout=5)
        assert wait_for_exit([child.sentinel], timeout=5), "the killed child's sentinel must be ready"
        child.join(0)
        assert not child.is_alive(), "tree-stop must leave multiprocessing exit status to its owner"
        assert child.exitcode is not None
    finally:
        if not wait_for_exit([child.sentinel], timeout=0):
            child.kill()
        child.join(5)
        if child.exitcode is not None:
            child.close()


@pytest.mark.parametrize("ended", ["missing", "zombie"])
def test_tree_stop_checks_only_its_members(ended: str, monkeypatch: pytest.MonkeyPatch) -> None:
    class Member:
        pid = 123
        def ppid(self) -> int:
            return os.getpid() + 1
        def is_running(self) -> bool:
            return True
        def kill(self) -> None:
            pass
        def status(self) -> str:
            if ended == "missing":
                raise psutil.NoSuchProcess(self.pid)
            return str(psutil.STATUS_ZOMBIE)
    member = Member()
    monkeypatch.setattr(probe, "process_members", lambda root: [member])
    monkeypatch.setattr(psutil, "wait_procs", lambda members, timeout: ([], members))
    def host_scan(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("tree-stop liveness checks must not scan unrelated host processes")
    monkeypatch.setattr(psutil, "process_iter", host_scan)
    probe.stop_process_tree(456, timeout=0.1)


@pytest.mark.parametrize("state", ["running", "denied"])
def test_tree_stop_refuses_a_live_or_unreadable_member(
    state: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Member:
        pid = 123
        def ppid(self) -> int:
            return os.getpid() + 1
        def is_running(self) -> bool:
            return True
        def kill(self) -> None:
            pass
        def status(self) -> str:
            if state == "denied":
                raise psutil.AccessDenied(self.pid)
            return str(psutil.STATUS_RUNNING)
    member = Member()
    monkeypatch.setattr(probe, "process_members", lambda root: [member])
    monkeypatch.setattr(psutil, "wait_procs", lambda members, timeout: ([], members))
    expected = ProbeFailed if state == "running" else psutil.AccessDenied
    with pytest.raises(expected):
        probe.stop_process_tree(456, timeout=0.1)


def test_stopped_configuration_uses_sentinel_and_next_configuration_runs(
    tiny: TinyModel, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The real child's exit handle is ready but cached liveness stays stale, as after
    # another waiter reaps it on Linux. Inject that stale read on either host.
    context = multiprocessing.get_context("spawn")
    monkeypatch.setattr(type(context.Process()), "is_alive", lambda self: True)
    monkeypatch.setattr(probe, "sample_rss", lambda *args: 86)
    monkeypatch.setattr(watchdog, "memory_budget", lambda root: (100, 100, "host", None))
    source = probe.probe_slice(tiny_source(tiny), targets(tiny)[:4])
    outcomes, errors = [], []
    for workers in (1, 2):
        try:
            result = probe.run_configuration(Configuration("thread", workers, 60), tiny.profile,
                {}, source, None, tmp_path / str(workers), grace_seconds=5)
            outcomes.append(result["status"])
        except ProbeFailed as error:
            errors.append(str(error))
    assert not errors, "a stopped child's ready sentinel must permit the next configuration"
    assert outcomes == [probe.ABORTED_RSS, probe.ABORTED_RSS]


def test_configuration_that_ignores_stop_is_still_refused(
    tiny: TinyModel, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    context = multiprocessing.get_context("spawn")
    constructor = context.Process
    children: list[Any] = []
    def process(**kwargs: Any) -> Any:
        child = constructor(**kwargs)
        children.append(child)
        return child
    monkeypatch.setattr(context, "Process", process)
    monkeypatch.setattr(probe, "stop_process_tree", lambda *args, **kwargs: None)
    monkeypatch.setattr(probe, "sample_rss", lambda *args: 86)
    monkeypatch.setattr(watchdog, "memory_budget", lambda root: (100, 100, "host", None))
    try:
        with pytest.raises(ProbeFailed, match="configuration process did not stop within the grace budget"):
            probe.run_configuration(Configuration("thread", 1, 60), tiny.profile, {},
                probe.probe_slice(tiny_source(tiny), targets(tiny)[:4]), None, tmp_path / "work",
                grace_seconds=0.05)
    finally:
        for child in children:
            child.kill()
            child.join(5)


def test_probe_rss_breach_is_recorded_and_next_configuration_runs(
    tiny: TinyModel, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cloudrun import watchdog
    root = tmp_path / "cgroup"
    root.mkdir()
    (root / "memory.max").write_text("100")
    (root / "memory.stat").write_text("file 0\nshmem 0\nfile_dirty 0\nfile_writeback 0\n")
    usage = root / "memory.current"
    usage.write_text("86")
    actual = probe.run_configuration
    source = tiny_source(tiny)
    baseline = actual(Configuration("thread", 1, 60), tiny.profile,
        load_input_pins(tiny.profile, tiny.pins_path), probe.probe_slice(source, targets(tiny)[:4]),
        None, tmp_path / "baseline")
    calls = 0
    def configuration(*args: Any, **kwargs: Any) -> dict[str, object]:
        nonlocal calls
        calls += 1
        # Exercise the real abort once; completed successors isolate the parent's continuation.
        measured = actual(*args, **kwargs) if calls == 1 else _finished_configuration(*args, **kwargs)
        if calls != 1:
            measured["shared_hashes"] = baseline["shared_hashes"]
        usage.write_text("1")
        return measured
    monkeypatch.setattr(probe, "run_configuration", configuration)
    out = tmp_path / "out"
    try:
        result = probe.run_probe(profile=tiny.profile, model=tiny.model_dir, out=out,
            model_pins=tiny.pins_path, shared=targets(tiny)[:4], cgroup_root=root,
            configurations=[Configuration("thread", 1, 60), Configuration("thread", 2, 60),
                            Configuration("thread", 3, 60)])
    except ProbeFailed:
        # A continuation defect must fail the assertion below, rather than die on no agreement.
        result = json.loads((out / arms.PROBE_FILE).read_bytes())
    records = cast(list[dict[str, Any]], result["configurations"])
    assert [r["status"] for r in records] == [probe.ABORTED_RSS, probe.COMPLETE, probe.COMPLETE], (
        "RSS breach must abort once and continue to successors")
    assert records[0]["effective_ram_bytes"] == watchdog.total_ram(root) == 100, "probe uses effective RAM"
    assert records[0]["memory_source"] == "cgroup-v2"
    assert records[0]["tensors"] == [], "RSS refusal must stop work before the first task"
    assert records[0]["peak_compared_memory_bytes"] == 86, "probe records compared memory peak"
    assert result["comparison"]["cost_candidates"] == ["thread:2", "thread:3"]  # type: ignore[index]


def test_child_error_identity_reaches_published_probe_status(
    tiny: TinyModel, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from quantlab.hf32_contract import HF32Error
    resolved = inputs.resolve_model(tiny.model_dir, tiny.profile, tiny.pins_path)
    weight = tiny.model_dir / "model.safetensors"
    raw = bytearray(weight.read_bytes())
    raw[resolved.source.tensors[0].offset] ^= 1
    weight.write_bytes(raw)
    monkeypatch.setattr(inputs, "resolve_model", lambda *args: resolved)
    out, mount = tmp_path / "out", tmp_path / "mount"
    mount.mkdir()
    with pytest.raises(HF32Error) as failure:
        probe.run_probe(profile=tiny.profile, model=tiny.model_dir, out=out,
            model_pins=tiny.pins_path, shared=targets(tiny)[:4], publish_to=mount,
            configurations=[Configuration("thread", 1, 60)])
    end = json.loads((mount / "failed-status.jsonl").read_text().splitlines()[-1])
    assert end["error_type"] == "HF32Error"
    assert end["error_code"] == failure.value.code.value
    assert end["error_check"] == failure.value.check.value
    records = json.loads((mount / "failed-probe.json").read_bytes())["configurations"]
    assert all(r["error_fields"]["error_type"] == "HF32Error" for r in records)


def test_configuration_waits_for_the_initial_memory_sample(tiny: TinyModel, tmp_path: Path,
                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    import threading
    start_signal, entered = threading.Event(), threading.Event()
    monkeypatch.setattr(probe, "configuration_body", lambda *args: entered.set())
    work = tmp_path / "work"
    work.mkdir()
    child = threading.Thread(target=probe.configuration_child,
        args=(Configuration("thread", 1, 60), tiny.profile, {}, tiny_source(tiny), None,
              work, None, None, start_signal))
    child.start()
    try:
        assert not entered.wait(0.05), "configuration must wait for its initial RSS sample"
    finally:
        start_signal.set()
        child.join(5)
    assert not child.is_alive() and entered.is_set()


def test_rss_abort_never_signals_a_dead_child(tiny: TinyModel, tmp_path: Path,
                                             monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from cloudrun import watchdog
    state = {"alive": True, "stopped": False}
    exit_receiver, exit_sender = multiprocessing.get_context("spawn").Pipe(duplex=False)
    def set_signal() -> None:
        assert not state["stopped"], "cleanup must not acquire a killed child's event lock"
    process = SimpleNamespace(pid=123, exitcode=-9, sentinel=exit_receiver, start=lambda: None,
        is_alive=lambda: state["alive"], join=lambda timeout: None)
    connection = SimpleNamespace(close=lambda: None, poll=lambda: False)
    context = SimpleNamespace(Pipe=lambda **kwargs: (connection, connection),
        Event=lambda: SimpleNamespace(set=set_signal), Process=lambda **kwargs: process)
    monkeypatch.setattr(multiprocessing, "get_context", lambda mode: context)
    monkeypatch.setattr(probe, "sample_rss", lambda *args: 86)
    monkeypatch.setattr(watchdog, "total_ram", lambda root: 100)
    monkeypatch.setattr(watchdog, "memory_budget", lambda root: (100, 100, "host", None))
    def stop(*args: Any, **kwargs: Any) -> None:
        state.update(alive=False, stopped=True)
        exit_sender.close()
    monkeypatch.setattr(probe, "stop_process_tree", stop)
    try:
        result = probe.run_configuration(Configuration("thread", 1, 60), tiny.profile, {},
            probe.probe_slice(tiny_source(tiny), targets(tiny)[:4]), None, tmp_path / "work")
    finally:
        exit_sender.close()
        exit_receiver.close()
    assert result["status"] == probe.ABORTED_RSS and state["stopped"]


@pytest.mark.parametrize("version", ["v1", "v2"])
@pytest.mark.parametrize("kind,dirty,writeback,compared", [
    ("clean", 0, 0, 50), ("dirty", 850, 0, 900), ("writeback", 0, 850, 900),
])
def test_probe_uses_shared_clean_cache_rule(tiny: TinyModel, tmp_path: Path,
                                          monkeypatch: pytest.MonkeyPatch, version: str,
                                          kind: str, dirty: int, writeback: int, compared: int) -> None:
    root = tmp_path / "controller"
    root.mkdir()
    limit, usage = (("memory.max", "memory.current") if version == "v2" else
                    ("memory.limit_in_bytes", "memory.usage_in_bytes"))
    names = (("file", "shmem", "file_dirty", "file_writeback") if version == "v2" else
             ("total_cache", "total_shmem", "total_dirty", "total_writeback"))
    (root / limit).write_text("1000")
    (root / usage).write_text("950")
    (root / "memory.stat").write_text("".join(f"{name} {value}\n" for name, value in
        zip(names, (900, 0, dirty, writeback), strict=True)))
    calls: list[Path | None] = []
    actual = watchdog.memory_sample
    def sample(path: Path | None, rss: int | None) -> watchdog.MemorySample:
        calls.append(path)
        return actual(path, rss)
    monkeypatch.setattr(watchdog, "memory_sample", sample)
    result = probe.run_configuration(Configuration("thread", 1, 60), tiny.profile,
        load_input_pins(tiny.profile, tiny.pins_path),
        probe.probe_slice(tiny_source(tiny), targets(tiny)[:4]), None, tmp_path / "work",
        cgroup_root=root)
    assert calls and all(path == root / usage for path in calls), "probe calls shared memory rule"
    assert result["peak_compared_memory_bytes"] == compared, "probe peak uses clean-cache rule"
    assert result["status"] == (probe.COMPLETE if kind == "clean" else probe.ABORTED_RSS), (
        "probe clean-cache decision matches watchdog")


def test_child_error_is_sent_before_a_failed_result_write(tiny: TinyModel, tmp_path: Path,
                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    original = RuntimeError("child work failed")
    sent: list[object] = []
    order: list[list[object]] = []
    class Sender:
        def send(self, error: object) -> None:
            sent.append(error)
        def close(self) -> None:
            pass
    def fail(*args: object) -> None:
        raise original
    def write(*args: object) -> None:
        order.append(list(sent))
        raise OSError("child result disk full")
    monkeypatch.setattr(probe, "configuration_body", fail)
    monkeypatch.setattr(probe, "atomic_record", write)
    caught: BaseException | None = None
    try:
        probe.configuration_child(Configuration("thread", 1, 60), tiny.profile, {},
            tiny_source(tiny), None, tmp_path, errors=cast(Any, Sender()))
    except BaseException as error:
        caught = error
    assert caught is original, "result write preserves child work exception"
    assert sent == [original] and order == [[original]], "child error sent before result write"


def test_probe_cli_success_publishes_tiny_model(tiny: TinyModel, tmp_path: Path) -> None:
    import dataclasses

    hooks, mount = tmp_path / "hooks", tmp_path / "mount"
    hooks.mkdir()
    mount.mkdir()
    hook = f'''
from cloudrun import inputs, probe, stages
from quantlab.hf32_contract import Profile
profile = Profile(**{dataclasses.asdict(tiny.profile)!r})
probe.profile_named = lambda name: profile
stages.check_registered = lambda value: value
resolve, pins = inputs.resolve_model, probe.load_input_pins
inputs.resolve_model = lambda model, profile, model_pins=None: resolve(model, profile, {str(tiny.pins_path)!r})
probe.load_input_pins = lambda profile, model_pins=None: pins(profile, {str(tiny.pins_path)!r})
'''
    # The production parser still receives a registered name. Only the tiny fixture binding
    # crosses the registration boundary; all configurations and mount publication run for real.
    hook = "from pathlib import Path\n" + hook.replace(repr(str(tiny.pins_path)),
                                                        f"Path({str(tiny.pins_path)!r})")
    (hooks / "sitecustomize.py").write_text(hook)
    env = {**os.environ, "PYTHONPATH": os.pathsep.join((str(hooks), str(REPO_ROOT)))}
    result = subprocess.run([sys.executable, "-m", "cloudrun", "probe", "--arm", "magnitude",
        "--profile", "qwen3-0.6b", "--inputs", f"model={tiny.model_dir}",
        "--out", str(tmp_path / "out"), "--publish-to", str(mount), "--run-id", "cli-probe",
        "--configuration", "thread:1:60", "--configuration", "thread:2:60",
        "--shared", *targets(tiny)[:4]], capture_output=True, text=True, timeout=120, env=env)
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads((mount / arms.PROBE_FILE).read_bytes())["comparison"]["agreement"] is True
    assert json.loads((mount / arms.PUBLISH_RECORD).read_bytes())["rehashed_from_mount"] is True
    assert json.loads((mount / arms.TERMINAL_FILE).read_bytes())["ok"] is True


def test_probe_uses_watchdog_grace_budget() -> None:
    import inspect

    assert not hasattr(probe, "GRACE_SECONDS"), "probe must not own a second grace value"
    assert inspect.signature(probe.run_configuration).parameters["grace_seconds"].default == watchdog.GRACE_SECONDS
    assert inspect.signature(probe.run_probe).parameters["grace_seconds"].default == watchdog.GRACE_SECONDS


def test_probe_and_publish_refusal_classes_have_fixed_ids() -> None:
    from cloudrun.publish import PublishRefused

    assert getattr(ProbeRefused("x"), "refusal_id", None) == "probe-refused", "probe refusal id"
    assert getattr(ProbeFailed("x"), "refusal_id", None) == "probe-failed", "probe failure id"
    assert getattr(PublishRefused("x"), "refusal_id", None) == "publish-refused", "publish refusal id"
