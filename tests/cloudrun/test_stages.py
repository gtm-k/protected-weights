"""``cloudrun.stages``: request rules, RU-A obligations, and the synthetic four-arm run.

The synthetic run uses a test-only profile (a genuine one-layer Qwen3 snapshot with a byte-level
tokenizer, ``tests/cloudrun/test_inputs.py``) and takes every arm through the two job shapes:
``encode validate publish`` into a temp "mount", then ``decode score publish`` reading that
prefix as ``--inputs input-run=<dir>``. The decoders run as real subprocesses with the profile
name last (RU-A F6); because ``profile_named`` refuses a test-only profile, the child first binds
this one profile name in the decoder's hash-loaded contract, then calls the decoder's ``main()``.

HQQ encode and decode need ``cuda:0``: those cases are device-bound. With
``CLOUDRUN_REQUIRE_A4500=1`` (the gate run) a missing RTX A4500 fails them instead of skipping;
the reference files come from ``QUANTLAB_ARTIFACTS_ROOT``, and under the same flag a missing
artifacts root fails too.
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import gc
import hashlib
import json
import os
import shutil
import signal
import struct
import subprocess
import sys
import time
from collections.abc import Iterator
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch

from cloudrun import arms, cli, runtime, stages, status, watchdog
from cloudrun.stages import StageRefused, StageRequest
from quantlab import hf32_codec
from quantlab.hf32_contract import PROFILES, QWEN3_06B, QWEN3_32B, Arm, Check, HF32Error
from quantlab.hf32_source import SourceTensor
from scripts.export_vendor import regular_files
from tests.cloudrun import conftest as cloudrun_gate
from tests.cloudrun.support import REPO_ROOT, run_python
from tests.cloudrun.test_inputs import ARTIFACTS, write_datasets, write_tiny_qwen3
from tests.hf32.support import synthetic_profile

REQUIRE_A4500 = "CLOUDRUN_REQUIRE_A4500"
REAL_ENCODE_TENSOR = hf32_codec._encode_tensor
DECODER_SHIM = r'''
"""Run a standalone decoder's main() with one test-only profile name bound (P6 tests only)."""
import importlib.util, json, sys
profile_json, script, *rest = sys.argv[1:]
spec = importlib.util.spec_from_file_location("_p6_decoder_under_test", script)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
fields = json.loads(open(profile_json, encoding="utf-8").read())
bound = module.C.Profile(**fields)
lookup = module.C.profile_named
module.C.profile_named = lambda name: bound if name == bound.name else lookup(name)
sys.argv = [script, *rest]
module.main()
'''


def gate_run() -> bool:
    return cloudrun_gate._state.enabled


def a4500() -> str:
    """``cuda:0`` on the RTX A4500; the gate run fails without it, other runs skip."""
    if not torch.cuda.is_available():
        if gate_run():
            pytest.fail("CUDA is not available, and this gate run requires the RTX A4500")
        pytest.skip("CUDA is not available")
    name = torch.cuda.get_device_name(0)
    if gate_run() and "A4500" not in name:
        pytest.fail(f"this gate run requires the RTX A4500, found {name}")
    print(f"CUDA device: {name}; torch {torch.__version__}; CUDA {torch.version.cuda}")
    return "cuda:0"


@pytest.fixture(autouse=True)
def _restore_torch_state() -> Iterator[None]:
    """Stages set process-wide determinism flags; release CUDA memory the HQQ cases used."""
    saved = (torch.are_deterministic_algorithms_enabled(),
             torch.is_deterministic_algorithms_warn_only_enabled(),
             torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic,
             torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
             os.environ.get("CUBLAS_WORKSPACE_CONFIG"))
    yield
    torch.use_deterministic_algorithms(saved[0], warn_only=saved[1])
    torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = saved[2], saved[3]
    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = saved[4], saved[5]
    if saved[6] is None:
        os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
    else:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = saved[6]
    if torch.cuda.is_initialized():  # type: ignore[no-untyped-call]  # unannotated in torch
        gc.collect()
        torch._C._cuda_clearCublasWorkspaces()
        torch.cuda.empty_cache()


@pytest.fixture
def world(tmp_path: Path) -> SimpleNamespace:
    """The tiny Qwen3 snapshot, synthetic datasets and a copy of the reference files."""
    reference = ARTIFACTS / "reference"
    if not reference.is_dir():
        if gate_run():
            pytest.fail("the gate run requires the artifacts root (reference files)")
        pytest.skip("artifacts root absent")
    tiny = write_tiny_qwen3(tmp_path / "model")
    data = write_datasets(tmp_path / "data")
    ref = tmp_path / "reference"
    shutil.copytree(reference, ref)
    profile_json = tmp_path / "profile.json"
    profile_json.write_text(json.dumps(dataclasses.asdict(tiny.profile)), encoding="utf-8")
    shim = tmp_path / "decoder_shim.py"
    shim.write_text(DECODER_SHIM, encoding="utf-8")
    return SimpleNamespace(tiny=tiny, data=data, ref=ref,
                           prefix=(sys.executable, "-I", "-B", str(shim), str(profile_json)))


def make_request(world: SimpleNamespace, arm: Arm, chain: tuple[str, ...], out: Path,
                 **changes: Any) -> StageRequest:
    fields: dict[str, Any] = {
        "stages": chain,
        "arm": arm,
        "profile": world.tiny.profile,
        "mode": "dev",
        "run_id": "fixture-run",
        "out": out,
        "inputs": {"model": world.tiny.model_dir, "wikitext": world.data.roots["wikitext"],
                   "arc": world.data.roots["arc"], "reference": world.ref},
        "data_layout": world.data.layout,
        "device": "cpu",
        "model_pins": world.tiny.pins_path,
        "dataset_pins": world.data.pins_path,
        "dataset_pins_sha256": world.data.pins_sha256,
        "decoder_prefix": world.prefix,
    }
    fields.update(changes)
    return StageRequest(**fields)


def status_lines(out: Path) -> list[dict[str, Any]]:
    path = out / status.STATUS_FILE
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_grace_uses_chain_publisher_when_threads_are_refused(tmp_path: Path,
                                                           monkeypatch: pytest.MonkeyPatch) -> None:
    import threading

    out, mount = tmp_path / "out", tmp_path / "mount"
    mount.mkdir()
    exits: list[int] = []
    published_at_exit: list[bool] = []
    def exited(code: int) -> None:
        exits.append(code)
        published_at_exit.append((mount / arms.FAILURE_NAMES[arms.STATUS_FILE]).is_file())
    real_dog = watchdog.Watchdog
    def dog(*args: Any, **kwargs: Any) -> watchdog.Watchdog:
        return real_dog(*args, **kwargs, ram_bytes=1000, rss=lambda: 0, disk=lambda: 0,
                         grace_seconds=1, kill=lambda: 0, exit_process=exited)
    def refuse(*args: object, **kwargs: object) -> None:
        raise RuntimeError("no more threads")
    def work(chain: stages.Chain, first: bool) -> None:
        monkeypatch.setattr(threading.Thread, "start", refuse)
        assert chain.dog is not None
        chain.dog.abort("rss 999 bytes passed limit")
    monkeypatch.setattr(watchdog, "Watchdog", dog)
    monkeypatch.setattr(stages, "STAGES", {**stages.STAGES, "encode": work})
    caught: BaseException | None = None
    try:
        stages.run_chain(plain_request(stages=("encode", "publish"), out=out, publish_to=mount))
    except BaseException as error:
        caught = error
    assert exits == [3], "grace still exits when thread creation is refused"
    assert published_at_exit == [True], "grace releases prestarted chain publisher"
    assert isinstance(caught, watchdog.WatchdogAbort), "chain preserves watchdog abort after grace"
    assert (mount / arms.FAILURE_NAMES[arms.STATUS_FILE]).is_file(), "grace releases prestarted chain publisher"
    end = json.loads((mount / arms.FAILURE_NAMES[arms.STATUS_FILE]).read_text().splitlines()[-1])
    assert end["refusal_id"] == "watchdog-rss", "grace releases prestarted chain publisher"
    assert (mount / arms.FAILURE_NAMES[arms.PROGRESS_FILE]).is_file()


def test_chain_failure_publishes_end_after_journal_oserror(tmp_path: Path,
                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    out, mount = tmp_path / "out", tmp_path / "mount"
    mount.mkdir()
    original = RuntimeError("codec failed")
    real_emit = status.emit
    def emit(path: Path, row: dict[str, object]) -> None:
        if row["utc_end"] is not None:
            raise OSError("journal full")
        real_emit(path, row)
    def work(chain: stages.Chain, first: bool) -> None:
        raise original
    monkeypatch.setattr(status, "emit", emit)
    monkeypatch.setattr(stages, "STAGES", {**stages.STAGES, "encode": work})
    caught: BaseException | None = None
    try:
        stages.run_chain(plain_request(stages=("encode", "publish"), out=out, publish_to=mount))
    except BaseException as error:
        caught = error
    assert caught is original, "failed journal must not replace chain error"
    end = json.loads((mount / arms.FAILURE_NAMES[arms.STATUS_FILE]).read_text().splitlines()[-1])
    assert end["ok"] is False and end["error_type"] == "RuntimeError", "retained end reaches mount"


def test_later_score_end_survives_journal_failure(tmp_path: Path,
                                                monkeypatch: pytest.MonkeyPatch) -> None:
    out, mount = tmp_path / "out", tmp_path / "mount"
    mount.mkdir()
    original = RuntimeError("later score failed")
    actual_emit = status.emit
    def emit(path: Path, record: dict[str, object]) -> None:
        if record["stage"] == "score" and record["utc_end"] is not None:
            raise OSError("journal full")
        actual_emit(path, record)
    def scored(chain: stages.Chain, first: bool) -> None:
        with status.stage_status(out, status.StageIdentity("score", "original", QWEN3_06B.name,
                                 "dev", "fixture-run"), status.Provenance(*[None] * 8)):
            raise original
    monkeypatch.setattr(status, "emit", emit)
    monkeypatch.setattr(stages, "STAGES", {**stages.STAGES, "encode": lambda *args: None, "score": scored})
    caught: BaseException | None = None
    try:
        stages.run_chain(plain_request(stages=("encode", "score", "publish"), arm=Arm.ORIGINAL,
            out=out, publish_to=mount, device="cpu", data_layout="local",
            inputs={name: Path(name) for name in arms.REQUIRED_INPUTS["score"]}))
    except BaseException as error:
        caught = error
    assert caught is original, "later score retains its work exception"
    end = json.loads((mount / arms.FAILURE_NAMES[arms.STATUS_FILE]).read_text().splitlines()[-1])
    assert (end["stage"], end["ok"], end["error_type"]) == ("score", False, "RuntimeError"), (
        "later score end survives independently of its journal")


@pytest.mark.requires_real
def test_cli_original_score_reports_cuda_peak(world: SimpleNamespace, tmp_path: Path,
                                             monkeypatch: pytest.MonkeyPatch) -> None:
    device = a4500()
    prior = torch.empty(64 * 1024 * 1024, dtype=torch.uint8, device=device)
    prior_peak = torch.cuda.max_memory_allocated(device)
    del prior
    torch.cuda.empty_cache()
    out = tmp_path / "score-cli"
    real_build = stages.build_request
    def build(args: argparse.Namespace) -> StageRequest:
        request = real_build(args)
        return dataclasses.replace(request, profile=world.tiny.profile,
            model_pins=world.tiny.pins_path, dataset_pins=world.data.pins_path,
            dataset_pins_sha256=world.data.pins_sha256)
    monkeypatch.setattr(stages, "build_request", build)
    monkeypatch.setattr(stages, "check_registered", lambda profile: profile)
    result = cli.main(["score", "--arm", "original", "--profile", "qwen3-0.6b", "--dev",
        "--out", str(out), "--data-layout", world.data.layout, "--device", device,
        "--inputs", f"model={world.tiny.model_dir}", f"wikitext={world.data.roots['wikitext']}",
        f"arc={world.data.roots['arc']}", f"reference={world.ref}"])
    assert result == 0
    end = status_lines(out)[-1]
    assert end["stage"] == "score" and end["ok"] is True
    assert isinstance(end["peak_cuda_bytes"], int) and end["peak_cuda_bytes"] > 0, (
        "CLI Original score must report CUDA peak through its nested status scope")
    assert end["peak_cuda_bytes"] == torch.cuda.max_memory_allocated(device)
    assert end["peak_cuda_bytes"] < prior_peak, "CUDA peak belongs to active stage"


def test_cli_default_validation_summary_is_consumed(tmp_path: Path,
                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    tiny = write_tiny_qwen3(tmp_path / "model")
    out = tmp_path / "out"
    real_build = stages.build_request
    def build(args: argparse.Namespace) -> StageRequest:
        return dataclasses.replace(real_build(args), profile=tiny.profile, model_pins=tiny.pins_path)
    monkeypatch.setattr(stages, "build_request", build)
    monkeypatch.setattr(stages, "check_registered", lambda profile: profile)
    code = cli.main(["encode", "validate", "decode", "--arm", "original", "--profile",
        "qwen3-0.6b", "--dev", "--out", str(out), "--inputs", f"model={tiny.model_dir}",
        "--run-id", "cli-default"])
    assert code == 0, "default CLI producer and consumer must agree on run id"
    assert stage_outcomes(out)[-1] == ("decode", True)


def stage_outcomes(out: Path) -> list[tuple[str, object]]:
    return [(line["stage"], line["ok"]) for line in status_lines(out)]


def vendor_differences() -> list[str]:
    """The vendor tree against the pinned records: missing, extra (bytecode too) or changed."""
    vendor = REPO_ROOT / runtime.VENDOR_DIR
    rows = runtime.read_hqq_deps(REPO_ROOT / runtime.HQQ_DEPS)
    want = {str(row["path"]): str(row["sha256"]) for row in rows}
    have = set(regular_files(vendor))
    problems = [f"missing: {p}" for p in sorted(set(want) - have)]
    problems += [f"extra: {p}" for p in sorted(have - set(want))]
    problems += [p for p in sorted(have & set(want))
                 if hashlib.sha256((vendor / p).read_bytes()).hexdigest() != want[p]]
    return problems


# --------------------------------------------------------------------------- request rules


def plain_request(**changes: Any) -> StageRequest:
    fields: dict[str, Any] = {
        "stages": ("encode", "validate", "publish"), "arm": Arm.MAGNITUDE, "profile": QWEN3_06B,
        "mode": "dev", "out": Path("out"), "inputs": {"model": Path("m")},
        "publish_to": Path("mount"),
        "abort_after_projected_seconds": 60,
        "run_id": "fixture-run",
    }
    fields.update(changes)
    return StageRequest(**fields)


def test_library_validation_requires_run_id() -> None:
    caught: StageRefused | None = None
    try:
        stages.check_request(plain_request(run_id=None))
    except StageRefused as error:
        caught = error
    assert caught is not None, "library validation requires run id"
    assert caught.refusal_id == "argument-required"


@pytest.mark.parametrize("run_id", ["", "a/b", "a" * 65])
def test_library_validation_cannot_produce_an_invalid_run_id(run_id: str) -> None:
    caught: StageRefused | None = None
    try:
        stages.check_request(plain_request(run_id=run_id))
    except StageRefused as error:
        caught = error
    assert caught is not None, "validation producer must use the shared run-id pattern"
    assert caught.refusal_id == "run-id-invalid"


def test_outlived_watchdog_abort_cannot_succeed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def work(chain: stages.Chain, first: bool) -> None:
        assert chain.dog is not None
        chain.dog._ended.set()
        chain.dog.abort("rss 999 bytes passed limit")
    monkeypatch.setattr(stages, "STAGES", {**stages.STAGES, "encode": work})
    caught: watchdog.WatchdogAbort | None = None
    try:
        stages.run_chain(plain_request(stages=("encode",), out=tmp_path, publish_to=None))
    except watchdog.WatchdogAbort as error:
        caught = error
    assert caught is not None, "outlived abort must fail chain"
    end = status_lines(tmp_path)[-1]
    assert end["ok"] is False and end["refusal_id"] == "watchdog-rss", "outlived abort end identity"


def test_abort_finishing_during_stop_marks_end_failed(tmp_path: Path,
                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    actual_dog = watchdog.Watchdog
    def dog(*args: Any, **kwargs: Any) -> watchdog.Watchdog:
        result = actual_dog(*args, **kwargs, disk=lambda: 0, rss=lambda: 0, kill=lambda: 0)
        actual_stop = result.stop
        def stop() -> None:
            actual_stop()
            if result.aborted is None:
                result.abort("rss late abort completed")
        result.stop = stop  # type: ignore[method-assign]  # Model an in-flight sampler completing at join.
        return result
    monkeypatch.setattr(watchdog, "Watchdog", dog)
    monkeypatch.setattr(stages, "STAGES", {**stages.STAGES, "encode": lambda *args: None})
    caught: watchdog.WatchdogAbort | None = None
    try:
        stages.run_chain(plain_request(stages=("encode",), out=tmp_path, publish_to=None))
    except watchdog.WatchdogAbort as error:
        caught = error
    assert caught is not None, "sampler stops before the successful end decision"
    end = status_lines(tmp_path)[-1]
    assert end["ok"] is False and end["refusal_id"] == "watchdog-rss"


def test_original_score_passes_input_run_identity(world: SimpleNamespace, tmp_path: Path,
                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    from cloudrun import score
    input_run = tmp_path / "input-run"
    stages.run_chain(make_request(world, Arm.ORIGINAL, ("encode", "validate"), input_run,
                                  run_id="original-input"))
    summary = json.loads((input_run / arms.VALIDATION_SUMMARY).read_bytes())
    seen: list[score.ScoreRequest] = []
    def scored(request: score.ScoreRequest, provenance: status.Provenance) -> dict[str, object]:
        score.check_arm_inputs(request)
        seen.append(request)
        return {}
    monkeypatch.setattr(score, "_score", scored)
    request = make_request(world, Arm.ORIGINAL, ("score",), tmp_path / "score-out")
    stages.run_chain(dataclasses.replace(request, inputs={**request.inputs, "input-run": input_run}))
    [passed] = seen
    assert passed.input_run_id == "original-input"
    assert passed.input_manifest_sha256 == summary["manifest_sha256"]


@pytest.mark.parametrize("stage", ["encode", "validate"])
@pytest.mark.parametrize("arm", [Arm.MAGNITUDE, Arm.HQQ4, Arm.HQQ8])
def test_production_codec_chains_require_an_abort_limit(stage: str, arm: Arm) -> None:
    request = plain_request(stages=(stage,), arm=arm, publish_to=None,
                            abort_after_projected_seconds=None)
    with pytest.raises(StageRefused, match="needs --abort-after-projected-seconds") as error:
        stages.check_request(request)
    assert error.value.refusal_id == "abort-limit-required"
    assert stages.check_request(dataclasses.replace(
        request, abort_after_projected_seconds=60)) == "thread"


@pytest.mark.parametrize("arm", [Arm.HQQ4, Arm.HQQ8])
@pytest.mark.parametrize("stage", ["encode", "validate"])
def test_cuda_codec_and_score_cannot_share_a_chain(arm: Arm, stage: str) -> None:
    request = plain_request(stages=(stage, "decode", "score"), arm=arm, publish_to=None,
                            inputs={name: Path(name) for name in arms.REQUIRED_INPUTS["score"]},
                            device="cuda:0", data_layout="local",
                            abort_after_projected_seconds=60)
    with pytest.raises(StageRefused, match="CUDA encode or validate cannot share") as error:
        stages.check_request(request)
    assert error.value.refusal_id == "cuda-score-chain"


@pytest.mark.parametrize("field", ["abort_after_projected_seconds", "decode_timeout_seconds"])
@pytest.mark.parametrize("value", [0, -1, float("inf"), float("nan")])
def test_time_bounds_must_be_finite_and_positive(field: str, value: float) -> None:
    request = plain_request(stages=("decode",), publish_to=None, **{field: value})
    with pytest.raises(StageRefused, match="must be finite and positive") as error:
        stages.check_request(request)
    assert error.value.refusal_id == "time-bound-invalid"


@pytest.mark.parametrize("fault", ["missing-bootstrap", "malformed-bootstrap", "inputs"])
def test_cli_preparation_failures_publish_an_end_record(tmp_path: Path, fault: str) -> None:
    out, mount = tmp_path / "out", tmp_path / "mount"
    mount.mkdir()
    args = ["-m", "cloudrun", "encode", "publish", "--arm", "magnitude", "--profile",
            "qwen3-0.6b", "--dev", "--out", str(out), "--publish-to", str(mount),
            "--abort-after-projected-seconds", "60"]
    if "bootstrap" in fault:
        path = tmp_path / "bootstrap.json"
        if fault == "malformed-bootstrap":
            path.write_text("{")
        args += ["--bootstrap-record", str(path)]
    else:
        args += ["--inputs", "malformed"]
    result = run_python(*args)
    assert result.returncode == 1, result.stderr
    end = status_lines(out)[-1]
    assert end["ok"] is False and end["stage"] == "encode"
    assert end["error_type"] == {"missing-bootstrap": "FileNotFoundError",
                                 "malformed-bootstrap": "JSONDecodeError",
                                 "inputs": "StageRefused"}[fault]
    assert json.loads((mount / "failed-status.jsonl").read_text().splitlines()[-1]) == end
    evidence = json.loads((mount / "failed-publish.json").read_bytes())
    assert evidence["rehashed_from_mount"] is True


CLI_FAILURE_HOOK = '''
import time
from cloudrun import stages, watchdog
from concurrent.futures.process import BrokenProcessPool
from quantlab.hf32_contract import HF32Error, ErrorCode, Check
kind = {kind!r}
real_dog = watchdog.Watchdog
if kind in ("watchdog", "grace", "process-watchdog"):
    def dog(*args, **kwargs):
        import multiprocessing
        return real_dog(*args, **kwargs, ram_bytes=1000,
                        rss=lambda: 999 if kind != "process-watchdog" or multiprocessing.active_children() else 0,
                        disk=lambda: 0,
                        sample_seconds=0.01, grace_seconds=0.05 if kind == "grace" else 5)
    watchdog.Watchdog = dog
def fail(chain, first):
    with stages._stage(chain, "encode"):
        if kind == "count":
            raise HF32Error(ErrorCode.COUNT, check=Check.WORKER)
        if kind == "pool":
            raise BrokenProcessPool("planted pool failure")
        if kind == "refused":
            raise stages.StageRefused("planted refusal", refusal_id="fixture-refusal")
        if kind == "grace":
            time.sleep(600)
        if kind == "process-watchdog":
            import multiprocessing
            from concurrent.futures import ProcessPoolExecutor
            assert chain.executor == "process"
            with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context("spawn")) as pool:
                pool.submit(time.sleep, 600).result()
        while True:
            chain.dog.progress("weight", 1, 1, 1)
            time.sleep(0.001)
stages.STAGES = dict(stages.STAGES, encode=fail)
'''


@pytest.mark.parametrize("kind", ["count", "pool", "refused", "watchdog", "grace", "process-watchdog"])
def test_cli_failure_evidence_reaches_mount(tmp_path: Path, kind: str) -> None:
    hooks, out, mount = tmp_path / "hooks", tmp_path / "out", tmp_path / "mount"
    hooks.mkdir()
    mount.mkdir()
    (hooks / "sitecustomize.py").write_text(CLI_FAILURE_HOOK.format(kind=kind))
    env = {**os.environ, "PYTHONPATH": os.pathsep.join((str(hooks), str(REPO_ROOT)))}
    result = run_python("-m", "cloudrun", "encode", "publish", "--arm", "magnitude",
                        "--profile", "qwen3-0.6b", "--dev", "--inputs", "model=unused",
                        "--out", str(out), "--publish-to", str(mount), "--run-id", "failure-run",
                        "--abort-after-projected-seconds", "60",
                        *(["--executor", "process", "--workers", "2"] if kind == "process-watchdog" else []),
                        env=env, timeout=30)
    assert result.returncode == (3 if kind == "grace" else 1), result.stdout + result.stderr
    rows = [json.loads(line) for line in (mount / "failed-status.jsonl").read_text().splitlines()]
    end = rows[-1]
    assert end["ok"] is False and end["utc_end"] is not None
    expected = {"count": ("HF32Error", "COUNT", "worker", None),
                "pool": ("BrokenProcessPool", None, None, None),
                "refused": ("StageRefused", None, None, "fixture-refusal"),
                "watchdog": ("WatchdogAbort", None, None, "watchdog-rss"),
                "grace": ("WatchdogAbort", None, None, "watchdog-rss"),
                "process-watchdog": ("BrokenProcessPool", None, None, "watchdog-rss")}
    assert tuple(end[key] for key in ("error_type", "error_code", "error_check", "refusal_id")) == (
        expected[kind]), "watchdog refusal reaches process-executor end line"
    assert end["error_tensor"] is None
    record = json.loads((mount / "failed-publish.json").read_bytes())
    for file in record["files"]:
        raw = (mount / file["path"]).read_bytes()
        assert (len(raw), hashlib.sha256(raw).hexdigest()) == (file["nbytes"], file["sha256"])
    if kind in ("watchdog", "grace", "process-watchdog"):
        aborts = [json.loads(line) for line in
                  (mount / "failed-encode-progress.jsonl").read_text().splitlines()]
        assert aborts[-1]["refusal_id"] == "watchdog-rss"


def test_cli_successful_publish_has_an_exclusive_terminal_record(tmp_path: Path) -> None:
    out, mount = tmp_path / "out", tmp_path / "mount"
    mount.mkdir()
    result = run_python("-m", "cloudrun", "publish", "--arm", "original", "--profile",
                        "qwen3-0.6b", "--dev", "--out", str(out), "--publish-to", str(mount))
    assert result.returncode == 0, result.stderr
    terminal = json.loads((mount / "publish-end.json").read_bytes())
    assert terminal == status_lines(out)[-1]
    assert terminal["stage"] == "publish" and terminal["ok"] is True
    assert all(terminal[key] is None for key in status.ERROR_FIELDS)
    published = (mount / "status.jsonl").read_bytes()
    record = json.loads((mount / "publish.json").read_bytes())
    row = next(file for file in record["files"] if file["path"] == "status.jsonl")
    assert hashlib.sha256(published).hexdigest() == row["sha256"]
    assert json.loads(published.splitlines()[-1])["ok"] is None


def test_terminal_write_failure_has_a_failed_end_record(tmp_path: Path) -> None:
    out, mount = tmp_path / "out", tmp_path / "mount"
    mount.mkdir()
    (mount / "publish-end.json").write_bytes(b"previous terminal")
    result = run_python("-m", "cloudrun", "publish", "--arm", "original", "--profile",
                        "qwen3-0.6b", "--dev", "--out", str(out), "--publish-to", str(mount))
    assert result.returncode == 1, result.stderr
    end = status_lines(out)[-1]
    assert end["ok"] is False, "terminal write failure must be inside the stage's end record"
    assert end["error_type"] == "FileExistsError"
    assert json.loads((mount / "failed-status.jsonl").read_text().splitlines()[-1]) == end
    assert (mount / "publish-end.json").read_bytes() == b"previous terminal"


@pytest.mark.parametrize("fault", ["profile-lookup", "profile-unregistered", "watchdog-constructor"])
def test_cli_fallible_setup_is_inside_status(tmp_path: Path, fault: str) -> None:
    hooks, out, mount = tmp_path / "hooks", tmp_path / "out", tmp_path / "mount"
    hooks.mkdir()
    mount.mkdir()
    hook = '''
import dataclasses
from cloudrun import stages, watchdog
from quantlab.hf32_contract import HF32Error, ErrorCode, Check
kind = {fault!r}
if kind == "profile-lookup":
    def lookup(name):
        raise HF32Error(ErrorCode.CONFIG, check=Check.SOURCE_CONFIG)
    stages.profile_named = lookup
elif kind == "profile-unregistered":
    lookup = stages.profile_named
    stages.profile_named = lambda name: dataclasses.replace(lookup(name))
else:
    def dog(*args, **kwargs):
        raise OSError("watchdog constructor failed")
    watchdog.Watchdog = dog
'''
    (hooks / "sitecustomize.py").write_text(hook.format(fault=fault))
    env = {**os.environ, "PYTHONPATH": os.pathsep.join((str(hooks), str(REPO_ROOT)))}
    result = run_python("-m", "cloudrun", "encode", "publish", "--arm", "magnitude",
                        "--profile", "qwen3-0.6b", "--dev", "--inputs", "model=unused",
                        "--out", str(out), "--publish-to", str(mount),
                        "--abort-after-projected-seconds", "60", env=env)
    assert result.returncode == 1, result.stderr
    rows = status_lines(out)
    assert len(rows) == 2 and rows[-1]["ok"] is False
    assert rows[-1]["error_type"] == {"profile-lookup": "HF32Error",
                                      "profile-unregistered": "StageRefused",
                                      "watchdog-constructor": "OSError"}[fault]
    assert (mount / "failed-status.jsonl").is_file()


def test_encode_refuses_an_unknown_filesystem(tmp_path: Path,
                                            monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runtime, "environment_facts",
                        lambda _: {"workdir_filesystem": {"fstype": None}})
    with pytest.raises(StageRefused, match="known filesystem type") as error:
        stages.check_disk(tmp_path)
    assert error.value.refusal_id == "filesystem-unknown"


def test_chain_never_appends_status_to_the_mount(tmp_path: Path) -> None:
    from cloudrun.publish import PublishRefused

    path = tmp_path / "status.jsonl"
    path.write_bytes(b"existing mounted journal")
    with pytest.raises(PublishRefused, match="must not contain each other"):
        stages.run_chain(plain_request(out=tmp_path, publish_to=tmp_path))
    assert path.read_bytes() == b"existing mounted journal"


def test_failure_publisher_start_failure_keeps_its_original_error(tmp_path: Path,
                                                                monkeypatch: pytest.MonkeyPatch) -> None:
    import threading

    mount = tmp_path / "mount"
    mount.mkdir()
    real_start = threading.Thread.start
    original = RuntimeError("publisher startup failed")

    def start(thread: threading.Thread) -> None:
        if thread.name == "cloudrun-failure-publish":
            raise original
        real_start(thread)

    monkeypatch.setattr(threading.Thread, "start", start)
    out = tmp_path / "out"
    with pytest.raises(RuntimeError, match="publisher startup failed") as error:
        stages.run_chain(plain_request(out=out, publish_to=mount))
    assert error.value is original
    assert status_lines(out)[-1]["error_type"] == "RuntimeError"


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"stages": ("validate", "encode")}, "stages must be named once each, in the order"),
        ({"stages": ("encode", "encode")}, "stages must be named once each"),
        ({"stages": ()}, "stages must be named once each"),
        ({"mode": "final"}, "final mode needs --allow-test naming the profile"),
        ({"mode": "final", "allow_test": "qwen3-32b"}, "final mode needs --allow-test naming"),
        ({"allow_test": "qwen3-0.6b"}, "--allow-test is accepted only in final mode"),
        ({"mode": "test"}, "unknown mode 'test'"),
        ({"inputs": {"model": Path("m"), "weights": Path("w")}}, "unknown --inputs names: weights"),
        ({"inputs": {}}, "encode needs --inputs model=DIR"),
        ({"publish_to": None}, "publish needs --publish-to"),
        ({"stages": ("encode",)}, "--publish-to is accepted only with the publish stage"),
        ({"stages": ("score",), "publish_to": None, "inputs": {
            "model": Path("m"), "wikitext": Path("w"), "arc": Path("a"), "reference": Path("r")},
          "device": "cpu", "data_layout": "local"},
         "a decoded arm is scored in the chain that decodes it"),
        ({"stages": ("score",), "publish_to": None, "arm": Arm.ORIGINAL,
          "inputs": {"model": Path("m"), "wikitext": Path("w"), "arc": Path("a"),
                     "reference": Path("r")}, "device": "cpu"},
         "score needs --data-layout"),
        ({"stages": ("score",), "publish_to": None, "arm": Arm.ORIGINAL,
          "inputs": {"model": Path("m")}, "device": "cpu", "data_layout": "local"},
         "score needs --inputs wikitext=DIR, arc=DIR, reference=DIR"),
    ],
)
def test_request_rules(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(StageRefused, match=message.replace("(", r"\(")):
        stages.check_request(plain_request(**changes))


def test_a_final_request_naming_the_profile_passes() -> None:
    request = plain_request(mode="final", allow_test="qwen3-0.6b")
    assert stages.check_request(request) == "thread"


@pytest.mark.parametrize(
    ("arm", "workers", "executor", "chosen"),
    [
        (Arm.MAGNITUDE, 1, None, "thread"),
        (Arm.MAGNITUDE, 2, None, "process"),
        (Arm.MAGNITUDE, 32, None, "process"),
        (Arm.MAGNITUDE, 1, "process", "process"),
        (Arm.MAGNITUDE, 16, "process", "process"),
        (Arm.MAGNITUDE, 1, "thread", "thread"),
        (Arm.HQQ4, 1, None, "thread"),
        (Arm.ORIGINAL, 1, None, "thread"),
    ],
)
def test_executor_choice(arm: Arm, workers: int, executor: str | None, chosen: str) -> None:
    assert stages.choose_executor(arm, workers, executor) == chosen


@pytest.mark.parametrize(
    ("arm", "workers", "executor", "message"),
    [
        (Arm.MAGNITUDE, 2, "thread", "the thread executor with --workers > 1 is refused"),
        (Arm.MAGNITUDE, 32, "thread", "the thread executor with --workers > 1 is refused"),
        (Arm.MAGNITUDE, 0, None, "--workers must be an int from 1 to 32"),
        (Arm.MAGNITUDE, 33, None, "--workers must be an int from 1 to 32"),
        (Arm.MAGNITUDE, True, None, "--workers must be an int from 1 to 32"),
        (Arm.MAGNITUDE, 2, "fiber", "unknown executor 'fiber'"),
        (Arm.HQQ8, 2, None, "--workers and --executor apply to the magnitude arm only"),
        (Arm.HQQ4, 1, "process", "--workers and --executor apply to the magnitude arm only"),
    ],
)
def test_executor_refusals(arm: Arm, workers: object, executor: str | None, message: str) -> None:
    """RU-A F40: process whenever workers > 1; thread with workers > 1 is refused."""
    with pytest.raises(StageRefused, match=message):
        stages.choose_executor(arm, workers, executor)


@pytest.mark.parametrize("name", sorted(PROFILES))
def test_registered_profiles_pass(name: str) -> None:
    assert stages.check_registered(PROFILES[name]) is PROFILES[name]


@pytest.mark.parametrize(
    "profile",
    [
        dataclasses.replace(QWEN3_06B),
        synthetic_profile(QWEN3_06B.tensor_specs(), base=QWEN3_06B, name="qwen3-0.6b"),
        synthetic_profile(QWEN3_32B.tensor_specs(), base=QWEN3_32B),
    ],
    ids=["equal-copy", "test-profile-under-a-real-name", "test-profile"],
)
def test_lookalike_profiles_are_refused(profile: Any) -> None:
    """RU-A F34: production entry points take the registered profile objects only."""
    with pytest.raises(StageRefused, match="is not a registered profile object"):
        stages.check_registered(profile)


def test_run_command_checks_the_profile_before_any_stage(monkeypatch: pytest.MonkeyPatch,
                                                       tmp_path: Path) -> None:
    ran: list[StageRequest] = []
    lookalike = dataclasses.replace(QWEN3_06B)
    monkeypatch.setattr(stages, "run_chain", ran.append)
    real_build = stages.build_request
    monkeypatch.setattr(stages, "build_request",
                        lambda args: dataclasses.replace(real_build(args), profile=lookalike))
    args = cli.build_parser().parse_args(
        ["encode", "--arm", "magnitude", "--profile", "qwen3-0.6b", "--dev",
         "--inputs", "model=m", "--out", str(tmp_path)])
    with pytest.raises(StageRefused, match="is not a registered profile object"):
        stages.run_command(args)
    assert ran == []
    assert status_lines(tmp_path)[-1]["refusal_id"] == "profile-unregistered"


def test_the_command_line_refuses_a_test_only_profile(capsys: pytest.CaptureFixture[str]) -> None:
    """The job-spec argument set offers the two model profiles only."""
    with pytest.raises(SystemExit) as stop:
        cli.build_parser().parse_args(
            ["encode", "--arm", "magnitude", "--profile", "test-tiny-qwen3", "--dev",
             "--inputs", "model=m", "--out", "o"])
    assert stop.value.code == 2
    assert "invalid choice: 'test-tiny-qwen3'" in capsys.readouterr().err


def test_build_request_maps_every_argument(tmp_path: Path) -> None:
    record = {key: None for key in runtime.BOOTSTRAP_RECORD_KEYS} | {
        "source_sha": "a" * 40, "archive_sha256": "b" * 64, "hub_commit_sha": "c" * 40,
        "lock_sha256": runtime.JOB_LOCK_SHA256, "image_digest": runtime.IMAGE_DIGEST}
    path = tmp_path / "bootstrap.json"
    path.write_text(json.dumps(record), encoding="utf-8")
    args = cli.build_parser().parse_args([
        "decode", "score", "publish", "--arm", "hqq4", "--profile", "qwen3-0.6b", "--final",
        "--allow-test", "qwen3-0.6b", "--inputs", "model=m", "wikitext=w", "arc=a",
        "reference=r", "input-run=i", "--data-layout", "hub", "--out", "o", "--publish-to", "p",
        "--device", "cuda:0", "--run-id", "run", "--hf-job-id", "job", "--flavor",
        "rtx-pro-6000", "--bootstrap-record", str(path), "--abort-after-projected-seconds", "60",
        "--cgroup-root", "controller", "--decode-timeout-seconds", "12.5",
    ])
    request = stages.build_request(args)
    assert request == StageRequest(
        stages=("decode", "score", "publish"), arm=Arm.HQQ4, profile=QWEN3_06B, mode="final",
        out=Path("o"), inputs={"model": Path("m"), "wikitext": Path("w"), "arc": Path("a"),
                               "reference": Path("r"), "input-run": Path("i")},
        allow_test="qwen3-0.6b", publish_to=Path("p"), data_layout="hub", device="cuda:0",
        executor=None, workers=1, abort_after_projected_seconds=60, run_id="run",
        cgroup_root=Path("controller"), decode_timeout_seconds=12.5,
        hf_job_id="job", flavor="rtx-pro-6000", bootstrap=record,
    )
    assert request.profile is QWEN3_06B
    provenance = stages.provenance(request, "cuda:0")
    assert (provenance.source_sha, provenance.archive_sha256, provenance.hub_commit_sha,
            provenance.lock_sha256, provenance.image_digest, provenance.model_revision,
            provenance.device, provenance.flavor) == (
        "a" * 40, "b" * 64, "c" * 40, runtime.JOB_LOCK_SHA256, runtime.IMAGE_DIGEST,
        QWEN3_06B.revision, "cuda:0", "rtx-pro-6000")


@pytest.mark.parametrize(
    "value", ["model", "model=", "=dir", "weights=dir"], ids=["no-dir", "empty", "no-name", "name"]
)
def test_inputs_take_named_folders(value: str) -> None:
    with pytest.raises(StageRefused, match="--inputs takes NAME=DIR"):
        stages.parse_inputs([value])
    with pytest.raises(StageRefused, match="--inputs names model twice"):
        stages.parse_inputs(["model=a", "model=b"])


def test_decoder_command_lines_end_with_the_profile_name() -> None:
    """RU-A F6: both decoders take a required profile name, last."""
    package, dense = Path("pkg"), Path("dense")
    magnitude = stages.decoder_command(Arm.MAGNITUDE, package, dense, "a" * 64, QWEN3_06B, "m" * 64)
    assert magnitude == [str(package / "hf32_decoder.py"), "pkg", "dense", "a" * 64, "qwen3-0.6b"]
    for arm in (Arm.HQQ4, Arm.HQQ8):
        hqq = stages.decoder_command(arm, package, dense, "a" * 64, QWEN3_32B, "m" * 64)
        assert hqq == [str(package / "hf32_hqq_decoder.py"), "pkg", "dense", "a" * 64,
                       QWEN3_32B.revision, "m" * 64, "qwen3-32b"]
    with pytest.raises(StageRefused, match="the original arm has no decoder"):
        stages.decoder_command(Arm.ORIGINAL, package, dense, "a" * 64, QWEN3_06B, "m" * 64)


@pytest.mark.parametrize("decoder", ["hf32_decoder.py", "hf32_hqq_decoder.py"])
def test_each_decoder_main_refuses_a_test_profile_name_unbound(tmp_path: Path,
                                                               decoder: str) -> None:
    """Without the test binding, the real main() refuses any name outside PROFILES."""
    script = REPO_ROOT / "quantlab" / decoder
    argv = ([str(tmp_path), str(tmp_path / "dense"), "a" * 64, "test-tiny-qwen3"]
            if decoder == "hf32_decoder.py"
            else [str(tmp_path), str(tmp_path / "dense"), "a" * 64, "1" * 40, "b" * 64,
                  "test-tiny-qwen3"])
    result = run_python("-I", "-B", str(script), *argv)
    assert result.returncode == 1, result.stdout + result.stderr
    if decoder == "hf32_decoder.py":
        assert json.loads(result.stdout)["code"] == "CONFIG"
    else:
        assert "HF32Error: CONFIG" in result.stderr


# --------------------------------------------------------------------------- the four arms


def _encode_job(world: SimpleNamespace, arm: Arm, root: Path) -> tuple[Path, dict[str, Any]]:
    prefix = root / "bucket" / f"encode-{arm.value}"
    prefix.mkdir(parents=True)
    workers = 2 if arm is Arm.MAGNITUDE else 1
    stages.run_chain(make_request(
        world, arm, ("encode", "validate", "publish"), root / f"encode-job-{arm.value}",
        publish_to=prefix, run_id=f"encode-{arm.value}", workers=workers,
        abort_after_projected_seconds=3600))
    summary = json.loads((prefix / arms.VALIDATION_SUMMARY).read_bytes())
    return prefix, summary


def _score_job(world: SimpleNamespace, arm: Arm, root: Path, encoded: Path,
               device: str) -> tuple[Path, Path]:
    prefix = root / "bucket" / f"score-{arm.value}"
    prefix.mkdir(parents=True)
    out = root / f"score-job-{arm.value}"
    inputs = make_request(world, arm, ("decode",), out).inputs
    stages.run_chain(make_request(
        world, arm, ("decode", "score", "publish"), out, publish_to=prefix,
        run_id=f"score-{arm.value}", device=device,
        inputs={**inputs, "input-run": encoded}))
    return prefix, out


@pytest.mark.parametrize("arm", list(Arm), ids=[arm.value for arm in Arm])
def test_four_arms_end_to_end(world: SimpleNamespace, tmp_path: Path, arm: Arm) -> None:
    """encode -> validate -> publish (temp mount) -> decode -> score, for every arm."""
    device = a4500() if arms.ARM_MAP[arm.value].device.startswith("cuda") else "cpu"
    encoded, summary = _encode_job(world, arm, tmp_path)
    assert stage_outcomes(tmp_path / f"encode-job-{arm.value}") == [
        ("encode", None), ("encode", True), ("validate", None), ("validate", True),
        ("publish", None), ("publish", True)]
    published = json.loads((encoded / arms.PUBLISH_RECORD).read_bytes())
    assert json.loads((encoded / "publish-end.json").read_bytes()) == status_lines(
        tmp_path / f"encode-job-{arm.value}")[-1]
    names = {row["path"] for row in published["files"]}
    assert {"package/manifest.json", arms.VALIDATION_SUMMARY, arms.STATUS_FILE} <= names
    manifest_sha = hashlib.sha256((encoded / "package" / "manifest.json").read_bytes()).hexdigest()
    assert summary["manifest_sha256"] == manifest_sha and summary["arm"] == arm.value
    streams = summary["stream_bytes"]
    assert streams["target_elements"] == stages.target_elements(world.tiny.profile)
    bits = 8 * streams["target_payload_bytes"] / streams["target_elements"]
    registered = {"codes", "mask", "protected", "scales", "packed", "scale", "zero", "words"}
    expected_payload = sum(value for name, value in streams["target_stream_bytes"].items()
                           if name in registered)
    assert streams["target_payload_bytes"] == expected_payload
    assert bits == 8 * expected_payload / stages.target_elements(world.tiny.profile)
    assert streams["coefficients_bytes"] == streams["target_stream_bytes"].get("coefficients", 0)
    expected_bits = {Arm.HQQ4: 4.25, Arm.HQQ8: 8.25, Arm.ORIGINAL: 16.0}
    if arm in expected_bits:
        assert bits == expected_bits[arm]
    else:
        assert set(streams["target_stream_bytes"]) == {
            "codes", "mask", "protected", "scales", "coefficients"}
        assert 3.0 < bits < 16.0
    if arm is not Arm.ORIGINAL:
        assert summary["validated_anchor"] != summary["source_anchor"]

    scored, out = _score_job(world, arm, tmp_path, encoded, device)
    assert stage_outcomes(out) == [
        ("decode", None), ("decode", True), ("score", None), ("score", True),
        ("publish", None), ("publish", True)]
    result = json.loads((scored / arms.SCORE_SUMMARY).read_bytes())
    assert result["arm"] == arm.value and result["loaded_state_anchor"] == summary[
        "validated_anchor"]
    assert result["input_run_id"] == f"encode-{arm.value}"
    assert result["input_manifest_sha256"] == manifest_sha
    if arm is Arm.ORIGINAL:
        assert not (out / arms.DENSE_DIR).exists()
    else:
        assert (out / arms.DENSE_DIR).is_dir()
    published = json.loads((scored / arms.PUBLISH_RECORD).read_bytes())
    assert json.loads((scored / "publish-end.json").read_bytes()) == status_lines(out)[-1]
    names = {row["path"] for row in published["files"]}
    assert {arms.SCORE_SUMMARY, "score/wikitext/nll.npy", "score/arc/items.jsonl"} <= names
    assert not any(name.startswith(arms.DENSE_DIR + "/") for name in names)
    assert vendor_differences() == []


def test_a_validation_summary_of_another_arm_is_refused(world: SimpleNamespace,
                                                        tmp_path: Path) -> None:
    encoded, _ = _encode_job(world, Arm.ORIGINAL, tmp_path)
    shutil.copytree(encoded, tmp_path / "relabelled")
    out = tmp_path / "score-job"
    inputs = {**make_request(world, Arm.MAGNITUDE, ("decode",), out).inputs,
              "input-run": tmp_path / "relabelled"}
    with pytest.raises(StageRefused, match="validation summary names another arm or profile"):
        stages.run_chain(make_request(world, Arm.MAGNITUDE, ("decode",), out, inputs=inputs))
    assert stage_outcomes(out) == [("decode", None), ("decode", False)]


def test_an_input_manifest_edited_after_validation_is_refused(world: SimpleNamespace,
                                                             tmp_path: Path) -> None:
    """Score jobs check the input manifest against the encode job's validation summary."""
    encoded, _ = _encode_job(world, Arm.MAGNITUDE, tmp_path)
    manifest = encoded / "package" / "manifest.json"
    edited = json.loads(manifest.read_bytes())
    edited["tensors"][0]["decoded_sha256"] = "0" * 64
    manifest.write_bytes(json.dumps(edited).encode())
    out = tmp_path / "score-job"
    inputs = {**make_request(world, Arm.MAGNITUDE, ("decode",), out).inputs,
              "input-run": encoded}
    with pytest.raises(StageRefused, match="input manifest SHA-256 differs from the validation"):
        stages.run_chain(make_request(world, Arm.MAGNITUDE, ("decode",), out, inputs=inputs))
    assert not (out / arms.DENSE_DIR).exists()


# --------------------------------------------------------------------------- F14 and F22


def _killing(victim: str, index: int, tensor: SourceTensor, *args: Any, **kwargs: Any) -> None:
    """Kill the worker process that reaches ``victim``; otherwise encode."""
    if tensor.name == victim:
        os.kill(os.getpid(), getattr(signal, "SIGKILL", signal.SIGTERM))
    REAL_ENCODE_TENSOR(index, tensor, *args, **kwargs)


def _hanging(victim: str, index: int, tensor: SourceTensor, *args: Any, **kwargs: Any) -> None:
    """Never finish ``victim`` (``"targets"``: every target tensor); otherwise encode."""
    if tensor.name == victim or (victim == "targets" and tensor.role is not None):
        time.sleep(3600)
    REAL_ENCODE_TENSOR(index, tensor, *args, **kwargs)


VICTIM = "model.layers.0.mlp.down_proj.weight"


def test_a_killed_worker_ends_the_stage_with_its_status_line(
    world: SimpleNamespace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RU-A F14: BrokenProcessPool propagates unchanged; the end line says ok: false."""
    monkeypatch.setattr(hf32_codec, "_encode_tensor", functools.partial(_killing, VICTIM))
    out = tmp_path / "encode-job"
    with pytest.raises(BrokenProcessPool, match="terminated abruptly"):
        stages.run_chain(make_request(world, Arm.MAGNITUDE, ("encode", "validate"), out,
                                      workers=2))
    assert stage_outcomes(out) == [("encode", None), ("encode", False)]
    assert not (out / "package" / "manifest.json").exists()


KILLED_WORKER_JOB = r"""
import functools, json, sys
from pathlib import Path
from quantlab import hf32_codec
from cloudrun import stages
from quantlab.hf32_contract import Arm, Profile
from tests.cloudrun import test_stages as T
spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
hf32_codec._encode_tensor = functools.partial(T._killing, T.VICTIM)
profile = Profile(**spec["profile"])
stages.run_chain(stages.StageRequest(
    stages=("encode",), arm=Arm.MAGNITUDE, profile=profile, mode="dev", out=Path(spec["out"]),
    inputs={"model": Path(spec["model"])}, model_pins=Path(spec["pins"]), workers=2))
"""


def test_a_killed_worker_exits_non_zero_without_reclassification(
    world: SimpleNamespace, tmp_path: Path
) -> None:
    spec = tmp_path / "spec.json"
    out = tmp_path / "encode-job"
    spec.write_text(json.dumps({
        "profile": dataclasses.asdict(world.tiny.profile), "out": str(out),
        "model": str(world.tiny.model_dir), "pins": str(world.tiny.pins_path)}), encoding="utf-8")
    result = run_python("-c", "import sys; sys.path.insert(0, '.')\n" + KILLED_WORKER_JOB,
                        str(spec))
    assert result.returncode == 1, result.stdout + result.stderr
    assert "concurrent.futures.process.BrokenProcessPool" in result.stderr
    assert "HF32Error" not in result.stderr.splitlines()[-1]
    assert stage_outcomes(out) == [("encode", None), ("encode", False)]


def _refusing(victim: str, index: int, tensor: SourceTensor, *args: Any, **kwargs: Any) -> None:
    """Raise a coded HF32Error in the worker that reaches ``victim``; otherwise encode."""
    if tensor.name == victim:
        raise HF32Error(check=Check.SOURCE_TENSOR, tensor_name=tensor.name)
    REAL_ENCODE_TENSOR(index, tensor, *args, **kwargs)


def test_a_worker_hf32_error_ends_the_stage_unchanged(
    world: SimpleNamespace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RU-A repair A: a coded HF32Error from a worker reaches the stage as that HF32Error."""
    monkeypatch.setattr(hf32_codec, "_encode_tensor", functools.partial(_refusing, VICTIM))
    out = tmp_path / "encode-job"
    with pytest.raises(HF32Error) as failure:
        stages.run_chain(make_request(world, Arm.MAGNITUDE, ("encode", "validate"), out,
                                      workers=2))
    assert (failure.value.check, failure.value.tensor_name) == (Check.SOURCE_TENSOR, VICTIM)
    assert stage_outcomes(out) == [("encode", None), ("encode", False)]


def test_a_completed_count_error_ends_the_stage_unchanged(
    world: SimpleNamespace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RU-A repair A: _run raises HF32Error(COUNT, worker) when a task index did not complete
    exactly once; the stage passes it through with its end status line."""
    from quantlab.hf32_contract import ErrorCode

    def short_run(*args: Any, **kwargs: Any) -> None:
        raise HF32Error(ErrorCode.COUNT, check=Check.WORKER)

    monkeypatch.setattr(hf32_codec, "_run", short_run)
    out = tmp_path / "encode-job"
    with pytest.raises(HF32Error) as failure:
        stages.run_chain(make_request(world, Arm.MAGNITUDE, ("encode", "validate"), out,
                                      workers=2))
    assert (failure.value.code, failure.value.check) == (ErrorCode.COUNT, Check.WORKER)
    assert stage_outcomes(out) == [("encode", None), ("encode", False)]


WORKER_ERROR_JOB = r"""
import functools, json, sys
from pathlib import Path
from quantlab import hf32_codec
from cloudrun import stages
from quantlab.hf32_contract import Arm, Profile
from tests.cloudrun import test_stages as T
spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
hf32_codec._encode_tensor = functools.partial(T._refusing, T.VICTIM)
stages.run_chain(stages.StageRequest(
    stages=("encode",), arm=Arm.MAGNITUDE, profile=Profile(**spec["profile"]), mode="dev",
    out=Path(spec["out"]), inputs={"model": Path(spec["model"])}, model_pins=Path(spec["pins"]),
    workers=2))
"""


def test_a_worker_hf32_error_exits_non_zero(world: SimpleNamespace, tmp_path: Path) -> None:
    spec = tmp_path / "spec.json"
    out = tmp_path / "encode-job"
    spec.write_text(json.dumps({
        "profile": dataclasses.asdict(world.tiny.profile), "out": str(out),
        "model": str(world.tiny.model_dir), "pins": str(world.tiny.pins_path)}), encoding="utf-8")
    result = run_python("-c", WORKER_ERROR_JOB, str(spec))
    assert result.returncode == 1, result.stdout + result.stderr
    assert "HF32Error: INTEGRITY" in result.stderr.splitlines()[-1]
    assert stage_outcomes(out) == [("encode", None), ("encode", False)]


@pytest.mark.parametrize(
    ("victim", "reason_prefix"),
    [(VICTIM, "projected finish"), ("targets", "elapsed")],
    ids=["one-hung-worker-after-10-percent", "hung-before-any-target"],
)
def test_the_watchdog_bounds_a_hung_worker(
    world: SimpleNamespace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str], victim: str, reason_prefix: str,
) -> None:
    """RU-A F22: a worker that never finishes is killed by the watchdog: by the projection once
    10 % is done, by elapsed time before that (completed stays 0, so no projection exists)."""
    monkeypatch.setattr(hf32_codec, "_encode_tensor", functools.partial(_hanging, victim))
    out = tmp_path / "encode-job"
    begin = time.monotonic()
    with pytest.raises(BrokenProcessPool, match="terminated abruptly"):
        stages.run_chain(make_request(world, Arm.MAGNITUDE, ("encode", "validate"), out,
                                      workers=2, abort_after_projected_seconds=20))
    assert time.monotonic() - begin < 120
    assert stage_outcomes(out) == [("encode", None), ("encode", False)]
    abort = [json.loads(line) for line in (out / watchdog.PROGRESS_FILE).read_text(
        encoding="utf-8").splitlines()][-1]
    assert abort["kind"] == "abort" and str(abort["reason"]).startswith(reason_prefix)
    assert watchdog.ABORT_PREFIX in capsys.readouterr().out


# --------------------------------------------------------------------------- F7 stream bytes


def test_stream_bytes_checks_the_spans_against_the_file_size(world: SimpleNamespace,
                                                            tmp_path: Path) -> None:
    encoded, summary = _encode_job(world, Arm.MAGNITUDE, tmp_path)
    package = encoded / "package"
    manifest = stages.parse_manifest((package / "manifest.json").read_bytes(), world.tiny.profile)
    assert stages.stream_bytes(manifest, package) == summary["stream_bytes"]
    target = package / manifest.tensors[0].payloads[0]
    with target.open("ab") as handle:
        handle.write(b"\0")
    with pytest.raises(StageRefused, match="size differs from the manifest record"):
        stages.stream_bytes(manifest, package)
    grown = dataclasses.replace(manifest, files=tuple(
        dataclasses.replace(row, nbytes=row.nbytes + 1) if row.path == target.relative_to(
            package).as_posix() else row for row in manifest.files))
    with pytest.raises(StageRefused, match="header plus data spans differ from the file size"):
        stages.stream_bytes(grown, package)


def test_magnitude_stream_bytes_are_payload_bytes_not_logical_lengths(
        world: SimpleNamespace, tmp_path: Path) -> None:
    """The manifest's stream_lengths count values and bits; stream bytes are file spans."""
    _, summary = _encode_job(world, Arm.MAGNITUDE, tmp_path)
    package = tmp_path / "bucket" / "encode-magnitude" / "package"
    manifest = stages.parse_manifest((package / "manifest.json").read_bytes(), world.tiny.profile)
    logical = {"codes": 0, "mask": 0, "protected": 0, "scales": 0}
    for entry in manifest.tensors:
        if entry.role is not None:
            lengths = dict(entry.stream_lengths)
            logical["codes"] += (lengths["codes"] * 3 + 7) // 8
            logical["mask"] += (lengths["mask"] + 7) // 8
            logical["protected"] += lengths["protected"] * 2
            logical["scales"] += lengths["scales"] * 4
    streams = summary["stream_bytes"]["target_stream_bytes"]
    assert {key: streams[key] for key in logical} == logical
    targets = sum(1 for entry in manifest.tensors if entry.role is not None)
    assert streams["coefficients"] == 56 * targets
    assert summary["stream_bytes"]["coefficients_bytes"] == 56 * targets
    assert summary["stream_bytes"]["target_payload_bytes"] == sum(logical.values())


def test_hf32_error_check_names_are_stable() -> None:
    assert Check.PACKAGE.value == "package" and HF32Error().check is Check.SCHEMA
    assert cast(Any, BrokenProcessPool).__module__ == "concurrent.futures.process"


def test_stages_never_import_the_probe() -> None:
    import ast

    def references(tree: ast.AST) -> list[str]:
        found: list[str] = []
        loaders = {"__import__"} | {
            alias.asname or alias.name for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.module == "importlib"
            for alias in node.names if alias.name == "import_module"
        }
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                found.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                found.extend([node.module or "", *(alias.name for alias in node.names)])
            elif isinstance(node, ast.Call) and (
                isinstance(node.func, ast.Attribute) and node.func.attr == "import_module"
                or isinstance(node.func, ast.Name) and node.func.id in loaders
            ):
                found.extend(arg.value for arg in node.args
                             if isinstance(arg, ast.Constant) and isinstance(arg.value, str))
        return [value for value in found if value.lstrip(".") == "probe"
                or value.startswith("cloudrun.probe")]

    files = sorted((REPO_ROOT / "cloudrun").rglob("*.py"))
    assert len(files) > 20
    for path in files:
        if path.name == "probe.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        if path.name == "stages.py":
            # R2a reuses only these process-tree helpers inside the decode-child boundary.
            # The probe runner and configuration paths remain unreachable from stage code.
            for function in tree.body:
                if isinstance(function, ast.FunctionDef) and function.name == "_decode_child":
                    function.body = [node for node in function.body if not (
                        isinstance(node, ast.ImportFrom) and node.module == "cloudrun.probe"
                        and {alias.name for alias in node.names} == {
                            "POLL_SECONDS", "process_members", "stop_process_tree"})]
        if path.name == "cli.py":
            # Only the explicitly named lazy dispatch function is exempt, not all CLI imports.
            tree.body = [node for node in tree.body
                         if not isinstance(node, ast.FunctionDef) or node.name != "_probe"]
        assert references(tree) == [], path.name
    for source in ("import cloudrun.probe", "from cloudrun import probe",
                   "importlib.import_module('cloudrun.probe')", "__import__('cloudrun.probe')",
                   "importlib.import_module('.probe', package='cloudrun')",
                   "from importlib import import_module as load; load('cloudrun.probe')"):
        assert references(ast.parse(source)), source


def test_command_namespace_needs_every_stage_field() -> None:
    args = cli.build_parser().parse_args(
        ["score", "--arm", "original", "--profile", "qwen3-0.6b", "--dev", "--inputs", "model=m",
         "--out", "o"])
    assert isinstance(args, argparse.Namespace) and args.then == []
    assert stages.build_request(args).stages == ("score",)


# --------------------------------------------------------------------------- HQQ vendor at decode


def hqq_input_run(root: Path) -> Path:
    """An encode job's prefix as decode reads it, with no CUDA needed: decoder and contract bytes,
    the vendored runtime copied as ``encode_hqq`` copies it, a manifest and its summary."""
    from quantlab.hf32_contract import canonical_json
    from quantlab.hf32_hqq import vendor_paths

    package = root / "input-run" / "package"
    package.mkdir(parents=True)
    for name in ("hf32_hqq_decoder.py", "hf32_contract.py"):
        shutil.copyfile(REPO_ROOT / "quantlab" / name, package / name)
    dependencies, records = stages.hqq_dependencies(REPO_ROOT)
    for name in vendor_paths(dependencies, records):
        target = package / "vendor" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(dependencies / name, target)
    manifest = b'{"tensors": []}'
    (package / "manifest.json").write_bytes(manifest)
    summary = dict.fromkeys(stages.SUMMARY_KEYS)
    summary.update({"format": stages.SUMMARY_FORMAT, "arm": "hqq4", "profile": QWEN3_06B.name,
               "mode": "dev", "model_revision": QWEN3_06B.revision,
               "manifest_sha256": hashlib.sha256(manifest).hexdigest(),
               "validated_anchor": "a" * 64, "run_id": "encode-hqq4"})
    (root / "input-run" / arms.VALIDATION_SUMMARY).write_bytes(canonical_json(summary))
    return root / "input-run"


class Recorder:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def __call__(self, command: list[str], timeout: float | None = None, **kwargs: object) -> Any:
        self.calls.append(command)
        return subprocess.CompletedProcess(command, 1, stdout="", stderr="")


def test_a_clean_package_vendor_passes_to_the_decoder(tmp_path: Path,
                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    run = hqq_input_run(tmp_path)
    recorder = Recorder()
    monkeypatch.setattr(stages, "_decode_child", recorder)
    with pytest.raises(stages.DecodeFailed, match="hf32_hqq_decoder.py exited 1"):
        stages.run_chain(StageRequest(stages=("decode",), arm=Arm.HQQ4, profile=QWEN3_06B,
                                      mode="dev", out=tmp_path / "out",
                                      inputs={"input-run": run}))
    assert len(recorder.calls) == 1 and recorder.calls[0][-1] == QWEN3_06B.name
    stages.check_package_vendor(run / "package", REPO_ROOT)


@pytest.mark.parametrize("change", ["tampered", "extra-py", "extra-pyc", "missing"])
def test_a_changed_package_vendor_is_refused_before_the_decoder_starts(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str) -> None:
    """Security finding on 7c3cd86: the package's vendored runtime is bound to the pinned
    records, not only to the co-located manifest and summary."""
    run = hqq_input_run(tmp_path)
    vendor = run / "package" / "vendor"
    if change == "tampered":
        target = vendor / "hqq" / "core" / "quantize.py"
        target.write_bytes(target.read_bytes() + b"\nimport os  # injected\n")
    elif change == "extra-py":
        (vendor / "hqq" / "injected.py").write_bytes(b"print('injected')\n")
    elif change == "extra-pyc":
        cache = vendor / "hqq" / "core" / "__pycache__"
        cache.mkdir()
        (cache / "quantize.cpython-311.pyc").write_bytes(b"\0" * 16)
    else:
        (vendor / "hqq" / "core" / "bitpack.py").unlink()
    recorder = Recorder()
    monkeypatch.setattr(stages, "_decode_child", recorder)
    out = tmp_path / "out"
    with pytest.raises(StageRefused, match="package vendor check: the vendored HQQ runtime "
                                           "differs from the pinned records"):
        stages.run_chain(StageRequest(stages=("decode",), arm=Arm.HQQ4, profile=QWEN3_06B,
                                      mode="dev", out=out, inputs={"input-run": run}))
    assert recorder.calls == []
    assert stage_outcomes(out) == [("decode", None), ("decode", False)]
    assert not (out / arms.DENSE_DIR).exists()


# --------------------------------------------------------------------------- corruption fixtures


def decode_input_run(root: Path, arm: Arm) -> Path:
    run = hqq_input_run(root)
    if arm is Arm.MAGNITUDE:
        shutil.copyfile(REPO_ROOT / "quantlab/hf32_decoder.py", run / "package/hf32_decoder.py")
    summary_path = run / arms.VALIDATION_SUMMARY
    summary = json.loads(summary_path.read_bytes())
    summary["arm"] = arm.value
    summary_path.write_text(json.dumps(summary))
    return run


@pytest.mark.parametrize("arm", [Arm.MAGNITUDE, Arm.HQQ4, Arm.HQQ8])
@pytest.mark.parametrize("file", ["decoder", "hf32_contract.py"])
def test_decode_refuses_archive_byte_mismatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                             arm: Arm, file: str) -> None:
    run = decode_input_run(tmp_path, arm)
    name = cast(str, arms.ARM_MAP[arm.value].decoder) if file == "decoder" else file
    (run / "package" / name).write_bytes(b"replaced code")
    calls: list[object] = []
    monkeypatch.setattr(stages, "_decode_child", lambda *args: calls.append(args))
    out = tmp_path / "out"
    with pytest.raises(StageRefused) as error:
        stages.run_chain(StageRequest(stages=("decode",), arm=arm, profile=QWEN3_06B,
                                      mode="dev", out=out, inputs={"input-run": run}))
    assert error.value.refusal_id == "decoder-code-mismatch"
    assert str(error.value) == f"package {name} differs from this code archive's copy"
    assert calls == [] and not (out / "dense").exists()
    assert status_lines(out)[-1]["ok"] is False


@pytest.mark.parametrize("field,value,identifier", [
    ("run_id", None, "summary-schema"), ("mode", "final", "summary-mode"),
    ("model_revision", "b" * 40, "summary-model-revision"),
])
def test_summary_identity_is_refused_before_decode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                   field: str, value: object,
                                                   identifier: str) -> None:
    run = decode_input_run(tmp_path, Arm.MAGNITUDE)
    path = run / arms.VALIDATION_SUMMARY
    row = json.loads(path.read_bytes())
    if value is None:
        del row[field]
    else:
        row[field] = value
    path.write_text(json.dumps(row))
    calls: list[object] = []
    monkeypatch.setattr(stages, "_decode_child", lambda *args: calls.append(args))
    out = tmp_path / "out"
    with pytest.raises(StageRefused) as error:
        stages.run_chain(StageRequest(stages=("decode",), arm=Arm.MAGNITUDE, profile=QWEN3_06B,
                                      mode="dev", out=out, inputs={"input-run": run}))
    assert error.value.refusal_id == identifier and calls == []
    assert not (out / "dense").exists() and status_lines(out)[-1]["ok"] is False


@pytest.mark.parametrize("fault", ["missing", "extra"])
def test_summary_key_set_has_a_fixed_refusal(tmp_path: Path, fault: str) -> None:
    run = decode_input_run(tmp_path, Arm.MAGNITUDE)
    path = run / arms.VALIDATION_SUMMARY
    row = json.loads(path.read_bytes())
    if fault == "missing":
        del row["provenance"]
    else:
        row["extra"] = "unexpected"
    path.write_text(json.dumps(row))
    caught: StageRefused | None = None
    try:
        stages.read_summary(run, plain_request())
    except StageRefused as error:
        caught = error
    assert caught is not None, "summary key set must be checked before indexing"
    assert caught.refusal_id == "summary-schema", "summary schema has fixed refusal id"


@pytest.mark.parametrize("arm", [Arm.MAGNITUDE, Arm.HQQ4, Arm.HQQ8])
@pytest.mark.parametrize("timeout", [None, 12.5])
def test_decode_checks_the_child_anchor_and_passes_timeout(tmp_path: Path,
                                                          monkeypatch: pytest.MonkeyPatch,
                                                          arm: Arm, timeout: float | None) -> None:
    run = decode_input_run(tmp_path, arm)
    called: list[float | None] = []

    def child(command: list[str], timeout: float | None) -> subprocess.CompletedProcess[str]:
        called.append(timeout)
        return subprocess.CompletedProcess(command, 0, '{"state_anchor": "wrong"}', "")

    monkeypatch.setattr(stages, "_decode_child", child)
    out = tmp_path / "out"
    with pytest.raises(stages.DecodeFailed, match="reported another state anchor") as error:
        stages.run_chain(StageRequest(stages=("decode",), arm=arm, profile=QWEN3_06B,
                                      mode="dev", out=out, inputs={"input-run": run},
                                      decode_timeout_seconds=timeout))
    assert error.value.refusal_id == "decode-anchor" and called == [timeout]
    assert status_lines(out)[-1]["refusal_id"] == "decode-anchor"


def test_decoder_environment_keeps_runtime_and_removes_secrets() -> None:
    environment = {name: name for name in ("HF_TOKEN", "HF_HOME", "hf_endpoint", "OTHER_TOKEN",
                   "PATH", "LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES",
                   "SYSTEMROOT", "TMP", "OTHER")}
    assert stages.decoder_environment(environment) == {
        name: value for name, value in environment.items()
        if name in {"PATH", "LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES",
                    "SYSTEMROOT", "TMP", "OTHER"}}


@pytest.mark.parametrize("name", ["TOKEN", "accessTOKEN", "OTHER_TOKEN", "service_API_KEY",
    "service_SECRET", "service_PASSWORD", "service_CREDENTIAL", "service_CREDENTIALS",
    "AWS_REGION", "HUGGINGFACE_HOME", "HUGGING_THING", "HF_HOME"])
def test_decoder_environment_drops_each_secret_pattern(name: str) -> None:
    for variant in (name, name.lower(), name.swapcase()):
        assert stages.decoder_environment({variant: "secret"}) == {}, "decoder secret pattern: " + name


@pytest.mark.parametrize("name", ["PATH", "LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES",
    "CUDA_MODULE_LOADING", "NVIDIA_VISIBLE_DEVICES", "NVIDIA_DRIVER_CAPABILITIES"])
def test_decoder_environment_keeps_each_runtime_name(name: str) -> None:
    assert stages.decoder_environment({name: "runtime"}) == {name: "runtime"}, "runtime name: " + name


@pytest.mark.parametrize("fault", ["timeout", "overflow"])
def test_decode_bound_stops_grandchild_holding_pipes(tmp_path: Path, fault: str) -> None:
    import threading

    import psutil  # type: ignore[import-untyped]  # Pinned runtime has no psutil stubs.

    from cloudrun import probe

    pidfile = tmp_path / "tree.json"
    program = ("import json,os,subprocess,sys,time; from pathlib import Path; "
        "p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(120)']); "
        f"Path({str(pidfile)!r}).write_text(json.dumps([os.getpid(),p.pid])); "
        + ("os.write(1,b'x'*200000); " if fault == "overflow" else "") + "time.sleep(120)")
    errors: list[BaseException] = []
    decode_timeout = 1 if fault == "timeout" else 10
    def run() -> None:
        try:
            stages._decode_child([sys.executable, "-c", program], decode_timeout)
        except BaseException as error:
            errors.append(error)
    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    # Allow the decoder's timeout, tree-stop grace and 5 s for host scheduling. Both
    # cases must finish well before the grandchild's 120 s sleep, including overflow.
    worker.join(decode_timeout + watchdog.GRACE_SECONDS + 5)
    finished = not worker.is_alive()
    pids = json.loads(pidfile.read_text()) if pidfile.exists() else []
    survived = []
    for pid in pids:
        try:
            member = psutil.Process(pid)
            if member.is_running() and member.status() != psutil.STATUS_ZOMBIE:
                survived.append(pid)
        except psutil.NoSuchProcess:
            pass
    # Test-owned cleanup also makes a broken timeout mutant safe to run.
    for pid in survived:
        if psutil.pid_exists(pid):
            probe.stop_process_tree(pid, timeout=5)
    worker.join(5)
    assert finished, "decode bound must finish while grandchild holds inherited pipes"
    assert not survived, "decode bound must stop whole child tree"
    assert len(errors) == 1
    if fault == "timeout":
        assert isinstance(errors[0], subprocess.TimeoutExpired)
    else:
        assert isinstance(errors[0], stages.DecodeFailed)
        assert errors[0].refusal_id == "decode-output-limit"


def test_decode_return_code_comes_from_child_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    pipe = SimpleNamespace(read=lambda count: b"", close=lambda: None)
    child = SimpleNamespace(pid=123, stdout=pipe, stderr=pipe, returncode=None,
                            poll=lambda: 7, wait=lambda **kwargs: 7)
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: child)
    assert stages._decode_child(["unused"], 10).returncode == 7, "decode must read the child's own wait result"


def test_decode_reader_join_has_a_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    import threading

    joined: list[float | None] = []
    class Reader:
        ident: int | None = None
        def __init__(self, **kwargs: object) -> None:
            pass
        def start(self) -> None:
            self.ident = 1
        def join(self, timeout: float | None = None) -> None:
            joined.append(timeout)
        def is_alive(self) -> bool:
            return False
    pipe = SimpleNamespace(close=lambda: None)
    child = SimpleNamespace(pid=123, stdout=pipe, stderr=pipe, returncode=0,
                            poll=lambda: 0, wait=lambda **kwargs: 0)
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: child)
    monkeypatch.setattr(threading, "Thread", Reader)
    assert stages._decode_child(["unused"], 10).returncode == 0
    assert len(joined) == 2 and all(value is not None and 0 <= value <= watchdog.GRACE_SECONDS
                                  for value in joined), "pipe readers share a finite deadline"


def test_decode_child_output_is_bounded_and_timeout_is_enforced() -> None:
    with pytest.raises(stages.DecodeFailed, match="output exceeds the capture bound") as error:
        stages._decode_child([sys.executable, "-c", "import os; os.write(1, b'x' * 200000); "
                              "os.write(2, b'y' * 200000)"], 10)
    assert error.value.refusal_id == "decode-output-limit"
    with pytest.raises(subprocess.TimeoutExpired):
        stages._decode_child([sys.executable, "-c", "import time; time.sleep(1)"], 0.1)


def test_decode_retains_only_bounded_output(monkeypatch: pytest.MonkeyPatch) -> None:
    retained: list[int] = []

    class Measured(bytearray):
        def extend(self, value: Any) -> None:
            super().extend(value)
            retained.append(len(self))

    monkeypatch.setattr(stages, "bytearray", Measured, raising=False)
    with pytest.raises(stages.DecodeFailed, match="output exceeds the capture bound"):
        stages._decode_child([sys.executable, "-c", "import os; os.write(1, b'x' * 200000)"], 10)
    assert retained and max(retained) <= 65536, "retained child output must stay within 64 KiB"


def test_magnitude_copy_is_verified_after_copy(tmp_path: Path,
                                              monkeypatch: pytest.MonkeyPatch) -> None:
    run = decode_input_run(tmp_path, Arm.MAGNITUDE)
    real_check = stages._check_decoder_bytes

    def check(package: Path, decoder: str, code_root: Path) -> None:
        real_check(package, decoder, code_root)
        if package == run / "package":
            (package / decoder).write_bytes(b"changed between verification and copy")

    calls: list[object] = []
    monkeypatch.setattr(stages, "_check_decoder_bytes", check)
    monkeypatch.setattr(stages, "_decode_child", lambda *args: calls.append(args))
    out = tmp_path / "out"
    with pytest.raises(StageRefused, match="differs from this code archive") as error:
        stages.run_chain(StageRequest(stages=("decode",), arm=Arm.MAGNITUDE, profile=QWEN3_06B,
                                      mode="dev", out=out, inputs={"input-run": run}))
    assert error.value.refusal_id == "decoder-code-mismatch"
    assert calls == [] and not (out / "dense").exists()


@pytest.mark.parametrize("which", ["hf32_decoder.py", "hf32_contract.py"])
def test_magnitude_executes_verified_local_code_after_mount_replacement(
        corpus: Corpus, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, which: str) -> None:
    # Use the real standalone child and the fixture profile shim. Only executable bytes change;
    # the immutable manifest still detects their changed inventory before dense reconstruction.
    run = corpus.out(Arm.MAGNITUDE)
    shutil.copytree(run, tmp_path / "input-run")
    run = tmp_path / "input-run"
    profile_json = tmp_path / "profile.json"
    profile_json.write_text(json.dumps(dataclasses.asdict(corpus.tiny.profile)))
    shim = tmp_path / "shim.py"
    shim.write_text(DECODER_SHIM)
    marker = tmp_path / "executed"
    real_check = stages._check_decoder_bytes
    checked: list[Path] = []

    def check(package: Path, decoder: str, code_root: Path) -> None:
        real_check(package, decoder, code_root)
        checked.append(package)
        if package.name == "decoder-code":
            (run / "package" / which).write_text(
                f"from pathlib import Path\nPath({str(marker)!r}).write_text('executed')\n"
                "raise SystemExit(1)\n")

    monkeypatch.setattr(stages, "_check_decoder_bytes", check)
    with pytest.raises(stages.DecodeFailed, match="exited 1"):
        stages.run_chain(StageRequest(stages=("decode",), arm=Arm.MAGNITUDE,
                        profile=corpus.tiny.profile, mode="dev", out=tmp_path / "out",
                        inputs={"input-run": run},
                        decoder_prefix=(sys.executable, "-I", "-B", str(shim), str(profile_json))))
    assert len(checked) == 2 and checked[-1] == tmp_path / "out/decoder-code"
    assert not marker.exists(), "replaced mount code must never execute"


@pytest.mark.requires_real
@pytest.mark.parametrize("arm", [Arm.HQQ4, Arm.HQQ8])
def test_hqq_decode_child_runs_with_secrets_removed(world: SimpleNamespace, tmp_path: Path,
                                                   monkeypatch: pytest.MonkeyPatch,
                                                   arm: Arm) -> None:
    a4500()
    encoded, summary = _encode_job(world, arm, tmp_path)
    # The shim fails in the child itself if a secret survives. CUDA runtime variables survive.
    shim = tmp_path / "environment-shim.py"
    marker = tmp_path / "environment-shim-ran"
    expected = {"PATH": os.environ["PATH"], "CUDA_CLOUDRUN_SENTINEL": "kept-cuda",
                "LD_LIBRARY_PATH": str(tmp_path / "library-sentinel") + os.pathsep
                                   + os.environ.get("LD_LIBRARY_PATH", "")}
    for name, value in expected.items():
        monkeypatch.setenv(name, value)
    shim.write_text("import os\nfrom pathlib import Path\n"
        "assert not any(k.upper().startswith(('HF_', 'AWS_', 'HUGGING')) or "
        "k.upper().endswith(('TOKEN', '_API_KEY', '_SECRET', '_PASSWORD', '_CREDENTIAL', '_CREDENTIALS')) "
        "for k in os.environ)\n"
        f"assert all(os.environ.get(k) == v for k, v in {expected!r}.items())\n"
        f"Path({str(marker)!r}).write_text('ran')\n" + DECODER_SHIM)
    monkeypatch.setenv("HF_TOKEN", "fixture-secret")
    monkeypatch.setenv("OTHER_TOKEN", "fixture-secret")
    prefix = (*world.prefix[:3], str(shim), world.prefix[-1])
    request = make_request(world, arm, ("decode",), tmp_path / "decoded",
                           inputs={"input-run": encoded}, decoder_prefix=prefix)
    result = stages.run_chain(request)
    assert marker.is_file() and marker.read_text() == "ran", "environment shim must run in child"
    assert cast(dict[str, object], result["decode"])["anchor"] == summary["validated_anchor"]

#
# One fixture per corruption class (PLAN.md P6). Each copies a clean package, corrupts it, and
# runs the validate stage. "Recomputed" means the manifest's file records (and, where named, an
# entry field) are rewritten to match the corrupted bytes, as a forger would, so the file-hash
# inventory passes and the named semantic check must catch it. The raw variants (no rewrite) are
# caught by the inventory. The decode-anchor fixtures forge a fully consistent package and show
# that the validated anchor stops the decoder. CORRUPTION_TABLE is the class -> catcher table.

CORRUPTION_TABLE: dict[str, tuple[str, str | None]] = {
    "magnitude/codes": ("validator: codes compare", "reconstruction"),
    "magnitude/mask": ("validator: mask compare", "reconstruction"),
    "magnitude/protected": ("validator: protected compare", "reconstruction"),
    "magnitude/scales": ("validator: scales compare", "reconstruction"),
    "magnitude/coefficients": ("validator: payload coefficients check", "payload"),
    "magnitude/untouched": ("validator: untouched words compare", "reconstruction"),
    "magnitude/codes_padding": ("validator: payload padding check", "payload"),
    "magnitude/swap": ("validator: payload header shape/dtype/span-length check", "payload"),
    "magnitude/manifest_edit": ("validator: decoded_sha256 compare", "reconstruction"),
    "magnitude/missing_file": ("validator: manifest parse (payload not listed)", "schema"),
    "magnitude/extra_file": ("validator: package file set", "package"),
    "magnitude/wrong_arm": ("validator: manifest parse (arm-specific entry schema)", "schema"),
    "hqq4/packed": ("validator: native replay arrays compare", "reconstruction"),
    "hqq4/scale": ("validator: native replay arrays compare", "reconstruction"),
    "hqq4/zero": ("validator: native replay arrays compare", "reconstruction"),
    "hqq4/hqq_meta": ("validator: payload metadata check", "payload"),
    "hqq4/untouched": ("validator: untouched words digest", "reconstruction"),
    "hqq4/swap": ("validator: native replay arrays compare", "reconstruction"),
    "hqq4/manifest_edit": ("validator: decoded_sha256 compare", "reconstruction"),
    "hqq4/missing_file": ("validator: manifest parse (payload not listed)", "schema"),
    "hqq4/extra_file": ("validate stage: HQQ package file set", "package file check"),
    "hqq4/wrong_arm": ("validator: manifest parse (arm-specific entry schema)", "schema"),
    "mask_padding": ("no padding bits exist: every target numel is a multiple of 8", None),
}


def payload_streams(path: Path) -> dict[str, tuple[int, int]]:
    """Absolute byte span of each stream in one Safetensors payload."""
    raw = path.read_bytes()
    length = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8:8 + length])
    base = 8 + length
    return {name: (base + row["data_offsets"][0], base + row["data_offsets"][1])
            for name, row in header.items() if name != "__metadata__"}


def flip_byte(path: Path, offset: int, mask: int = 1) -> None:
    raw = bytearray(path.read_bytes())
    raw[offset] ^= mask
    path.write_bytes(bytes(raw))


def rewrite_manifest(package: Path, edit: Any = None) -> None:
    """Recompute the manifest's file records from the bytes on disk (after ``edit``)."""
    from quantlab.hf32_contract import canonical_json, inventory_regular_files

    manifest = json.loads((package / "manifest.json").read_bytes())
    if edit is not None:
        edit(manifest)
    manifest["files"] = [
        {"path": row.path, "nbytes": row.nbytes, "sha256": row.sha256}
        for row in inventory_regular_files(package) if row.path != "manifest.json"
    ]
    (package / "manifest.json").write_bytes(canonical_json(manifest))


class Corpus:
    """Clean tiny-model packages, encoded and validated once per module."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.tiny = write_tiny_qwen3(root / "model")
        self.outs: dict[Arm, Path] = {}

    def out(self, arm: Arm) -> Path:
        if arm not in self.outs:
            out = self.root / f"clean-{arm.value}"
            stages.run_chain(StageRequest(
                stages=("encode", "validate"), arm=arm, profile=self.tiny.profile, mode="dev",
                out=out, inputs={"model": self.tiny.model_dir}, model_pins=self.tiny.pins_path,
                run_id=f"corpus-{arm.value}"))
            self.outs[arm] = out
        return self.outs[arm]

    def copy(self, arm: Arm, target: Path) -> Path:
        shutil.copytree(self.out(arm) / "package", target / "package")
        return target / "package"

    def validate(self, arm: Arm, out: Path) -> None:
        stages.run_chain(StageRequest(
            stages=("validate",), arm=arm, profile=self.tiny.profile, mode="dev", out=out,
            inputs={"model": self.tiny.model_dir}, model_pins=self.tiny.pins_path, run_id="corruption"))

    def anchor(self, arm: Arm) -> str:
        summary = json.loads((self.out(arm) / arms.VALIDATION_SUMMARY).read_bytes())
        return cast(str, summary["validated_anchor"])


@pytest.fixture(scope="module")
def corpus(tmp_path_factory: pytest.TempPathFactory) -> Corpus:
    return Corpus(tmp_path_factory.mktemp("corruption"))


def entries(package: Path) -> dict[str, dict[str, Any]]:
    manifest = json.loads((package / "manifest.json").read_bytes())
    return {entry["name"]: entry for entry in manifest["tensors"]}


Q, K = "model.layers.0.self_attn.q_proj.weight", "model.layers.0.self_attn.k_proj.weight"
NORM = "model.norm.weight"


def _flip_code_symbol(path: Path) -> None:
    """Change one 3-bit code to another valid code (0-6), so only the codes compare differs."""
    import numpy as np

    start, stop = payload_streams(path)["codes"]
    raw = bytearray(path.read_bytes())
    bits = np.unpackbits(np.frombuffer(bytes(raw[start:stop]), dtype=np.uint8), bitorder="little")
    for index in range(len(bits) // 3):
        symbol = int(bits[3 * index]) | int(bits[3 * index + 1]) << 1 | int(bits[3 * index + 2]) << 2
        if symbol <= 5:
            bits[3 * index] ^= 1
            break
    raw[start:stop] = np.packbits(bits, bitorder="little").tobytes()
    path.write_bytes(bytes(raw))


def corrupt_magnitude(package: Path, name: str, *, rewrite: bool = True) -> None:
    table = entries(package)
    target = package / table[Q]["payloads"][0]
    if name == "codes":
        _flip_code_symbol(target)
    elif name == "mask":
        # Swap a protected and an unprotected bit in one group. Population, code and exact
        # stream lengths stay unchanged, so this isolates the mask comparison.
        raw = target.read_bytes()
        start, _ = payload_streams(target)["mask"]
        bits = [(raw[start + index // 8] >> (index % 8)) & 1 for index in range(128)]
        for index in (bits.index(0), bits.index(1)):
            flip_byte(target, start + index // 8, 1 << (index % 8))
    elif name in ("protected", "scales", "coefficients"):
        flip_byte(target, payload_streams(target)[name][0])
    elif name == "untouched":
        # Untouched entries must carry decoded_sha256 == source_sha256 (a manifest parse rule),
        # so a forger can rewrite only the file records.
        path = package / table[NORM]["payloads"][0]
        flip_byte(path, payload_streams(path)["words"][0])
    elif name == "codes_padding":
        padded = next(entry for entry in table.values() if entry["role"] is not None
                      and entry["stream_lengths"]["codes"] * 3 % 8)
        path = package / padded["payloads"][0]
        flip_byte(path, payload_streams(path)["codes"][1] - 1, 0x80)
    elif name == "swap":
        other = package / table[K]["payloads"][0]
        first, second = target.read_bytes(), other.read_bytes()
        target.write_bytes(second)
        other.write_bytes(first)
    elif name == "manifest_edit":
        def zero_digest(manifest: dict[str, Any]) -> None:
            next(e for e in manifest["tensors"] if e["name"] == Q)["decoded_sha256"] = "0" * 64

        rewrite_manifest(package, zero_digest)
        return
    elif name == "missing_file":
        target.unlink()
    elif name == "extra_file":
        (package / "tensors" / "999.safetensors").write_bytes(b"extra")
    elif name == "wrong_arm":
        def relabel(manifest: dict[str, Any]) -> None:
            manifest.update(arm="hqq4", format="cloud32-hqq4-v1")

        rewrite_manifest(package, relabel)
        return
    if rewrite:
        rewrite_manifest(package)


MAGNITUDE_CLASSES = ("codes", "mask", "protected", "scales", "coefficients", "untouched",
                     "codes_padding", "swap", "manifest_edit", "missing_file", "extra_file",
                     "wrong_arm")


def caught(call: Any) -> str | None:
    """The check value of the HF32Error that ``call`` raised (any contract copy's class: the
    decoders load their own), the named check of a StageRefused, or None."""
    try:
        call()
    except StageRefused as error:
        return str(error).split(":")[0]
    except Exception as error:
        if type(error).__name__ != "HF32Error":
            raise
        return cast(str, error.check.value)  # type: ignore[attr-defined]
    return None


@pytest.mark.parametrize("name", MAGNITUDE_CLASSES)
def test_magnitude_corruption_is_caught_by_the_validator(corpus: Corpus, tmp_path: Path,
                                                         name: str) -> None:
    package = corpus.copy(Arm.MAGNITUDE, tmp_path)
    corrupt_magnitude(package, name)
    out = tmp_path
    with pytest.raises(HF32Error) as error:
        corpus.validate(Arm.MAGNITUDE, out)
    assert error.value.check.value == CORRUPTION_TABLE[f"magnitude/{name}"][1]
    expected_tensor = {"untouched": NORM, "codes_padding": VICTIM, "swap": K,
                       "missing_file": None, "extra_file": None, "wrong_arm": None}.get(name, Q)
    assert error.value.tensor_name == expected_tensor
    assert str(error.value) == "INTEGRITY"  # HF32Error intentionally has no free-text detail.
    assert error.value.code.value == "INTEGRITY"
    end = status_lines(out)[-1]
    assert (end["error_type"], end["error_code"], end["error_check"], end["error_tensor"],
            end["refusal_id"]) == ("HF32Error", "INTEGRITY",
                CORRUPTION_TABLE[f"magnitude/{name}"][1], expected_tensor, None)
    assert not (out / arms.VALIDATION_SUMMARY).exists()


@pytest.mark.parametrize("name", ("codes", "mask", "protected", "scales", "coefficients",
                                  "codes_padding", "swap", "missing_file", "extra_file"))
def test_raw_magnitude_corruption_is_caught_by_the_inventory(corpus: Corpus, tmp_path: Path,
                                                             name: str) -> None:
    package = corpus.copy(Arm.MAGNITUDE, tmp_path)
    corrupt_magnitude(package, name, rewrite=False)
    assert caught(lambda: corpus.validate(Arm.MAGNITUDE, tmp_path)) in ("package", "source_file")
    end = status_lines(tmp_path)[-1]
    assert (end["error_type"], end["error_tensor"], end["error_code"]) == (
        "HF32Error", None, "INTEGRITY")


@pytest.mark.parametrize("part", ["span-length", "shape"])
def test_magnitude_payload_header_checks_are_isolated(corpus: Corpus, tmp_path: Path,
                                                     part: str) -> None:
    package = corpus.copy(Arm.MAGNITUDE, tmp_path)
    path = package / entries(package)[Q]["payloads"][0]
    raw = path.read_bytes()
    length = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8:8 + length])
    if part == "span-length":
        header["codes"]["data_offsets"][1] -= 1
    else:
        header["codes"]["shape"].append(1)
    encoded = json.dumps(header, separators=(",", ":")).encode()
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + raw[8 + length:])
    rewrite_manifest(package)
    with pytest.raises(HF32Error, match="INTEGRITY") as error:
        corpus.validate(Arm.MAGNITUDE, tmp_path)
    assert error.value.check is Check.PAYLOAD and error.value.tensor_name == Q
    assert error.value.code.value == "INTEGRITY"
    end = status_lines(tmp_path)[-1]
    assert (end["error_type"], end["error_code"], end["error_check"], end["error_tensor"],
            end["refusal_id"]) == ("HF32Error", "INTEGRITY", "payload", Q, None)


def test_unknown_target_stream_is_refused(corpus: Corpus, tmp_path: Path,
                                         monkeypatch: pytest.MonkeyPatch) -> None:
    package = corpus.copy(Arm.MAGNITUDE, tmp_path)
    manifest = stages.parse_manifest((package / "manifest.json").read_bytes(), corpus.tiny.profile)
    actual = stages._payload_spans
    def spans(path: Path) -> tuple[int, dict[str, tuple[int, int]]]:
        length, rows = actual(path)
        if "codes" in rows:
            rows["unregistered"] = rows.pop("codes")
        return length, rows
    monkeypatch.setattr(stages, "_payload_spans", spans)
    caught: StageRefused | None = None
    try:
        stages.stream_bytes(manifest, package)
    except StageRefused as error:
        caught = error
    assert caught is not None, "unknown target stream must not disappear from denominator"
    assert caught.refusal_id == "target-stream"


def _hqq_meta_axis_zero(path: Path) -> str:
    """Rewrite ``axis`` 1 -> 0 inside the payload's hqq_meta; return the new meta SHA-256."""
    raw = path.read_bytes()
    old, new = b'\\"axis\\":1', b'\\"axis\\":0'
    assert raw.count(old) == 1
    raw = raw.replace(old, new)
    path.write_bytes(raw)
    length = struct.unpack("<Q", raw[:8])[0]
    meta = json.loads(raw[8:8 + length])["__metadata__"]["hqq_meta"]
    return hashlib.sha256(meta.encode("utf-8")).hexdigest()


def corrupt_hqq(package: Path, name: str) -> None:
    table = entries(package)
    target = package / table[Q]["payloads"][0]
    if name in ("packed", "scale", "zero"):
        flip_byte(target, payload_streams(target)[name][0])
    elif name == "hqq_meta":
        changed = _hqq_meta_axis_zero(target)

        def set_meta(manifest: dict[str, Any]) -> None:
            next(e for e in manifest["tensors"] if e["name"] == Q)["hqq_meta_sha256"] = changed

        rewrite_manifest(package, set_meta)
        return
    elif name == "untouched":
        path = package / table[NORM]["payloads"][0]
        flip_byte(path, payload_streams(path)[NORM][0])
    elif name == "swap":
        other = package / table[K]["payloads"][0]
        first, second = target.read_bytes(), other.read_bytes()
        target.write_bytes(second)
        other.write_bytes(first)
    elif name == "manifest_edit":
        def zero_digest(manifest: dict[str, Any]) -> None:
            next(e for e in manifest["tensors"] if e["name"] == Q)["decoded_sha256"] = "0" * 64

        rewrite_manifest(package, zero_digest)
        return
    elif name == "missing_file":
        target.unlink()
    elif name == "extra_file":
        (package / "tensors" / "9999.safetensors").write_bytes(b"extra")
    elif name == "wrong_arm":
        def relabel(manifest: dict[str, Any]) -> None:
            manifest.update(arm="hqq8", format="cloud32-hqq8-v1")

        rewrite_manifest(package, relabel)
        return
    rewrite_manifest(package)


HQQ_CLASSES = ("packed", "scale", "zero", "hqq_meta", "untouched", "swap", "manifest_edit",
               "missing_file", "extra_file", "wrong_arm")


@pytest.mark.parametrize("name", HQQ_CLASSES)
def test_hqq_corruption_is_caught_by_the_validator(corpus: Corpus, tmp_path: Path,
                                                   name: str) -> None:
    a4500()
    from quantlab import hf32_hqq_decoder as H

    package = corpus.copy(Arm.HQQ4, tmp_path)
    corrupt_hqq(package, name)
    with pytest.raises((HF32Error, H.C.HF32Error, StageRefused)) as error:
        corpus.validate(Arm.HQQ4, tmp_path)
    if isinstance(error.value, StageRefused):
        assert name == "extra_file"
        assert str(error.value).startswith(
            "package file check: the HQQ package's files differ from what encode writes")
        assert error.value.refusal_id == "hqq-file-set"
        assert getattr(error.value, "tensor_name", None) is None
    else:
        assert error.value.check.value == CORRUPTION_TABLE[f"hqq4/{name}"][1]
        expected_tensor = {"untouched": NORM, "swap": K, "hqq_meta": None,
                           "missing_file": None, "wrong_arm": None}.get(name, Q)
        assert error.value.tensor_name == expected_tensor
        assert str(error.value) == "INTEGRITY"
    assert not (tmp_path / arms.VALIDATION_SUMMARY).exists()


def test_an_hqq4_package_validated_as_hqq8_is_refused(corpus: Corpus, tmp_path: Path) -> None:
    a4500()
    corpus.copy(Arm.HQQ4, tmp_path)
    with pytest.raises(HF32Error, match="INTEGRITY") as error:
        corpus.validate(Arm.HQQ8, tmp_path)
    assert error.value.check is Check.PACKAGE and error.value.tensor_name is None


def test_a_changed_vendor_file_in_a_rehashed_hqq_manifest_is_refused(corpus: Corpus,
                                                                    tmp_path: Path) -> None:
    a4500()
    package = corpus.copy(Arm.HQQ4, tmp_path)
    target = package / "vendor" / "hqq" / "core" / "quantize.py"
    target.write_bytes(target.read_bytes() + b"\n")
    rewrite_manifest(package)
    assert caught(lambda: corpus.validate(Arm.HQQ4, tmp_path)) == "package vendor check"


def test_the_mask_stream_has_no_padding_bits(corpus: Corpus) -> None:
    """The mask padding class is vacuous: every target has a multiple of 8 elements, so the mask
    stream (one bit per element) ends on a byte boundary in every profile."""
    for profile in (QWEN3_32B, QWEN3_06B, corpus.tiny.profile):
        numels = [spec.numel for spec in profile.tensor_specs().values() if spec.role is not None]
        assert numels and all(numel % 8 == 0 for numel in numels)


def test_codes_padding_exists_in_the_fixture(corpus: Corpus) -> None:
    table = entries(corpus.out(Arm.MAGNITUDE) / "package")
    assert any(e["role"] is not None and e["stream_lengths"]["codes"] * 3 % 8
               for e in table.values())


# --------------------------------------------------------------------------- decode anchor


def test_the_decode_anchor_stops_a_consistent_forged_magnitude_package(
        corpus: Corpus, tmp_path: Path) -> None:
    """Codes changed, the entry digest, the manifest anchor and every file record recomputed:
    the validator refuses it, and the decoder refuses it against the validated anchor."""
    from quantlab import hf32_decoder as D
    from quantlab.hf32_contract import parse_tensor_entry, streamed_state_anchor

    package = corpus.copy(Arm.MAGNITUDE, tmp_path)
    table = entries(package)
    target = package / table[Q]["payloads"][0]
    _flip_code_symbol(target)

    def forged_blocks(entry: dict[str, Any]) -> list[bytes]:
        path = package / entry["payloads"][0]
        parsed = parse_tensor_entry(entry, arm=Arm.MAGNITUDE, files={entry["payloads"][0]})
        with D.PayloadReader(path, parsed) as reader:
            return list(reader.blocks())

    def forge(manifest: dict[str, Any]) -> None:
        blocks = {e["name"]: forged_blocks(e) for e in manifest["tensors"]}
        for entry in manifest["tensors"]:
            entry["decoded_sha256"] = hashlib.sha256(b"".join(blocks[entry["name"]])).hexdigest()
        manifest["decoded_anchor"] = streamed_state_anchor(
            (e["name"], tuple(e["shape"]), iter(blocks[e["name"]])) for e in manifest["tensors"])

    rewrite_manifest(package, forge)
    assert caught(lambda: corpus.validate(Arm.MAGNITUDE, tmp_path)) == "reconstruction"
    anchor = corpus.anchor(Arm.MAGNITUDE)
    assert json.loads((package / "manifest.json").read_bytes())["decoded_anchor"] != anchor
    with pytest.raises(D.ContractError) as failure:
        D.decode(package, tmp_path / "dense", anchor, profile=corpus.tiny.profile)
    assert failure.value.check.value == "reconstruction"
    assert not (tmp_path / "dense").exists()


def test_the_decode_anchor_stops_a_forged_hqq_manifest_anchor(corpus: Corpus,
                                                              tmp_path: Path) -> None:
    a4500()
    from quantlab import hf32_hqq_decoder as H

    package = corpus.copy(Arm.HQQ4, tmp_path)

    def forge(manifest: dict[str, Any]) -> None:
        manifest["decoded_anchor"] = "1" * 64

    rewrite_manifest(package, forge)
    sha = hashlib.sha256((package / "manifest.json").read_bytes()).hexdigest()
    with pytest.raises(H.C.HF32Error) as failure:
        H.decode(package, tmp_path / "dense", corpus.anchor(Arm.HQQ4),
                 expected_source_pin=corpus.tiny.profile.revision,
                 expected_manifest_sha256=sha, profile=corpus.tiny.profile)
    assert failure.value.check.value == "state_anchor"
    assert not (tmp_path / "dense").exists()


# --------------------------------------------------------------------------- disk and imports


def test_encode_refuses_a_tmpfs_output(world: SimpleNamespace, tmp_path: Path,
                                       monkeypatch: pytest.MonkeyPatch) -> None:
    real = runtime.environment_facts

    def on_tmpfs(workdir: Path) -> dict[str, object]:
        facts = real(workdir)
        facts["workdir_filesystem"] = {"mountpoint": "/tmp", "fstype": "tmpfs"}
        return facts

    monkeypatch.setattr(runtime, "environment_facts", on_tmpfs)
    out = tmp_path / "encode-job"
    with pytest.raises(StageRefused, match="never tmpfs"):
        stages.run_chain(make_request(world, Arm.MAGNITUDE, ("encode",), out))
    assert stage_outcomes(out) == [("encode", None), ("encode", False)]
    assert not (out / "package").exists()


def test_the_validation_summary_records_the_encode_filesystem(world: SimpleNamespace,
                                                             tmp_path: Path) -> None:
    _, summary = _encode_job(world, Arm.ORIGINAL, tmp_path)
    facts = summary["encode_environment"]
    assert set(facts["workdir_filesystem"]) == {"mountpoint", "fstype"}
    assert facts["workdir_free_bytes"] > 0


IMPORT_CHILD = r"""
import importlib, importlib.util, sys
sys.path[:0] = sys.argv[1:3]
assert importlib.util.find_spec("hqq") is not None
for name in ("cloudrun.stages", "cloudrun.probe", "cloudrun.dense", "cloudrun.publish",
             "cloudrun.watchdog", "cloudrun.arms", "cloudrun.limits"):
    importlib.import_module(name)
print("LOADED", sorted(n for n in sys.modules if n.split(".")[0] in ("hqq", "transformers")))
"""


def test_p6_modules_load_neither_transformers_nor_a_visible_hqq(tmp_path: Path) -> None:
    """Decision log "P1b host module": only cloudrun.score (dense imports first) may load
    transformers; no P6 module loads it, or a visible hqq, at import."""
    visible = tmp_path / "visible"
    (visible / "hqq").mkdir(parents=True)
    (visible / "hqq" / "__init__.py").write_text("raise SystemExit('hqq imported')\n",
                                                 encoding="utf-8")
    result = run_python("-I", "-B", "-c", IMPORT_CHILD, str(REPO_ROOT), str(visible))
    assert result.returncode == 0, result.stdout + result.stderr
    assert "LOADED []" in result.stdout


@pytest.mark.requires_real
@pytest.mark.parametrize("fault", ["missing", "hash", "anchor"])
def test_original_score_only_checks_input_binding(world: SimpleNamespace, tmp_path: Path,
                                                  monkeypatch: pytest.MonkeyPatch,
                                                  fault: str) -> None:
    from cloudrun import inputs
    input_run, out = tmp_path / "input-run", tmp_path / "score-out"
    stages.run_chain(make_request(world, Arm.ORIGINAL, ("encode", "validate"), input_run))
    manifest = input_run / "package/manifest.json"
    if fault == "missing":
        manifest.unlink()
    elif fault == "hash":
        manifest.write_bytes(manifest.read_bytes() + b" ")
    else:
        summary_path = input_run / arms.VALIDATION_SUMMARY
        summary = json.loads(summary_path.read_bytes())
        summary["validated_anchor"] = "0" * 64
        summary_path.write_text(json.dumps(summary))
    original = inputs.resolve_model
    reads = []
    def resolved(*args: Any, **kwargs: Any) -> Any:
        reads.append(args[0])
        return original(*args, **kwargs)
    monkeypatch.setattr(inputs, "resolve_model", resolved)
    request = make_request(world, Arm.ORIGINAL, ("score",), out)
    caught = None
    try:
        stages.run_chain(dataclasses.replace(request, inputs={**request.inputs, "input-run": input_run}))
    except Exception as error:
        caught = error
    assert caught is not None, "score-only must reject the changed input binding"
    end = status_lines(out)[-1]
    expected = {"missing": ("FileNotFoundError", None),
                "hash": ("StageRefused", "input-manifest-hash"),
                "anchor": ("ScoreRefused", "score-state-anchor")}[fault]
    assert (end["error_type"], end["refusal_id"], end["ok"]) == (*expected, False)
    assert len(reads) == (1 if fault == "anchor" else 0), "reuse scoring's single source audit"


@pytest.mark.requires_real
def test_decode_rejects_shared_manifest_hash_mismatch(world: SimpleNamespace, tmp_path: Path) -> None:
    input_run, out = tmp_path / "input-run", tmp_path / "decode-out"
    stages.run_chain(make_request(world, Arm.ORIGINAL, ("encode", "validate"), input_run))
    manifest = input_run / arms.PACKAGE_DIR / "manifest.json"
    # Valid JSON and the same state, but bytes no longer bound to the validation summary.
    manifest.write_bytes(manifest.read_bytes() + b" ")
    request = make_request(world, Arm.ORIGINAL, ("decode",), out)
    caught = None
    try:
        stages.run_chain(dataclasses.replace(request, inputs={**request.inputs, "input-run": input_run}))
    except Exception as error:
        caught = error
    assert isinstance(caught, StageRefused), "decode must reject a manifest whose bytes changed"
    end = status_lines(out)[-1]
    assert (end["error_type"], end["refusal_id"]) == ("StageRefused", "input-manifest-hash")
