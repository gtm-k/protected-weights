"""Synthetic process, bundle and failure routing tests."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import cast

import pytest
import torch

from quantlab.comparison_run import record
from quantlab.evaluate import canonical_json, file_sha256
from quantlab.run import ProgressWriter


def test_fresh_random_decoder_uses_written_files_only(tmp_path: Path) -> None:
    from quantlab.comparison import build_package
    from quantlab.comparison_decoder import state_hash

    state = {"w": torch.tensor([[0, 1, 2, 3, 4, 5, 6, 127]], dtype=torch.bfloat16)}
    package = tmp_path / "package"
    manifest = build_package(state, {"w"}, package, "random3-seed2129")
    output, evidence = tmp_path / "dense.safetensors", tmp_path / "evidence.json"
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            str(package / "comparison_decoder.py"),
            str(package),
            str(output),
            str(evidence),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    from safetensors.torch import load_file

    assert state_hash(load_file(str(output))) == manifest["state_sha256"]
    assert json.loads(evidence.read_text())["package_unchanged"] is True


def test_score_worker_rejects_decoder_or_quantizer_imports() -> None:
    script = """
import sys
from quantlab.dense_imports import dense_transformers_imports
dense_transformers_imports()
from quantlab.comparison_run import assert_score_imports_clean
assert_score_imports_clean()
for name in ('hqq.synthetic', 'termcolor', 'einops.test', 'quantlab.comparison_decoder'):
    sys.modules[name] = object()
    try:
        assert_score_imports_clean()
    except RuntimeError:
        pass
    else:
        raise AssertionError('score process accepted ' + name)
    del sys.modules[name]
print('score-import-boundary-ok')
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", script], capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "score-import-boundary-ok"


def test_family_unavailability_preserves_random_and_distinguishes_not_run() -> None:
    from quantlab.comparison_run import arm_schedule

    assert arm_schedule({"hqq_available": False}) == {
        "hqq3": "not-run-family-unavailable",
        "hqq4": "not-run-family-unavailable",
        "random3-seed2129": "pending",
    }
    assert arm_schedule({"hqq_available": True})["hqq3"] == "pending"


def test_shared_preflight_detects_input_mutation_before_independent_arm(tmp_path: Path) -> None:
    from quantlab.comparison_run import shared_preflight

    path = tmp_path / "input"
    path.write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="input hash"):
        shared_preflight(tmp_path, {str(path): "0" * 64}, cuda=False, minimum_free=1)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not os.environ.get("QUANTLAB_COMPARISON_DEPS"),
    reason="explicit isolated HQQ dependency directory and CUDA required",
)
def test_actual_hqq_bundle_native_metadata_fresh_decode(tmp_path: Path) -> None:
    completed = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "scripts.run_comparison",
            "--probe-output",
            str(tmp_path / "probe"),
            "--dependencies",
            os.environ["QUANTLAB_COMPARISON_DEPS"],
        ],
        capture_output=True,
        text=True,
        timeout=240,
        env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1"),
    )
    assert completed.returncode == 0, completed.stderr
    from quantlab.comparison_run import read

    result = read(tmp_path / "probe/probe.json")
    context = read(tmp_path / "probe/cli-context.json")
    assert context["python_dont_write_bytecode"] is True
    assert record(context["deterministic_settings"])["deterministic_algorithms"] is True
    assert context["network_guard"] == "socket creation disabled"
    for arm in ("hqq3", "hqq4"):
        row = record(result[arm])
        if row.get("status") == "unavailable":
            assert "not repeatable" in str(row["error"]), result
            assert record(result[arm + "-shared-preflight"])["non_hqq_cuda_check"] is True
            assert record(result["random3-seed2129"])["fresh_parity"] is True
            continue
        assert row["native_scale_dtype"] == "float16"
        assert row["native_zero_dtype"] == "float16"
        assert row["fresh_parity"] is True
        assert row["repeatable"] is True


def test_descriptive_pairs_match_item_identity_and_count_gains_losses() -> None:
    from quantlab.comparison_run import paired_counts

    left: list[dict[str, object]] = [
        {"item_id": str(i), "gold_choice": 0, "correct_norm": correct}
        for i, correct in enumerate([True, False, False, True])
    ]
    right: list[dict[str, object]] = [
        {"item_id": str(i), "gold_choice": 0, "correct_norm": correct}
        for i, correct in enumerate([False, True, True, True])
    ]
    assert paired_counts(left, right) == {"g": 2, "l": 1, "n": 4, "arc_delta_pp": 25.0}
    right[0]["item_id"] = "wrong"
    with pytest.raises(ValueError, match="identity"):
        paired_counts(left, right)


def test_score_worker_rejects_dense_checkpoint_mutation(tmp_path: Path) -> None:
    from quantlab.comparison_run import verify_dense

    path = tmp_path / "dense"
    path.write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="dense file"):
        verify_dense(path, "0" * 64)


def test_smoke_reads_only_validation_with_existing_limits(tmp_path: Path) -> None:
    from quantlab.comparison_run import scoring_inputs

    wiki, arc, maximum, count, smoke = scoring_inputs(tmp_path, "smoke")
    assert wiki == tmp_path / "artifacts/data/wikitext/validation.parquet"
    assert arc == tmp_path / "artifacts/data/arc/validation.parquet"
    assert maximum == 8192 and count == 10 and smoke is True
    wiki, arc, maximum, count, smoke = scoring_inputs(tmp_path, "score")
    assert wiki == tmp_path / ".review/four-version-pilot/sealed-inputs/wikitext.bin"
    assert maximum is None and count is None and smoke is False


def test_frozen_dependency_set_rejects_new_uncounted_source(tmp_path: Path) -> None:
    from quantlab.comparison_run import verify_frozen
    from quantlab.evaluate import canonical_json, file_sha256

    deps = tmp_path / "deps"
    deps.mkdir()
    original = deps / "module.py"
    original.write_text("pass")
    freeze = tmp_path / "freeze.json"
    freeze.write_bytes(
        canonical_json(
            {
                "source_hashes": {},
                "input_hashes": {},
                "dependency_root": str(deps),
                "dependency_hashes": {str(original): file_sha256(original)},
            }
        )
    )
    (deps / "extra.py").write_text("pass")
    with pytest.raises(RuntimeError, match="dependency file set"):
        verify_frozen({"freeze": str(freeze), "freeze_sha256": file_sha256(freeze)})


def test_unrelated_hqq_failures_preserve_random_but_matching_shared_failures_stop() -> None:
    from quantlab.comparison_run import failure_outcome

    schedule = dict.fromkeys(("hqq3", "hqq4", "random3-seed2129"), "pending")
    seen: dict[str, set[str]] = {}
    failure_outcome(
        schedule, "hqq3", {"exception_type": "RuntimeError", "message": "nonfinite logits"}, seen
    )
    failure_outcome(
        schedule, "hqq4", {"exception_type": "OutOfMemoryError", "message": "CUDA OOM"}, seen
    )
    assert schedule["random3-seed2129"] == "pending"
    shared: dict[str, object] = {
        "shared_component": "worker-progress",
        "exception_type": "PermissionError",
        "message": "synthetic denied",
    }
    schedule = dict.fromkeys(schedule, "pending")
    failure_outcome(schedule, "hqq3", shared, seen)
    failure_outcome(schedule, "hqq3", shared, seen)
    assert schedule["random3-seed2129"] == "pending"
    failure_outcome(schedule, "hqq4", shared, seen)
    assert schedule["random3-seed2129"] == "not-run-repeated-shared-failure"


def test_launch_preserves_worker_error_and_monitor_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import quantlab.comparison_run as runner

    def failed(argv: Sequence[str], root: Path, progress: ProgressWriter) -> dict[str, object]:
        directory = progress.directory
        runner.write(
            directory / "comparison-error.json",
            {
                "exception_type": "ValueError",
                "message": "synthetic numerical error",
                "traceback": "retained",
                "shared_component": None,
            },
        )
        return {"exit_code": 1, "error_code": "WORKER_EXIT", "pid": 123}

    monkeypatch.setattr(runner, "monitor_worker", failed)
    with pytest.raises(runner.ComparisonWorkerFailure) as error:
        runner.launch({"arm": "hqq3", "action": "convert"}, tmp_path / "worker")
    assert record(error.value.evidence["worker_error"])["message"] == "synthetic numerical error"
    assert record(error.value.evidence["monitor"])["pid"] == 123


def test_launch_uses_real_monitor_with_synthetic_progress_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import quantlab.comparison_run as runner
    from quantlab.run import monitor_worker

    script = tmp_path / "trivial.py"
    script.write_text(
        "import json,sys\nfrom pathlib import Path\np=Path(sys.argv[1])\nt=json.loads((p/'task.json').read_text())\n(p/'worker-progress.json').write_text(json.dumps(dict(completed=1,total=1,peak_gpu_allocated_bytes=0,peak_gpu_reserved_bytes=0),sort_keys=True,separators=(',',':'))+'\\n')\n(p/'result.json').write_text(json.dumps(dict(action=t['action'],synthetic_only=True)))\n",
        encoding="utf-8",
    )

    def monitored(argv: Sequence[str], root: Path, progress: ProgressWriter) -> dict[str, object]:
        return monitor_worker(
            [sys.executable, "-B", str(script), str(progress.directory)],
            root,
            progress,
            timeout_s=30,
        )

    monkeypatch.setattr(runner, "monitor_worker", monitored)
    result = runner.launch({"action": "convert", "arm": "hqq3"}, tmp_path / "worker")
    assert result == {"action": "convert", "synthetic_only": True}
    terminal = runner.read(tmp_path / "worker/progress.json")
    assert terminal["state"] == "complete" and terminal["completed"] == 1


def _synthetic_scores(root: Path, name: str) -> dict[str, object]:
    import hashlib
    import math

    import numpy as np

    from quantlab.evaluate import canonical_json, file_sha256

    directory = root / "confirmation" / name
    directory.mkdir(parents=True, exist_ok=True)
    np.save(directory / "nll.npy", np.array([2.0, 2.0], dtype=np.float64))
    item = {
        "item_id": "synthetic-0",
        "gold_choice": 0,
        "choice_labels": ["A", "B"],
        "raw_scores": [-1.0, -2.0],
        "norm_scores": [-1.0, -2.0],
        "predicted": 0,
        "predicted_norm": 0,
        "correct": True,
        "correct_norm": True,
        "tied_indices": [0],
        "tied_norm_indices": [0],
    }
    (directory / "items.jsonl").write_bytes(canonical_json(item))
    wiki = {
        "row_count": 1,
        "row_order_sha256": "a" * 64,
        "joined_text_sha256": "b" * 64,
        "token_count": 3,
        "target_count": 2,
        "token_sha256": "c" * 64,
        "max_targets": None,
        "nll_file": f"confirmation/{name}/nll.npy",
        "nll_sha256": file_sha256(directory / "nll.npy"),
        "total_nll": 4.0,
        "mean_nll": 2.0,
        "ppl": math.exp(2),
    }
    arc = {
        "n": 1,
        "item_order_sha256": hashlib.sha256(canonical_json(["synthetic-0"])).hexdigest(),
        "choices_total": 2,
        "choice_counts": [2],
        "tokenization_sha256": "d" * 64,
        "items_file": f"confirmation/{name}/items.jsonl",
        "items_sha256": file_sha256(directory / "items.jsonl"),
        "acc": 1.0,
        "acc_norm": 1.0,
        "correct_count": 1,
        "correct_norm_count": 1,
        "merge_events": 0,
    }
    return {"name": name, "state": "complete", "wikitext": wiki, "arc": arc}


def _baseline_fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, Path, dict[str, object]]:
    import quantlab.comparison_run as runner
    import quantlab.run as old
    from quantlab.evaluate import file_sha256

    project, baseline = tmp_path / "project", tmp_path / "project/artifacts/runs/baseline"
    provenance: dict[str, object] = {
        "code_file_hashes": {},
        "observed_runtime": {"synthetic_only": True},
        "input_file_hashes": {},
        "package_file_hashes": {},
        "validation_evidence_hashes": {},
        "decoded_state_sha256_by_arm": {"original": "anchor", "prime": "anchor"},
    }
    rows = []
    for name in ("original", "prime"):
        package = (
            project / "artifacts/original" if name == "original" else baseline / "packages/prime"
        )
        package.mkdir(parents=True)
        files = (
            {"model.safetensors": b"synthetic-model"}
            if name == "original"
            else {
                "payload.bin": b"payload",
                "untouched.safetensors": b"untouched",
                "manifest.json": b'{"tensors":[{"protected_count":4}]}',
            }
        )
        for filename, raw in files.items():
            (package / filename).write_bytes(raw)
        hashes = {
            path.relative_to(project).as_posix(): file_sha256(path) for path in package.iterdir()
        }
        record(provenance["package_file_hashes"])[name] = hashes
        row = _synthetic_scores(baseline, name)
        row["sizes"] = {
            "complete_bytes": sum(path.stat().st_size for path in package.iterdir()),
            "verified_files": [
                {"path": path.name, "nbytes": path.stat().st_size, "sha256": file_sha256(path)}
                for path in package.iterdir()
            ],
        }
        runner.write(
            baseline / f"confirmation/{name}/load.json",
            {"state_sha256_before": "anchor", "state_sha256_after": "anchor"},
        )
        rows.append(row)
    runner.write(
        baseline / "confirmation-inputs.json", {key: rows[0][key] for key in ("wikitext", "arc")}
    )
    smoke = baseline / "development/audit/smoke"
    smoke.mkdir(parents=True)
    runner.write(smoke / "audits.json", {key: rows[0][key] for key in ("wikitext", "arc")})
    report = {"provenance": provenance, "confirmation": {"arms": rows}}
    runner.write(baseline / "report.json", report)
    monkeypatch.setattr(runner, "BASELINE_SHA", file_sha256(baseline / "report.json"))
    monkeypatch.setattr(old, "observed_runtime", lambda: {"synthetic_only": True})
    return project, baseline, report


@pytest.mark.parametrize("corruption", ["extra", "size", "hash"])
def test_baseline_snapshot_rejects_package_identity_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, corruption: str
) -> None:
    import quantlab.comparison_run as runner

    project, baseline, report = _baseline_fixture(tmp_path, monkeypatch)
    if corruption == "extra":
        (project / "artifacts/original/extra.txt").write_text("uncounted")
    elif corruption == "size":
        row = cast(list[dict[str, object]], record(report["confirmation"])["arms"])[0]
        size = record(row["sizes"])
        size["complete_bytes"] = cast(int, size["complete_bytes"]) + 1
        (baseline / "report.json").write_bytes(canonical_json(report))
        monkeypatch.setattr(runner, "BASELINE_SHA", file_sha256(baseline / "report.json"))
    else:
        (baseline / "packages/prime/payload.bin").write_bytes(b"changed")
    output = tmp_path / "snapshot"
    output.mkdir()
    with pytest.raises(RuntimeError, match="baseline package"):
        runner.baseline_snapshot(project, baseline, output)


def test_summary_integrates_copied_baselines_and_all_five_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import quantlab.comparison_run as runner
    from quantlab.comparison import build_package

    project, baseline, _ = _baseline_fixture(tmp_path, monkeypatch)
    output = tmp_path / "run"
    output.mkdir()
    baselines = runner.baseline_snapshot(project, baseline, output)
    status: dict[str, object] = {
        "baselines": baselines,
        "arms": dict.fromkeys(runner.ARMS, "complete"),
    }
    for name in runner.ARMS:
        scores = _synthetic_scores(output, name)
        build_package(
            {"w": torch.ones((1, 128), dtype=torch.bfloat16)},
            {"w"},
            output / "packages" / name,
            "random3-seed2129",
        )
        status[name] = {"score": {"scores": scores}, "conversion": {"validation": {"groups": 1}}}
    result = runner.summarize(status, output)
    rows = record(result["rows"])
    assert set(rows) == {"original", "prime", *runner.ARMS}
    prime_comparison = record(record(rows["prime"])["comparison"])
    assert prime_comparison["ppl_ratio"] == 1.0
    assert "complete_reduction_bytes" in prime_comparison
    assert prime_comparison["reference_limits"] in {"within", "outside"}
    paired = record(result["prime_vs_random"])
    assert paired["g"] == paired["l"] == 0
    assert isinstance(
        record(result["prime_vs_random_storage"])["complete_byte_delta_random_minus_prime"], int
    )


def test_dirty_comparison_source_rejected_before_run_creation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import argparse

    import quantlab.comparison_run as runner
    from quantlab import PilotError

    for name in ("quantlab/comparison_run.py", "pyproject.toml", "requirements.txt"):
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.write_text("# synthetic source\n", encoding="utf-8")
    for git_args in (
        ("init", "-q"),
        ("add", "."),
        ("commit", "-q", "-m", "Synthetic comparison provenance fixture"),
    ):
        subprocess.run(["git", "-C", str(tmp_path), *git_args], check=True, capture_output=True)
    (tmp_path / "quantlab/comparison_run.py").write_text(
        "# dirty comparison source\n", encoding="utf-8"
    )
    monkeypatch.setattr(runner, "__file__", str(tmp_path / "quantlab/comparison_run.py"))
    plan = tmp_path / "plan"
    plan.write_text("synthetic plan")
    monkeypatch.setattr(runner, "PLAN_SHA", file_sha256(plan))
    args = argparse.Namespace(
        project_root=str(tmp_path), run_id="comparison-20261015-01", plan=str(plan)
    )
    with pytest.raises(PilotError):
        runner.run_comparison(args)
    assert not (tmp_path / "artifacts/runs/comparison-20261015-01").exists()


def test_probe_repeat_mismatch_keeps_evidence_and_runs_random(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import quantlab.comparison as codec
    import quantlab.comparison_run as runner

    real_builder = codec.build_package
    calls: list[str] = []

    def synthetic_builder(
        state: object, targets: object, package: Path, arm: str, **kwargs: object
    ) -> dict[str, object]:
        calls.append(package.name)
        manifest = real_builder(state, targets, package, "random3-seed2129")  # type: ignore[arg-type]
        if package.name.endswith("-repeat"):
            (package / "extra").write_bytes(b"repeat mismatch")
        return manifest

    checks: list[bool] = []

    def healthy(*args: object, **kwargs: object) -> dict[str, object]:
        checks.append(True)
        return {"non_hqq_cuda_check": True}

    monkeypatch.setattr(codec, "build_package", synthetic_builder)
    monkeypatch.setattr(runner, "shared_preflight", healthy)
    result = runner.synthetic_probe(tmp_path / "probe", tmp_path / "deps")
    assert result["hqq_available"] is False
    assert "not repeatable" in str(record(result["hqq3"])["error"])
    assert record(result["random3-seed2129"])["fresh_parity"] is True
    assert len(checks) == 2 and calls[-1] == "random3-seed2129"

    def unhealthy(*args: object, **kwargs: object) -> dict[str, object]:
        raise RuntimeError("shared CUDA unavailable")

    monkeypatch.setattr(runner, "shared_preflight", unhealthy)
    with pytest.raises(RuntimeError, match="shared CUDA"):
        runner.synthetic_probe(tmp_path / "failed-probe", tmp_path / "deps")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="ordinary worker preflight requires CUDA")
def test_actual_worker_decode_and_error_publication_are_synthetic(tmp_path: Path) -> None:
    from safetensors.torch import load_file

    import quantlab.comparison_run as runner
    from quantlab import state_digest
    from quantlab.comparison import build_package

    deps = tmp_path / "deps"
    deps.mkdir()
    manifest = build_package(
        {"w": torch.ones((1, 128), dtype=torch.bfloat16)},
        {"w"},
        tmp_path / "packages" / runner.ARMS[2],
        runner.ARMS[2],
    )
    freeze = tmp_path / "freeze.json"
    runner.write(
        freeze,
        {
            "dependency_root": str(deps),
            "dependency_hashes": {},
            "source_hashes": {},
            "input_hashes": {},
        },
    )
    task: dict[str, object] = {
        "project_root": str(tmp_path),
        "run_dir": str(tmp_path),
        "freeze": str(freeze),
        "freeze_sha256": file_sha256(freeze),
        "arm": runner.ARMS[2],
        "action": "decode",
    }
    result = runner.launch(task, tmp_path / "decode-worker")
    assert result["state_sha256"] == manifest["state_sha256"]
    assert (
        state_digest(load_file(str(tmp_path / f"{runner.ARMS[2]}-dense.safetensors")))
        == result["state_sha256"]
    )
    with pytest.raises(runner.ComparisonWorkerFailure) as error:
        runner.launch(dict(task, action="synthetic-invalid"), tmp_path / "error-worker")
    evidence = record(error.value.evidence["worker_error"])
    assert evidence["exception_type"] == "ValueError"
    assert evidence["message"] == "unknown action"
    assert evidence["shared_component"] is None
    assert "raise ValueError" in str(evidence["traceback"])


@pytest.mark.parametrize(
    "run_id,plan_matches",
    [
        ("comparison-20261015-03", True),
        ("unapproved-run", True),
        ("../comparison-20261015-02", True),
        ("comparison-20261015-01", False),
        ("comparison-20261015-02", False),
    ],
)
def test_unapproved_run_or_plan_rejected_before_run_creation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, run_id: str, plan_matches: bool
) -> None:
    import argparse

    import quantlab.comparison_run as runner

    plan = tmp_path / "plan"
    plan.write_text("synthetic plan", encoding="utf-8")
    monkeypatch.setattr(runner, "PLAN_SHA", file_sha256(plan) if plan_matches else "0" * 64)
    args = argparse.Namespace(project_root=str(tmp_path), run_id=run_id, plan=str(plan))
    with pytest.raises(ValueError, match="approved run/plan required"):
        runner.run_comparison(args)
    assert not (tmp_path / "artifacts").exists()


@pytest.mark.parametrize("run_id", ["comparison-20261015-01", "comparison-20261015-02"])
@pytest.mark.parametrize("failure_mode", ["unrelated-hqq", "shared-conversion"])
def test_supervisor_uses_baseline_freeze_and_failure_identity_before_random(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure_mode: str, run_id: str
) -> None:
    import argparse

    import quantlab.comparison_run as runner
    from quantlab.comparison import build_package

    project, baseline, _ = _baseline_fixture(tmp_path, monkeypatch)
    for name in (
        "quantlab/comparison_run.py",
        "scripts/run_comparison.py",
        "pyproject.toml",
        "requirements.txt",
    ):
        path = project / name
        path.parent.mkdir(exist_ok=True)
        path.write_text("# synthetic comparison source\n", encoding="utf-8", newline="\n")
    (project / ".gitignore").write_text("artifacts/\n", encoding="utf-8")
    for git_args in (
        ("init", "-q"),
        ("add", "."),
        ("commit", "-q", "-m", "Synthetic supervisor fixture"),
    ):
        subprocess.run(["git", "-C", str(project), *git_args], check=True, capture_output=True)
    monkeypatch.setattr(runner, "__file__", str(project / "quantlab/comparison_run.py"))
    deps = tmp_path / "deps"
    deps.mkdir()
    plan, probe = tmp_path / "plan", tmp_path / "probe.json"
    plan.write_text("synthetic plan")
    monkeypatch.setattr(runner, "PLAN_SHA", file_sha256(plan))
    runner.write(
        probe,
        {
            "source_files": runner.source_hashes(),
            "dependency_hashes": {},
            "synthetic_only": True,
            "hqq_available": True,
            runner.ARMS[2]: {"fresh_parity": True},
        },
    )
    checks: list[str] = []

    def healthy(directory: Path, hashes: dict[str, str]) -> dict[str, object]:
        for path, expected in hashes.items():
            assert file_sha256(Path(path)) == expected
        checks.append("shared")
        return {"non_hqq_cuda_check": True}

    monkeypatch.setattr(runner, "shared_preflight", healthy)
    attempted: list[tuple[str, str]] = []

    def synthetic_launch(task: dict[str, object], directory: Path) -> dict[str, object]:
        runner.verify_frozen(task)
        arm, action = str(task["arm"]), str(task["action"])
        attempted.append((arm, action))
        output = Path(str(task["run_dir"]))
        if arm in runner.ARMS[:2] and action == (
            "convert" if failure_mode == "shared-conversion" else "score"
        ):
            detail: dict[str, object] = {
                "exception_type": "PermissionError"
                if failure_mode == "shared-conversion"
                else "RuntimeError",
                "message": "same synthetic progress error"
                if failure_mode == "shared-conversion"
                else arm + " synthetic numerical error",
                "traceback": "synthetic traceback",
                "shared_component": "worker-progress"
                if failure_mode == "shared-conversion"
                else None,
            }
            raise runner.ComparisonWorkerFailure(
                {
                    "directory": str(directory),
                    "worker_error": detail,
                    "monitor": {"exit_code": 1, "error_code": "WORKER_EXIT"},
                }
            )
        if action == "convert":
            manifest = build_package(
                {"w": torch.ones((1, 128), dtype=torch.bfloat16)},
                {"w"},
                output / "packages" / arm,
                runner.ARMS[2],
            )
            return {"manifest": manifest, "validation": {"groups": 1}}
        if action == "decode":
            manifest = runner.read(output / "packages" / arm / "manifest.json")
            return {"state_sha256": manifest["state_sha256"], "dense_sha256": "synthetic"}
        return {"scores": _synthetic_scores(output, arm)}

    monkeypatch.setattr(runner, "launch", synthetic_launch)
    args = argparse.Namespace(
        project_root=str(project),
        run_id=run_id,
        plan=str(plan),
        probe=str(probe),
        baseline=str(baseline),
        dependencies=str(deps),
    )
    assert runner.run_comparison(args) == 0
    output = project / "artifacts/runs" / run_id
    summary = runner.read(output / "summary.json")
    if failure_mode == "unrelated-hqq":
        assert (runner.ARMS[2], "score") in attempted
        assert record(summary["arms"])[runner.ARMS[2]] == "complete"
        assert len(checks) == 5
        assert "prime_vs_random_storage" in record(summary["descriptive_results"])
    else:
        assert not any(arm == runner.ARMS[2] for arm, action in attempted)
        assert record(summary["arms"])[runner.ARMS[2]] == "not-run-repeated-shared-failure"
        assert summary["status"] == "stopped-repeated-shared-failure"
    assert record(record(summary["hqq3"])["failure"])["worker_error"]
    frozen = runner.read(output / "freeze.json")
    assert record(frozen["source_snapshot"])["tracked_clean"] is True
    saved_summary = (output / "summary.json").read_bytes()
    sentinel = output / "exclusive-sentinel"
    sentinel.write_bytes(b"preserve terminal directory")
    with pytest.raises(FileExistsError):
        runner.run_comparison(args)
    assert sentinel.read_bytes() == b"preserve terminal directory"
    assert (output / "summary.json").read_bytes() == saved_summary
    inputs = record(frozen["input_hashes"])
    assert str(output / "baseline-inputs.json") in inputs
    assert any("baseline-evidence" in path for path in inputs)
    copied = output / "baseline-inputs.json"
    copied.write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="frozen file mismatch"):
        runner.verify_frozen(
            {
                "freeze": str(output / "freeze.json"),
                "freeze_sha256": file_sha256(output / "freeze.json"),
            }
        )


def test_actual_failure_origins_distinguish_shared_preflight_and_model_resources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    import quantlab.comparison_run as runner
    import quantlab.run as old
    from quantlab import ErrorCode, ErrorSection, PilotError

    monkeypatch.setattr("psutil.virtual_memory", lambda: SimpleNamespace(available=0))
    try:
        old.preflight_resources()
    except PilotError as error:
        evidence = runner.failure_evidence(error)
    else:
        raise AssertionError("shared low-RAM preflight did not fail")
    assert evidence["shared_component"] == "shared-preflight"
    assert evidence["code"] == "RESOURCE_CAP"
    for code in (ErrorCode.RESOURCE_CAP, ErrorCode.NONFINITE, ErrorCode.NUMERIC_INVALID):
        assert (
            runner.failure_evidence(PilotError(code, ErrorSection.WIKITEXT))["shared_component"]
            is None
        )


def test_shared_progress_origin_is_retained_in_failure_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import quantlab.comparison_run as runner
    import quantlab.run as old
    from quantlab import PilotError

    def denied(*args: object, **kwargs: object) -> None:
        raise PermissionError(13, "synthetic progress denied")

    monkeypatch.setattr(old, "_atomic", denied)
    with pytest.raises(PilotError) as error:
        old._publish_worker_progress(tmp_path / "progress.json", {}, tmp_path)
    evidence = runner.failure_evidence(error.value)
    assert evidence["shared_component"] == "worker-progress"
    assert evidence["code"] == "WORKER_EXIT"
    assert "synthetic progress denied" in str(evidence["traceback"])


def test_different_shared_progress_causes_do_not_count_as_same_failure() -> None:
    from quantlab.comparison_run import failure_outcome

    schedule = dict.fromkeys(("hqq3", "hqq4", "random3-seed2129"), "pending")
    seen: dict[str, set[str]] = {}
    base: dict[str, object] = {
        "shared_component": "worker-progress",
        "exception_type": "PilotError",
        "code": "WORKER_EXIT",
        "message": "WORKER_EXIT",
    }
    first = dict(
        base,
        cause={"exception_type": "PermissionError", "errno": 13, "message": "synthetic denied"},
    )
    second = dict(
        base,
        cause={"exception_type": "FileNotFoundError", "errno": 2, "message": "synthetic missing"},
    )
    failure_outcome(schedule, "hqq3", first, seen)
    failure_outcome(schedule, "hqq4", second, seen)
    assert schedule["random3-seed2129"] == "pending"
