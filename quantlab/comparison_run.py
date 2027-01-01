"""Small sequential comparison supervisor; conversion and scoring are separate workers."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path
from threading import Lock
from typing import cast

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from quantlab import PilotError, state_digest
from quantlab.evaluate import canonical_json, file_sha256
from quantlab.run import (
    ProgressWriter,
    WorkerProgress,
    block_worker_network,
    code_snapshot,
    monitor_worker,
    worker_environment,
)

Record = dict[str, object]
ARMS = ("hqq3", "hqq4", "random3-seed2129")
PLAN_SHA = "8d0191eff67f435a400aa9044e850bc528358abcc3761809b159ede8a62d4b39"
BASELINE_SHA = "183021e9df647ed71fd52845562f72e7626106251b89ef4f58ad9378a032311b"


def record(value: object) -> Record:
    if not isinstance(value, dict):
        raise ValueError("object required")
    return cast(Record, value)


def read(path: Path) -> Record:
    return record(json.loads(path.read_text(encoding="utf-8")))


def write(path: Path, value: object) -> None:
    with path.open("xb") as stream:
        stream.write(canonical_json(value))


def assert_score_imports_clean() -> None:
    forbidden = ("hqq", "termcolor", "einops", "quantlab.comparison_decoder", "comparison_decoder")
    if any(
        name == prefix or name.startswith(prefix + ".")
        for name in sys.modules
        for prefix in forbidden
    ):
        raise RuntimeError("quantizer/decoder imported in score process")


def arm_schedule(probe: Record) -> dict[str, str]:
    return {
        arm: "pending"
        if arm == ARMS[2] or probe.get("hqq_available") is True
        else "not-run-family-unavailable"
        for arm in ARMS
    }


def shared_preflight(
    directory: Path, hashes: dict[str, str], *, cuda: bool = True, minimum_free: int = 8 * 2**30
) -> Record:
    if np.__version__ != "2.2.6":
        raise RuntimeError("NumPy 2.2.6 required")
    for name, expected in hashes.items():
        if file_sha256(Path(name)) != expected:
            raise RuntimeError("shared input hash mismatch: " + name)
    free = shutil.disk_usage(directory).free
    if free < minimum_free:
        raise RuntimeError("shared disk space unavailable")
    if cuda:
        if not torch.cuda.is_available():
            raise RuntimeError("shared CUDA unavailable")
        value = torch.ones(2, device="cuda:0", dtype=torch.float32)
        if (value + value).sum().item() != 4:
            raise RuntimeError("shared CUDA operation failed")
        torch.cuda.synchronize()
    return {"input_hashes_verified": hashes, "disk_free_bytes": free, "non_hqq_cuda_check": cuda}


def source_hashes() -> dict[str, str]:
    root = Path(__file__).resolve().parent.parent
    files = (
        list((root / "quantlab").glob("*.py"))
        + list((root / "tests").glob("test_comparison*.py"))
        + [root / "scripts/run_comparison.py"]
    )
    return {str(path): file_sha256(path) for path in sorted(files)}


def synthetic_probe(directory: Path, dependencies: Path) -> Record:
    """Actual whole-vendor builder -> fresh offline decoder on synthetic inputs only."""
    from quantlab.comparison import build_package, package_size, validate_random_package
    from quantlab.comparison_decoder import inventory_files

    directory.mkdir(parents=True, exist_ok=False)
    state = {
        "matrix": torch.linspace(-1, 1, 512).reshape(4, 128).bfloat16(),
        "untouched": torch.tensor([-0.0, 2.0], dtype=torch.bfloat16),
    }
    result: Record = {
        "synthetic_only": True,
        "hqq_available": True,
        "source_files": source_hashes(),
        "dependency_hashes": dependency_files(dependencies),
    }
    for arm in (*ARMS[:2], ARMS[2]):
        try:
            package = directory / arm
            manifest = build_package(state, {"matrix"}, package, arm, dependencies=dependencies)
            if arm == ARMS[2]:
                validate_random_package(state, {"matrix"}, package)
            before = inventory_files(package)
            if arm != ARMS[2]:
                repeat = directory / (arm + "-repeat")
                build_package(state, {"matrix"}, repeat, arm, dependencies=dependencies)
                if inventory_files(repeat) != before:
                    raise RuntimeError("HQQ synthetic packed output not repeatable")
            worker = directory / (arm + "-offline")
            worker.mkdir()
            dense, evidence = worker / "dense.safetensors", worker / "decode.json"
            completed = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(package / "comparison_decoder.py"),
                    str(package),
                    str(dense),
                    str(evidence),
                ],
                cwd=worker,
                env=dict(
                    worker_environment(os.environ, worker),
                    TORCHINDUCTOR_CACHE_DIR=str(worker / "torchinductor-cache"),
                    USERNAME="quantlab-worker",
                ),
                capture_output=True,
                timeout=120,
            )
            (worker / "stdout.log").write_bytes(completed.stdout)
            (worker / "stderr.log").write_bytes(completed.stderr)
            if completed.returncode != 0:
                raise RuntimeError("fresh bundled decoder failed; inspect local stderr.log")
            output = load_file(str(dense))
            if (
                state_digest(output) != manifest["state_sha256"]
                or inventory_files(package) != before
            ):
                raise ValueError("fresh decode parity/package mutation")
            metadata = record(record(manifest["tensors"])["matrix"])
            native = record(metadata["metadata"])
            result[arm] = {
                "fresh_parity": True,
                "repeatable": True,
                "native_scale_dtype": native.get("scale"),
                "native_zero_dtype": native.get("zero"),
                "decode": read(evidence),
                "sizes": package_size(package),
            }
        except Exception:
            if arm == ARMS[2]:
                raise
            result["hqq_available"] = False
            result[arm] = {"status": "unavailable", "error": traceback.format_exc()}
            # Family-specific failures only permit independent work after shared checks.
            result[arm + "-shared-preflight"] = shared_preflight(directory, {}, minimum_free=2**20)
    write(directory / "probe.json", result)
    return result


class ComparisonProgress(ProgressWriter):
    """Only the old progress label restriction changes; monitor semantics are reused."""

    def __init__(self, directory: Path, arm: str, action: str) -> None:
        self.directory = directory
        self.started = time.monotonic()
        self.mutex = Lock()
        self.row = {
            "run_id": "comparison",
            "stage": action,
            "arm": arm,
            "state": "running",
            "completed": 0,
            "total": 0,
            "elapsed_s": 0.0,
            "peak_rss_bytes": 0,
            "peak_gpu_allocated_bytes": 0,
            "peak_gpu_reserved_bytes": 0,
            "error_code": None,
            "log_path": "worker.log",
        }


class ComparisonWorkerFailure(RuntimeError):
    """Preserve monitor and worker evidence for the parent's failure classification."""

    def __init__(self, evidence: Record) -> None:
        self.evidence = evidence
        super().__init__("comparison worker failed: " + str(evidence["directory"]))


def failure_evidence(error: Exception) -> Record:
    if isinstance(error, ComparisonWorkerFailure):
        return error.evidence
    component: str | None = None
    frames = traceback.extract_tb(error.__traceback__)
    # Only known shared infrastructure origins establish a shared component.
    # A scorer/quantizer numerical error or a model-specific OOM does not.
    for frame in frames:
        if Path(frame.filename).name == "run.py" and frame.name == "_publish_worker_progress":
            component = "worker-progress"
        elif Path(frame.filename).name == "comparison_run.py" and frame.name == "verify_frozen":
            component = "immutable-inputs"
        elif Path(frame.filename).name == "load.py" and frame.name == "deterministic_settings":
            component = "base-runtime"
        elif Path(frame.filename).name == "run.py" and frame.name == "preflight_resources":
            component = "shared-preflight"
    if isinstance(error, OSError) and (
        error.errno == 28 or getattr(error, "winerror", None) == 112
    ):
        component = "disk"
    if isinstance(error, PilotError) and (
        error.code.value in {"NONFINITE", "NUMERIC_INVALID"}
        or (error.code.value == "RESOURCE_CAP" and component != "shared-preflight")
    ):
        component = None
    return {
        "exception_type": type(error).__name__,
        "message": str(error),
        "traceback": "".join(traceback.format_exception(error)),
        "code": error.code.value if isinstance(error, PilotError) else None,
        "section": error.section.value if isinstance(error, PilotError) else None,
        "errno": error.errno if isinstance(error, OSError) else None,
        "shared_component": component,
        "cause": {
            "exception_type": type(error.__cause__).__name__,
            "message": str(error.__cause__),
            "errno": error.__cause__.errno if isinstance(error.__cause__, OSError) else None,
        }
        if error.__cause__ is not None
        else None,
    }


def launch(task: Record, directory: Path) -> Record:
    directory.mkdir(parents=True, exist_ok=False)
    task = dict(task, worker_dir=str(directory))
    write(directory / "task.json", task)
    root = Path(__file__).resolve().parent.parent
    outcome = monitor_worker(
        [
            sys.executable,
            "-B",
            "-m",
            "scripts.run_comparison",
            "--worker",
            str(directory / "task.json"),
        ],
        root,
        ComparisonProgress(directory, str(task.get("arm", "shared")), str(task["action"])),
    )
    if outcome["error_code"] is not None or outcome["exit_code"] != 0:
        evidence: Record = {"directory": str(directory), "monitor": outcome}
        if (directory / "comparison-error.json").is_file():
            evidence["worker_error"] = read(directory / "comparison-error.json")
        if (directory / "worker-error.json").is_file():
            progress_error = read(directory / "worker-error.json")
            evidence["progress_error"] = progress_error
            if "worker_error" not in evidence:
                evidence["worker_error"] = dict(
                    progress_error,
                    exception_type="PilotError",
                    shared_component="worker-progress"
                    if progress_error.get("code") in {"WORKER_EXIT", "INTEGRITY"}
                    else None,
                )
        raise ComparisonWorkerFailure(evidence)
    return read(directory / "result.json")


def verify_frozen(task: Record) -> None:
    freeze_path = Path(str(task["freeze"]))
    if file_sha256(freeze_path) != task["freeze_sha256"]:
        raise RuntimeError("freeze hash mismatch")
    freeze = read(freeze_path)
    dependency_root = Path(str(freeze["dependency_root"]))
    actual_dependencies = {
        str(path)
        for path in dependency_root.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc"
    }
    if actual_dependencies != set(record(freeze["dependency_hashes"])):
        raise RuntimeError("frozen dependency file set mismatch")
    for group in ("source_hashes", "input_hashes", "dependency_hashes"):
        for path, expected in record(freeze[group]).items():
            if file_sha256(Path(path)) != expected:
                raise RuntimeError("frozen file mismatch: " + path)


def worker(task: Record) -> Record:
    block_worker_network()
    verify_frozen(task)
    root, run = Path(str(task["project_root"])), Path(str(task["run_dir"]))
    directory = Path(str(task["worker_dir"]))
    action, arm = str(task["action"]), str(task["arm"])
    if action in ("convert", "decode"):
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(directory / "torchinductor-cache")
    from quantlab.load import deterministic_settings
    from quantlab.run import preflight_resources

    deterministic_settings()
    preflight_resources()
    with WorkerProgress(directory) as progress:
        if action == "convert":
            from quantlab.comparison import build_package, package_size, validate_random_package
            from quantlab.decoder import TRUSTED_INVENTORY_SHA256, parse_inventory
            from quantlab.run import verified_source_state

            inventory_path = root / "artifacts/environment/source-inventory.json"
            inventory = parse_inventory(inventory_path.read_bytes(), TRUSTED_INVENTORY_SHA256)
            source = verified_source_state(
                root / "artifacts/original", inventory_path, progress=progress
            )
            targets = {row.name for row in inventory.tensors if row.target}
            if sum(source[name].numel() for name in targets) != 440401920 or any(
                source[name].shape[1] % 128 for name in targets
            ):
                raise RuntimeError("target coverage/group shape mismatch")
            package = run / "packages" / arm
            manifest = build_package(
                source,
                targets,
                package,
                arm,
                assets=root / "artifacts/original",
                dependencies=Path(str(task["dependencies"])),
                progress=progress,
            )
            validation = (
                validate_random_package(source, targets, package, progress)
                if arm == ARMS[2]
                else {"library_direct_parity": "pending-fresh-decode-anchor-check"}
            )
            if manifest["untouched_elements"] != 311230464:
                raise RuntimeError("untouched coverage mismatch")
            return {"manifest": manifest, "validation": validation, "sizes": package_size(package)}
        if action == "decode":
            # Execute the counted standalone source rather than importing the repository decoder.
            import importlib.util

            package = run / "packages" / arm
            spec = importlib.util.spec_from_file_location(
                "comparison_decoder", package / "comparison_decoder.py"
            )
            if spec is None or spec.loader is None:
                raise RuntimeError("decoder source missing")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            state = module.decode_package(package, progress=progress)
            save_file(state, str(run / f"{arm}-dense.safetensors"))
            paths = {
                name: str(getattr(sys.modules[name], "__file__", ""))
                for name in ("hqq", "termcolor", "einops")
                if name in sys.modules
            }
            return {
                "state_sha256": state_digest(state),
                "module_paths": paths,
                "dense_sha256": file_sha256(run / f"{arm}-dense.safetensors"),
            }
        if action in ("score", "smoke"):
            assert_score_imports_clean()
            from quantlab.load import load_model
            from quantlab.run import (
                _audit_pair,
                _dataset_rows,
                _local_tokenizer,
                match_scored_inputs,
                score_live_arm,
            )

            verify_dense(run / f"{arm}-dense.safetensors", str(task["dense_sha256"]))
            state = load_file(str(run / f"{arm}-dense.safetensors"))
            anchor = str(task["anchor"])
            if state_digest(state) != anchor:
                raise RuntimeError("dense anchor mismatch")
            wiki, arc, maximum, limit, smoke = scoring_inputs(root, action)
            rows, items = _dataset_rows(wiki, arc)
            if not smoke and len(items) != 2376:
                raise RuntimeError("ARC count mismatch")
            tokenizer = _local_tokenizer(root / "artifacts/original")
            if limit is not None:
                items = items[:limit]
            scores_dir = run / ("smoke" if smoke else "scores") / arm
            scores_dir.mkdir(parents=True, exist_ok=False)
            audits = _audit_pair(tokenizer, rows, items, maximum, scores_dir, run, progress)
            expected = read(
                run / ("baseline-smoke-inputs.json" if smoke else "baseline-inputs.json")
            )
            match_scored_inputs(record(audits["wikitext"]), record(audits["arc"]), expected)
            if not smoke and record(audits["wikitext"])["target_count"] != 299077:
                raise RuntimeError("WikiText target count mismatch")
            model, load = load_model(state, root / "artifacts/original", "cuda:0")
            write(scores_dir / "load.json", load)
            scores = score_live_arm(
                model,
                tokenizer,
                rows,
                items,
                audits,
                scores_dir,
                run,
                anchor,
                max_targets=maximum,
                progress=progress,
                smoke=smoke,
            )
            assert_score_imports_clean()
            return {"scores": scores, "anchor": anchor, "forbidden_modules_absent": True}
    raise ValueError("unknown action")


def baseline_snapshot(project: Path, baseline: Path, run: Path) -> Record:
    """Verify exact old hashes/runtime/anchors and copy evidence with rebased paths."""
    from quantlab.run import _size_files_valid, observed_runtime

    if file_sha256(baseline / "report.json") != BASELINE_SHA:
        raise RuntimeError("baseline report mismatch; fixed baseline rerun required")
    report = read(baseline / "report.json")
    provenance = record(report["provenance"])
    code_root = Path(__file__).resolve().parent.parent
    for name, expected in record(provenance["code_file_hashes"]).items():
        if file_sha256(code_root / name) != expected:
            raise RuntimeError("baseline scorer/source mismatch; fixed baseline rerun required")
    if observed_runtime() != provenance["observed_runtime"]:
        raise RuntimeError("baseline runtime mismatch; fixed baseline rerun required")
    for name, expected in record(provenance["input_file_hashes"]).items():
        if file_sha256(project / name) != expected:
            raise RuntimeError("baseline input mismatch; fixed baseline rerun required")
    for name in ("original", "prime"):
        for path, expected in record(record(provenance["package_file_hashes"])[name]).items():
            if file_sha256(project / path) != expected:
                raise RuntimeError("baseline package mismatch; fixed baseline rerun required")
    for name, expected in record(provenance["validation_evidence_hashes"]).items():
        if file_sha256(baseline / name) != expected:
            raise RuntimeError("baseline evidence mismatch; fixed baseline rerun required")

    def rebase(value: object) -> object:
        if isinstance(value, dict):
            return {key: rebase(item) for key, item in value.items()}
        if isinstance(value, list):
            return [rebase(item) for item in value]
        if (
            isinstance(value, str)
            and len(value) < 240
            and ("/" in value)
            and (baseline / value).is_file()
        ):
            source = (baseline / value).resolve()
            if not source.is_relative_to(baseline.resolve()):
                raise ValueError("baseline evidence path")
            target = run / "baseline-evidence" / value
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                shutil.copyfile(source, target)
            if file_sha256(source) != file_sha256(target):
                raise ValueError("baseline evidence copy")
            return target.relative_to(run).as_posix()
        return value

    selected: Record = {}
    for value in cast(list[object], record(report["confirmation"])["arms"]):
        row = record(value)
        name = str(row["name"])
        if name not in ("original", "prime"):
            continue
        sizes = record(row["sizes"])
        package_hashes = record(record(provenance["package_file_hashes"])[name])
        verified = cast(list[Record], sizes.get("verified_files", []))
        if not _size_files_valid(sizes, package_hashes, project) or sizes.get(
            "complete_bytes"
        ) != sum(cast(int, entry["nbytes"]) for entry in verified):
            raise RuntimeError(
                "baseline package file set/size mismatch; fixed baseline rerun required"
            )
        load = read(baseline / "confirmation" / name / "load.json")
        anchor = record(provenance["decoded_state_sha256_by_arm"])[name]
        if (
            load["state_sha256_before"] != anchor
            or load["state_sha256_after"] != anchor
            or row["state"] != "complete"
        ):
            raise RuntimeError("baseline anchor/state mismatch; fixed baseline rerun required")
        row = dict(row, comparison=None, outcome="descriptive", reasons=[])
        selected[name] = rebase(row)
        from quantlab.evaluate import _arc_records, _validated_nll

        copied = record(selected[name])
        _validated_nll(record(copied["wikitext"]), run)
        _arc_records(record(copied["arc"]), run)
        sizes = record(copied["sizes"])
        package = (
            project / "artifacts/original" if name == "original" else baseline / "packages/prime"
        )
        payload = (
            (package / "model.safetensors").stat().st_size
            if name == "original"
            else (package / "payload.bin").stat().st_size
            + (package / "untouched.safetensors").stat().st_size
        )
        sizes.update(
            payload_bytes=payload,
            decoder_vendor_asset_bytes=cast(int, sizes["complete_bytes"]) - payload,
        )
        if name == "prime":
            old_manifest = read(package / "manifest.json")
            copied["protected_elements"] = sum(
                cast(int, record(tensor)["protected_count"])
                for tensor in cast(list[object], old_manifest["tensors"])
            )
    if set(selected) != {"original", "prime"}:
        raise RuntimeError("baseline rows missing; fixed baseline rerun required")
    shutil.copyfile(baseline / "confirmation-inputs.json", run / "baseline-inputs.json")
    shutil.copyfile(
        baseline / "development/audit/smoke/audits.json", run / "baseline-smoke-inputs.json"
    )
    return selected


def run_comparison(args: argparse.Namespace) -> int:
    project, run = Path(args.project_root), Path(args.project_root) / "artifacts/runs" / args.run_id
    if (
        args.run_id not in ("comparison-20261015-01", "comparison-20261015-02")
        or file_sha256(Path(args.plan)) != PLAN_SHA
    ):
        raise ValueError("approved run/plan required")
    source = code_snapshot(Path(__file__).resolve().parent.parent)
    run.mkdir(parents=True, exist_ok=False)
    status: Record = {"status": "preflight", "arms": {}}
    try:
        probe = read(Path(args.probe))
        if (
            probe.get("source_files") != source_hashes()
            or probe.get("synthetic_only") is not True
            or not isinstance(probe.get(ARMS[2]), dict)
        ):
            raise RuntimeError("successful same-source synthetic probe required")
        baseline = Path(args.baseline)
        baselines = baseline_snapshot(project, baseline, run)
        prior = read(baseline / "report.json")
        hashes = {
            str(project / name): str(sha)
            for name, sha in record(record(prior["provenance"])["input_file_hashes"]).items()
        }
        hashes[str(Path(args.plan))] = PLAN_SHA
        hashes[str(Path(args.probe))] = file_sha256(Path(args.probe))
        dependencies = Path(args.dependencies)
        dep_hashes = dependency_files(dependencies)
        if probe.get("dependency_hashes") != dep_hashes:
            raise RuntimeError("same-dependency synthetic probe required")
        for path in (run / "baseline-evidence").rglob("*"):
            if path.is_file():
                hashes[str(path)] = file_sha256(path)
        for path in (
            run / "baseline-inputs.json",
            run / "baseline-smoke-inputs.json",
            baseline / "report.json",
        ):
            hashes[str(path)] = file_sha256(path)
        freeze: Record = {
            "source_hashes": source_hashes(),
            "input_hashes": hashes,
            "dependency_hashes": dep_hashes,
            "dependency_root": str(dependencies),
            "source_commit": source["code_commit"],
            "source_snapshot": source,
            "plan_sha256": PLAN_SHA,
            "probe_sha256": file_sha256(Path(args.probe)),
            "settings": {
                "arms": ARMS,
                "seed": 2129,
                "group_size": 128,
                "nbits": [3, 4],
                "optimize": True,
                "round_zero": False,
                "channel_wise": True,
                "axis": 1,
                "compute_dtype": "float32",
                "native_metadata": True,
            },
        }
        write(run / "freeze.json", freeze)
        schedule = arm_schedule(probe)
        status = {
            "status": "running",
            "arms": schedule,
            "baselines": baselines,
            "interpretation": "exploratory reused-exposed data; descriptive; one random seed",
        }
        task_base: Record = {
            "project_root": str(project),
            "run_dir": str(run),
            "freeze": str(run / "freeze.json"),
            "freeze_sha256": file_sha256(run / "freeze.json"),
            "dependencies": str(dependencies),
            "wiki": str(project / ".review/four-version-pilot/sealed-inputs/wikitext.bin"),
            "arc": str(project / ".review/four-version-pilot/sealed-inputs/arc.bin"),
        }
        shared_failures: dict[str, set[str]] = {}
        for arm in ARMS:
            write(run / f"{arm}-shared-preflight.json", shared_preflight(run, hashes))
            if schedule[arm] != "pending":
                continue
            try:
                operation = "convert"
                converted = launch(
                    dict(task_base, action="convert", arm=arm), run / "workers" / (arm + "-convert")
                )
                operation = "decode"
                decoded = launch(
                    dict(task_base, action="decode", arm=arm), run / "workers" / (arm + "-decode")
                )
                if decoded["state_sha256"] != record(converted["manifest"])["state_sha256"]:
                    raise RuntimeError("encoder/fresh decoder anchor mismatch")
                operation = "smoke"
                smoked = launch(
                    dict(
                        task_base,
                        action="smoke",
                        arm=arm,
                        anchor=decoded["state_sha256"],
                        dense_sha256=decoded["dense_sha256"],
                    ),
                    run / "workers" / (arm + "-smoke"),
                )
                operation = "score"
                scored = launch(
                    dict(
                        task_base,
                        action="score",
                        arm=arm,
                        anchor=decoded["state_sha256"],
                        dense_sha256=decoded["dense_sha256"],
                    ),
                    run / "workers" / (arm + "-score"),
                )
                schedule[arm] = "complete"
                status[arm] = {
                    "conversion": converted,
                    "decode": decoded,
                    "smoke": smoked,
                    "score": scored,
                }
            except Exception as error:
                evidence = failure_evidence(error)
                status[arm] = {
                    "action": operation,
                    "error": traceback.format_exc(),
                    "failure": evidence,
                }
                schedule[arm] = "failed"
                # Record the actual failure before a potentially failing shared preflight.
                (run / "progress.json").write_bytes(canonical_json(status))
                write(run / f"{arm}-failure-shared-preflight.json", shared_preflight(run, hashes))
                failure_outcome(schedule, arm, evidence, shared_failures)
            (run / "progress.json").write_bytes(canonical_json(status))
        status["descriptive_results"] = summarize(status, run)
        status["status"] = (
            "stopped-repeated-shared-failure"
            if any(len(arms) >= 2 for arms in shared_failures.values())
            else "complete-with-missing-arms"
            if any(value != "complete" for value in schedule.values())
            else "complete"
        )
    except Exception:
        status.update(status="stopped", error=traceback.format_exc())
        write(run / "summary.json", status)
        raise
    write(run / "summary.json", status)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker")
    parser.add_argument("--probe-output")
    parser.add_argument("--dependencies")
    parser.add_argument("--project-root")
    parser.add_argument("--run-id", default="comparison-20261015-01")
    parser.add_argument("--plan")
    parser.add_argument("--probe")
    parser.add_argument("--baseline")
    args = parser.parse_args(argv)
    if args.worker:
        task = read(Path(args.worker))
        try:
            result = worker(task)
        except Exception as error:
            write(Path(str(task["worker_dir"])) / "comparison-error.json", failure_evidence(error))
            raise
        write(Path(str(task["worker_dir"])) / "result.json", result)
        return 0
    if args.probe_output and args.dependencies:
        block_worker_network()
        from quantlab.load import deterministic_settings

        settings = deterministic_settings()
        result = synthetic_probe(Path(args.probe_output), Path(args.dependencies))
        write(
            Path(args.probe_output) / "cli-context.json",
            {
                "deterministic_settings": settings,
                "network_guard": "socket creation disabled",
                "python_dont_write_bytecode": sys.dont_write_bytecode,
            },
        )
        print(
            json.dumps(
                {
                    "hqq_available": result["hqq_available"],
                    "probe": str(Path(args.probe_output) / "probe.json"),
                }
            )
        )
        return 0
    if not all((args.dependencies, args.project_root, args.plan, args.probe, args.baseline)):
        parser.error("run requires --dependencies --project-root --plan --probe --baseline")
    return run_comparison(args)


def verify_dense(path: Path, expected: str) -> None:
    if file_sha256(path) != expected:
        raise RuntimeError("dense file hash mismatch")


def paired_counts(left: list[Record], right: list[Record]) -> Record:
    if not left or len(left) != len(right):
        raise ValueError("paired count mismatch")
    gains = losses = 0
    for original, custom in zip(left, right, strict=True):
        if original.get("item_id") != custom.get("item_id") or original.get(
            "gold_choice"
        ) != custom.get("gold_choice"):
            raise ValueError("paired identity mismatch")
        a, b = original.get("correct_norm"), custom.get("correct_norm")
        if type(a) is not bool or type(b) is not bool:
            raise ValueError("paired correctness type")
        gains += int(b and not a)
        losses += int(a and not b)
    return {
        "g": gains,
        "l": losses,
        "n": len(left),
        "arc_delta_pp": 100 * (gains - losses) / len(left),
    }


def descriptive_comparison(original: Record, custom: Record, root: Path) -> Record:
    from quantlab.evaluate import _arc_records, _validated_nll, ppl_bootstrap
    from quantlab.run import match_scored_inputs

    match_scored_inputs(record(custom["wikitext"]), record(custom["arc"]), original)
    result = ppl_bootstrap(
        _validated_nll(record(original["wikitext"]), root),
        _validated_nll(record(custom["wikitext"]), root),
    )
    result.update(
        paired_counts(
            _arc_records(record(original["arc"]), root), _arc_records(record(custom["arc"]), root)
        )
    )
    result["interpretation"] = (
        "descriptive reused-exposed data; sensitivity interval is conditional on fixed text blocks"
    )
    return result


def summarize(status: Record, root: Path) -> Record:
    from quantlab.comparison import package_size

    baselines = record(status["baselines"])
    original, prime = record(baselines["original"]), record(baselines["prime"])
    original_bytes = cast(int, record(original["sizes"])["complete_bytes"])
    prime_comparison = descriptive_comparison(original, prime, root)
    reference_limits(prime_comparison, original_bytes, record(prime["sizes"]))
    prime = dict(prime, comparison=prime_comparison, outcome="descriptive")
    rows: Record = {"original": original, "prime": prime}
    for name, value in record(status["arms"]).items():
        if value != "complete":
            rows[name] = {"status": value}
            continue
        completed = record(status[name])
        scores = record(record(completed["score"])["scores"])
        comparison = descriptive_comparison(original, scores, root)
        sizes = package_size(root / "packages" / name)
        reference_limits(comparison, original_bytes, sizes)
        rows[name] = {
            "status": "complete",
            "scores": scores,
            "comparison_to_original": comparison,
            "sizes": sizes,
        }
    result: Record = {
        "rows": rows,
        "interpretation": "All comparisons descriptive; no family ARC coverage claim; one random seed does not describe selector variability.",
    }
    if record(status["arms"])[ARMS[2]] == "complete":
        random = record(record(record(status[ARMS[2]])["score"])["scores"])
        result["prime_vs_random"] = descriptive_comparison(prime, random, root)
        random_manifest = read(root / "packages" / ARMS[2] / "manifest.json")
        result["prime_vs_random_storage"] = {
            "random_protected_elements": random_manifest["protected_elements"],
            "prime_protected_elements": prime["protected_elements"],
            "preserved_count_equality": random_manifest["protected_elements"]
            == prime["protected_elements"],
            "per_group_counts_validated": record(record(status[ARMS[2]])["conversion"])[
                "validation"
            ],
            "complete_byte_delta_random_minus_prime": cast(
                int, package_size(root / "packages" / ARMS[2])["complete_bytes"]
            )
            - cast(int, record(prime["sizes"])["complete_bytes"]),
        }
    return result


def scoring_inputs(project: Path, action: str) -> tuple[Path, Path, int | None, int | None, bool]:
    if action == "smoke":
        return (
            project / "artifacts/data/wikitext/validation.parquet",
            project / "artifacts/data/arc/validation.parquet",
            8192,
            10,
            True,
        )
    if action == "score":
        return (
            project / ".review/four-version-pilot/sealed-inputs/wikitext.bin",
            project / ".review/four-version-pilot/sealed-inputs/arc.bin",
            None,
            None,
            False,
        )
    raise ValueError("unknown scoring action")


def reference_limits(comparison: Record, original_bytes: int, sizes: Record) -> None:
    reduction = original_bytes - cast(int, sizes["complete_bytes"])
    comparison.update(
        complete_reduction_bytes=reduction,
        reference_limits="within"
        if cast(float, comparison["ppl_ratio"]) <= 1.05
        and cast(float, comparison["arc_delta_pp"]) >= -2
        and reduction > 0
        else "outside",
    )


def failure_outcome(
    schedule: dict[str, str], arm: str, evidence: Record, shared_failures: dict[str, set[str]]
) -> None:
    schedule[arm] = "failed"
    failure = record(evidence.get("worker_error", evidence))
    if failure.get("shared_component") not in {
        "worker-progress",
        "immutable-inputs",
        "base-runtime",
        "shared-preflight",
        "disk",
    }:
        return
    identity = {
        key: failure.get(key)
        for key in ("shared_component", "exception_type", "code", "section", "errno")
    }
    if failure.get("errno") is None:
        identity["message"] = failure.get("message")
    if failure.get("cause") is not None:
        cause = record(failure["cause"])
        identity["cause"] = {
            "exception_type": cause.get("exception_type"),
            "errno": cause.get("errno"),
            "message": cause.get("message") if cause.get("errno") is None else None,
        }
    key = canonical_json(identity).decode("utf-8")
    shared_failures.setdefault(key, set()).add(arm)
    if len(shared_failures[key]) >= 2:
        for pending, state in schedule.items():
            if state == "pending":
                schedule[pending] = "not-run-repeated-shared-failure"


def dependency_files(dependencies: Path) -> dict[str, str]:
    return {
        str(path): file_sha256(path)
        for path in sorted(dependencies.rglob("*"))
        if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc"
    }
