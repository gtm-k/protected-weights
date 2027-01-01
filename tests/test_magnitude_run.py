"""One-arm authority and synthetic process seams."""

import json
import os
from pathlib import Path
from typing import cast

import pytest

from quantlab.codebook_run import PreflightFailure, WorkerFailure, inventory, read, write

Record = dict[str, object]


def test_one_arm_identity_and_read_only_precheck(tmp_path: Path) -> None:
    from quantlab import magnitude_run as run

    assert run.ARM == "magnitude-uniform3-fit10"
    assert run.RUN_ID == "magnitude-20261015-01"
    assert callable(run.precheck)
    with pytest.raises(ValueError, match="fixed approved"):
        run.authorize("another", tmp_path / "missing")
    assert not (tmp_path / ".review").exists()


@pytest.fixture(scope="module")
def actual_magnitude(tmp_path_factory: pytest.TempPathFactory) -> Path:
    import subprocess
    import sys

    from quantlab import magnitude_run as run

    output = tmp_path_factory.mktemp("actual-magnitude") / "synthetic"
    result = subprocess.run(
        [sys.executable, "-B", "-m", "scripts.run_magnitude", "--synthetic-output", str(output)],
        cwd=Path.cwd(),
        env=dict(os.environ, PYTHONPATH=str(run.ROOT) + os.pathsep + os.environ.get("PYTHONPATH", "")),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=180,
    )
    output.parent.joinpath("cli.stdout").write_text(result.stdout, encoding="utf-8")
    output.parent.joinpath("cli.stderr").write_text(result.stderr, encoding="utf-8")
    assert result.returncode == 0, result.stdout + result.stderr
    return output


def test_actual_supervised_one_arm_cli(actual_magnitude: Path) -> None:
    import json

    from quantlab import magnitude_run as run

    output = actual_magnitude
    probe = json.loads((output / "probe.json").read_text(encoding="utf-8"))
    assert probe["one_arm_supervised"] is True
    status = read(output / "run/summary.json")
    assert status["events"] == [run.ARM + ":" + a for a in ("convert", "decode", "smoke", "score")]
    assert read(output / "run/development-barrier.json")["one_arm_integrity"] is True
    # A completed supervised probe is also valid development evidence.
    run.verify_development(output / "run", status, read(output / "run/freeze.json"))
    score_task = read(output / "run/workers" / (run.ARM + "-score") / "task.json")
    run.verify_barrier(output / "run", score_task, read(output / "run/freeze.json"))
    import copy

    for name in (
        "task.json",
        "result.json",
        "owned-exit.json",
        "progress.json",
        "worker-progress.json",
    ):
        path = output / "run/workers" / (run.ARM + "-smoke") / name
        original = path.read_bytes()
        value = read(path)
        value["mutation"] = True
        path.write_text(json.dumps(value), encoding="utf-8")
        with pytest.raises(RuntimeError, match="barrier"):
            run.verify_barrier(output / "run", score_task, read(output / "run/freeze.json"))
        path.write_bytes(original)
    forged = copy.deepcopy(score_task)
    forged["anchor"] = "0" * 64
    with pytest.raises(RuntimeError, match="barrier"):
        run.verify_barrier(output / "run", forged, read(output / "run/freeze.json"))
    for action in ("convert", "decode", "smoke", "score"):
        assert (
            read(output / "run/workers" / (run.ARM + "-" + action) / "owned-exit.json")["exit_code"]
            == 0
        )


def test_old_controller_rejects_magnitude(tmp_path: Path) -> None:
    from quantlab.codebook_run import GoldenProgress

    with pytest.raises(ValueError, match="worker identity"):
        GoldenProgress(tmp_path, "any", "magnitude-uniform3-fit10", "convert")


def test_group_reference_binding_rejects_counts_and_container(tmp_path: Path) -> None:
    from quantlab import magnitude_run as run
    from quantlab.codebook import build_package
    from quantlab.codebook_run import inventory, synthetic_assets, synthetic_state

    state, targets = synthetic_state()
    assets = synthetic_assets(tmp_path / "assets")
    ref, new = tmp_path / "reference", tmp_path / "new"
    build_package(state, targets, ref, "prime-uniform3-fit10", assets=assets)
    build_package(state, targets, new, run.ARM, assets=assets)
    bound = inventory(ref)
    result = run.verify_reference_counts(new, ref, bound, expected_targets=1, expected_total=None)
    assert result["groups"] == 16 and result["every_group_equal"] is True
    (ref / "config.json").write_bytes(b"mutation")
    with pytest.raises(RuntimeError, match="reference.*inventory"):
        run.verify_reference_counts(new, ref, bound, expected_targets=1, expected_total=None)


def test_frozen_source_set_and_synthetic_input_authority(actual_magnitude: Path) -> None:
    import copy
    import json

    from quantlab import magnitude_run as run
    from quantlab.evaluate import file_sha256

    output = actual_magnitude
    task = read(output / "run/workers" / (run.ARM + "-score") / "task.json")
    path = output / "run/freeze.json"
    original = path.read_bytes()
    for mutation in ("source-set", "input-outside"):
        frozen = read(path)
        if mutation == "source-set":
            cast(Record, frozen["source_hashes"]).pop(
                next(iter(cast(Record, frozen["source_hashes"])))
            )
        else:
            cast(Record, frozen["input_hashes"])[str(run.ROOT / "requirements.txt")] = file_sha256(
                run.ROOT / "requirements.txt"
            )
        path.write_text(json.dumps(frozen), encoding="utf-8")
        forged = copy.deepcopy(task)
        forged["freeze_sha256"] = file_sha256(path)
        try:
            with pytest.raises(RuntimeError, match="frozen.*(source|synthetic)"):
                run.verify_frozen(forged)
        finally:
            path.write_bytes(original)


def test_copied_and_self_consistent_forged_development_rejected(
    actual_magnitude: Path, tmp_path: Path
) -> None:
    import copy
    import json
    import shutil

    from quantlab import magnitude_run as run
    from quantlab.evaluate import file_sha256

    copied = tmp_path / "copied"
    shutil.copytree(actual_magnitude / "run", copied)
    with pytest.raises(WorkerFailure, match="barrier"):
        run.verify_development(copied, read(copied / "summary.json"), read(copied / "freeze.json"))
    output = actual_magnitude / "run"
    barrier_path = output / "development-barrier.json"
    barrier_original = barrier_path.read_bytes()
    task_path = output / "workers" / (run.ARM + "-smoke") / "task.json"
    task_original = task_path.read_bytes()
    task = read(task_path)
    task["anchor"] = "0" * 64
    try:
        task_path.write_text(json.dumps(task), encoding="utf-8")
        barrier = read(barrier_path)
        barrier["records"] = run.development_hashes(output)
        barrier_path.write_text(json.dumps(barrier), encoding="utf-8")
        score = copy.deepcopy(read(output / "workers" / (run.ARM + "-score") / "task.json"))
        score["barrier_sha256"] = file_sha256(barrier_path)
        with pytest.raises(RuntimeError, match="barrier"):
            run.verify_barrier(output, score, read(output / "freeze.json"))
    finally:
        task_path.write_bytes(task_original)
        barrier_path.write_bytes(barrier_original)


@pytest.mark.parametrize("kind", ["name", "shape", "prefix", "extent", "group-swap"])
def test_bound_reference_structural_and_group_negatives(tmp_path: Path, kind: str) -> None:
    import numpy as np
    import torch
    from safetensors.torch import load_file, save_file

    from quantlab import magnitude_run as run
    from quantlab.codebook import build_package
    from quantlab.codebook_decoder import canonical, inventory_files
    from quantlab.codebook_run import inventory, synthetic_assets, synthetic_state

    state, targets = synthetic_state()
    assets = synthetic_assets(tmp_path / "assets")
    ref, new = tmp_path / "reference", tmp_path / "new"
    build_package(state, targets, ref, run.REFERENCE_ARM, assets=assets)
    build_package(state, targets, new, run.ARM, assets=assets)
    manifest = read(ref / "manifest.json")
    tensors = cast(Record, manifest["tensors"])
    row = cast(Record, tensors["weight"])
    payload_path = ref / "targets.safetensors"
    payload = {name: value.clone() for name, value in load_file(str(payload_path)).items()}
    if kind == "name":
        tensors["wrong-weight"] = tensors.pop("weight")
    elif kind == "shape":
        row["shape"] = [8, 256]
    elif kind == "prefix":
        row["prefix"] = "t9999"
        payload = {name.replace("t0000", "t9999"): value for name, value in payload.items()}
    elif kind == "extent":
        payload["t0000.mask"] = torch.cat(
            [payload["t0000.mask"], torch.zeros(1, dtype=torch.uint8)]
        )
    else:
        mask = np.unpackbits(payload["t0000.mask"].numpy(), bitorder="little")
        yes = int(np.flatnonzero(mask[:128])[0])
        no = 128 + int(np.flatnonzero(mask[128:256] == 0)[0])
        mask[yes], mask[no] = 0, 1
        payload["t0000.mask"] = torch.from_numpy(np.packbits(mask, bitorder="little"))
    save_file(payload, str(payload_path))
    manifest["files"] = inventory_files(ref, manifest=False)
    (ref / "manifest.json").write_bytes(canonical(manifest))
    with pytest.raises((ValueError, RuntimeError)):
        run.verify_reference_counts(
            new, ref, inventory(ref), expected_targets=1, expected_total=None
        )


def test_actual_four_row_summary_and_selector_contrast(actual_magnitude: Path) -> None:
    import copy

    from quantlab import magnitude_run as run
    from quantlab.codebook import package_size

    output = actual_magnitude
    root = output / "run"
    status = read(root / "summary.json")
    scores = copy.deepcopy(cast(Record, cast(Record, status[run.ARM])["score"])["scores"])
    baselines: Record = {}
    for name in ("original", "hqq4"):
        directory = root / ("synthetic-reference-" + name)
        directory.mkdir()
        roles = (
            {"model.safetensors": 100, "metadata.json": 4}
            if name == "original"
            else {
                "tensor-target.safetensors": 50,
                "tensor-untouched.safetensors": 40,
                "metadata.json": 4,
            }
        )
        for filename, count in roles.items():
            (directory / filename).write_bytes(b"x" * count)
        sizes: Record = {
            "complete_bytes": sum(roles.values()),
            "verified_files": [
                {"path": filename, "nbytes": count} for filename, count in roles.items()
            ],
        }
        if name == "hqq4":
            sizes.update(
                target_payload_bytes=50,
                untouched_payload_bytes=40,
                decoder_vendor_asset_bytes=4,
                files=inventory(directory),
            )
        baselines[name] = (
            dict(copy.deepcopy(cast(Record, scores)), sizes=sizes)
            if name == "original"
            else {"scores": copy.deepcopy(scores), "sizes": sizes}
        )
    reference_manifest = read(output / "reference/manifest.json")
    baselines[run.REFERENCE_ARM] = {
        "scores": copy.deepcopy(scores),
        "sizes": package_size(output / "reference"),
        "package_root": str(output / "reference"),
        "diagnostics": reference_manifest["diagnostics"],
    }
    status["baselines"] = baselines
    result = run.summarize(status, root, read(root / "freeze.json"))
    rows = cast(Record, result["rows"])
    assert set(rows) == {"original", "hqq4", run.REFERENCE_ARM, run.ARM}
    contrast = cast(Record, cast(Record, result["contrasts"])["matched-selector"])
    assert contrast["left"] == run.REFERENCE_ARM and contrast["right"] == run.ARM
    assert contrast["complete_byte_delta_right_minus_left"] == cast(
        int, cast(Record, cast(Record, rows[run.ARM])["sizes"])["complete_bytes"]
    ) - cast(int, cast(Record, cast(Record, rows[run.REFERENCE_ARM])["sizes"])["complete_bytes"])
    for name in (run.REFERENCE_ARM, run.ARM):
        row = cast(Record, rows[name])
        sizes = cast(Record, row["sizes"])
        assert (
            cast(int, sizes["decoder_file_bytes"]) > 0
            and cast(int, sizes["manifest_file_bytes"]) > 0
        )
        assert sizes["packed_mask_stream_bytes"] == 16 * 128 // 8
        assert row["diagnostics"]
        assert cast(Record, row["comparison_to_original"])["reference_limits"] == "outside"
    assert cast(Record, cast(Record, rows["original"])["sizes"])["target_file_bytes"] is None
    write(root / "synthetic-four-row-report.json", dict(result, synthetic_only=True))


@pytest.fixture
def historical_reference_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, dict[str, str]]:
    import hashlib
    import subprocess

    from quantlab import magnitude_run as run

    # run.git reads module ROOT at call time. Keep its Git authority bound to
    # the real checkout before ROOT is redirected to the exact baseline fixture.
    source_root = run.ROOT

    def source_git(*args: str) -> bytes:
        return subprocess.check_output(
            ["git", "-C", str(source_root), *args], stderr=subprocess.PIPE, timeout=30
        )

    root = tmp_path / "historical-sources"
    names = source_git("ls-tree", "-r", "--name-only", run.BASE).decode().splitlines()
    sources: dict[str, str] = {}
    for name in names:
        if name not in ("pyproject.toml", "requirements.txt") and not (
            name.endswith(".py") and name.split("/")[0] in ("quantlab", "scripts", "tests")
        ):
            continue
        raw = source_git("show", run.BASE + ":" + name)
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        sources[str(path)] = hashlib.sha256(raw).hexdigest()
    monkeypatch.setattr(run, "ROOT", root)
    monkeypatch.setattr(run, "git", source_git)
    return root, sources


def test_reference_source_set_and_old_codec_binding(
    historical_reference_sources: tuple[Path, dict[str, str]],
) -> None:
    from quantlab import magnitude_run as run

    root, sources = historical_reference_sources
    run.verify_reference_sources(root, {"source_hashes": sources})
    omitted = dict(sources)
    omitted.pop(str(root / "quantlab/load.py"))
    with pytest.raises(RuntimeError, match="source.*set"):
        run.verify_reference_sources(root, {"source_hashes": omitted})
    forged = dict(sources)
    forged[str(root / "quantlab/codebook_numerics.py")] = "0" * 64
    with pytest.raises(RuntimeError, match="source|codec"):
        run.verify_reference_sources(root, {"source_hashes": forged})


def test_reference_source_fixture_rejects_tampered_shared_file(
    historical_reference_sources: tuple[Path, dict[str, str]],
) -> None:
    from quantlab import magnitude_run as run

    root, sources = historical_reference_sources
    # A valid pass first excludes Git/cwd failures from the negative case.
    run.verify_reference_sources(root, {"source_hashes": sources})
    target = root / "tests/test_run.py"
    target.write_bytes(target.read_bytes() + b"# synthetic fixture tamper\n")
    with pytest.raises(RuntimeError, match="shared source changed: tests/test_run\\.py"):
        run.verify_reference_sources(root, {"source_hashes": sources})


@pytest.mark.parametrize("kind", ["config", "tie", "tf32", "warn-only", "seed", "anchor"])
def test_reference_load_exact_binding(tmp_path: Path, kind: str) -> None:
    from quantlab import magnitude_run as run
    from quantlab.evaluate import file_sha256

    project = tmp_path / "project"
    config = project / "artifacts/original/config.json"
    config.parent.mkdir(parents=True)
    config.write_bytes(b"synthetic config")
    load: Record = {
        "state_sha256_before": run.REFERENCE_STATE,
        "state_sha256_after": run.REFERENCE_STATE,
        "strict_state_bits": True,
        "attention": "eager",
        "all_params_bf16": True,
        "config_sha256": file_sha256(config),
        "tied_storage_groups": [["lm_head.weight", "model.embed_tokens.weight"]],
        "deterministic_flags": {
            "seed": 2129,
            "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
            "deterministic_algorithms": True,
            "warn_only": False,
            "cudnn_benchmark": False,
            "cudnn_deterministic": True,
            "cuda_matmul_allow_tf32": False,
            "cudnn_allow_tf32": False,
        },
    }
    run.verify_reference_load(project, load)
    if kind == "config":
        load["config_sha256"] = "0" * 64
    elif kind == "tie":
        load["tied_storage_groups"] = []
    elif kind == "anchor":
        load["state_sha256_before"] = "0" * 64
    else:
        cast(Record, load["deterministic_flags"])[
            {"tf32": "cuda_matmul_allow_tf32", "warn-only": "warn_only", "seed": "seed"}[kind]
        ] = 0 if kind == "seed" else True
    with pytest.raises(RuntimeError, match="reference.*load"):
        run.verify_reference_load(project, load)


def test_completed_probe_reopens_score_and_frozen_authority(actual_magnitude: Path) -> None:
    from quantlab import magnitude_run as run
    from quantlab.evaluate import file_sha256

    path = actual_magnitude / "probe.json"
    run.verify_probe(path)
    root = actual_magnitude / "run"
    score = root / "workers" / (run.ARM + "-score")
    cases = [
        (path, "source_hashes", {}),
        (path, "one_arm_supervised", False),
        (root / "summary.json", "status", "running"),
        (root / "freeze.json", "observed_runtime", {}),
        (root / "freeze.json", "authority", {"kind": "production", "project": "wrong"}),
        (root / "freeze.json", "source_hashes", {}),
        (root / "freeze.json", "input_hashes", {}),
        (score / "task.json", "anchor", "0" * 64),
        (score / "task.json", "dense_sha256", "0" * 64),
        (score / "task.json", "authority", {"kind": "production", "project": "wrong"}),
        (score / "owned-exit.json", "exit_code", 1),
        (score / "result.json", "anchor", "0" * 64),
        (score / "progress.json", "state", "running"),
        (score / "worker-progress.json", "completed", 0),
    ]
    for target, field, value in cases:
        original, probe_original = target.read_bytes(), path.read_bytes()
        task_path = score / "task.json"
        task_original = task_path.read_bytes()
        content = read(target)
        content[field] = value
        target.write_bytes(json.dumps(content).encode("utf-8"))
        # Even a self-consistent summary hash cannot authorize incomplete work.
        if target.name == "summary.json":
            probe = read(path)
            probe["summary_sha256"] = file_sha256(target)
            path.write_bytes(json.dumps(probe).encode("utf-8"))
        expected_error = None
        if target == root / "freeze.json" and field in ("source_hashes", "input_hashes"):
            task = read(task_path)
            task["freeze_sha256"] = file_sha256(target)
            task_path.write_bytes(json.dumps(task).encode("utf-8"))
            expected_error = (
                "frozen whole source" if field == "source_hashes" else "frozen synthetic input"
            )
        try:
            with pytest.raises((RuntimeError, WorkerFailure, ValueError), match=expected_error):
                run.verify_probe(path)
        finally:
            target.write_bytes(original)
            path.write_bytes(probe_original)
            task_path.write_bytes(task_original)


@pytest.mark.parametrize("action", ["convert", "decode", "smoke", "score"])
def test_reference_worker_bound_records(tmp_path: Path, action: str) -> None:
    from quantlab import magnitude_run as run

    root = tmp_path / "golden"
    directory = root / "workers" / (run.REFERENCE_ARM + "-" + action)
    directory.mkdir(parents=True)
    authority: Record = {"kind": "production", "project": str(tmp_path)}
    task: Record = {
        "authority": authority,
        "run_dir": str(root),
        "worker_dir": str(directory),
        "freeze": str(root / "freeze.json"),
        "freeze_sha256": run.GOLDEN_FREEZE_SHA,
        "arm": run.REFERENCE_ARM,
        "action": action,
    }
    if action != "convert":
        task["anchor"] = run.REFERENCE_STATE
    if action in ("smoke", "score"):
        task["dense_sha256"] = run.REFERENCE_DENSE
    if action == "decode":
        task.update(
            package=str(root / "packages" / run.REFERENCE_ARM),
            decoder=str(root / "packages" / run.REFERENCE_ARM / "codebook_decoder.py"),
            decoder_sha256=run.LEGACY_CODEC_SHA["quantlab/codebook_decoder.py"],
            dense=str(root / (run.REFERENCE_ARM + "-dense.safetensors")),
            synthetic=False,
        )
    monitor: Record = {"exit_code": 0, "error_code": None, "pid": 123}
    heartbeat: Record = {"completed": 2, "total": 2}
    progress: Record = dict(
        heartbeat,
        state="complete",
        error_code=None,
        run_id="golden-20261015-01",
        arm=run.REFERENCE_ARM,
        stage=action,
        elapsed_s=1,
        peak_rss_bytes=1,
        peak_gpu_allocated_bytes=0,
        peak_gpu_reserved_bytes=0,
    )
    saved: Record = {
        "answer": "synthetic record fixture",
        "owned_worker": {"directory": str(directory), "monitor": monitor, "progress": heartbeat},
    }
    for name, value in (
        ("task", task),
        ("owned-exit", monitor),
        ("worker-progress", heartbeat),
        ("progress", progress),
        ("result", {"answer": "synthetic record fixture"}),
    ):
        write(directory / (name + ".json"), value)

    def verify() -> None:
        run.verify_owned_records(
            root,
            run.REFERENCE_ARM,
            action,
            saved,
            freeze_sha=run.GOLDEN_FREEZE_SHA,
            run_id="golden-20261015-01",
            authority=authority,
            anchor=run.REFERENCE_STATE,
            dense_sha=run.REFERENCE_DENSE,
            decoder_sha=run.LEGACY_CODEC_SHA["quantlab/codebook_decoder.py"],
        )

    verify()
    for field in task:
        original = (directory / "task.json").read_bytes()
        mutated = dict(task, **{field: "wrong"})
        (directory / "task.json").write_bytes(json.dumps(mutated).encode("utf-8"))
        try:
            with pytest.raises((RuntimeError, ValueError)):
                verify()
        finally:
            (directory / "task.json").write_bytes(original)
    original = (directory / "owned-exit.json").read_bytes()
    (directory / "owned-exit.json").write_bytes(
        json.dumps(dict(monitor, exit_code=1)).encode("utf-8")
    )
    with pytest.raises(RuntimeError):
        verify()
    (directory / "owned-exit.json").write_bytes(original)


def test_original_confirmation_selection_uses_verified_report() -> None:
    from quantlab import magnitude_run as run

    original: Record = {"name": "original", "state": "complete", "wikitext": {"pin": "verified"}}
    prior: Record = {"confirmation": {"arms": [{"name": "prime"}, original]}}
    assert run.original_confirmation(prior) is original
    with pytest.raises(RuntimeError):
        run.original_confirmation({"confirmation": {"arms": [original, original]}})


def fresh_failure_fixture(actual: Path, destination: Path) -> tuple[Path, Record]:
    import shutil

    from quantlab.evaluate import file_sha256

    destination.mkdir()
    for name in ("assets", "reference"):
        shutil.copytree(actual / name, destination / name)
    shutil.copyfile(actual / "source-inventory.json", destination / "source-inventory.json")
    root = destination / "run"
    root.mkdir()
    freeze = read(actual / "run/freeze.json")
    authority: Record = {"kind": "synthetic-v1", "root": str(destination.resolve())}
    freeze["authority"] = authority
    freeze["input_hashes"] = {
        str(destination / Path(name).relative_to(actual)): expected
        for name, expected in cast(Record, freeze["input_hashes"]).items()
    }
    freeze["reference_inventory"] = inventory(destination / "reference")
    write(root / "freeze.json", freeze)
    assert file_sha256(root / "freeze.json")
    return root, authority


def test_actual_owned_magnitude_integrity_failure_stops_without_score(
    actual_magnitude: Path,
    tmp_path: Path,
) -> None:
    from quantlab import magnitude_run as run

    root, authority = fresh_failure_fixture(actual_magnitude, tmp_path / "failure")
    (root.parent / "reference/config.json").write_bytes(b"deliberately corrupt synthetic reference")
    status = run.run_family(authority, root, {})
    assert status["status"] == "stopped" and status["arms"] == {run.ARM: "failed"}
    assert status["events"] == [run.ARM + ":convert"]
    worker = root / "workers" / (run.ARM + "-convert")
    assert read(worker / "owned-exit.json")["exit_code"] != 0
    error = read(worker / "codebook-error.json")
    assert "reference package inventory" in str(error["message"])
    assert (
        cast(Record, cast(Record, read(worker / "launch-error.json")["worker"])["worker_error"])
        == error
    )
    assert "score" not in cast(Record, status[run.ARM])
    assert "descriptive_results" not in status and not (root / "scores").exists()
    assert not (root / "development-barrier.json").exists()
    original = (root / "summary.json").read_bytes()
    with pytest.raises(FileExistsError):
        run.synthetic_probe(root.parent)
    assert (root / "summary.json").read_bytes() == original


@pytest.mark.parametrize("resource", ["ram", "gpu-api"])
def test_actual_magnitude_child_resource_failure_and_terminal(
    actual_magnitude: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    resource: str,
) -> None:
    import sys
    from collections.abc import Callable, Sequence

    from quantlab import magnitude_run as run
    from quantlab.run import monitor_worker

    root, authority = fresh_failure_fixture(actual_magnitude, tmp_path / "resource-failure")
    # Actual parent validates the synthetic authority and frozen task. Only the child
    # resource observations/production classification are controlled; no real input is read.
    child = r"""
import sys
from types import SimpleNamespace
import torch
from quantlab import magnitude_run as run
from quantlab import codebook_run as shared
checked = run.verify_frozen(run.read(__import__('pathlib').Path(sys.argv[1])))
run.verify_frozen = lambda task: checked
run.fixture_authority = lambda authority: False
run.bind_task = lambda *args: None
shared.host_commit = lambda: {'api':'synthetic','units':'bytes','headroom_bytes':12*2**30}
shared.psutil.virtual_memory = lambda: SimpleNamespace(available=(15 if sys.argv[2]=='ram' else 16)*2**30,total=32*2**30)
shared.shutil.disk_usage = lambda path: SimpleNamespace(free=8*2**30)
torch.cuda.is_available = lambda: True
def info():
    if sys.argv[2]=='gpu-api': raise OSError('controlled synthetic GPU observation failed')
    return 8*2**30,16*2**30
torch.cuda.mem_get_info=info
raise SystemExit(run.main(['--worker',sys.argv[1]]))
"""

    def injected(
        argv: Sequence[str],
        cwd: Path,
        progress: run.MagnitudeProgress,
        *,
        before_launch: Callable[[], None] | None = None,
    ) -> Record:
        return monitor_worker(
            [sys.executable, "-B", "-c", child, argv[-1], resource],
            cwd,
            progress,
            before_launch=before_launch,
            timeout_s=60,
        )

    monkeypatch.setattr(run, "monitor_worker", injected)
    status = run.run_family(authority, root, {})
    worker = root / "workers" / (run.ARM + "-convert")
    assert read(worker / "owned-exit.json")["exit_code"] != 0
    error = read(worker / "codebook-error.json")
    assert error["failed_resource"] == ("ram" if resource == "ram" else "gpu")
    measured = cast(Record, error["resource_preflight"])
    assert measured["units"] == "bytes"
    assert measured["ram_available_bytes"] == (15 if resource == "ram" else 16) * 2**30
    assert measured["disk_free_bytes"] == 8 * 2**30
    assert cast(Record, measured["host_commit"])["headroom_bytes"] == 12 * 2**30
    if resource == "gpu-api":
        assert "controlled synthetic GPU observation failed" in str(measured["unavailable"])
    assert status["status"] == "stopped" and "score" not in cast(Record, status[run.ARM])
    assert status["events"] == [run.ARM + ":convert"] and not (root / "scores").exists()
    assert (
        cast(Record, cast(Record, read(worker / "launch-error.json")["worker"])["worker_error"])
        == error
    )

    # Route the same measured rejection through the actual owned precheck-failure terminal sink.
    # This test stub isolates that sink from immutable real reference prechecks.
    def rejected(*args: object, **kwargs: object) -> Record:
        raise PreflightFailure(str(error["failed_resource"]), measured)

    monkeypatch.setattr(run, "precheck", rejected)
    project = tmp_path / "terminal-project"
    terminal = project / ".review/terminal.json"
    args = [
        "--project-root",
        str(project),
        "--plan",
        str(tmp_path / "unused"),
        "--probe",
        str(tmp_path / "unused"),
        "--baseline",
        str(tmp_path / "unused"),
        "--hqq4",
        str(tmp_path / "unused"),
        "--golden",
        str(tmp_path / "unused"),
        "--terminal-status",
        str(terminal),
    ]
    assert run.main(args) == 1
    failure = cast(Record, read(terminal)["failure"])
    assert (
        failure["resource_preflight"] == measured
        and failure["failed_resource"] == error["failed_resource"]
    )
    assert not (project / "artifacts/runs" / run.RUN_ID).exists()
    assert read(project / ".review" / run.RUN_ID / "terminal-status.json") == read(terminal)
    assert read(terminal)["reservation_created"] is True
    prior = terminal.read_bytes()
    with pytest.raises(ValueError, match="exclusive"):
        run.main(args)
    assert terminal.read_bytes() == prior


def test_production_failure_blocks_alternate_terminal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from quantlab import magnitude_run as run

    calls = 0

    def reject(*args: object, **kwargs: object) -> Record:
        nonlocal calls
        calls += 1
        raise RuntimeError("controlled synthetic precheck failure")

    monkeypatch.setattr(run, "precheck", reject)
    project = tmp_path / "production"
    first = project / ".review/first-terminal.json"
    second = project / ".review/second-terminal.json"
    args = [
        "--project-root",
        str(project),
        "--plan",
        str(tmp_path / "unused"),
        "--probe",
        str(tmp_path / "unused"),
        "--baseline",
        str(tmp_path / "unused"),
        "--hqq4",
        str(tmp_path / "unused"),
        "--golden",
        str(tmp_path / "unused"),
        "--terminal-status",
        str(first),
    ]
    assert run.main(args) == 1
    original = first.read_bytes()
    assert read(first)["status"] == "stopped"
    assert not (project / "artifacts/runs" / run.RUN_ID).exists()
    args[-1] = str(second)
    with pytest.raises(ValueError, match="exclusive"):
        run.main(args)
    assert calls == 1 and first.read_bytes() == original and not second.exists()


def test_standalone_precheck_failure_remains_non_consuming(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from quantlab import magnitude_run as run

    calls = 0

    def reject(*args: object, **kwargs: object) -> Record:
        nonlocal calls
        calls += 1
        raise RuntimeError("controlled synthetic standalone precheck failure")

    monkeypatch.setattr(run, "precheck", reject)
    project = tmp_path / "precheck"
    args = [
        "--precheck",
        "--project-root",
        str(project),
        "--plan",
        str(tmp_path / "unused"),
        "--probe",
        str(tmp_path / "unused"),
        "--baseline",
        str(tmp_path / "unused"),
        "--hqq4",
        str(tmp_path / "unused"),
        "--golden",
        str(tmp_path / "unused"),
    ]
    assert run.main(args) == run.main(args) == 1
    assert calls == 2 and not project.exists()


def test_overlapping_production_entry_keeps_terminal_with_owner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from threading import Event, Thread

    from quantlab import magnitude_run as run

    entered = Event()
    release = Event()
    calls = 0
    outcomes: list[int] = []
    errors: list[BaseException] = []

    def blocked_precheck(*args: object, **kwargs: object) -> Record:
        nonlocal calls
        calls += 1
        if calls != 1:
            raise RuntimeError("contender reached precheck")
        entered.set()
        if not release.wait(10):
            raise RuntimeError("owner release timed out")
        raise RuntimeError("controlled owner precheck failure")

    monkeypatch.setattr(run, "precheck", blocked_precheck)
    project = tmp_path / "overlapping-production"
    first = project / ".review/owner-terminal.json"
    second = project / ".review/contender-terminal.json"
    canonical = project / ".review" / run.RUN_ID / "terminal-status.json"
    args = ["--project-root", str(project)]
    for option in ("--plan", "--probe", "--baseline", "--hqq4", "--golden"):
        args.extend((option, str(tmp_path / "unused")))
    args.extend(("--terminal-status", str(first)))

    def owner_entry() -> None:
        try:
            outcomes.append(run.main(args))
        except BaseException as error:
            errors.append(error)

    owner = Thread(target=owner_entry)
    owner.start()
    try:
        assert entered.wait(10), "owner did not reach controlled precheck"
        with pytest.raises(ValueError, match="exclusive"):
            run.main([*args[:-1], str(second)])
        assert calls == 1
        assert not first.exists() and not second.exists() and not canonical.exists()
    finally:
        release.set()
        owner.join(10)
    assert not owner.is_alive() and not errors and outcomes == [1]
    terminal = read(canonical)
    assert terminal == read(first)
    assert terminal["reservation_created"] is True
    assert terminal["run_directory_created"] is False
    assert "controlled owner precheck failure" in str(terminal["failure"])
    assert not second.exists()
    assert not (project / "artifacts/runs" / run.RUN_ID).exists()
    assert not (project / "scores").exists()
