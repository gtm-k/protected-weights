"""Synthetic controller contracts; no real weights or dataset rows are opened."""
from __future__ import annotations

import copy
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import cast

import pytest

from quantlab import codebook_run as run
from quantlab.evaluate import file_sha256

Record = dict[str, object]
ROOT = Path(__file__).resolve().parents[1]


def read(path: Path) -> Record:
    return cast(Record, json.loads(path.read_bytes()))


@pytest.fixture(scope="module")
def actual_synthetic(tmp_path_factory: pytest.TempPathFactory) -> Path:
    output = tmp_path_factory.mktemp("actual-synthetic") / "synthetic"
    completed = subprocess.run(
        [sys.executable, "-B", "-m", "scripts.run_codebook", "--synthetic-output", str(output)],
        cwd=Path.cwd(), env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1",
                                 PYTHONPATH=str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", "")),
        capture_output=True, text=True, timeout=240,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    return output


def test_actual_four_arm_supervised_cli(actual_synthetic: Path) -> None:
    output = actual_synthetic
    summary = read(output / "run/summary.json")
    assert summary["status"] == "complete" and summary["synthetic_only"] is True
    assert summary["arms"] == dict.fromkeys(run.ARMS, "complete")
    events = cast(list[str], summary["events"])
    assert max(events.index(arm + ":smoke") for arm in run.ARMS) < min(
        events.index(arm + ":score") for arm in run.ARMS)
    for arm in run.ARMS:
        row = cast(Record, summary[arm])
        converted = cast(Record, row["convert"])
        decoded = cast(Record, row["decode"])
        assert decoded["state_sha256"] == cast(Record, converted["validation"])["expected_state_sha256"]
        assert decoded["forbidden_modules"] == []
        assert Path(str(decoded["decoder_module_path"])).resolve() == (
            output / "run/packages" / arm / "codebook_decoder.py").resolve()
        for action in ("convert", "decode", "smoke", "score"):
            worker = output / "run/workers" / (arm + "-" + action)
            assert read(worker / "owned-exit.json")["exit_code"] == 0
            progress = read(worker / "worker-progress.json")
            assert progress["completed"] == progress["total"] and progress["total"] != 0
        scores = cast(Record, cast(Record, row["score"])["scores"])
        assert cast(Record, scores["arc"])["n"] == 10
        assert cast(Record, scores["wikitext"])["target_count"] == 32
        assert cast(Record, row["score"])["forbidden_modules_absent"] is True
    probe = read(output / "probe.json")
    assert probe["source_hashes"] == run.source_hashes()
    assert probe["all_four_supervised"] is True
    again = subprocess.run(
        [sys.executable, "-B", "-m", "scripts.run_codebook", "--synthetic-output", str(output)],
        cwd=ROOT, capture_output=True, text=True, timeout=20,
    )
    assert again.returncode != 0


def test_wrong_arm_path_rejected_from_actual_manifest(tmp_path: Path) -> None:
    from quantlab.codebook import build_package
    assets = run.synthetic_assets(tmp_path / "assets")
    state, targets = run.synthetic_state()
    package = tmp_path / run.ARMS[0]
    build_package(state, targets, package, run.ARMS[1], assets=assets)
    with pytest.raises(ValueError, match="intended arm"):
        run.verify_package_identity(package, run.ARMS[0])
    manifest = read(package / "manifest.json")
    run.verify_package_identity(package, run.ARMS[1])
    manifest["codebook_hex"] = ["0x0.0p+0"] * 7
    (package / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="codebook"):
        run.verify_package_identity(package, run.ARMS[1])


def test_host_commit_adapter_records_real_bytes_and_threshold() -> None:
    if os.name != "nt":
        pytest.skip("Windows GetPerformanceInfo adapter")
    actual = run.host_commit()
    assert actual["headroom_bytes"] == cast(int, actual["limit_bytes"]) - cast(int, actual["committed_bytes"])
    assert cast(int, actual["page_size_bytes"]) > 0
    run.require_commit(actual, minimum=0)
    with pytest.raises(RuntimeError, match="commit"):
        run.require_commit(actual, minimum=cast(int, actual["headroom_bytes"]) + 1)


def test_scorer_bans_module_alias_by_actual_file_path(monkeypatch: pytest.MonkeyPatch) -> None:
    alias = ModuleType("innocent_alias")
    alias.__file__ = str(ROOT / "quantlab/codebook_numerics.py")
    # Only this alias may trigger the guard: genuine quantizer imports from
    # preceding tests must not make the path branch pass accidentally.
    monkeypatch.setattr(sys, "modules", {alias.__name__: alias})
    with pytest.raises(RuntimeError, match="innocent_alias"):
        run.assert_score_imports_clean()


def test_safe_attempt_and_immutable_protocol(tmp_path: Path) -> None:
    for bad in ("../golden-20261015-01", "another", "golden-20261015-02"):
        with pytest.raises(ValueError, match="approved"):
            run.authorize(bad, tmp_path / "missing")
    plan = tmp_path / "PLAN.md"
    plan.write_text("synthetic drift", encoding="utf-8")
    with pytest.raises(ValueError, match="protocol"):
        run.authorize(run.RUN_ID, plan)
    with pytest.raises(ValueError, match="synthetic"):
        run.synthetic_assets(tmp_path / "artifacts/original")


def test_first_failure_stops_and_all_four_barrier(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    def failed(task: Record, directory: Path) -> Record:
        events.append(str(task["arm"]) + ":" + str(task["action"]))
        raise run.WorkerFailure({"action": task["action"], "category": "allocation", "exit_code": 1})
    monkeypatch.setattr(run, "launch", failed)
    output = tmp_path / "run"
    output.mkdir()
    summary = run.run_family({"kind": "synthetic-v1", "root": str(tmp_path)}, output, {})
    assert summary["status"] == "stopped"
    assert events == [run.ARMS[0] + ":convert"]
    assert list(cast(Record, summary["arms"]).values()) == ["failed", "not-run", "not-run", "not-run"]
    assert not any("score" in event for event in events)
    assert (output / "summary.json").is_file()


def test_generic_evidence_copy_is_rebased_verified_and_contained(tmp_path: Path) -> None:
    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir()
    new.mkdir()
    (old / "evidence.json").write_text('{"synthetic":true}\n', encoding="utf-8")
    value = {"nested": {"file": "evidence.json", "sha256": file_sha256(old / "evidence.json")}}
    copied = cast(Record, run.copy_evidence(value, old, new, "baseline-evidence"))
    nested = cast(Record, copied["nested"])
    assert nested["file"] == "baseline-evidence/evidence.json"
    assert file_sha256(new / str(nested["file"])) == cast(Record, value["nested"])["sha256"]
    with pytest.raises(ValueError, match="path"):
        run.copy_evidence({"file": "../old/evidence.json"}, old, new, "escape")


def test_precreation_failure_is_terminal_without_attempt_directory(tmp_path: Path) -> None:
    plan = tmp_path / "PLAN.md"
    plan.write_bytes(b"synthetic invalid protocol\n")
    terminal = tmp_path / ".review/terminal.json"
    code = run.main(["--project-root", str(tmp_path), "--plan", str(plan),
        "--probe", str(tmp_path / "not-read"), "--baseline", str(tmp_path / "not-read"),
        "--hqq4", str(tmp_path / "not-read"), "--terminal-status", str(terminal)])
    assert code == 1 and not (tmp_path / "artifacts").exists()
    status = read(terminal)
    assert cast(Record, status["failure"])["action"] == "authorization"
    assert status["run_directory_created"] is False
    assert status["arms"] == dict.fromkeys(run.ARMS, "not-run")


def test_baseline_compatibility_uses_actual_synthetic_evidence(tmp_path: Path) -> None:
    from quantlab import state_digest
    from quantlab.evaluate import (
        _arc_records,
        _validated_nll,
        audit_arc_tokenization,
        audit_wikitext_tokens,
    )
    from quantlab.run import observed_runtime, score_live_arm
    from tests.test_evaluate import CharacterTokenizer, PositionModel, arc_item
    old = tmp_path / "old"
    old.mkdir()
    tokenizer, model = CharacterTokenizer(), PositionModel()
    rows, items = ["synthetic" * 8], [arc_item(index) for index in range(10)]
    audits: Record = {"wikitext": audit_wikitext_tokens(tokenizer, rows, 32),
                      "arc": audit_arc_tokenization(tokenizer, items)}
    anchor = state_digest(model.state_dict())
    packages: Record = {}
    arms: list[Record] = []
    for name in ("original", "prime"):
        package = old / "packages/prime" if name == "prime" else tmp_path / "package-original"
        package.mkdir(parents=True)
        payload = package / ("payload.bin" if name == "prime" else "synthetic.bin")
        payload.write_bytes(b"synthetic immutable payload" + name.encode())
        if name == "prime":
            (package / "untouched.safetensors").write_bytes(b"synthetic untouched bytes")
            run.write(package / "manifest.json", {"synthetic_only": True,
                "tensors": [{"protected_count": 129565858}]})
        packages[name] = {item.relative_to(tmp_path).as_posix(): file_sha256(item)
                          for item in package.iterdir()}
        directory = old / "confirmation" / name
        directory.mkdir(parents=True)
        scores = score_live_arm(model, tokenizer, rows, items, audits, directory, old,
                                anchor, max_targets=32)
        run.write(directory / "load.json", {"state_sha256_before": anchor,
            "state_sha256_after": anchor, "strict_state_bits": True,
            "attention": "eager", "all_params_bf16": True})
        arms.append(dict(scores, name=name, state="complete", sizes={
            "verified_files": [{"path": item.name, "nbytes": item.stat().st_size,
                                "sha256": file_sha256(item)} for item in package.iterdir()],
            "complete_bytes": sum(item.stat().st_size for item in package.iterdir())}))
    run.write(old / "confirmation-inputs.json", audits)
    smoke = old / "development/audit/smoke"
    smoke.mkdir(parents=True)
    run.write(smoke / "audits.json", audits)
    report: Record = {"provenance": {"code_file_hashes": {"quantlab/run.py": file_sha256(ROOT / "quantlab/run.py")},
        "observed_runtime": observed_runtime(), "input_file_hashes": {},
        "package_file_hashes": packages, "validation_evidence_hashes": {},
        "decoded_state_sha256_by_arm": dict.fromkeys(("original", "prime"), anchor)},
        "confirmation": {"arms": arms}}
    before = run.inventory(tmp_path)
    run.verify_baseline_evidence(tmp_path, old, report)
    assert run.inventory(tmp_path) == before
    canonical_hashes = packages["prime"]
    decoy = tmp_path / "decoy-prime"
    shutil.copytree(old / "packages/prime", decoy)
    packages["prime"] = {item.relative_to(tmp_path).as_posix(): file_sha256(item) for item in decoy.iterdir()}
    with pytest.raises(RuntimeError, match="Prime package path"):
        run.verify_baseline_evidence(tmp_path, old, report)
    packages["prime"] = canonical_hashes
    copied = tmp_path / "copied"
    copied.mkdir()
    selected = cast(Record, run.copy_evidence(arms[0], old, copied, "baseline-evidence"))
    assert _validated_nll(cast(Record, selected["wikitext"]), copied).shape == (32,)
    assert len(_arc_records(cast(Record, selected["arc"]), copied)) == 10
    manifest_path = old / "packages/prime/manifest.json"
    manifest_path.write_bytes(b'{"synthetic_only":true,"tensors":[{"protected_count":1}]}\n')
    prime_row = arms[1]
    prime_sizes = cast(Record, prime_row["sizes"])
    verified = cast(list[Record], prime_sizes["verified_files"])
    for entry in verified:
        if entry["path"] == "manifest.json":
            entry.update(nbytes=manifest_path.stat().st_size, sha256=file_sha256(manifest_path))
    prime_sizes["complete_bytes"] = sum(cast(int, entry["nbytes"]) for entry in verified)
    cast(Record, packages["prime"])[manifest_path.relative_to(tmp_path).as_posix()] = file_sha256(manifest_path)
    with pytest.raises(RuntimeError, match="Prime protected count"):
        run.verify_baseline_evidence(tmp_path, old, report)
    manifest_path.write_bytes(b'{"synthetic_only":true,"tensors":[{"protected_count":129565858}]}\n')
    (old / "packages/prime/payload.bin").write_bytes(b"corruption")
    with pytest.raises(RuntimeError, match="package file set/size/hash"):
        run.verify_baseline_evidence(tmp_path, old, report)


def test_reference_size_fields_use_actual_containers() -> None:
    original: Record = {"complete_bytes": 104, "payload_bytes": 100,
        "verified_files": [{"path": "model.safetensors", "nbytes": 100}]}
    corrected = run.reference_sizes("original", original)
    assert corrected["nonpayload_bytes"] == 4
    assert corrected["target_file_bytes"] is None and corrected["target_file_effective_bits"] is None
    prime: Record = {"complete_bytes": 120, "verified_files": [
        {"path": "payload.bin", "nbytes": 60}, {"path": "untouched.safetensors", "nbytes": 40}]}
    corrected = run.reference_sizes("prime", prime)
    assert corrected["target_file_bytes"] == 60 and corrected["untouched_file_bytes"] == 40
    assert corrected["payload_bytes"] == 100 and corrected["nonpayload_bytes"] == 20


@pytest.mark.parametrize("field,value", [("ram", 15 * 2**30), ("disk", 7 * 2**30),
    ("gpu", 7 * 2**30), ("commit", 11 * 2**30)])
def test_preflight_rejects_each_fixed_resource_threshold(field: str, value: int,
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace
    counters = {"ram": 16 * 2**30, "disk": 8 * 2**30, "gpu": 8 * 2**30, "commit": 12 * 2**30}
    counters[field] = value
    monkeypatch.setattr(run, "host_commit", lambda: {"headroom_bytes": counters["commit"]})
    monkeypatch.setattr("psutil.virtual_memory", lambda: SimpleNamespace(available=counters["ram"], total=32 * 2**30))
    monkeypatch.setattr("shutil.disk_usage", lambda path: SimpleNamespace(free=counters["disk"]))
    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    monkeypatch.setattr("torch.cuda.mem_get_info", lambda: (counters["gpu"], 16 * 2**30))
    with pytest.raises(RuntimeError, match="shared"):
        run.resource_preflight(tmp_path, {})


def test_frozen_inputs_and_expected_anchor_fail_before_scoring(tmp_path: Path) -> None:
    from quantlab.codebook import build_package
    from quantlab.evaluate import canonical_json
    from quantlab.run import WorkerProgress
    source = tmp_path / "fixture"
    source.mkdir()
    assets = run.synthetic_assets(source / "assets")
    (source / "source-inventory.json").write_bytes(run.synthetic_inventory())
    state, targets = run.synthetic_state()
    package = tmp_path / "run/packages" / run.ARMS[0]
    manifest = build_package(state, targets, package, run.ARMS[0], assets=assets,
        source_inventory=source / "source-inventory.json")
    from safetensors.torch import save_file
    # Original state is intentionally NOT the quantized state. A correct file
    # hash must not be accepted as proof of the independent expected state.
    dense = tmp_path / "run" / (run.ARMS[0] + "-dense.safetensors")
    save_file(state, str(dense))
    worker = tmp_path / "worker"
    worker.mkdir()
    task: Record = {"authority": {"kind": "synthetic-v1", "root": str(source)},
        "arm": run.ARMS[0], "action": "smoke", "run_dir": str(tmp_path / "run"),
        "anchor": manifest["state_sha256"], "dense_sha256": file_sha256(dense)}
    freeze: Record = {"decoder_sha256": file_sha256(ROOT / "quantlab/codebook_decoder.py"),
        "inventory_sha256": file_sha256(source / "source-inventory.json")}
    # Test package imports exist in this pytest context; the separately tested
    # scorer guard is disabled ONLY here to reach the actual loaded-state check.
    import unittest.mock
    with unittest.mock.patch.object(run, "assert_score_imports_clean"):
        with WorkerProgress(worker, gpu=False) as progress:
            with pytest.raises(RuntimeError, match="expected state anchor"):
                run.score_worker(task, freeze, progress, True)
    frozen = tmp_path / "freeze.json"
    frozen.write_bytes(canonical_json({"source_hashes": {}, "input_hashes": {
        str(source / "source-inventory.json"): file_sha256(source / "source-inventory.json")},
        "decoder_sha256": file_sha256(ROOT / "quantlab/codebook_decoder.py")}))
    checked: Record = {"freeze": str(frozen), "freeze_sha256": file_sha256(frozen)}
    run.verify_frozen(checked)
    (source / "source-inventory.json").write_bytes(b"synthetic mutation")
    with pytest.raises(RuntimeError, match="frozen file hash"):
        run.verify_frozen(checked)


def test_worker_tasks_are_bound_to_the_frozen_attempt(tmp_path: Path) -> None:
    task: Record = {"authority": {"kind": "production", "project": str(tmp_path)},
        "action": "score", "arm": run.ARMS[0], "run_dir": str(tmp_path / "wrong"),
        "worker_dir": str(tmp_path / "wrong/workers/one"), "freeze": str(tmp_path / "wrong/freeze.json")}
    with pytest.raises(RuntimeError, match="attempt"):
        run.bind_task(task, {"run_id": "synthetic-golden-probe"}, False)


def test_actual_owned_decoder_failure_retains_exit_and_stops_before_output(tmp_path: Path) -> None:
    from quantlab.codebook import build_package
    source = tmp_path / "fixture"
    source.mkdir()
    assets = run.synthetic_assets(source / "assets")
    (source / "source-inventory.json").write_bytes(run.synthetic_inventory())
    state, targets = run.synthetic_state()
    directory = source / "run"
    directory.mkdir()
    package = directory / "packages" / run.ARMS[0]
    build_package(state, targets, package, run.ARMS[0], assets=assets,
                  source_inventory=source / "source-inventory.json")
    frozen = directory / "freeze.json"
    run.write(frozen, {"run_id": "synthetic-golden-probe", "source_hashes": run.source_hashes(),
        "input_hashes": {}, "decoder_sha256": file_sha256(ROOT / "quantlab/codebook_decoder.py"),
        "inventory_sha256": file_sha256(source / "source-inventory.json")})
    worker = directory / "workers" / (run.ARMS[0] + "-decode")
    task: Record = {"authority": {"kind": "synthetic-v1", "root": str(source)},
        "action": "decode", "arm": run.ARMS[0], "run_dir": str(directory),
        "freeze": str(frozen), "freeze_sha256": file_sha256(frozen), "anchor": "0" * 64}
    with pytest.raises(run.WorkerFailure):
        run.launch(task, worker)
    assert read(worker / "owned-exit.json")["exit_code"] != 0
    assert "independent expected anchor mismatch" in (worker / "worker.log").read_text(encoding="utf-8")
    assert not (directory / (run.ARMS[0] + "-dense.safetensors")).exists()


def test_precreation_failure_consumes_fixed_attempt_with_another_report(tmp_path: Path) -> None:
    plan = tmp_path / "PLAN.md"
    plan.write_bytes(b"controlled synthetic protocol failure\n")
    first, second = tmp_path / ".review/first.json", tmp_path / ".review/second.json"
    arguments = ["--project-root", str(tmp_path), "--plan", str(plan), "--probe", str(tmp_path / "unused"),
        "--baseline", str(tmp_path / "unused"), "--hqq4", str(tmp_path / "unused"), "--terminal-status"]
    assert run.main([*arguments, str(first)]) == 1
    preserved = first.read_bytes()
    with pytest.raises(FileExistsError):
        run.main([*arguments, str(second)])
    canonical = tmp_path / ".review" / run.RUN_ID / "terminal-status.json"
    assert canonical.read_bytes() == preserved == first.read_bytes()
    assert not second.exists() and not (tmp_path / "artifacts").exists()


def test_partial_fixed_reservation_cannot_authorize_retry(tmp_path: Path) -> None:
    (tmp_path / ".review" / run.RUN_ID).mkdir(parents=True)
    with pytest.raises(FileExistsError):
        run.main(["--project-root", str(tmp_path), "--plan", str(tmp_path / "unused"),
            "--probe", str(tmp_path / "unused"), "--baseline", str(tmp_path / "unused"),
            "--hqq4", str(tmp_path / "unused"), "--terminal-status", str(tmp_path / ".review/status.json")])


def synthetic_reference_status(output: Path) -> Record:
    status = read(output / "run/summary.json")
    scores = cast(Record, cast(Record, cast(Record, status[run.ARMS[0]])["score"])["scores"])
    baselines: Record = {}
    for name in ("original", "prime", "hqq4"):
        directory = output / "run" / ("synthetic-reference-" + name)
        directory.mkdir()
        roles = {"model.safetensors": 100} if name == "original" else (
            {"payload.bin": 60, "untouched.safetensors": 40} if name == "prime" else
            {"tensor-target.safetensors": 50, "tensor-untouched.safetensors": 40})
        roles["metadata.json"] = 4
        for file, count in roles.items():
            (directory / file).write_bytes(b"x" * count)
        sizes: Record = {"complete_bytes": sum(roles.values()), "verified_files": [
            {"path": file, "nbytes": (directory / file).stat().st_size,
             "sha256": file_sha256(directory / file)} for file in roles]}
        if name == "hqq4":
            sizes.update(target_payload_bytes=50, untouched_payload_bytes=40,
                         decoder_vendor_asset_bytes=4, files=run.inventory(directory))
        baselines[name] = dict(copy.deepcopy(scores), sizes=sizes, protected_elements=129565858) if name != "hqq4" else {
            "scores": copy.deepcopy(scores), "sizes": sizes}
    status["baselines"] = baselines
    return status


def test_actual_seven_row_summary_and_three_contrasts(actual_synthetic: Path, tmp_path: Path) -> None:
    output = tmp_path / "summary-fixture"
    shutil.copytree(actual_synthetic, output)
    status = synthetic_reference_status(output)
    result = run.summarize(status, output / "run", read(output / "run/freeze.json"))
    rows = cast(Record, result["rows"])
    assert set(rows) == {"original", "prime", "hqq4", *run.ARMS}
    assert set(cast(Record, result["contrasts"])) == {
        "no-mask-ruler", "Prime-ruler", "bundle change, not ruler effect"}
    for value in cast(Record, result["contrasts"]).values():
        contrast = cast(Record, value)
        assert contrast["ppl_direction"] == "right/left"
        assert contrast["arc_direction"] == "right-left percentage points"
        left, right = cast(Record, rows[str(contrast["left"])]), cast(Record, rows[str(contrast["right"])])
        assert contrast["complete_byte_delta_right_minus_left"] == (
            cast(int, cast(Record, right["sizes"])["complete_bytes"]) - cast(int, cast(Record, left["sizes"])["complete_bytes"]))
    assert cast(Record, cast(Record, rows["original"])["sizes"])["target_file_bytes"] is None
    assert cast(Record, cast(Record, rows["hqq4"])["sizes"])["nonpayload_bytes"] == 4


def test_final_summary_rejects_manifest_only_mutation(actual_synthetic: Path, tmp_path: Path) -> None:
    output = tmp_path / "manifest-fixture"
    shutil.copytree(actual_synthetic, output)
    status = synthetic_reference_status(output)
    manifest_path = output / "run/packages" / run.ARMS[0] / "manifest.json"
    manifest = read(manifest_path)
    manifest["protected_elements"] = cast(int, manifest["protected_elements"]) + 1
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(RuntimeError, match="inventory"):
        run.summarize(status, output / "run", read(output / "run/freeze.json"))
    assert (output / "run/summary.json").is_file()


def test_earlier_arm_mutation_reaches_real_barrier_and_reports_identity(
        actual_synthetic: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    output = tmp_path / "barrier-fixture"
    shutil.copytree(actual_synthetic, output)
    prior = read(output / "run/summary.json")
    (output / "run/summary.json").unlink()
    (output / "run/development-barrier.json").unlink()
    mutated = output / "run/packages" / run.ARMS[0] / "config.json"
    mutated.write_bytes(b'{"synthetic_mutation":true}\n')
    actions: list[str] = []
    def replay(task: Record, directory: Path) -> Record:
        arm, action = str(task["arm"]), str(task["action"])
        actions.append(action)
        return cast(Record, cast(Record, prior[arm])[action])
    monkeypatch.setattr(run, "launch", replay)
    summary = run.run_family({"kind": "synthetic-v1", "root": str(output)}, output / "run", {})
    assert len(actions) == 12 and "score" not in actions
    assert summary["status"] == "stopped" and summary["failed_arm"] == run.ARMS[0]
    assert cast(Record, summary["failure"])["action"] == "development-barrier"
    assert summary["arms"] == dict.fromkeys(run.ARMS, "developed") | {run.ARMS[0]: "failed"}
    assert not (output / "run/development-barrier.json").exists()


@pytest.mark.parametrize("resource", ["commit", "ram", "disk", "gpu", "commit-unavailable"])
def test_rejected_preflight_preserves_all_available_counters(resource: str,
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace
    counters = {"commit": 12 * 2**30, "ram": 16 * 2**30, "disk": 8 * 2**30, "gpu": 8 * 2**30}
    if resource in counters:
        counters[resource] -= 1
    def commit() -> Record:
        if resource == "commit-unavailable":
            raise OSError("synthetic API unavailable")
        return {"api": "synthetic", "units": "bytes", "headroom_bytes": counters["commit"],
                "committed_bytes": 1, "limit_bytes": counters["commit"] + 1}
    monkeypatch.setattr(run, "host_commit", commit)
    monkeypatch.setattr("psutil.virtual_memory", lambda: SimpleNamespace(available=counters["ram"], total=32 * 2**30))
    monkeypatch.setattr("shutil.disk_usage", lambda path: SimpleNamespace(free=counters["disk"]))
    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    monkeypatch.setattr("torch.cuda.mem_get_info", lambda: (counters["gpu"], 16 * 2**30))
    with pytest.raises(RuntimeError) as rejected:
        run.resource_preflight(tmp_path, {})
    evidence = run.failure(rejected.value, "resource-preflight")
    observations = cast(Record, evidence["resource_preflight"])
    assert evidence["failed_resource"] == resource.split("-")[0]
    assert observations["units"] == "bytes"
    assert observations["ram_available_bytes"] == counters["ram"]
    assert observations["disk_free_bytes"] == counters["disk"]
    assert observations["gpu_free_bytes"] == counters["gpu"]
    assert observations["minimum_commit_bytes"] == 12 * 2**30
    if resource == "commit-unavailable":
        assert "synthetic API unavailable" in str(observations["unavailable"])
        assert "headroom_bytes" not in cast(Record, observations["host_commit"])
    else:
        assert cast(Record, observations["host_commit"])["headroom_bytes"] == counters["commit"]


@pytest.mark.parametrize("field,value", [("target_payload_bytes", None),
    ("target_payload_bytes", True), ("untouched_payload_bytes", "40"),
    ("decoder_vendor_asset_bytes", -1), ("complete_bytes", 93)])
def test_hqq_reference_requires_complete_integer_byte_fields(field: str, value: object) -> None:
    sizes: Record = {"complete_bytes": 94, "target_payload_bytes": 50,
        "untouched_payload_bytes": 40, "decoder_vendor_asset_bytes": 4}
    sizes[field] = value
    with pytest.raises(ValueError, match="HQQ4.*bytes"):
        run.reference_sizes("hqq4", sizes)


def test_preflight_failure_survives_terminal_and_worker_launch_records(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import hashlib
    from types import SimpleNamespace
    monkeypatch.setattr(run, "host_commit", lambda: {"units": "bytes", "headroom_bytes": 12 * 2**30})
    monkeypatch.setattr("psutil.virtual_memory", lambda: SimpleNamespace(available=15 * 2**30, total=32 * 2**30))
    monkeypatch.setattr("shutil.disk_usage", lambda path: SimpleNamespace(free=8 * 2**30))
    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    monkeypatch.setattr("torch.cuda.mem_get_info", lambda: (8 * 2**30, 16 * 2**30))
    # Isolate the two persistence sinks from production authority/input access.
    # The actual resource collector and both actual exception handlers still run.
    monkeypatch.setattr(run, "verify_hashes", lambda hashes: None)
    monkeypatch.setattr(run, "authorize", lambda run_id, plan: None)
    monkeypatch.setattr(run, "source_snapshot", lambda: {})
    monkeypatch.setattr(run, "source_hashes", lambda: {})
    monkeypatch.setattr(run, "baseline_precheck", lambda *args: {"provenance": {
        "input_file_hashes": {}, "observed_runtime": {}}})
    monkeypatch.setattr(run, "hqq_precheck", lambda *args: {})
    source = tmp_path / "artifacts/original"
    source.mkdir(parents=True)
    for name in run.ASSETS:
        (source / name).write_bytes(b"synthetic persistence-only asset")
    probe_run = tmp_path / "probe-run"
    probe_run.mkdir()
    run.write(probe_run / "summary.json", {"status": "complete"})
    probe = tmp_path / "probe.json"
    run.write(probe, {"synthetic_only": True, "all_four_supervised": True, "source_hashes": {},
        "bootstrap_sha256": hashlib.sha256(run.DECODER_BOOTSTRAP.encode()).hexdigest(),
        "run": str(probe_run), "summary_sha256": file_sha256(probe_run / "summary.json")})
    terminal = tmp_path / ".review/terminal.json"
    assert run.main(["--project-root", str(tmp_path), "--plan", str(tmp_path / "unused-plan"),
        "--probe", str(probe), "--baseline", str(tmp_path / "unused-baseline"),
        "--hqq4", str(tmp_path / "unused-hqq"), "--terminal-status", str(terminal)]) == 1
    terminal_failure = cast(Record, read(terminal)["failure"])
    assert terminal_failure["action"] == "resource-preflight"
    assert terminal_failure["failed_resource"] == "ram"
    assert cast(Record, terminal_failure["resource_preflight"])["ram_available_bytes"] == 15 * 2**30
    assert not (tmp_path / "artifacts/runs" / run.RUN_ID).exists()
    freeze: Record = {"run_id": run.RUN_ID, "input_hashes": {}}
    monkeypatch.setattr(run, "verify_frozen", lambda task: freeze)
    monkeypatch.setattr(run, "fixture_authority", lambda authority: False)
    monkeypatch.setattr(run, "bind_task", lambda *args: None)
    worker = tmp_path / "worker"
    with pytest.raises(RuntimeError, match="ram"):
        run.launch({"authority": {"kind": "production", "project": str(tmp_path)},
            "arm": run.ARMS[0], "action": "convert", "run_dir": str(tmp_path)}, worker)
    launch_failure = read(worker / "launch-error.json")
    assert launch_failure["failed_resource"] == "ram"
    assert launch_failure["resource_preflight"] == terminal_failure["resource_preflight"]
    assert not (worker / "owned-exit.json").exists()



@pytest.mark.parametrize("action,resource", [
    ("convert", "ram"), ("convert", "gpu-free"), ("convert", "gpu-total"),
    ("convert", "gpu-api"), ("convert", "allocator-api"),
    ("decode", "gpu-free"), ("decode", "gpu-total"),
    ("decode", "gpu-api"), ("decode", "allocator-api"),
])
def test_parent_pass_child_rejection_retains_observations(
        action: str, resource: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from collections.abc import Callable, Sequence
    from types import SimpleNamespace

    from quantlab.run import monitor_worker
    # Only external observations/authority are substituted. launch(), the owned
    # process monitor, worker/main or the exact decoder bootstrap, and error IPC run.
    monkeypatch.setattr(run, "host_commit", lambda: {"api": "synthetic", "units": "bytes",
        "headroom_bytes": 12 * 2**30})
    monkeypatch.setattr("psutil.virtual_memory", lambda: SimpleNamespace(available=16 * 2**30, total=32 * 2**30))
    monkeypatch.setattr("shutil.disk_usage", lambda path: SimpleNamespace(free=8 * 2**30))
    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    monkeypatch.setattr("torch.cuda.mem_get_info", lambda: (8 * 2**30, 16 * 2**30))
    freeze: Record = {"run_id": run.RUN_ID, "input_hashes": {}}
    monkeypatch.setattr(run, "verify_frozen", lambda task: freeze)
    monkeypatch.setattr(run, "fixture_authority", lambda authority: False)
    monkeypatch.setattr(run, "bind_task", lambda *args: None)
    monkeypatch.setattr(run, "verify_package_freeze", lambda *args: {})
    package = tmp_path / "packages" / run.ARMS[0]
    package.mkdir(parents=True)
    decoder = package / "codebook_decoder.py"
    shutil.copyfile(ROOT / "quantlab/codebook_decoder.py", decoder)
    freeze["decoder_sha256"] = file_sha256(decoder)
    # Counter injection is test-only and runs before the unmodified child entry.
    prefix = f'''
import sys, torch
from types import SimpleNamespace
resource={resource!r}
torch.cuda.is_available=lambda: True
def info():
    if resource=="gpu-api": raise OSError("synthetic child GPU query failed")
    return (8*2**30-(resource=="gpu-free"), (12 if resource=="gpu-total" else 16)*2**30-(resource=="gpu-total"))
def allocator(fraction, device):
    if resource=="allocator-api": raise OSError("synthetic child allocator API failed")
    if not 0<fraction<=1: raise ValueError("synthetic invalid allocator fraction")
torch.cuda.mem_get_info=info
torch.cuda.set_per_process_memory_fraction=allocator
torch.cuda.reset_peak_memory_stats=lambda device: None
torch.cuda.max_memory_allocated=lambda device: 0
torch.cuda.max_memory_reserved=lambda device: 0
'''
    ordinary = '''
from quantlab import codebook_run as run
run.verify_frozen=lambda task: {"input_hashes": {}}
run.fixture_authority=lambda authority: False
run.bind_task=lambda *args: None
run.host_commit=lambda: {"api":"synthetic", "units":"bytes", "headroom_bytes":12*2**30}
run.psutil.virtual_memory=lambda: SimpleNamespace(available=(16*2**30-(resource=="ram")),total=32*2**30)
run.shutil.disk_usage=lambda path: SimpleNamespace(free=8*2**30)
raise SystemExit(run.main(["--worker",sys.argv[1]]))
'''
    actual_monitor = monitor_worker
    def injected(argv: Sequence[str], cwd: Path, progress: run.GoldenProgress,
                 *, before_launch: Callable[[], None] | None = None) -> Record:
        code = prefix + ("\nexec(" + repr(run.DECODER_BOOTSTRAP) + ")" if action == "decode" else ordinary)
        command = [sys.executable, *(["-I"] if action == "decode" else []), "-B", "-c", code, argv[-1]]
        return actual_monitor(command, cwd, progress, before_launch=before_launch, timeout_s=60)
    monkeypatch.setattr(run, "monitor_worker", injected)
    directory = tmp_path / "worker"
    with pytest.raises(run.WorkerFailure):
        run.launch({"authority": {"kind": "production", "project": str(tmp_path)},
            "arm": run.ARMS[0], "action": action, "run_dir": str(tmp_path), "anchor": "not-decoded"}, directory)
    parent = read(directory / "preflight.json")
    assert parent["ram_available_bytes"] == 16 * 2**30
    assert parent["gpu_free_bytes"] == 8 * 2**30 and parent["gpu_total_bytes"] == 16 * 2**30
    assert read(directory / "owned-exit.json")["exit_code"] != 0
    error = read(directory / "codebook-error.json")
    assert error["action"] == action
    assert error["failed_resource"] == ("ram" if resource == "ram" else "gpu")
    measured = cast(Record, error["resource_preflight"])
    assert measured["units"] == "bytes"
    assert measured["minimum_gpu_free_bytes"] == 8 * 2**30
    assert measured["minimum_gpu_total_bytes"] == 12 * 2**30
    if resource == "gpu-api":
        assert "synthetic child GPU query failed" in str(cast(Record, measured["unavailable"])["gpu"])
        assert "gpu_free_bytes" not in measured and "gpu_total_bytes" not in measured
    else:
        assert measured["gpu_free_bytes"] == 8 * 2**30 - (resource == "gpu-free")
        assert measured["gpu_total_bytes"] == (12 if resource == "gpu-total" else 16) * 2**30 - (resource == "gpu-total")
        if resource == "allocator-api":
            assert "synthetic child allocator API failed" in str(cast(Record, measured["unavailable"])["gpu"])
    if action == "convert":
        assert measured["ram_available_bytes"] == 16 * 2**30 - (resource == "ram")
        assert measured["minimum_physical_bytes"] == 16 * 2**30
        assert measured["disk_free_bytes"] == 8 * 2**30
        assert cast(Record, measured["host_commit"])["headroom_bytes"] == 12 * 2**30
    assert cast(Record, cast(Record, read(directory / "launch-error.json")["worker"])["worker_error"]) == error
    assert not (directory / "result.json").exists()
    assert not (tmp_path / (run.ARMS[0] + "-dense.safetensors")).exists()


@pytest.mark.parametrize("controller", ["codebook_run", "magnitude_run"])
@pytest.mark.parametrize("synthetic", [False, True])
def test_legacy_child_cwd_preserves_only_synthetic_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, controller: str, synthetic: bool,
) -> None:
    import importlib

    module = importlib.import_module("quantlab." + controller)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.chdir(workspace)
    monkeypatch.setattr(module, "verify_frozen", lambda task: {"run_id": "synthetic"})
    monkeypatch.setattr(module, "fixture_authority", lambda authority: synthetic)
    monkeypatch.setattr(module, "bind_task", lambda *args: None)

    class CapturedLaunch(Exception):
        pass

    def capture(argv: list[str], cwd: Path, progress: object, **kwargs: object) -> Record:
        assert cwd == (workspace if synthetic else module.ROOT)
        assert argv[1:4] == ["-B", "-m", "scripts.run_" + controller.removesuffix("_run")]
        raise CapturedLaunch

    monkeypatch.setattr(module, "monitor_worker", capture)
    with pytest.raises(CapturedLaunch):
        module.launch({"authority": {}, "action": "smoke", "arm": module.ARMS[0],
                       "run_dir": str(tmp_path / "run")}, tmp_path / "worker")


@pytest.mark.parametrize("entrypoint", ["run_codebook", "run_magnitude"])
def test_legacy_entrypoint_selects_dense_imports_with_visible_hqq(
    tmp_path: Path, entrypoint: str,
) -> None:
    visible = tmp_path / "visible"
    package = visible / "hqq"
    package.mkdir(parents=True)
    sentinel = tmp_path / "executed"
    (package / "__init__.py").write_text(
        "from pathlib import Path\nPath(" + repr(str(sentinel)) + ").touch()\n")
    metadata = visible / "hqq-0.2.8.post1.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text("Name: hqq\nVersion: 0.2.8.post1\n")
    code = """import importlib,importlib.metadata,importlib.util,runpy,sys
sys.path[:0]=sys.argv[1:3]
assert importlib.util.find_spec('hqq') is not None
assert importlib.metadata.version('hqq')=='0.2.8.post1'
runpy.run_module('scripts.'+sys.argv[3],run_name='_entrypoint_import')
assert not any(name=='hqq' or name.startswith('hqq.') for name in sys.modules)
importlib.import_module('quantlab.'+sys.argv[3].removeprefix('run_')+'_run').assert_score_imports_clean()
# Encoder workers can still import their explicitly requested backend.
__import__('hqq')
assert importlib.metadata.version('hqq')=='0.2.8.post1'
"""
    child = subprocess.run([sys.executable, "-I", "-B", "-c", code, str(ROOT), str(visible), entrypoint],
                           capture_output=True, text=True, timeout=60)
    assert child.returncode == 0, child.stdout + child.stderr
    assert sentinel.exists()
