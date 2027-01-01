from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar, cast

import numpy as np
import pytest

from quantlab import ErrorCode, PilotError, run
from quantlab.evaluate import REFERENCE_HASHES, canonical_json

Record = dict[str, object]
_FixtureValue = TypeVar("_FixtureValue")
ARMS = ("original", "prime", "fibonacci", "union")
REAL_ROOT = Path("C:/Users/gowth/Documents/quantization")
REAL_SEALED = REAL_ROOT / ".review/four-version-pilot/sealed-inputs"
REAL_ARC = "4160597d618ae851c7eb04e281574f3f654776216ac6b6641588d64527b47177"
REAL_WIKI = "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91"
REAL_FP = "adfafbb689f5b613f1439286d25595ece64e51cbb9b67cf3a7b3a0e076f67b04"


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def save(path: Path, value: object) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(canonical_json(value))
    return sha(path.read_bytes())


def _fixture_io(operation: Callable[[], _FixtureValue]) -> _FixtureValue:
    """Retry only transient PermissionError during synthetic fixture setup."""
    deadline = time.monotonic() + 1.0
    while True:
        try:
            return operation()
        except PermissionError:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise
            time.sleep(min(0.01, remaining))


def authority(root: Path) -> run.ExposureAuthority:
    sealed = root / "sealed"
    sealed.mkdir()
    (sealed / "arc.bin").write_bytes(b"synthetic arc bytes only")
    (sealed / "wikitext.bin").write_bytes(b"synthetic wiki bytes only")
    hashes = {
        name: sha((sealed / file).read_bytes())
        for name, file in [("arc_test", "arc.bin"), ("wikitext_test", "wikitext.bin")]
    }
    return run.ExposureAuthority(root, sealed, hashes, _synthetic_root=root)


@pytest.mark.parametrize(
    "identifier",
    ["first", "First", "FIRST", "CON", "nul", "COM1", "LPT1", "a/b", "", "x" * 65, "é"],
)
def test_ids_reject_windows_aliases_before_records(identifier: str) -> None:
    with pytest.raises(PilotError) as failure:
        run.validate_id(identifier)
    assert failure.value.code == ErrorCode.CONFIG


@pytest.mark.parametrize("field", ["root", "sealed", "arc", "wiki", "fingerprint"])
def test_synthetic_override_independently_refuses_real_authority(
    field: str, tmp_path: Path
) -> None:
    hashes = {"arc_test": "a" * 64, "wikitext_test": "b" * 64}
    root, sealed = tmp_path, tmp_path / "sealed"
    if field == "root":
        root = REAL_ROOT
    elif field == "sealed":
        sealed = REAL_SEALED
    elif field == "arc":
        hashes["arc_test"] = REAL_ARC
    elif field == "wiki":
        hashes["wikitext_test"] = REAL_WIKI
    else:
        hashes = {"arc_test": REAL_ARC, "wikitext_test": REAL_WIKI}
    with pytest.raises(PilotError) as failure:
        run.ExposureAuthority(root, sealed, hashes, _synthetic_root=root)
    assert failure.value.code == ErrorCode.CONFIG
    assert not (tmp_path / "artifacts").exists()


def test_real_root_and_sealed_cli_boundary_does_not_read_rows(tmp_path: Path) -> None:
    with pytest.raises(PilotError):
        run.ExposureAuthority(
            tmp_path, REAL_SEALED, {"arc_test": REAL_ARC, "wikitext_test": REAL_WIKI}
        )
    with pytest.raises(PilotError):
        run.ExposureAuthority(
            REAL_ROOT, tmp_path, {"arc_test": REAL_ARC, "wikitext_test": REAL_WIKI}
        )


def test_lock_exclusive_cleanup_and_hashing_is_not_exposure(tmp_path: Path) -> None:
    registry = authority(tmp_path)
    registry.verify_inputs()
    with registry.lock("one"):
        assert registry.scan() is False
        with pytest.raises(PilotError) as failure:
            with registry.lock("two"):
                pass
        assert failure.value.code == ErrorCode.CONFIG
    assert not registry.lock_path.exists()
    assert not registry.records_dir.exists()


def test_access_observed_and_attempt_bytes_survive_new_run(tmp_path: Path) -> None:
    registry = authority(tmp_path)
    registry.records_dir.mkdir(parents=True)
    save(
        registry.records_dir / "scan.access.json",
        {
            "schema_version": 1,
            "kind": "access_observed",
            "test_fingerprint": registry.fingerprint,
            "test_input_hashes": registry.input_hashes,
            "phase": "phase2",
            "discovered_at_utc": "2026-10-14T03:00:00Z",
            "evidence_sha256": "d" * 64,
        },
    )
    with registry.lock("one"):
        assert registry.scan() is True
        first = registry.expose("one", "one", "c" * 64, tmp_path / "run1")
    assert first["exposed_rerun"] is True
    raw = (registry.records_dir / "one.json").read_bytes()
    assert (tmp_path / "run1/exposure.json").read_bytes() == raw
    with registry.lock("two"):
        second = registry.expose("two", "two", "e" * 64, tmp_path / "run2")
    assert second["exposed_rerun"] is True
    assert (registry.records_dir / "one.json").read_bytes() == raw


@pytest.mark.parametrize("kind", ["unknown", "torn", "malformed", "alias"])
def test_scan_rejects_unknown_torn_and_alias_records(kind: str, tmp_path: Path) -> None:
    registry = authority(tmp_path)
    with registry.lock("one"):
        registry.expose("one", "one", "c" * 64, tmp_path / "run1")
    if kind == "unknown":
        (registry.records_dir / "notes.txt").write_text("unexpected")
    elif kind == "torn":
        path = registry.records_dir / "one.json"
        path.write_bytes(path.read_bytes().rstrip(b"\n"))
    elif kind == "malformed":
        save(registry.records_dir / "other.json", {"unexpected": True})
    else:
        row = json.loads((registry.records_dir / "one.json").read_bytes())
        row.update(run_id="ONE", attempt_id="ONE")
        save(registry.records_dir / "ONE.json", row)
    with registry.lock("two"), pytest.raises(PilotError) as failure:
        registry.scan()
    assert failure.value.code == ErrorCode.INTEGRITY


def test_changed_opaque_input_bytes_stop_before_markers(tmp_path: Path) -> None:
    registry = authority(tmp_path)
    (registry.sealed_dir / "arc.bin").write_bytes(b"changed")
    with registry.lock("one"), pytest.raises(PilotError) as failure:
        registry.expose("one", "one", "a" * 64, tmp_path / "run")
    assert failure.value.code == ErrorCode.CONFIG
    assert not registry.records_dir.exists()


def scores(root: Path, arm: str) -> tuple[Record, Record]:
    directory = root / "development" / arm
    directory.mkdir(parents=True)
    values = np.full(8192, 2.0, dtype=np.float64)
    np.save(directory / "nll.npy", values, allow_pickle=False)
    wiki: Record = {
        "schema_version": 1,
        "row_count": 1,
        "row_order_sha256": "a" * 64,
        "joined_text_sha256": "b" * 64,
        "token_count": 8193,
        "target_count": 8192,
        "token_sha256": "c" * 64,
        "max_targets": 8192,
        "nll_file": f"development/{arm}/nll.npy",
        "nll_sha256": sha((directory / "nll.npy").read_bytes()),
        "total_nll": 16384.0,
        "mean_nll": 2.0,
        "ppl": math.exp(2),
        "alignment_check": None,
    }
    items = [
        {
            "item_id": str(i),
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
        for i in range(100)
    ]
    raw = b"".join(canonical_json(item) for item in items)
    (directory / "items.jsonl").write_bytes(raw)
    arc: Record = {
        "schema_version": 1,
        "n": 100,
        "item_order_sha256": sha(canonical_json([str(i) for i in range(100)])),
        "choices_total": 200,
        "choice_counts": [2] * 100,
        "tokenization_sha256": "d" * 64,
        "items_file": f"development/{arm}/items.jsonl",
        "items_sha256": sha(raw),
        "acc": 1.0,
        "acc_norm": 1.0,
        "correct_count": 100,
        "correct_norm_count": 100,
        "merge_events": 0,
        "smoke_evidence_file": None,
        "smoke_evidence_sha256": None,
        "alignment_check": None,
    }
    return wiki, arc


def development(root: Path) -> tuple[Record, Record]:
    arms: list[Record] = []
    files: dict[str, Record] = {}
    evidence: Record = {}
    anchors: Record = {}
    assets = [
        "config.json",
        "generation_config.json",
        "merges.txt",
        "tokenizer_config.json",
        "tokenizer.json",
        "vocab.json",
    ]
    for name in ARMS:
        wiki, arc = scores(root, name)
        names = assets + (
            ["model.safetensors"]
            if name == "original"
            else [
                "payload.bin",
                "untouched.safetensors",
                "manifest.json",
                "source-inventory.json",
                "decoder.py",
            ]
        )
        package = root / "packages" / name
        package.mkdir(parents=True)
        expected: Record = {}
        verified: list[Record] = []
        for file in names:
            raw = ("synthetic " + file).encode()
            (package / file).write_bytes(raw)
            expected[f"packages/{name}/{file}"] = sha(raw)
            verified.append({"path": file, "sha256": sha(raw), "nbytes": len(raw)})
        files[name] = expected
        anchor = sha(name.encode())
        anchors[name] = anchor
        diag: Record = {"groups": 1}
        validation: Record = {"valid": True, "decoded_state_sha256": anchor}
        if name != "original":
            validation.update(selector=name, verified_diagnostics=diag)
        evidence[f"development/{name}/validation.json"] = save(
            root / "development" / name / "validation.json", validation
        )
        evidence[f"development/{name}/load.json"] = save(
            root / "development" / name / "load.json",
            {
                "all_params_bf16": True,
                "attention": "eager",
                "strict_state_bits": True,
                "state_sha256_before": anchor,
                "state_sha256_after": anchor,
            },
        )
        diagnostics = (
            None
            if name == "original"
            else {
                "encoder": diag,
                "verified": diag,
                "validator_evidence_sha256": evidence[f"development/{name}/validation.json"],
            }
        )
        arms.append(
            {
                "name": name,
                "state": "complete",
                "error_code": None,
                "wikitext": wiki,
                "arc": arc,
                "diagnostics": diagnostics,
                "sizes": {
                    "verification_state": "verified",
                    "reason": None,
                    "verified_files": verified,
                },
            }
        )
    evidence["development/original/smoke.json"] = save(
        root / "development/original/smoke.json", {"passed": True, "repeat_bit_identical": True}
    )
    stage: Record = {
        "arms": arms,
        "baseline_available": True,
        "reason": None,
        "cross_arm_checks": {
            "mask_or_checked": True,
            "groups_checked": True,
            "sse_checked": True,
            "passed": True,
            "missing_arms": [],
            "reason": None,
        },
    }
    freeze: Record = {
        "schema_version": 1,
        "run_id": "one",
        "code_commit": "a" * 40,
        "tracked_clean": True,
        "code_file_hashes": {},
        "protocol_hash": "b" * 64,
        "environment_lock_hash": "c" * 64,
        "observed_runtime": {},
        "settings": {},
        "input_file_hashes": {},
        "package_file_hashes": files,
        "validation_evidence_hashes": evidence,
        "decoded_state_sha256_by_arm": anchors,
        "arms": list(ARMS),
        "quality_limits": {"ppl_limit": 1.05, "arc_margin_pp": -2, "size_margin_bytes": 0},
    }
    return stage, freeze


@pytest.mark.parametrize("arm,error", [("original", "TIMEOUT"), ("prime", "WORKER_EXIT")])
def test_gate_rejects_failed_development_retains_other_scores(
    arm: str, error: str, tmp_path: Path
) -> None:
    registry = authority(tmp_path)
    stage, freeze = development(tmp_path / "run")
    failed = next(row for row in cast(list[Record], stage["arms"]) if row["name"] == arm)
    failed.update(state="invalid", error_code=error)
    before = copy.deepcopy(stage)
    with registry.lock("one"), pytest.raises(PilotError):
        run.freeze_development(stage, freeze, tmp_path / "run", registry)
    assert stage == before
    assert not (tmp_path / "run/freeze.json").exists()
    assert not registry.records_dir.exists()


@pytest.mark.parametrize("target", ["package", "evidence", "anchor"])
@pytest.mark.parametrize("kind", ["missing", "invalid"])
def test_complete_arms_missing_or_invalid_anchor_cannot_freeze(
    target: str, kind: str, tmp_path: Path
) -> None:
    registry = authority(tmp_path)
    root = tmp_path / "run"
    stage, freeze = development(root)
    if target == "package":
        path = root / "packages/prime/payload.bin"
    else:
        path = (
            root / "development/prime" / ("load.json" if target == "anchor" else "validation.json")
        )
    if kind == "missing":
        path.unlink()
    elif target == "anchor":
        row = json.loads(path.read_bytes())
        row["state_sha256_after"] = "f" * 64
        digest = save(path, row)
        cast(Record, freeze["validation_evidence_hashes"])["development/prime/load.json"] = digest
    else:
        path.write_bytes(b"changed")
    with registry.lock("one"), pytest.raises(PilotError):
        run.freeze_development(stage, freeze, root, registry)
    assert all(row["state"] == "complete" for row in cast(list[Record], stage["arms"]))
    assert not (root / "freeze.json").exists()
    assert not registry.records_dir.exists()


@pytest.mark.parametrize("target", ["package", "evidence", "anchor"])
def test_second_gate_prevents_exposure_after_freeze_drift(target: str, tmp_path: Path) -> None:
    registry = authority(tmp_path)
    root = tmp_path / "run"
    stage, frozen = development(root)
    with registry.lock("one"):
        digest = run.freeze_development(stage, frozen, root, registry)
        if target == "package":
            (root / "packages/prime/payload.bin").write_bytes(b"changed")
        elif target == "evidence":
            (root / "development/prime/validation.json").unlink()
        else:
            cast(Record, frozen["decoded_state_sha256_by_arm"])["prime"] = "e" * 64
        with pytest.raises(PilotError) as failure:
            run.expose_after_development(stage, frozen, root, registry, "one", digest)
    assert failure.value.code in {ErrorCode.INTEGRITY, ErrorCode.FREEZE_MISMATCH}
    assert sha((root / "freeze.json").read_bytes()) == digest
    assert not registry.records_dir.exists()


def test_finite_poor_development_quality_does_not_tune_or_block(tmp_path: Path) -> None:
    registry = authority(tmp_path)
    root = tmp_path / "run"
    stage, frozen = development(root)
    for row in cast(list[Record], stage["arms"])[1:]:
        wiki = cast(Record, row["wikitext"])
        values = np.full(8192, 10.0, dtype=np.float64)
        np.save(root / cast(str, wiki["nll_file"]), values, allow_pickle=False)
        wiki.update(
            nll_sha256=sha((root / cast(str, wiki["nll_file"])).read_bytes()),
            mean_nll=10.0,
            total_nll=81920.0,
            ppl=math.exp(10),
        )
    before = copy.deepcopy(stage)
    with registry.lock("one"):
        digest = run.freeze_development(stage, frozen, root, registry)
        marker = run.expose_after_development(stage, frozen, root, registry, "one", digest)
    assert stage == before
    assert marker["exposed_rerun"] is False
    assert sha((root / "freeze.json").read_bytes()) == digest


@pytest.mark.parametrize(
    "section,field",
    [
        ("wikitext", "token_sha256"),
        ("wikitext", "joined_text_sha256"),
        ("arc", "tokenization_sha256"),
        ("arc", "item_order_sha256"),
    ],
)
def test_scored_input_matcher_catches_same_count_token_or_order_drift(
    section: str, field: str
) -> None:
    wiki: Record = {
        key: index
        for index, key in enumerate(
            (
                "row_count",
                "row_order_sha256",
                "joined_text_sha256",
                "token_count",
                "target_count",
                "token_sha256",
                "max_targets",
            )
        )
    }
    arc: Record = {
        key: index
        for index, key in enumerate(
            (
                "n",
                "item_order_sha256",
                "choices_total",
                "choice_counts",
                "tokenization_sha256",
                "merge_events",
            )
        )
    }
    audited: Record = {"wikitext": copy.deepcopy(wiki), "arc": copy.deepcopy(arc)}
    run.match_scored_inputs(wiki, arc, audited)
    (wiki if section == "wikitext" else arc)[field] = "mutated same-count input"
    with pytest.raises(PilotError) as failure:
        run.match_scored_inputs(wiki, arc, audited)
    assert failure.value.code == ErrorCode.FREEZE_MISMATCH
    run.match_scored_inputs(None, None, audited)


def test_worker_environment_removes_case_insensitive_secrets_and_overrides(tmp_path: Path) -> None:
    inherited = {
        "Path": "allowed",
        "SystemRoot": "allowed-system",
        "hf_token": "synthetic-token",
        "HTTPS_PROXY": "synthetic-proxy",
        "HF_ENDPOINT": "synthetic-endpoint",
        "REQUESTS_CA_BUNDLE": "synthetic-ca",
        "GIT_CONFIG_COUNT": "1",
        "PIP_INDEX_URL": "synthetic-index",
    }
    env = run.worker_environment(inherited, tmp_path)
    assert env["PATH"] == "allowed"
    assert env["HF_HUB_OFFLINE"] == env["HF_HUB_DISABLE_IMPLICIT_TOKEN"] == "1"
    assert env["PYTHONDONTWRITEBYTECODE"] == "1"
    assert env["PIP_CONFIG_FILE"] in {"nul", "NUL", "/dev/null"}
    assert not any("synthetic-" in value for value in env.values())
    result = subprocess.run(
        [sys.executable, "-c", "import os; print(sorted(os.environ))"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "HF_TOKEN" not in result.stdout and "HTTPS_PROXY" not in result.stdout


@pytest.mark.parametrize(
    "section,raw,expected",
    [
        ("arc", b'{"item_id":"0"}\n{"item_id":"1"}', 1),
        ("arc", b'{"item_id":"0"}\n{"item_id":"\xc3', 1),
        ("wikitext", b'{"a":1,"b":3,"nll":[1.0,2.0]}\n{"a":2', 2),
    ],
)
def test_partial_counts_only_complete_ordered_lf_prefix(
    section: str, raw: bytes, expected: int, tmp_path: Path
) -> None:
    if section == "arc":
        raw = canonical_json(arc_partial_row("0")) + raw.split(b"\n", 1)[1]
    path = tmp_path / "partial.jsonl"
    path.write_bytes(raw)
    result = run.partial_evidence(path, section, ["0", "1"], 4, tmp_path)
    assert result["completed"] == expected
    assert result["sha256"] == sha(raw)
    assert result["expected"] == 4


def arc_partial_row(item_id: str) -> Record:
    return {
        "item_id": item_id, "gold_choice": 0, "choice_labels": ["A", "B"],
        "raw_scores": [-1.0, -2.0], "norm_scores": [-1.0, -2.0],
        "predicted": 0, "predicted_norm": 0, "correct": True, "correct_norm": True,
        "tied_indices": [0], "tied_norm_indices": [0],
    }


@pytest.mark.parametrize("change", ["missing", "nonfinite", "prediction", "tie", "boolean", "gold", "duplicate_label"])
def test_partial_arc_rejects_full_row_corruption(change: str, tmp_path: Path) -> None:
    row = arc_partial_row("0")
    if change == "missing":
        del row["raw_scores"]
    elif change == "nonfinite":
        row["raw_scores"] = [float("inf"), -2.0]
    elif change == "prediction":
        row["predicted_norm"] = 1
    elif change == "tie":
        row["tied_indices"] = [0, 1]
    elif change == "boolean":
        row["correct"] = 1
    elif change == "gold":
        row["gold_choice"] = 2
    else:
        row["choice_labels"] = ["A", "A"]
    path = tmp_path / "partial.jsonl"
    path.write_bytes((json.dumps(row, allow_nan=True) + "\n").encode("utf-8"))
    with pytest.raises(PilotError):
        run.partial_evidence(path, "arc", ["0"], 1, tmp_path)


def test_duplicate_json_key_in_exposure_and_partial_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "duplicate.json"
    path.write_bytes(b'{"schema_version":1,"schema_version":1}\n')
    with pytest.raises(PilotError):
        run._read_json(path)
    path.write_bytes(b'{"a":1,"a":1,"b":2,"nll":[1.0]}\n')
    with pytest.raises(PilotError):
        run.partial_evidence(path, "wikitext", [], 1, tmp_path)


def test_synthetic_fingerprint_guard_is_independent_of_real_hashes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(run, "_sha", lambda _: REAL_FP)
    with pytest.raises(PilotError) as failure:
        run.ExposureAuthority(tmp_path, tmp_path / "sealed", {"arc_test": "a" * 64, "wikitext_test": "b" * 64}, _synthetic_root=tmp_path)
    assert failure.value.code == ErrorCode.CONFIG


@pytest.mark.parametrize("references", [{}, {"model.py": "a" * 64}])
def test_confirmation_audit_rejects_wrong_reference_hashes(references: Record) -> None:
    wiki, arc = confirmation_audits()
    arc["reference_hashes"] = references
    with pytest.raises(PilotError):
        run._confirmation_audits(wiki, arc)


def test_code_snapshot_requires_clean_commit_and_tracks_all_contract_sources(tmp_path: Path) -> None:
    for name in ["quantlab/a.py", "tests/a.py", "scripts/a.py", "pyproject.toml", "requirements.txt"]:
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.write_text("# synthetic source\n", encoding="utf-8", newline="\n")
    for args in [["init", "-q"], ["add", "."], ["commit", "-q", "-m", "Synthetic provenance fixture"]]:
        subprocess.run(["git", "-C", str(tmp_path), *args], check=True, capture_output=True)
    observed = run.code_snapshot(tmp_path)
    assert observed["tracked_clean"] is True
    assert set(cast(Record, observed["code_file_hashes"])) == {"quantlab/a.py", "tests/a.py", "scripts/a.py", "pyproject.toml", "requirements.txt"}
    (tmp_path / "tests/a.py").write_text("changed", encoding="utf-8")
    with pytest.raises(PilotError) as failure:
        run.code_snapshot(tmp_path)
    assert failure.value.code == ErrorCode.CONFIG


def test_runtime_inventory_lock_normalization_and_drift(tmp_path: Path) -> None:
    lock = tmp_path / "requirements.lock.txt"
    lock.write_text("Torch==2.8.0+cu128\nhuggingface_hub==0.34.4\n", encoding="utf-8")
    runtime: Record = {"packages": {"torch": "2.8.0+cu128", "huggingface-hub": "0.34.4"}, "gpu_name": "synthetic GPU"}
    run.verify_runtime(lock, runtime, runtime)
    for changed in [{**runtime, "gpu_name": "changed"}, {**runtime, "packages": {"torch": "2.7"}}]:
        with pytest.raises(PilotError) as failure:
            run.verify_runtime(lock, runtime, changed)
        assert failure.value.code == ErrorCode.FREEZE_MISMATCH
    lock.write_text("torch==2.8\nTorch==2.8\n", encoding="utf-8")
    with pytest.raises(PilotError):
        run.verify_runtime(lock, runtime, runtime)


@pytest.mark.parametrize("kind,expected", [("success", None), ("exit", "WORKER_EXIT"), ("timeout", "TIMEOUT"), ("rss", "RESOURCE_CAP")])
def test_actual_monitored_worker_completion_exit_timeout_cap(kind: str, expected: str | None, tmp_path: Path) -> None:
    from threading import Event, Thread

    progress = run.ProgressWriter(tmp_path, "run1", "development", "original", "worker.log")
    sentinel = tmp_path / "rss-observed"
    released, cancel = Event(), Event()
    observed_peak: list[int] = []
    observer_errors: list[OSError] = []
    observer: Thread | None = None

    def observe_real_rss() -> None:
        deadline = time.monotonic() + 5
        while not cancel.is_set() and time.monotonic() < deadline:
            try:
                sample = json.loads((tmp_path / "progress.json").read_bytes())
            except (FileNotFoundError, PermissionError, json.JSONDecodeError, UnicodeDecodeError):
                cancel.wait(0.005)
                continue
            peak = sample.get("peak_rss_bytes")
            if type(peak) is int and peak > 0:
                try:
                    sentinel.write_bytes(b"release\n")
                except OSError as error:
                    observer_errors.append(error)
                    return
                observed_peak.append(peak)
                released.set()
                return
            cancel.wait(0.005)

    script = "import os,time; print(os.getpid(),flush=True); "
    if kind in {"success", "exit"}:
        script += (
            "\nfrom pathlib import Path\n"
            f"sentinel=Path({str(sentinel)!r})\n"
            "deadline=time.monotonic()+6\n"
            "while not sentinel.is_file():\n"
            " if time.monotonic()>=deadline: raise RuntimeError('RSS observation barrier not released')\n"
            " time.sleep(0.005)\n"
            "print('RSS observation barrier released',flush=True)\n"
        )
        observer = Thread(target=observe_real_rss, daemon=True)
        observer.start()
    if kind == "success":
        script += "print('synthetic complete',flush=True)"
    elif kind == "exit":
        script += "raise SystemExit(7)"
    else:
        script += "time.sleep(10)"
    try:
        result = run.monitor_worker([sys.executable, "-I", "-c", script], tmp_path, progress, timeout_s=0.3 if kind == "timeout" else 10, rss_cap_bytes=1 if kind == "rss" else 40 * 2**30)
    finally:
        cancel.set()
        if observer is not None:
            observer.join(timeout=1)
            assert not observer.is_alive(), "RSS observer did not stop"
    if observer is not None:
        assert not observer_errors
        assert released.is_set() and sentinel.is_file() and observed_peak[0] > 0
        assert "RSS observation barrier released" in (tmp_path / "worker.log").read_text(encoding="utf-8")
    assert result["error_code"] == expected
    saved = json.loads((tmp_path / "progress.json").read_bytes())
    assert saved["state"] == ("complete" if expected is None else "invalid")
    assert saved["error_code"] == expected
    assert saved["elapsed_s"] < 8
    pid = int((tmp_path / "worker.log").read_text(encoding="utf-8").splitlines()[0]) if kind != "rss" else cast(int, result["pid"])
    import psutil  # type: ignore[import-untyped]  # Pinned runtime has no bundled stubs.
    assert not psutil.pid_exists(pid)
    assert saved["peak_rss_bytes"] > 0


def test_actual_worker_empty_environment_and_socket_block_inside_child(tmp_path: Path) -> None:
    progress = run.ProgressWriter(tmp_path, "one", "development", "prime", "worker.log")
    code = f"import sys; sys.path.insert(0,{str(Path(run.__file__).parent.parent)!r}); from quantlab.run import block_worker_network; block_worker_network(); import socket,os; print(sorted(k for k in os.environ if k.upper() in ['HF_TOKEN','HTTP_PROXY','HF_ENDPOINT']),flush=True); socket.socket()"
    inherited = {key: value for key, value in os.environ.items() if key.upper() in {"PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "COMSPEC"}}
    inherited.update(HF_TOKEN="synthetic-token", HTTP_PROXY="synthetic-proxy")
    result = run.monitor_worker([sys.executable, "-I", "-c", code], tmp_path, progress, inherited=inherited)
    assert result["error_code"] == "WORKER_EXIT"
    log = (tmp_path / "worker.log").read_text(encoding="utf-8")
    assert "[]" in log
    assert "synthetic-token" not in log and "synthetic-proxy" not in log
    assert "Network disabled" in log


def test_progress_flush_is_atomic_and_callback_preserves_counts(tmp_path: Path) -> None:
    progress = run.ProgressWriter(tmp_path, "one", "development", "prime", "worker.log")
    progress(3, 9, "arc")
    saved = json.loads((tmp_path / "progress.json").read_bytes())
    assert (saved["completed"], saved["total"], saved["state"]) == (3, 9, "running")
    assert saved["run_id"] == "one" and saved["arm"] == "prime"
    assert set(saved) == {"run_id", "stage", "arm", "state", "completed", "total", "elapsed_s", "peak_rss_bytes", "peak_gpu_allocated_bytes", "peak_gpu_reserved_bytes", "error_code", "log_path"}


def test_monitor_refuses_drift_before_launch(tmp_path: Path) -> None:
    progress = run.ProgressWriter(tmp_path, "one", "development", "prime", "worker.log")
    marker = tmp_path / "should-not-launch"
    def guard() -> None:
        raise PilotError(ErrorCode.FREEZE_MISMATCH)
    with pytest.raises(PilotError):
        run.monitor_worker([sys.executable, "-c", f"open({str(marker)!r},'w').close()"], tmp_path, progress, before_launch=guard)
    assert not marker.exists() and not (tmp_path / "worker.log").exists()


def producer_stage(root: Path) -> tuple[Record, Record, run.ExposureAuthority]:
    from quantlab.codec import _encode_fixture
    from quantlab.report import build_sizes
    from quantlab.validation import _validate_fixture
    from tests.test_codec import fixture
    registry = authority(root)
    packages = root / "packages"
    packages.mkdir()
    original, trusted = fixture(packages, [[0x3F80, 0x3F00, 0, 0x8000], [0, 0, 0, 0]], duplicate=True)
    _fixture_io(lambda: original.rename(packages / "original"))
    original = packages / "original"
    source_inventory = json.loads(trusted.raw)
    source_path = root / "inventory.json"
    source_path.write_bytes(trusted.raw)
    encodes: dict[str, Record] = {}
    validations: dict[str, Record] = {}
    package_dirs: dict[str, Path] = {}
    evidence: Record = {}
    package_hashes: Record = {}
    anchors: Record = {}
    original_state = run.verified_source_state(original, source_path, _fixture_authority=trusted)
    from quantlab import state_digest
    original_validation: Record = {"valid": True, "decoded_state_sha256": state_digest(original_state)}
    validations["original"] = original_validation
    for arm in ARMS[1:]:
        package_dirs[arm] = packages / arm
        encodes[arm] = _encode_fixture(original, packages / arm, arm, trusted)
        validations[arm] = _validate_fixture(original, packages / arm, trusted)
    original_files = [{"path": path.name, "nbytes": path.stat().st_size, "sha256": sha(path.read_bytes())} for path in sorted(original.iterdir())]
    sizes = build_sizes(original, package_dirs, original_files, encodes, source_inventory)
    arms: list[Record] = []
    for arm in ARMS:
        wiki, arc = scores(root, arm)
        checked = validations[arm]
        anchor = cast(str, checked["decoded_state_sha256"])
        anchors[arm] = anchor
        evidence[f"development/{arm}/validation.json"] = save(root / f"development/{arm}/validation.json", checked)
        evidence[f"development/{arm}/load.json"] = save(root / f"development/{arm}/load.json", {"all_params_bf16": True, "attention": "eager", "strict_state_bits": True, "state_sha256_before": anchor, "state_sha256_after": anchor})
        files = original_files if arm == "original" else cast(list[Record], encodes[arm]["package_files"])
        package_hashes[arm] = {f"packages/{arm}/{item['path']}": item["sha256"] for item in files}
        diagnostics = None if arm == "original" else {"encoder": encodes[arm]["diagnostics"], "verified": checked["verified_diagnostics"], "validator_evidence_sha256": evidence[f"development/{arm}/validation.json"]}
        arms.append({"name": arm, "state": "complete", "error_code": None, "wikitext": wiki, "arc": arc, "diagnostics": diagnostics, "sizes": sizes[arm]})
    evidence["development/original/smoke.json"] = save(root / "development/original/smoke.json", {"passed": True, "repeat_bit_identical": True})
    cross = run.verify_cross_arm_packages(package_dirs, encodes, {arm: validations[arm] for arm in ARMS[1:]})
    stage: Record = {"arms": arms, "cross_arm_checks": cross, "baseline_available": True, "reason": None}
    freeze: Record = {"schema_version": 1, "run_id": "one", "code_commit": "a" * 40, "tracked_clean": True, "code_file_hashes": {}, "protocol_hash": "b" * 64, "environment_lock_hash": "c" * 64, "observed_runtime": {}, "settings": {}, "input_file_hashes": {}, "package_file_hashes": package_hashes, "validation_evidence_hashes": evidence, "decoded_state_sha256_by_arm": anchors, "arms": list(ARMS), "quality_limits": {"ppl_limit": 1.05, "arc_margin_pp": -2, "size_margin_bytes": 0}}
    return stage, freeze, registry


@pytest.mark.parametrize("broken", [None, "mask", "sse", "diagnostics", "missing"])
def test_cross_arm_verifies_actual_masks_and_independent_sse(broken: str | None, tmp_path: Path) -> None:
    stage, _, _ = producer_stage(tmp_path)
    assert cast(Record, stage["cross_arm_checks"])["passed"] is True
    dirs = {arm: tmp_path / "packages" / arm for arm in ARMS[1:]}
    from quantlab.decoder import FixtureAuthority
    from quantlab.validation import _validate_fixture
    raw = (tmp_path / "inventory.json").read_bytes()
    trusted = FixtureAuthority(raw, sha(raw))
    checks = {arm: _validate_fixture(tmp_path / "packages/original", dirs[arm], trusted) for arm in ARMS[1:]}
    encodes = {arm: {"diagnostics": checks[arm]["verified_diagnostics"], "package_files": [{"path": p.name, "nbytes": p.stat().st_size, "sha256": sha(p.read_bytes())} for p in sorted(dirs[arm].iterdir())]} for arm in ARMS[1:]}
    if broken == "missing":
        del dirs["prime"]
        result = run.verify_cross_arm_packages(dirs, encodes, checks)
        assert result["passed"] is None and result["missing_arms"] == ["prime"]
        return
    if broken == "mask":
        path = dirs["union"] / "payload.bin"
        changed = bytearray(path.read_bytes())
        changed[0] ^= 1
        path.write_bytes(changed)
        for item in cast(list[Record], encodes["union"]["package_files"]):
            if item["path"] == "payload.bin":
                item["sha256"] = sha(bytes(changed))
    elif broken in {"sse", "diagnostics"}:
        checks = copy.deepcopy(checks)
        diag = cast(Record, checks["union"]["verified_diagnostics"])
        if broken == "diagnostics":
            diag["clipped_count"] = 999
        else:
            for matrix in cast(list[Record], diag["matrices"]):
                matrix["sse"] = 100.0
            encodes["union"]["diagnostics"] = copy.deepcopy(diag)
    if broken is None:
        assert run.verify_cross_arm_packages(dirs, encodes, checks)["passed"] is True
    else:
        with pytest.raises(PilotError) as failure:
            run.verify_cross_arm_packages(dirs, encodes, checks)
        assert failure.value.code == ErrorCode.INTEGRITY


@pytest.mark.parametrize("case", ["original_timeout", "custom_exit", "missing_anchor", "invalid_anchor", "second_guard", "poor_quality", "pre_freeze_report", "post_freeze_report"])
def test_gate_saved_json_html_all_required_branches(case: str, tmp_path: Path) -> None:
    stage, freeze, registry = producer_stage(tmp_path)
    rows = cast(list[Record], stage["arms"])
    expectations = hash_expectations()
    report_error = ErrorCode.NOT_RUN
    with registry.lock("one"):
        if case == "poor_quality":
            for arm in rows[1:]:
                path = tmp_path / f"development/{arm['name']}/nll.npy"
                np.save(path, np.full(8192, 4.0, dtype=np.float64), allow_pickle=False)
                cast(Record, arm["wikitext"]).update(nll_sha256=sha(path.read_bytes()), total_nll=32768.0, mean_nll=4.0, ppl=math.exp(4))
        if case in {"original_timeout", "custom_exit"}:
            row = rows[0 if case == "original_timeout" else 1]
            row.update(state="invalid", error_code="TIMEOUT" if case == "original_timeout" else "WORKER_EXIT")
            report_error = ErrorCode(cast(str, row["error_code"]))
        elif case in {"missing_anchor", "invalid_anchor"}:
            anchors = cast(Record, freeze["decoded_state_sha256_by_arm"])
            if case == "missing_anchor":
                del anchors["prime"]
            else:
                anchors["prime"] = "f" * 64
            report_error = ErrorCode.INTEGRITY
        if case not in {"original_timeout", "custom_exit", "missing_anchor", "invalid_anchor", "pre_freeze_report"}:
            expectations["freeze_sha256"] = run.freeze_development(stage, freeze, tmp_path, registry)
            if case in {"second_guard", "post_freeze_report"}:
                (tmp_path / "packages/prime/payload.bin").write_bytes(b"corrupt")
                report_error = ErrorCode.INTEGRITY
                with pytest.raises(PilotError):
                    run.expose_after_development(stage, freeze, tmp_path, registry, "one", cast(str, expectations["freeze_sha256"]))
            else:
                exposure = run.expose_after_development(stage, freeze, tmp_path, registry, "one", cast(str, expectations["freeze_sha256"]))
                expectations["exposure_sha256"] = sha((tmp_path / "exposure.json").read_bytes())
                wiki, arc = confirmation_audits()
                inputs, seal = run.seal_confirmation_audit(tmp_path, registry, wiki, arc)
                expectations.update(confirmation_inputs_sha256=inputs, confirmation_audit_seal_sha256=seal)
                assert exposure["exposed_rerun"] is False
        elif case != "pre_freeze_report":
            with pytest.raises(PilotError):
                run.freeze_development(stage, freeze, tmp_path, registry)
        report = run.assemble_report("one", stage, None, expectations, report_error=report_error, evidence_root=tmp_path, provenance={"package_file_hashes": freeze["package_file_hashes"], "validation_evidence_hashes": freeze["validation_evidence_hashes"]})
        saved_sha = run.save_verified_report(report, tmp_path, registry)
        saved = json.loads((tmp_path / "report.json").read_bytes())
        html = (tmp_path / "report.html").read_text(encoding="utf-8")
        assert "development-caption" in html and "confirmation-caption" in html
        assert all(arm in html for arm in ARMS)
        assert saved["failed_audit"] is None
        assert saved["freeze_sha256"] == expectations["freeze_sha256"]
        if case != "poor_quality":
            assert saved["exposure_sha256"] is None
            assert all(arm["state"] == "not_run" for arm in saved["confirmation"]["arms"])
            assert not registry.records_dir.exists()
        run.rerender_verified_report(tmp_path, registry, saved_sha)
        assert saved_sha == sha((tmp_path / "report.json").read_bytes())
        if case == "post_freeze_report":
            assert saved["provenance"]["hash_reasons"]["exposure_sha256"] == "INTEGRITY"
            assert saved["development"]["arms"][1]["sizes"]["verification_state"] == "invalid"
        (tmp_path / "report.json").write_bytes(b"tampered\n")
        with pytest.raises(PilotError):
            run.rerender_verified_report(tmp_path, registry, saved_sha)


def test_packaged_decoder_fresh_offline_process_without_repository_or_source(tmp_path: Path) -> None:
    producer_stage(tmp_path)
    validation = json.loads((tmp_path / "development/prime/validation.json").read_bytes())
    from quantlab.decoder import FixtureAuthority
    raw = (tmp_path / "inventory.json").read_bytes()
    trusted = FixtureAuthority(raw, sha(raw))
    directory = tmp_path / "offline-worker"
    directory.mkdir()
    (tmp_path / "packages/original").rename(tmp_path / "source-unavailable")
    progress = run.ProgressWriter(directory, "one", "development", "prime", "worker.log")
    argv = run.offline_decoder_argv(tmp_path / "packages/prime", directory / "decode.json", validation["decoded_state_sha256"], _fixture_authority=trusted)
    result = run.monitor_worker(argv, directory, progress, timeout_s=90)
    assert result["error_code"] is None
    decoded = json.loads((directory / "decode.json").read_bytes())
    assert decoded["decoded_state_sha256"] == validation["decoded_state_sha256"]
    assert decoded["repository_unavailable"] is True


def test_offline_decoder_refuses_changed_decoder_before_launch(tmp_path: Path) -> None:
    producer_stage(tmp_path)
    decoder = tmp_path / "packages/prime/decoder.py"
    decoder.write_bytes(decoder.read_bytes() + b"# changed\n")
    with pytest.raises(PilotError) as failure:
        run.offline_decoder_argv(tmp_path / "packages/prime", tmp_path / "decode.json", "a" * 64)
    assert failure.value.code == ErrorCode.INTEGRITY


@pytest.mark.parametrize(
    "raw", [b'bad\n{"item_id":"1"}', b'{"item_id":"1"}\n', b'{"item_id":"0"}\n{"item_id":"0"}\n']
)
def test_malformed_non_tail_or_out_of_order_partial_is_not_skipped(
    raw: bytes, tmp_path: Path
) -> None:
    path = tmp_path / "partial.jsonl"
    path.write_bytes(raw)
    with pytest.raises(PilotError):
        run.partial_evidence(path, "arc", ["0", "1"], 4, tmp_path)


def confirmation_audits() -> tuple[Record, Record]:
    wiki: Record = {
        "schema_version": 1,
        "row_count": 2,
        "row_order_sha256": "a" * 64,
        "joined_text_sha256": "b" * 64,
        "token_count": 6,
        "target_count": 5,
        "token_sha256": "c" * 64,
        "max_targets": None,
    }
    arc: Record = {
        "schema_version": 1,
        "n": 2376,
        "item_order_sha256": "d" * 64,
        "choices_total": 4752,
        "choice_counts": [2] * 2376,
        "tokenization_sha256": "e" * 64,
        "merge_events": 3,
        "prefix_mismatch_count": 0,
        "empty_context_count": 0,
        "empty_continuation_count": 0,
        "overlength_count": 0,
        "reference_hashes": dict(REFERENCE_HASHES),
    }
    return wiki, arc


def hash_expectations(
    freeze: str | None = None,
    exposure: str | None = None,
    inputs: str | None = None,
    seal: str | None = None,
) -> Record:
    return {
        "freeze_sha256": freeze,
        "exposure_sha256": exposure,
        "confirmation_inputs_sha256": inputs,
        "confirmation_audit_seal_sha256": seal,
        "failed_audit": None,
    }


def test_no_exposure_verifier_checks_absence_without_reading_nonexistent_files(
    tmp_path: Path,
) -> None:
    registry = authority(tmp_path)
    root = tmp_path / "run"
    root.mkdir()
    with registry.lock("one"):
        run.verify_confirmation_evidence(root, registry, hash_expectations())
        (root / "confirmation-inputs.json").write_bytes(b"unexpected")
        with pytest.raises(PilotError) as failure:
            run.verify_confirmation_evidence(root, registry, hash_expectations())
    assert failure.value.code == ErrorCode.FREEZE_MISMATCH


def test_post_freeze_no_exposure_branch_retains_expected_freeze(tmp_path: Path) -> None:
    registry = authority(tmp_path)
    root = tmp_path / "run"
    stage, frozen = development(root)
    with registry.lock("one"):
        digest = run.freeze_development(stage, frozen, root, registry)
        (root / "packages/prime/payload.bin").write_bytes(b"broken-before-exposure")
        run.verify_confirmation_evidence(root, registry, hash_expectations(digest))
        assert not registry.records_dir.exists()
        assert sha((root / "freeze.json").read_bytes()) == digest


@pytest.mark.parametrize(
    "drift", ["none", "freeze", "exposure", "audit", "seal", "lost-seal-sha", "lost-audit-sha"]
)
def test_success_seal_bound_to_previously_retained_hashes(drift: str, tmp_path: Path) -> None:
    registry = authority(tmp_path)
    root = tmp_path / "run"
    stage, frozen = development(root)
    wiki, arc = confirmation_audits()
    with registry.lock("one"):
        digest = run.freeze_development(stage, frozen, root, registry)
        run.expose_after_development(stage, frozen, root, registry, "one", digest)
        audit_sha, seal_sha = run.seal_confirmation_audit(root, registry, wiki, arc)
        expected = hash_expectations(
            digest, sha((root / "exposure.json").read_bytes()), audit_sha, seal_sha
        )
        if drift == "lost-seal-sha":
            expected["confirmation_audit_seal_sha256"] = None
        elif drift == "lost-audit-sha":
            expected["confirmation_inputs_sha256"] = None
        elif drift != "none":
            path = {
                "freeze": root / "freeze.json",
                "exposure": root / "exposure.json",
                "audit": root / "confirmation-inputs.json",
                "seal": registry.records_dir / "one.audit.json",
            }[drift]
            path.write_bytes(path.read_bytes() + b" ")
        if drift == "none":
            run.verify_confirmation_evidence(root, registry, expected)
        else:
            with pytest.raises(PilotError):
                run.verify_confirmation_evidence(root, registry, expected)


def test_invariant_failure_retains_safe_audits_and_no_success_seal(tmp_path: Path) -> None:
    from quantlab import ErrorSection

    registry = authority(tmp_path)
    root = tmp_path / "run"
    stage, frozen = development(root)
    wiki, arc = confirmation_audits()
    arc["prefix_mismatch_count"] = 1
    with registry.lock("one"):
        digest = run.freeze_development(stage, frozen, root, registry)
        run.expose_after_development(stage, frozen, root, registry, "one", digest)
        with pytest.raises(PilotError) as failure:
            run.seal_confirmation_audit(root, registry, wiki, arc)
        assert failure.value.code == ErrorCode.PROTOCOL_INVALID
        failed = run.save_failed_audit(
            root,
            registry,
            wiki,
            arc,
            [PilotError(ErrorCode.PROTOCOL_INVALID, ErrorSection.ARC, indices=(1,))],
        )
        expected = hash_expectations(digest, sha((root / "exposure.json").read_bytes()))
        expected["failed_audit"] = failed
        run.verify_confirmation_evidence(root, registry, expected)
        assert not (registry.records_dir / "one.audit.json").exists()
        (root / "failed-audit.json").write_bytes(b"tampered")
        with pytest.raises(PilotError):
            run.verify_confirmation_evidence(root, registry, expected)


@pytest.mark.parametrize("code", ["TIMEOUT", "RESOURCE_CAP", "WORKER_EXIT"])
def test_interrupted_audit_requires_recorded_error_and_never_adopts_unretained_hash(
    code: str, tmp_path: Path
) -> None:
    registry = authority(tmp_path)
    root = tmp_path / "run"
    stage, frozen = development(root)
    with registry.lock("one"):
        digest = run.freeze_development(stage, frozen, root, registry)
        run.expose_after_development(stage, frozen, root, registry, "one", digest)
        expected = hash_expectations(digest, sha((root / "exposure.json").read_bytes()))
        (root / "confirmation-inputs.json").write_bytes(b"unretained partial raw evidence")
        run.verify_confirmation_evidence(
            root, registry, expected, _recorded_interruption=ErrorCode(code)
        )
        with pytest.raises(PilotError):
            run.verify_confirmation_evidence(root, registry, expected)
        assert expected["confirmation_inputs_sha256"] is None


@pytest.mark.parametrize("code", [ErrorCode.TIMEOUT, ErrorCode.NONFINITE, ErrorCode.INTEGRITY, ErrorCode.FREEZE_MISMATCH])
def test_actual_stage_routing_preserves_completed_scores(code: ErrorCode, tmp_path: Path) -> None:
    stage, _, _ = producer_stage(tmp_path)
    original = cast(list[Record], stage["arms"])[0]
    original_wiki = original["wikitext"]
    halt = run.route_failure(stage, "original", PilotError(code))
    assert original["wikitext"] is original_wiki
    assert original["state"] == "invalid"
    assert halt == (code != ErrorCode.TIMEOUT)
    assert stage["reason"] == ("BASELINE_UNAVAILABLE" if code == ErrorCode.TIMEOUT else code.value)


def test_real_package_root_is_separate_from_score_evidence(tmp_path: Path) -> None:
    stage, frozen, _ = producer_stage(tmp_path)
    evidence = tmp_path / "run"
    evidence.mkdir()
    (tmp_path / "development").rename(evidence / "development")
    run.verify_development_gate(stage, frozen, evidence, package_root=tmp_path)
    report = run.assemble_report("one", stage, None, {}, evidence_root=evidence, package_root=tmp_path, provenance={"package_file_hashes": frozen["package_file_hashes"]})
    assert cast(list[Record], cast(Record, report["development"])["arms"])[0]["state"] == "complete"


def test_cli_closed_flags_and_wrong_root_never_launch(tmp_path: Path) -> None:
    command = [sys.executable, "-B", "-m", "quantlab.run"]
    help_result = subprocess.run(command + ["--help"], capture_output=True, text=True, timeout=15)
    assert help_result.returncode == 0
    assert all(flag in help_result.stdout for flag in ["--project-root", "--protocol-dir", "--sealed-inputs-dir", "--run-id"])
    assert "--resume" not in help_result.stdout and "--worker" not in help_result.stdout
    bad = subprocess.run(command + ["--project-root", str(tmp_path), "--protocol-dir", str(tmp_path), "--sealed-inputs-dir", str(tmp_path), "--run-id", "new"], capture_output=True, text=True, timeout=15)
    assert bad.returncode != 0 and "CONFIG" in bad.stderr
    assert not (tmp_path / "artifacts").exists()


def test_scoring_task_matches_actual_forward_arrays_and_retains_sections(tmp_path: Path) -> None:
    from quantlab import state_digest
    from quantlab.evaluate import audit_arc_tokenization, audit_wikitext_tokens
    from tests.test_evaluate import CharacterTokenizer, PositionModel, arc_item
    model, tokenizer = PositionModel(), CharacterTokenizer()
    rows, items = ["x" * 8193], [arc_item(i) for i in range(100)]
    audit: Record = {"wikitext": audit_wikitext_tokens(tokenizer, rows, 8192), "arc": audit_arc_tokenization(tokenizer, items)}
    directory = tmp_path / "development/original"
    directory.mkdir(parents=True)
    anchor = state_digest(model.state_dict())
    result = run.score_live_arm(model, tokenizer, rows, items, audit, directory, tmp_path, anchor, max_targets=8192)
    assert cast(Record, result["wikitext"])["target_count"] == 8192
    assert cast(Record, result["arc"])["n"] == 100
    assert (directory / "wikitext-score.json").exists() and (directory / "arc-score.json").exists()
    changed = dict(audit)
    changed["arc"] = dict(cast(Record, audit["arc"]), tokenization_sha256="0" * 64)
    other = tmp_path / "changed"
    other.mkdir()
    with pytest.raises(PilotError) as failure:
        run.score_live_arm(model, tokenizer, rows, items, changed, other, tmp_path, anchor, max_targets=8192)
    assert failure.value.code == ErrorCode.FREEZE_MISMATCH
    assert (other / "wikitext-score.json").exists()
    assert (other / "arc-score.json").exists()


def test_complete_task_codec_validation_wire_callbacks(tmp_path: Path) -> None:
    from tests.test_codec import fixture
    source, trusted = fixture(tmp_path, [[0x3F80, 0x3F00, 0]], duplicate=True)
    package = tmp_path / "package"
    worker = tmp_path / "worker"
    worker.mkdir()
    task: Record = {"kind": "encode", "arm": "prime", "stage": "development", "run_dir": str(tmp_path), "work_dir": str(worker), "source_dir": str(source), "package_dir": str(package), "inventory_path": str(tmp_path / "inventory.json")}
    (tmp_path / "inventory.json").write_bytes(trusted.raw)
    run.perform_task(task, _fixture_authority=trusted)
    progress = json.loads((worker / "worker-progress.json").read_bytes())
    assert progress["completed"] == progress["total"] == 3
    task["kind"] = "validate"
    checked = run.perform_task(task, _fixture_authority=trusted)
    assert checked["valid"] is True and checked["decoded_state_sha256"]
    assert json.loads((worker / "worker-progress.json").read_bytes())["completed"] == 3


def test_resource_preflight_rejects_below_fixed_free_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    import torch
    monkeypatch.setattr("psutil.virtual_memory", lambda: SimpleNamespace(total=64 * 2**30, available=15 * 2**30))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (9 * 2**30, 16 * 2**30))
    with pytest.raises(PilotError) as failure:
        run.preflight_resources()
    assert failure.value.code == ErrorCode.RESOURCE_CAP


def test_full_settings_and_frozen_protocol_bytes(tmp_path: Path) -> None:
    settings = run.pilot_settings()
    assert settings["dev_arc"] == 100 and settings["worker_timeout_s"] == 43200
    assert settings["selector_sets"] == {"prime": [v for v in range(2, 128) if all(v % f for f in range(2, math.isqrt(v) + 1))], "fibonacci": [1,2,3,5,8,13,21,34,55,89], "union": sorted({v for v in range(2,128) if all(v % f for f in range(2, math.isqrt(v)+1))} | {1,2,3,5,8,13,21,34,55,89})}
    protocol = Path("C:/Users/gowth/Documents/quantization/.review/four-version-pilot/input")
    actual = run.protocol_snapshot(protocol)
    assert actual["prd_commit"] == "3e1c1c5"
    for name in ["PLAN.md", "VISION.md", "PREMORTEM.md"]:
        (tmp_path/name).write_bytes((protocol/name).read_bytes())
    assert run.protocol_snapshot(tmp_path) == actual
    (tmp_path / "VISION.md").write_bytes(b"synthetic drift")
    with pytest.raises(PilotError):
        run.protocol_snapshot(tmp_path)


@pytest.mark.parametrize("failure", [None, "original-timeout", "prime-exit", "second-guard", "audit-timeout", "audit-invariant", "audit-config", "audit-count", "copy-io", "retained-parse", "missing-original-load"])
def test_supervisor_actual_freeze_exposure_failure_flow(failure: str | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    from quantlab import ErrorSection
    stage, frozen, registry = producer_stage(tmp_path)
    inventory = json.loads((tmp_path / "inventory.json").read_bytes())
    # Only synthetic authority injection; no public CLI test mode or real rows.
    controller = object.__new__(run.PilotController)
    controller.project = controller.run_dir = tmp_path
    controller.protocol = tmp_path
    controller.sealed = registry.sealed_dir
    controller.run_id = "one"
    controller.authority = registry
    controller.expected = hash_expectations()
    controller.provenance = {key: value for key, value in frozen.items() if key not in {"schema_version", "run_id", "arms", "quality_limits"}}
    controller.encodes = {}
    controller.validations = {}
    controller.sizes = {}
    controller.packages = {arm: tmp_path / "packages" / arm for arm in ARMS[1:]}
    controller.source = tmp_path / "packages/original"
    controller.inventory = tmp_path / "inventory.json"
    controller.budgets = {}
    controller.interruption = None
    controller.report_error = ErrorCode.NOT_RUN
    controller.exposed_rerun = False
    if failure == "copy-io":
        def broken_copy(source: object, output: object) -> None:
            raise OSError("synthetic private error C:/Users/secret/é dataset 漢 text")
        monkeypatch.setattr("shutil.copyfileobj", broken_copy)
    if failure == "retained-parse":
        monkeypatch.setattr(run, "_dataset_rows", lambda w, a: (["synthetic wiki"], [{"id": str(i)} for i in range(2376)]))
    monkeypatch.setattr(controller, "_initialize", lambda: inventory)
    def prepare(actual: Record, inv: Record) -> Record:
        actual.update(copy.deepcopy(stage))
        return {"wikitext": {field: cast(Record, cast(list[Record], stage["arms"])[0]["wikitext"])[field] for field in run._WIKI_MATCH}, "arc": {field: cast(Record, cast(list[Record], stage["arms"])[0]["arc"])[field] for field in run._ARC_MATCH}}
    monkeypatch.setattr(controller, "_prepare", prepare)
    guards = 0
    def guard(task: Record) -> None:
        nonlocal guards
        guards += 1
        if failure == "second-guard" and guards == 2:
            raise PilotError(ErrorCode.FREEZE_MISMATCH, ErrorSection.FREEZE)
    monkeypatch.setattr(run, "verify_current_provenance", guard)
    events: list[str] = []
    actual_task = controller._task
    if failure in {"audit-config", "audit-count"}:
        monitor = run.monitor_worker
        code_root = str(Path(run.__file__).parent.parent)
        def audit_worker(argv: list[str], cwd: Path, progress: run.ProgressWriter, **kwargs: object) -> Record:
            child = list(argv)
            # Only fixture runtime/provenance observations are injected. The real
            # worker error producer, monitor, _task and report consumer run below.
            child[-2] = f"""import sys
sys.path.insert(0,{code_root!r})
from quantlab import run, PilotError, ErrorCode, ErrorSection
run.deterministic_settings = lambda: None
run.verify_current_provenance = lambda task: None
run.preflight_resources = lambda: {{'synthetic_fixture': True}}
def failing_audit(task):
    if {failure!r} == 'audit-config':
        raise RuntimeError('synthetic private audit C:/Users/secret/é dataset 漢 text')
    raise PilotError(ErrorCode.COUNT, ErrorSection.AUDIT, indices=(3,))
run.perform_task = failing_audit
run.worker_entry(sys.argv[1])
"""
            return monitor(child, cwd, progress, **kwargs)  # type: ignore[arg-type]
        monkeypatch.setattr(run, "monitor_worker", audit_worker)
    wiki_audit, arc_audit = confirmation_audits()
    # Bind confirmation audit hashes to the actual fixture arrays saved below.
    arc_audit.update(item_order_sha256=sha(canonical_json([str(i) for i in range(2376)])), merge_events=0)
    def task(kind: str, stage_name: str, arm_name: str, **extra: object) -> Record:
        events.append(f"{stage_name}:{kind}:{arm_name}")
        if stage_name == "development":
            if failure == "missing-original-load" and arm_name == "original":
                (tmp_path / "development/original/load.json").unlink()
            if failure == "original-timeout" and arm_name == "original":
                raise PilotError(ErrorCode.TIMEOUT, ErrorSection.WORKER)
            if failure == "prime-exit" and arm_name == "prime":
                raise PilotError(ErrorCode.WORKER_EXIT, ErrorSection.WORKER)
            row = cast(list[Record], stage["arms"])[ARMS.index(arm_name)]
            return {"wikitext": row["wikitext"], "arc": row["arc"]}
        assert (tmp_path / "exposure.json").is_file()
        assert (tmp_path / "freeze.json").is_file()
        assert (tmp_path / "confirmation-data/arc/test.parquet").read_bytes() == b"synthetic arc bytes only"
        if kind == "audit":
            assert not (registry.records_dir / "one.audit.json").exists()
            if failure in {"audit-config", "audit-count"}:
                return actual_task(kind, stage_name, arm_name, **extra)
            if failure == "audit-timeout":
                raise PilotError(ErrorCode.TIMEOUT, ErrorSection.AUDIT)
            if failure == "audit-invariant":
                save(tmp_path / "confirmation/audit/audits.json", {"wikitext": wiki_audit, "arc": None, "failures": ["PROTOCOL_INVALID PilotError arc"]})
                raise PilotError(ErrorCode.PROTOCOL_INVALID, ErrorSection.AUDIT)
            return {"wikitext": wiki_audit, "arc": arc_audit, "failures": []}
        assert (registry.records_dir / "one.audit.json").is_file()
        directory = tmp_path / "confirmation" / arm_name
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "nll.npy", np.full(5, 2.0, dtype=np.float64), allow_pickle=False)
        wiki = dict(cast(Record, cast(list[Record], stage["arms"])[0]["wikitext"]), **wiki_audit, nll_file=f"confirmation/{arm_name}/nll.npy", nll_sha256=sha((directory / "nll.npy").read_bytes()), total_nll=10.0)
        records = [dict(json.loads((tmp_path / "development/original/items.jsonl").read_bytes().split(b"\n")[0]), item_id=str(i)) for i in range(2376)]
        raw = b"".join(canonical_json(row) for row in records)
        (directory / "items.jsonl").write_bytes(raw)
        arc = dict(cast(Record, cast(list[Record], stage["arms"])[0]["arc"]), **{field:arc_audit[field] for field in run._ARC_MATCH}, correct_count=2376, correct_norm_count=2376, items_file=f"confirmation/{arm_name}/items.jsonl", items_sha256=sha(raw))
        anchor = cast(Record, frozen["decoded_state_sha256_by_arm"])[arm_name]
        save(directory / "load.json", {"strict_state_bits": True, "all_params_bf16": True, "attention": "eager", "state_sha256_before": anchor, "state_sha256_after": anchor})
        if failure == "retained-parse" and arm_name == "prime":
            save(directory / "wikitext-score.json", wiki)
            (directory / "arc-score.json").write_bytes(b'{"bad":"synthetic private parse error"\n')
            partial = directory / "arc/items.jsonl"
            partial.parent.mkdir()
            partial.write_bytes(canonical_json(arc_partial_row("0")))
            raise PilotError(ErrorCode.WORKER_EXIT, ErrorSection.WORKER)
        return {"wikitext": wiki, "arc": arc}
    monkeypatch.setattr(controller, "_task", task)
    result_path = controller.execute()
    assert result_path.is_file()
    report = json.loads((tmp_path / "report.json").read_bytes())
    captured = capsys.readouterr()
    assert "synthetic private" not in captured.err and "C:/Users/secret" not in captured.err and "漢" not in captured.err
    assert not registry.lock_path.exists()
    if failure == "missing-original-load":
        assert events == ["development:score:original"]
        assert report["development"]["arms"][0]["error_code"] == "INTEGRITY"
        assert "load" in report["development"]["arms"][0]["error_summary"]
        assert report["confirmation"]["reason"] == "NOT_RUN"
        assert not (tmp_path / "freeze.json").exists()
    elif failure in {"original-timeout", "prime-exit"}:
        assert not (tmp_path / "freeze.json").exists()
        assert not registry.records_dir.exists()
        assert report["confirmation"]["reason"] == "NOT_RUN"
        assert all(row["state"] == "not_run" for row in report["confirmation"]["arms"])
        assert all(row["wikitext"] is not None for row in report["development"]["arms"])
    elif failure == "second-guard":
        assert report["freeze_sha256"] and not registry.records_dir.exists()
        assert report["provenance"]["hash_reasons"]["exposure_sha256"] == "FREEZE_MISMATCH"
    elif failure == "copy-io":
        assert report["exposure_sha256"] and report["confirmation_audit_seal_sha256"] is None
        assert all(row["state"] == "invalid" and row["error_code"] == "INTEGRITY" for row in report["confirmation"]["arms"])
        assert (registry.records_dir / "one.json").read_bytes() == (tmp_path / "exposure.json").read_bytes()
        assert "synthetic private" not in (tmp_path / "report.json").read_text(encoding="utf-8")
        assert "synthetic private" not in (tmp_path / "report.html").read_text(encoding="utf-8")
        assert len(events) == 4
        local = (tmp_path / "operator.log").read_text(encoding="utf-8")
        assert "C:/Users/secret/é dataset 漢 text" in local
        assert "INTEGRITY" in captured.err and "exposure" in captured.err
    elif failure == "retained-parse":
        prime = report["confirmation"]["arms"][1]
        assert prime["state"] == "invalid" and prime["error_code"] == "INTEGRITY"
        assert prime["wikitext"] is not None and prime["arc"] is None
        assert prime["partial_evidence"][0]["completed"] == 1
        assert all(row["state"] == "complete" for row in report["confirmation"]["arms"] if row["name"] != "prime")
        assert "synthetic private" not in (tmp_path / "report.json").read_text(encoding="utf-8")
        assert "synthetic private" not in (tmp_path / "report.html").read_text(encoding="utf-8")
        assert (registry.records_dir / "one.json").read_bytes() == (tmp_path / "exposure.json").read_bytes()
    elif failure in {"audit-config", "audit-count"}:
        code = "CONFIG" if failure == "audit-config" else "COUNT"
        assert report["exposure_sha256"] and report["confirmation_inputs_sha256"] is None
        assert report["confirmation_audit_seal_sha256"] is None and report["failed_audit"] is None
        assert all(row["state"] == "invalid" and row["error_code"] == code and row["wikitext"] is None and row["arc"] is None for row in report["confirmation"]["arms"])
        assert all(row["state"] == "complete" for row in report["development"]["arms"])
        expected_summary = "CONFIG PilotError worker" if failure == "audit-config" else "COUNT PilotError audit indices=3"
        assert all(row["error_summary"] == expected_summary for row in report["confirmation"]["arms"])
        assert report["provenance"]["hash_reasons"]["confirmation_inputs_sha256"] == code
        assert report["provenance"]["hash_reasons"]["confirmation_audit_seal_sha256"] == code
        assert (registry.records_dir / "one.json").read_bytes() == (tmp_path / "exposure.json").read_bytes()
        assert not (registry.records_dir / "one.audit.json").exists() and len(events) == 5
        directory = tmp_path / "confirmation/original/workers/audit"
        assert run._read_worker_error(directory / "worker-error.json").code.value == code
        assert not (directory / "result.json").exists()
        for name in ("report.json", "report.html"):
            raw = (tmp_path / name).read_text(encoding="utf-8")
            assert "synthetic private" not in raw and "C:/Users/secret" not in raw and "漢" not in raw
            assert code in raw
        if failure == "audit-config":
            assert "synthetic private audit" in (directory / "worker.log").read_text(encoding="utf-8")
    elif failure in {"audit-timeout", "audit-invariant"}:
        assert report["exposure_sha256"] and report["confirmation_audit_seal_sha256"] is None
        assert all(row["state"] == "invalid" for row in report["confirmation"]["arms"])
        assert (report["failed_audit"] is not None) == (failure == "audit-invariant")
        assert len(events) == 5
    else:
        assert all(row["state"] == "complete" for row in report["confirmation"]["arms"])
        assert report["confirmation_audit_seal_sha256"]
        assert events[4] == "confirmation:audit:original"
        assert events[5:] == [f"confirmation:score:{name}" for name in ARMS]


@pytest.mark.parametrize("kind", ["malformed", "gpu"])
def test_actual_worker_bad_callback_is_terminal(kind: str, tmp_path: Path) -> None:
    script = "import json,time,os; from pathlib import Path; print(os.getpid(),flush=True); Path('worker-progress.json').write_text(json.dumps(" + repr({"completed": 3 if kind == "malformed" else 1, "total": 1, "peak_gpu_allocated_bytes": 0 if kind == "malformed" else 13 * 2**30, "peak_gpu_reserved_bytes": 0}) + ") + chr(10)); time.sleep(10)"
    progress = run.ProgressWriter(tmp_path, "one", "development", "prime", "worker.log")
    result = run.monitor_worker([sys.executable, "-B", "-c", script], tmp_path, progress, timeout_s=5)
    assert result["error_code"] == ("INTEGRITY" if kind == "malformed" else "RESOURCE_CAP")
    saved = json.loads((tmp_path / "progress.json").read_bytes())
    assert saved["state"] == "invalid" and saved["error_code"] == result["error_code"]
    import psutil
    assert not psutil.pid_exists(cast(int, result["pid"]))


@pytest.mark.parametrize("tail", [b'{"a":2', b'{"a":2,"b":3,"nll":[1.0]}', bytes([0xE2,0x82])])
def test_actual_worker_death_keeps_lf_prefix_and_full_torn_hash(tail: bytes, tmp_path: Path) -> None:
    raw = b'{"a":1,"b":2,"nll":[1.0]}\n' + tail
    script = f"import os; from pathlib import Path; f=Path('partial-nll.jsonl').open('wb'); f.write({raw!r}); f.flush(); os.fsync(f.fileno()); os._exit(3)"
    progress = run.ProgressWriter(tmp_path, "one", "development", "prime", "worker.log")
    result = run.monitor_worker([sys.executable, "-B", "-c", script], tmp_path, progress, timeout_s=5)
    assert result["error_code"] == "WORKER_EXIT"
    retained = run.partial_evidence(tmp_path / "partial-nll.jsonl", "wikitext", [], 3, tmp_path)
    assert retained["completed"] == 1 and retained["sha256"] == sha(raw)


def test_independent_reference_all_choice_token_hash_and_smoke_check(tmp_path: Path) -> None:
    from quantlab.evaluate import audit_arc_tokenization, score_arc
    from tests.test_evaluate import CharacterTokenizer, PositionModel, arc_item
    tokenizer = CharacterTokenizer()
    items = [arc_item(i) for i in range(10)]
    audited = audit_arc_tokenization(tokenizer, items)
    run.reference_arc_audit(tokenizer, items, audited)
    changed = dict(audited, tokenization_sha256="0" * 64)
    with pytest.raises(PilotError) as failure:
        run.reference_arc_audit(tokenizer, items, changed)
    assert failure.value.code == ErrorCode.PROTOCOL_INVALID
    scored = score_arc(PositionModel(), tokenizer, items, tmp_path / "arc", tmp_path, smoke_items=10)
    run._check_arc_smoke(scored, items, tmp_path)


def test_source_worker_timeout_still_prepares_custom_absolute_arms(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # This synthetic TIMEOUT consumes no 12-hour budget; it covers routing
    # with budget available, not recovery after cumulative budget exhaustion.
    from quantlab import ErrorSection
    from quantlab.codec import _encode_fixture
    from quantlab.validation import _validate_fixture
    from tests.test_codec import fixture
    source, trusted = fixture(tmp_path, [[0x3F80, 0x3F00, 0]], duplicate=True)
    inventory = json.loads(trusted.raw)
    controller = object.__new__(run.PilotController)
    controller.project = tmp_path
    controller.run_dir = tmp_path / "run"
    controller.run_dir.mkdir()
    (controller.run_dir / "packages").mkdir()
    controller.source = source
    controller.run_id = "one"
    controller.inventory = tmp_path / "inventory.json"
    controller.inventory.write_bytes(trusted.raw)
    controller.encodes = {}
    controller.validations = {}
    controller.sizes = {}
    controller.packages = {arm: controller.run_dir / "packages" / arm for arm in ARMS[1:]}
    controller.provenance = {"input_file_hashes": {f"artifacts/original/{path.name}": sha(path.read_bytes()) for path in source.iterdir()}, "package_file_hashes": {}, "validation_evidence_hashes": {}, "decoded_state_sha256_by_arm": {}}
    events: list[str] = []
    def task(kind: str, stage_name: str, arm_name: str, **extra: object) -> Record:
        events.append(kind + ":" + arm_name)
        if kind == "source":
            raise PilotError(ErrorCode.TIMEOUT, ErrorSection.WORKER)
        if kind == "audit":
            return {"development": {}, "smoke": {}, "full": {}}
        if kind == "encode":
            return _encode_fixture(source, controller.packages[arm_name], arm_name, trusted)
        assert kind == "validate"
        return _validate_fixture(source, controller.packages[arm_name], trusted)
    monkeypatch.setattr(controller, "_task", task)
    monkeypatch.setattr(controller, "_offline_decode", lambda arm, anchor: None)
    stage = controller._stage(inventory)
    result = controller._prepare(stage, inventory)
    assert result is not None
    assert events == ["source:original", "audit:original", "encode:prime", "validate:prime", "encode:fibonacci", "validate:fibonacci", "encode:union", "validate:union"]
    assert cast(list[Record], stage["arms"])[0]["state"] == "invalid"
    assert all(row["state"] != "invalid" for row in cast(list[Record], stage["arms"])[1:])
    assert all(cast(Record, row["sizes"])["verification_state"] == "verified" for row in cast(list[Record], stage["arms"]))


@pytest.mark.parametrize("drift", [False, True])
def test_isolated_decoder_runtime_preflight_has_safe_drift_scope(drift: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from importlib import metadata
    from types import SimpleNamespace

    import torch
    packages = {run._normalize_package(d.metadata["Name"]): d.version for d in metadata.distributions()}
    expected: Record = {"python": ".".join(str(v) for v in sys.version_info[:3]), "packages": packages, "torch": torch.__version__, "cuda": torch.version.cuda, "cudnn": str(torch.backends.cudnn.version()), "gpu_name": "synthetic GPU", "gpu_total_memory_bytes": 16 * 2**30, "driver_version": "synthetic", "os_family": os.name}  # type: ignore[no-untyped-call]  # Pinned torch helper lacks a type signature.
    if drift:
        expected["gpu_name"] = "different synthetic GPU"
    calls: list[float] = []
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: SimpleNamespace(name="synthetic GPU", total_memory=16 * 2**30))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (9 * 2**30, 16 * 2**30))
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda fraction, _: calls.append(fraction))
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda _: None)
    monkeypatch.setattr("psutil.virtual_memory", lambda: SimpleNamespace(total=64 * 2**30, available=20 * 2**30))
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **k: b"synthetic\n")
    script = run.offline_worker_bootstrap(tmp_path, expected)
    if drift:
        with pytest.raises(RuntimeError):
            exec(script, {})
        assert run._read_worker_error(tmp_path / "decode-error.json").code == ErrorCode.FREEZE_MISMATCH
    else:
        exec(script, {})
        assert calls == [0.75]
        assert json.loads((tmp_path / "resources.json").read_bytes())["gpu_free_bytes"] == 9 * 2**30


@pytest.mark.parametrize("when", ["initial", "rerender"])
@pytest.mark.parametrize("frozen", [False, True])
@pytest.mark.parametrize("evidence", ["validation", "load"])
@pytest.mark.parametrize("damage", ["missing", "changed"])
def test_damaged_development_evidence_saves_integrity_stop(
    when: str, frozen: bool, evidence: str, damage: str, tmp_path: Path
) -> None:
    stage, freeze, registry = producer_stage(tmp_path)
    expected = hash_expectations()
    with registry.lock("one"):
        if frozen:
            expected["freeze_sha256"] = run.freeze_development(stage, freeze, tmp_path, registry)
        report = run.assemble_report("one", stage, None, expected, evidence_root=tmp_path,
            provenance={"package_file_hashes": freeze["package_file_hashes"],
                        "validation_evidence_hashes": freeze["validation_evidence_hashes"]})
        path = tmp_path / f"development/prime/{evidence}.json"
        trusted = cast(Record, freeze["validation_evidence_hashes"])[path.relative_to(tmp_path).as_posix()]
        if when == "rerender":
            digest = run.save_verified_report(report, tmp_path, registry)
        if damage == "missing":
            path.unlink()
        else:
            path.write_bytes(b"changed evidence\n")
        if when == "rerender":
            run.rerender_verified_report(tmp_path, registry, digest)
        else:
            run.save_verified_report(report, tmp_path, registry)
        saved = json.loads((tmp_path / "report.json").read_bytes())
        prime = saved["development"]["arms"][1]
        assert prime["state"] == "invalid" and prime["error_code"] == "INTEGRITY"
        assert prime["wikitext"] is not None and prime["arc"] is not None
        assert all(row["state"] == "complete" for row in saved["development"]["arms"] if row["name"] != "prime")
        assert saved["provenance"]["validation_evidence_hashes"][path.relative_to(tmp_path).as_posix()] == trusted
        assert saved["freeze_sha256"] == expected["freeze_sha256"]
        assert saved["exposure_sha256"] is None and not registry.records_dir.exists()
        html = (tmp_path / "report.html").read_text(encoding="utf-8")
        assert "INTEGRITY" in html
        assert "--run-id" in html and "FRESH_UNIQUE_RUN_ID" in html
        assert "--protocol-dir" in html and "--sealed-inputs-dir" in html



@pytest.mark.parametrize("when", ["initial", "rerender"])
@pytest.mark.parametrize("arm_name", ["original", "prime"])
@pytest.mark.parametrize("evidence", ["validation", "load"])
@pytest.mark.parametrize("damage", ["missing", "changed"])
def test_post_exposure_development_evidence_invalidates_dependent_confirmation(
    when: str, arm_name: str, evidence: str, damage: str, tmp_path: Path
) -> None:
    stage, freeze, registry = producer_stage(tmp_path)
    with registry.lock("one"):
        frozen_sha = run.freeze_development(stage, freeze, tmp_path, registry)
        run.expose_after_development(stage, freeze, tmp_path, registry, "one", frozen_sha)
        exposure_raw = (tmp_path / "exposure.json").read_bytes()
        wiki, arc = confirmation_audits()
        audit_sha, seal_sha = run.seal_confirmation_audit(tmp_path, registry, wiki, arc)
        expected = hash_expectations(frozen_sha, sha(exposure_raw), audit_sha, seal_sha)
        report = run.assemble_report("one", stage, copy.deepcopy(stage), expected,
            evidence_root=tmp_path, provenance={"package_file_hashes": freeze["package_file_hashes"],
                "validation_evidence_hashes": freeze["validation_evidence_hashes"]})
        index = ARMS.index(arm_name)
        independent = copy.deepcopy(cast(list[Record], cast(Record, report["confirmation"])["arms"]))
        path = tmp_path / f"development/{arm_name}/{evidence}.json"
        relative = path.relative_to(tmp_path).as_posix()
        trusted = cast(Record, freeze["validation_evidence_hashes"])[relative]
        if when == "rerender":
            digest = run.save_verified_report(report, tmp_path, registry)
        if damage == "missing":
            path.unlink()
        else:
            path.write_bytes(b"changed synthetic evidence\n")
        if when == "rerender":
            run.rerender_verified_report(tmp_path, registry, digest)
        else:
            run.save_verified_report(report, tmp_path, registry)
        saved = json.loads((tmp_path / "report.json").read_bytes())
        for stage_name in ("development", "confirmation"):
            affected = saved[stage_name]["arms"][index]
            assert affected["state"] == "invalid" and affected["error_code"] == "INTEGRITY"
            assert affected["comparison"] is None and affected["outcome"] == "invalid"
            assert any(reason["code"] == "INTEGRITY" for reason in affected["reasons"])
            assert saved[stage_name]["reason"] == "INTEGRITY"
            if evidence == "validation":
                assert affected["diagnostics"] is None
        for offset, row in enumerate(saved["confirmation"]["arms"]):
            assert row["wikitext"] == independent[offset]["wikitext"]
            assert row["arc"] == independent[offset]["arc"]
            assert row["sizes"] == independent[offset]["sizes"]
            if offset != index:
                assert row["state"] == "complete"
                if arm_name == "original":
                    assert row["comparison"] is None and row["error_code"] == "BASELINE_UNAVAILABLE"
                    assert row["outcome"] == "invalid"
                else:
                    assert row["error_code"] is None
        assert saved["provenance"]["validation_evidence_hashes"][relative] == trusted
        assert all(saved[key] == expected[key] for key in ("freeze_sha256", "exposure_sha256", "confirmation_inputs_sha256", "confirmation_audit_seal_sha256"))
        assert (tmp_path / "freeze.json").read_bytes() == canonical_json(freeze)
        assert (tmp_path / "exposure.json").read_bytes() == exposure_raw
        assert (registry.records_dir / "one.json").read_bytes() == exposure_raw
        assert "INTEGRITY" in (tmp_path / "report.html").read_text(encoding="utf-8")

def test_prepare_failed_audit_binds_produced_development_evidence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from quantlab import ErrorSection
    registry = authority(tmp_path)
    controller = object.__new__(run.PilotController)
    controller.project = tmp_path
    controller.run_dir = tmp_path / "run"
    controller.run_dir.mkdir()
    controller.run_id = "one"
    controller.provenance = {"package_file_hashes": {}, "validation_evidence_hashes": {}, "decoded_state_sha256_by_arm": {}}
    controller.validations = {}
    inventory: Record = {"tensors": [{"numel": 1, "target": True}]}
    def task(kind: str, stage: str, arm: str, **extra: object) -> Record:
        if kind == "source":
            return {"valid": True, "decoded_state_sha256": "a" * 64}
        assert kind == "audit"
        save(controller.run_dir / "development/audit/full/audits.json", {"wikitext": {}, "arc": None, "failures": ["PROTOCOL_INVALID PilotError arc"]})
        raise PilotError(ErrorCode.PROTOCOL_INVALID, ErrorSection.AUDIT)
    monkeypatch.setattr(controller, "_task", task)
    stage = controller._stage(inventory)
    assert controller._prepare(stage, inventory) is None
    audit_path = controller.run_dir / "development/audit/full/audits.json"
    assert cast(Record, controller.provenance["validation_evidence_hashes"])[audit_path.relative_to(controller.run_dir).as_posix()] == sha(audit_path.read_bytes())
    assert json.loads((controller.run_dir / "development-provenance.json").read_bytes()) == controller.provenance
    assert all(row["state"] == "invalid" for row in cast(list[Record], stage["arms"]))
    with registry.lock("one"):
        report = run.assemble_report("one", stage, None, hash_expectations(), evidence_root=controller.run_dir, provenance=controller.provenance)
        run.save_verified_report(report, controller.run_dir, registry)
    assert (controller.run_dir / "report.html").is_file()
    assert not registry.records_dir.exists()


@pytest.mark.skipif(os.name != "nt", reason="Windows sharing semantics")
@pytest.mark.parametrize("persistent", [False, True])
def test_worker_progress_held_reader_is_bounded(persistent: bool, tmp_path: Path) -> None:
    import threading
    import time
    progress = run.WorkerProgress(tmp_path, gpu=False)
    progress.flush()
    failures: list[BaseException] = []
    def publish() -> None:
        try:
            progress(1, 3, "validation")
        except BaseException as error:
            failures.append(error)
    started = time.monotonic()
    with (tmp_path / "worker-progress.json").open("rb"):
        thread = threading.Thread(target=publish)
        thread.start()
        if persistent:
            thread.join(timeout=3)
        else:
            time.sleep(0.2)
            assert thread.is_alive()
    thread.join(timeout=3)
    assert not thread.is_alive() and time.monotonic() - started < 4
    if persistent:
        assert len(failures) == 1 and isinstance(failures[0], PilotError)
        assert failures[0].code == ErrorCode.WORKER_EXIT
    else:
        assert failures == []
        assert json.loads((tmp_path / "worker-progress.json").read_bytes())["completed"] == 1


def test_monitor_transient_progress_read_keeps_healthy_child(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real_read = Path.read_bytes
    failures = 0
    def read(path: Path) -> bytes:
        nonlocal failures
        if path.name == "worker-progress.json" and failures < 2:
            failures += 1
            raise PermissionError("synthetic sharing overlap")
        return real_read(path)
    monkeypatch.setattr(Path, "read_bytes", read)
    source = str(Path(run.__file__).parent.parent)
    script = f"import sys,time; sys.path.insert(0,{source!r}); from quantlab.run import WorkerProgress; from pathlib import Path; p=WorkerProgress(Path.cwd(),gpu=False); p(1,1,'validation'); time.sleep(0.4)"
    progress = run.ProgressWriter(tmp_path, "one", "development", "prime", "worker.log")
    result = run.monitor_worker([sys.executable, "-I", "-c", script], tmp_path, progress, timeout_s=15)
    assert failures == 2 and result["error_code"] is None
    assert json.loads((tmp_path / "progress.json").read_bytes())["completed"] == 1


def test_monitor_stale_progress_is_terminal_without_another_callback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(run, "WORKER_FLUSH_BOUND_S", 0.4, raising=False)
    row = {"completed": 1, "total": 2, "peak_gpu_allocated_bytes": 0, "peak_gpu_reserved_bytes": 0}
    script = f"import json,time; from pathlib import Path; Path('worker-progress.json').write_text(json.dumps({row!r})+chr(10)); time.sleep(8)"
    progress = run.ProgressWriter(tmp_path, "one", "development", "prime", "worker.log")
    result = run.monitor_worker([sys.executable, "-I", "-c", script], tmp_path, progress, timeout_s=4)
    assert result["error_code"] == "WORKER_EXIT"
    assert json.loads((tmp_path / "progress.json").read_bytes())["elapsed_s"] < 2


def test_poll_failure_reaches_supervisor_during_no_callback(tmp_path: Path) -> None:
    source = str(Path(run.__file__).parent.parent)
    script = f"""import sys,time
sys.path.insert(0,{source!r})
from pathlib import Path
from quantlab import run
calls = 0
def allocated(device):
    global calls
    calls += 1
    if calls > 1: raise RuntimeError('synthetic private GPU error')
    return 0
run.torch.cuda.max_memory_allocated = allocated
run.torch.cuda.max_memory_reserved = lambda device: 0
Path('child-ready.monotonic').write_text(str(time.monotonic()), encoding='ascii')
with run.WorkerProgress(Path.cwd()):
    time.sleep(20)
"""
    progress = run.ProgressWriter(tmp_path, "one", "development", "prime", "worker.log")
    result = run.monitor_worker([sys.executable, "-I", "-c", script], tmp_path, progress, timeout_s=12)
    stopped = time.monotonic()
    assert result["error_code"] == "WORKER_EXIT"
    # Cold imports precede readiness; the whole attempt still has its 12-second cap.
    ready = float((tmp_path / "child-ready.monotonic").read_text(encoding="ascii"))
    assert 0 <= stopped - ready < 10
    saved = json.loads((tmp_path / "progress.json").read_bytes())
    assert (saved["state"], saved["error_code"]) == ("invalid", "WORKER_EXIT")
    error = run._read_worker_error(tmp_path / "worker-error.json")
    assert error.code == ErrorCode.WORKER_EXIT
    assert "synthetic private" not in (tmp_path / "progress.json").read_text(encoding="utf-8")
    import psutil
    assert not psutil.pid_exists(cast(int, result["pid"]))


def test_offline_worker_reports_verified_physical_tensor_sequence(tmp_path: Path) -> None:
    producer_stage(tmp_path)
    from quantlab.decoder import FixtureAuthority
    raw = (tmp_path / "inventory.json").read_bytes()
    trusted = FixtureAuthority(raw, sha(raw))
    directory = tmp_path / "offline"
    directory.mkdir()
    anchor = json.loads((tmp_path / "development/prime/validation.json").read_bytes())["decoded_state_sha256"]
    (tmp_path / "packages/original").rename(tmp_path / "source-unavailable")
    argv = run.offline_decoder_argv(tmp_path / "packages/prime", directory / "decode.json", anchor, _fixture_authority=trusted)
    # Observe real IPC publications in the launched standalone worker, without
    # importing quantlab or reading the unavailable source/cache in that child.
    prefix = """import os,json
from pathlib import Path
original_replace = os.replace
def observed_replace(source, target):
    original_replace(source, target)
    if Path(target).name == 'worker-progress.json':
        with Path('observed-counts.jsonl').open('ab') as out:
            out.write(Path(target).read_bytes())
os.replace = observed_replace
"""
    argv[-1] = prefix + argv[-1]
    progress = run.ProgressWriter(directory, "one", "development", "prime", "worker.log")
    result = run.monitor_worker(argv, directory, progress, timeout_s=90)
    assert result["error_code"] is None
    rows = [json.loads(line) for line in (directory / "observed-counts.jsonl").read_bytes().splitlines()]
    counts = sorted({(row["completed"], row["total"]) for row in rows if row["completed"] > 0})
    total = len(json.loads(raw)["tensors"])
    assert counts == [(i, total) for i in range(1, total + 1)]
    assert json.loads((directory / "decode.json").read_bytes())["repository_unavailable"] is True
    assert json.loads((directory / "progress.json").read_bytes())["completed"] == total


@pytest.mark.parametrize("kind", ["audit", "score"])
@pytest.mark.parametrize("drift", [False, True])
def test_confirmation_byte_guard_at_real_task_prelaunch_and_parse(
    kind: str, drift: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import pyarrow as pa  # type: ignore[import-untyped]
    import pyarrow.parquet as pq  # type: ignore[import-untyped]

    from quantlab import ErrorSection
    from quantlab.evaluate import audit_arc_tokenization
    from tests.test_evaluate import CharacterTokenizer, arc_item
    stage, frozen, registry = producer_stage(tmp_path)
    items = [arc_item(i) for i in range(2)]
    materialized = tmp_path / "confirmation-data"
    for name in ("arc", "wikitext"):
        (materialized / name).mkdir(parents=True)
    arc_path = materialized / "arc/test.parquet"
    wiki_path = materialized / "wikitext/test.parquet"
    pq.write_table(pa.Table.from_pylist(items), arc_path)
    pq.write_table(pa.Table.from_pylist([{"text": "synthetic wiki"}]), wiki_path)
    # Bind these synthetic fixture bytes through the existing authority record.
    (registry.sealed_dir / "arc.bin").write_bytes(arc_path.read_bytes())
    (registry.sealed_dir / "wikitext.bin").write_bytes(wiki_path.read_bytes())
    registry.input_hashes = {"arc_test": sha(arc_path.read_bytes()), "wikitext_test": sha(wiki_path.read_bytes())}
    registry.fingerprint = run._sha(canonical_json(registry.input_hashes))
    lock = tmp_path / "artifacts/environment/requirements.lock.txt"
    lock.parent.mkdir(parents=True)
    lock.write_bytes(b"fixture==1\n")
    frozen["environment_lock_hash"] = sha(lock.read_bytes())
    frozen["observed_runtime"] = {"packages": {"fixture": "1"}}
    frozen["settings"] = run.pilot_settings()
    controller = object.__new__(run.PilotController)
    controller.project = controller.run_dir = tmp_path
    controller.protocol = tmp_path
    controller.source = tmp_path / "packages/original"
    controller.inventory = tmp_path / "inventory.json"
    controller.sealed = registry.sealed_dir
    controller.authority = registry
    controller.run_id = "one"
    controller.budgets = {}
    controller.packages = {arm: tmp_path / "packages" / arm for arm in ARMS[1:]}
    controller.provenance = {key: value for key, value in frozen.items() if key not in {"schema_version", "run_id", "arms", "quality_limits"}}
    monkeypatch.setattr(run, "code_snapshot", lambda _: {key: frozen[key] for key in ("code_commit", "tracked_clean", "code_file_hashes")})
    monkeypatch.setattr(run, "protocol_snapshot", lambda _: {"protocol_hash": frozen["protocol_hash"]})
    monkeypatch.setattr(run, "observed_runtime", lambda: {"packages": {"fixture": "1"}})
    monkeypatch.setattr(run, "ExposureAuthority", lambda *args: registry)
    with registry.lock("one"):
        digest = run.freeze_development(stage, frozen, tmp_path, registry)
        run.expose_after_development(stage, frozen, tmp_path, registry, "one", digest)
        wiki, arc = confirmation_audits()
        audit_hash, seal_hash = (run.seal_confirmation_audit(tmp_path, registry, wiki, arc) if kind == "score" else (None, None))
        controller.expected = hash_expectations(digest, sha((tmp_path / "exposure.json").read_bytes()), audit_hash, seal_hash)
        before = audit_arc_tokenization(CharacterTokenizer(), items)
        if drift:
            items[0]["answerKey"] = "2" if items[0]["answerKey"] != "2" else "1"
            pq.write_table(pa.Table.from_pylist(items), arc_path)
            after = audit_arc_tokenization(CharacterTokenizer(), items)
            assert before["tokenization_sha256"] == after["tokenization_sha256"]
            assert before["item_order_sha256"] == after["item_order_sha256"]
            launched = False
            def popen(*args: object, **kwargs: object) -> object:
                nonlocal launched
                launched = True
                raise AssertionError("guard allowed changed copied bytes before launch")
            monkeypatch.setattr("quantlab.run.subprocess.Popen", popen)
            with pytest.raises(PilotError) as failure:
                controller._task(kind, "confirmation", "original", **controller._inputs("confirmation"), evidence_dir=str(tmp_path / "confirmation/original"))
            assert failure.value.code == ErrorCode.FREEZE_MISMATCH and failure.value.section == ErrorSection.EXPOSURE and not launched
        else:
            task: Record = {"project_root": str(tmp_path), "protocol_dir": str(tmp_path), "run_dir": str(tmp_path), "sealed_dir": str(registry.sealed_dir), "provenance": controller.provenance, "stage": "confirmation", "kind": kind, "expected_confirmation": controller.expected, "authority_lock_sha256": sha(registry.lock_path.read_bytes())}
            run.verify_current_provenance(task)
            task["authority_lock_sha256"] = "0" * 64
            with pytest.raises(PilotError) as lock_failure:
                run.verify_current_provenance(task)
            assert lock_failure.value.code == ErrorCode.FREEZE_MISMATCH
        # Independently hit the worker's immediate pre-parse check; no model work.
        task = {"kind": kind, "arm": "original", "stage": "confirmation", "run_dir": str(tmp_path), "work_dir": str(tmp_path / "parse-worker"), "source_dir": str(controller.source), "inventory_path": str(controller.inventory), "package_dir": str(controller.source), **controller._inputs("confirmation")}
        (tmp_path / "parse-worker").mkdir()
        parsed = False
        def parse(wiki: Path, arc: Path) -> tuple[list[str], list[Record]]:
            nonlocal parsed
            parsed = True
            raise PilotError(ErrorCode.COUNT, ErrorSection.AUDIT)
        monkeypatch.setattr(run, "_dataset_rows", parse)
        from quantlab.decoder import FixtureAuthority
        raw = controller.inventory.read_bytes()
        with pytest.raises(PilotError) as failure:
            run.perform_task(task, _fixture_authority=FixtureAuthority(raw, sha(raw)))
        assert parsed is (not drift)
        assert failure.value.code == (ErrorCode.FREEZE_MISMATCH if drift else ErrorCode.COUNT)


@pytest.mark.parametrize("code", [ErrorCode.INTEGRITY, ErrorCode.FREEZE_MISMATCH, ErrorCode.CONFIG, ErrorCode.COUNT])
@pytest.mark.parametrize("artifact", ["none", "seal", "failed", "lost-audit-hash", "unrecorded"])
def test_recorded_supervisor_stop_cannot_adopt_confirmation_evidence(code: ErrorCode, artifact: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    stage, frozen, registry = producer_stage(tmp_path)
    with registry.lock("one"):
        digest = run.freeze_development(stage, frozen, tmp_path, registry)
        run.expose_after_development(stage, frozen, tmp_path, registry, "one", digest)
        expected = hash_expectations(digest, sha((tmp_path / "exposure.json").read_bytes()))
        if artifact == "seal":
            wiki, arc = confirmation_audits()
            run.seal_confirmation_audit(tmp_path, registry, wiki, arc)
        elif artifact == "failed":
            save(tmp_path / "failed-audit.json", {"unexpected": True})
        elif artifact == "lost-audit-hash":
            wiki, arc = confirmation_audits()
            run.seal_confirmation_audit(tmp_path, registry, wiki, arc)
            (registry.records_dir / "one.audit.json").unlink()
        before = (tmp_path / "exposure.json").read_bytes()
        recorded = None if artifact == "unrecorded" else code
        if artifact in {"none", "lost-audit-hash"}:
            run.verify_confirmation_evidence(tmp_path, registry, expected, _recorded_interruption=recorded)
            if artifact == "lost-audit-hash":
                raw_incomplete = (tmp_path / "confirmation-inputs.json").read_bytes()
                report = run.assemble_report("one", stage, None, expected, report_error=code, evidence_root=tmp_path,
                    provenance={"package_file_hashes": frozen["package_file_hashes"], "validation_evidence_hashes": frozen["validation_evidence_hashes"]})
                run.save_verified_report(report, tmp_path, registry, recorded_interruption=recorded)
                saved = json.loads((tmp_path / "report.json").read_bytes())
                assert saved["confirmation_inputs_sha256"] is None
                assert all(row["state"] == "invalid" and row["wikitext"] is None and row["arc"] is None for row in saved["confirmation"]["arms"])
                assert (tmp_path / "confirmation-inputs.json").read_bytes() == raw_incomplete
                controller = object.__new__(run.PilotController)
                controller.authority = registry
                controller.run_dir = tmp_path
                controller.expected = expected
                controller.provenance = frozen
                def refuse_score(*args: object, **kwargs: object) -> Record:
                    raise AssertionError("unsealed raw audit reached scoring")
                monkeypatch.setattr(controller, "_task", refuse_score)
                pending = controller._stage(json.loads((tmp_path / "inventory.json").read_bytes()))
                controller._score_stage("confirmation", pending, {})
                assert all(row["state"] == "invalid" for row in cast(list[Record], pending["arms"]))
        else:
            with pytest.raises(PilotError) as failure:
                run.verify_confirmation_evidence(tmp_path, registry, expected, _recorded_interruption=recorded)
            assert failure.value.code == ErrorCode.FREEZE_MISMATCH
        assert before == (registry.records_dir / "one.json").read_bytes()
        assert expected["confirmation_inputs_sha256"] is None and expected["confirmation_audit_seal_sha256"] is None


def test_failed_smoke_never_rebinds_prior_development_audit_hash(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from quantlab import ErrorSection
    controller = object.__new__(run.PilotController)
    controller.project = controller.run_dir = tmp_path
    controller.run_id = "one"
    controller.provenance = {"validation_evidence_hashes": {}, "decoded_state_sha256_by_arm": {}}
    controller.validations = {}
    audit_path = tmp_path / "development/audit/full/audits.json"
    expected = ""
    def task(kind: str, stage: str, arm: str, **extra: object) -> Record:
        nonlocal expected
        if kind == "source":
            return {"valid": True, "decoded_state_sha256": "a" * 64}
        if kind == "audit":
            expected = save(audit_path, {"synthetic": "original audit"})
            return {"smoke": {}, "development": {}}
        assert kind == "smoke"
        audit_path.write_bytes(b"changed prior evidence\n")
        raise PilotError(ErrorCode.PROTOCOL_INVALID, ErrorSection.SMOKE)
    monkeypatch.setattr(controller, "_task", task)
    stage = controller._stage({"tensors": [{"numel": 1, "target": True}]})
    assert controller._prepare(stage, {"tensors": []}) is None
    assert cast(Record, controller.provenance["validation_evidence_hashes"])[audit_path.relative_to(tmp_path).as_posix()] == expected
    assert expected != sha(audit_path.read_bytes())



@pytest.mark.parametrize("code", [ErrorCode.CONFIG, ErrorCode.COUNT])
@pytest.mark.parametrize("damage", [None, "audit", "freeze", "exposure", "backref"])
def test_recorded_audit_failure_verifies_retained_unsealed_hashes(
    code: ErrorCode, damage: str | None, tmp_path: Path
) -> None:
    stage, frozen, registry = producer_stage(tmp_path)
    with registry.lock("one"):
        digest = run.freeze_development(stage, frozen, tmp_path, registry)
        run.expose_after_development(stage, frozen, tmp_path, registry, "one", digest)
        wiki, arc = confirmation_audits()
        audit_sha, _ = run.seal_confirmation_audit(tmp_path, registry, wiki, arc)
        (registry.records_dir / "one.audit.json").unlink()
        expected = hash_expectations(digest, sha((tmp_path / "exposure.json").read_bytes()), audit_sha)
        before = copy.deepcopy(expected)
        if damage == "backref":
            audit = json.loads((tmp_path / "confirmation-inputs.json").read_bytes())
            audit["freeze_sha256"] = "f" * 64
            expected["confirmation_inputs_sha256"] = save(tmp_path / "confirmation-inputs.json", audit)
        elif damage == "audit":
            audit = json.loads((tmp_path / "confirmation-inputs.json").read_bytes())
            audit["wikitext"]["row_count"] += 1
            save(tmp_path / "confirmation-inputs.json", audit)
        elif damage is not None:
            name = {"freeze": "freeze.json", "exposure": "exposure.json"}[damage]
            (tmp_path / name).write_bytes(b"changed synthetic authority evidence\n")
        if damage is None:
            report = run.assemble_report("one", stage, None, expected, report_error=code,
                evidence_root=tmp_path, provenance={"package_file_hashes": frozen["package_file_hashes"],
                    "validation_evidence_hashes": frozen["validation_evidence_hashes"]})
            report_sha = run.save_verified_report(report, tmp_path, registry, recorded_interruption=code)
            run.rerender_verified_report(tmp_path, registry, report_sha, recorded_interruption=code)
            saved = json.loads((tmp_path / "report.json").read_bytes())
            assert saved["confirmation_inputs_sha256"] == audit_sha
            assert all(row["state"] == "invalid" and row["error_code"] == code.value and row["wikitext"] is None and row["arc"] is None for row in saved["confirmation"]["arms"])
            assert expected == before
        else:
            with pytest.raises(PilotError) as failure:
                run.verify_confirmation_evidence(tmp_path, registry, expected, _recorded_interruption=code)
            assert failure.value.code == ErrorCode.FREEZE_MISMATCH
            assert not (tmp_path / "report.json").exists()

@pytest.mark.parametrize("failure", ["success", "worker-exit", "code", "protocol", "lock", "runtime", "input", "package", "evidence"])
def test_initialized_real_task_and_worker_entry_use_synthetic_fixture_only(
    failure: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts import prepare_inputs
    from tests.test_codec import fixture
    # The tiny committed fixture project lets code_snapshot run without a stub.
    for name in ["quantlab/a.py", "tests/a.py", "scripts/a.py", "pyproject.toml", "requirements.txt"]:
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.write_text("# synthetic fixture source\n", encoding="utf-8", newline="\n")
    for args in [["init", "-q"], ["add", "."], ["commit", "-q", "-m", "Synthetic worker fixture"]]:
        subprocess.run(["git", "-C", str(tmp_path), *args], check=True, capture_output=True)
    (tmp_path / "fixture").mkdir()
    source, trusted = fixture(tmp_path / "fixture", [[0x3F80, 0x3F00, 0]], duplicate=True)
    inventory = tmp_path / "artifacts/environment/source-inventory.json"
    inventory.parent.mkdir(parents=True)
    inventory.write_bytes(trusted.raw)
    lock = inventory.with_name("requirements.lock.txt")
    lock.write_text("fixture==1\n", encoding="utf-8")
    protocol = tmp_path / "protocol"
    protocol.mkdir()
    frozen_protocol = REAL_ROOT / ".review/four-version-pilot/input"
    for name in run.PROTOCOL_HASHES:
        (protocol / name).write_bytes((frozen_protocol / name).read_bytes())
    registry = authority(tmp_path)
    controller = object.__new__(run.PilotController)
    controller.project = tmp_path
    controller.run_dir = tmp_path / "artifacts/runs/one"
    controller.protocol = protocol
    controller.sealed = registry.sealed_dir
    controller.authority = registry
    controller.run_id = "one"
    controller.source = source
    controller.inventory = inventory
    controller.packages = {arm: controller.run_dir / "packages" / arm for arm in ARMS[1:]}
    controller.budgets = {}
    monkeypatch.setattr(prepare_inputs, "public_inputs", lambda: [])
    monkeypatch.setattr(run, "REFERENCE_HASHES", {})
    monkeypatch.setattr(run, "TRUSTED_INVENTORY_SHA256", trusted.sha256)
    monkeypatch.setattr(run, "observed_runtime", lambda: {"packages": {"fixture": "1"}})
    with registry.lock("one"):
        initialized = controller._initialize()
        assert initialized == json.loads(trusted.raw)
        assert controller.provenance["tracked_clean"] is True
        # Keep the actual _task monitor/prelaunch guard, worker_entry, independent
        # child guard, perform_task and evidence writes. Only resource/runtime
        # observations and the existing in-process fixture authority are injected.
        monitor = run.monitor_worker
        code_root = str(Path(run.__file__).parent.parent)
        def launch(argv: list[str], cwd: Path, progress: run.ProgressWriter, **kwargs: object) -> Record:
            child = list(argv)
            child[-2] = f"""import sys,json
sys.path.insert(0,{code_root!r})
from pathlib import Path
from quantlab import run
from quantlab.decoder import FixtureAuthority
run.observed_runtime = lambda: {{'packages': {{'fixture':'1'}}}}
run.preflight_resources = lambda: {{'synthetic_fixture': True}}
actual = run.perform_task
def synthetic(task):
    raw = Path(task['inventory_path']).read_bytes()
    return actual(task, _fixture_authority=FixtureAuthority(raw, run._sha(raw)))
run.perform_task = synthetic
run.worker_entry(sys.argv[1])
"""
            return monitor(child, cwd, progress, **kwargs)  # type: ignore[arg-type]
        monkeypatch.setattr(run, "monitor_worker", launch)
        if failure not in {"success", "worker-exit"}:
            if failure == "code":
                (tmp_path / "quantlab/a.py").write_bytes(b"changed tracked source")
            elif failure == "protocol":
                (protocol / "PLAN.md").write_bytes(b"changed frozen protocol")
            elif failure == "lock":
                lock.write_bytes(b"fixture==2\n")
            elif failure == "runtime":
                monkeypatch.setattr(run, "observed_runtime", lambda: {"packages": {"fixture": "2"}})
            elif failure == "input":
                inventory.write_bytes(inventory.read_bytes() + b" ")
            elif failure == "package":
                path = tmp_path / "synthetic-package.bin"
                expected = save(path, {"synthetic": True})
                cast(Record, controller.provenance["package_file_hashes"])["original"] = {"synthetic-package.bin": expected}
                path.write_bytes(b"changed package")
            else:
                path = controller.run_dir / "validation.json"
                expected = save(path, {"synthetic": True})
                cast(Record, controller.provenance["validation_evidence_hashes"])["validation.json"] = expected
                path.write_bytes(b"changed validation")
            with pytest.raises(PilotError) as error:
                controller._task("source", "development", "original")
            assert error.value.code == (ErrorCode.CONFIG if failure == "code" else ErrorCode.FREEZE_MISMATCH)
            assert not (controller.run_dir / "development/original/workers/source/worker.log").exists()
            return
        if failure == "worker-exit":
            with pytest.raises(PilotError) as error:
                controller._task("synthetic-unknown-operation", "development", "original")
            assert error.value.code == ErrorCode.WORKER_EXIT
            directory = controller.run_dir / "development/original/workers/synthetic-unknown-operation"
            assert run._read_worker_error(directory / "worker-error.json").code == ErrorCode.WORKER_EXIT
            assert not (directory / "result.json").exists()
        else:
            result = controller._task("source", "development", "original")
            assert result["valid"] is True and result["decoded_state_sha256"]
            directory = controller.run_dir / "development/original/workers/source"
            assert json.loads((directory / "resources.json").read_bytes()) == {"synthetic_fixture": True}
            assert json.loads((directory / "worker-progress.json").read_bytes())["completed"] == len(cast(list[Record], initialized["tensors"]))
            assert not (directory / "worker-error.json").exists()
        saved_task = json.loads((directory / "task.json").read_bytes())
        assert saved_task["provenance"] == controller.provenance
        assert saved_task["work_dir"] == str(directory)


@pytest.mark.parametrize("raw", [b"{malformed json}\n", b'{"completed":0,"total":0}'])
def test_actual_worker_malformed_progress_json_is_terminal(raw: bytes, tmp_path: Path) -> None:
    script = f"import time; from pathlib import Path; Path('worker-progress.json').write_bytes({raw!r}); time.sleep(8)"
    progress = run.ProgressWriter(tmp_path, "one", "development", "prime", "worker.log")
    result = run.monitor_worker([sys.executable, "-I", "-c", script], tmp_path, progress, timeout_s=3)
    assert result["error_code"] == "INTEGRITY"
    saved = json.loads((tmp_path / "progress.json").read_bytes())
    assert saved["state"] == "invalid" and saved["error_code"] == "INTEGRITY"
    assert saved["elapsed_s"] < 2


@pytest.mark.parametrize("first_sample", [True, False])
def test_monitor_startup_silence_uses_worker_timeout(first_sample: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(run, "WORKER_FLUSH_BOUND_S", 0.2)
    row = {"completed": 1, "total": 1, "peak_gpu_allocated_bytes": 0, "peak_gpu_reserved_bytes": 0}
    publish = f"Path('worker-progress.json').write_text(json.dumps({row!r})+chr(10))" if first_sample else "time.sleep(5)"
    script = f"import time,json; from pathlib import Path; time.sleep(0.6); {publish}"
    progress = run.ProgressWriter(tmp_path, "one", "development", "prime", "worker.log")
    result = run.monitor_worker([sys.executable, "-I", "-c", script], tmp_path, progress, timeout_s=1.5)
    assert result["error_code"] == (None if first_sample else "TIMEOUT")
    saved = json.loads((tmp_path / "progress.json").read_bytes())
    assert saved["completed"] == (1 if first_sample else 0)
    assert saved["state"] == ("complete" if first_sample else "invalid")


@pytest.mark.skipif(os.name != "nt", reason="Windows sharing semantics")
@pytest.mark.parametrize("persistent", [False, True])
@pytest.mark.parametrize("when", ["startup", "running"])
def test_actual_monitor_supervisor_progress_held_reader(persistent: bool, when: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import threading
    import time

    from quantlab import ErrorSection
    progress = run.ProgressWriter(tmp_path, "one", "development", "prime", "worker.log")
    progress.update()
    ready = threading.Event()
    release = threading.Event()
    observed: list[str] = []
    reader_errors: list[Exception] = []
    replace = os.replace
    def observed_replace(source: str | Path, target: str | Path) -> None:
        try:
            replace(source, target)
        except PermissionError:
            if Path(target).name == "progress.json":
                observed.append("sharing")
            raise
    monkeypatch.setattr(os, "replace", observed_replace)
    def hold() -> None:
        try:
            if when == "running":
                until = time.monotonic() + 3
                while not (tmp_path / "worker-progress.json").exists():
                    assert time.monotonic() < until
                    time.sleep(0.01)
            with _fixture_io(lambda: (tmp_path / "progress.json").open("rb")):
                ready.set()
                if not persistent and when == "running":
                    time.sleep(0.2)
                    release.set()
                release.wait(timeout=1.5 if persistent and when == "running" else 4)
        except Exception as error:
            reader_errors.append(error)
    reader = threading.Thread(target=hold)
    timer = threading.Timer(0.2, release.set)
    reader.start()
    try:
        if when == "startup":
            assert ready.wait(timeout=2)
        if not persistent and when == "startup":
            timer.start()
        started = time.monotonic()
        row = {"completed": 1, "total": 1, "peak_gpu_allocated_bytes": 0, "peak_gpu_reserved_bytes": 0}
        script = f"import time,json; from pathlib import Path; time.sleep(0.1); Path('worker-progress.json').write_text(json.dumps({row!r})+chr(10)); time.sleep({4 if persistent else 0.8})"
        if persistent and when == "startup":
            with pytest.raises(PilotError) as caught:
                run.monitor_worker([sys.executable, "-I", "-c", script], tmp_path, progress, timeout_s=3)
            assert caught.value.code == ErrorCode.INTEGRITY and caught.value.section == ErrorSection.WORKER
            assert not (tmp_path / "worker.log").exists()
        else:
            result = run.monitor_worker([sys.executable, "-I", "-c", script], tmp_path, progress, timeout_s=3)
            assert ready.is_set()
            assert result["error_code"] == ("INTEGRITY" if persistent else None)
            assert json.loads((tmp_path / "progress.json").read_bytes())["state"] == ("invalid" if persistent else "complete")
        assert observed and time.monotonic() - started < 3
    finally:
        release.set()
        reader.join(timeout=2)
        if not persistent and when == "startup" and timer.ident is not None:
            timer.join(timeout=2)
        if reader_errors:
            raise reader_errors[0]
    assert not reader.is_alive()


@pytest.mark.parametrize("timing", ["early", "partial", "poll-first", "main-first", "exit-before-read"])
def test_actual_task_worker_error_publication_preserves_identity(timing: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from quantlab import ErrorSection
    controller = object.__new__(run.PilotController)
    controller.project = controller.protocol = controller.sealed = controller.source = tmp_path
    controller.run_dir = tmp_path / "run"
    controller.run_id = "one"
    controller.inventory = tmp_path / "inventory.json"
    controller.provenance = {}
    controller.packages = {}
    controller.budgets = {}
    monkeypatch.setattr(run, "verify_current_provenance", lambda task: None)
    monitor = run.monitor_worker
    monitoring = False
    actual_exists = Path.exists
    def exists(path: Path) -> bool:
        return False if timing == "exit-before-read" and monitoring and path.name == "worker-error.json" else actual_exists(path)
    monkeypatch.setattr(Path, "exists", exists)
    code_root = str(Path(run.__file__).parent.parent)
    def launch(argv: list[str], cwd: Path, progress: run.ProgressWriter, **kwargs: object) -> Record:
        nonlocal monitoring
        child = list(argv)
        child[-2] = f"""import sys,time,os
sys.path.insert(0,{code_root!r})
from pathlib import Path
from quantlab import run,ErrorCode,ErrorSection,PilotError
run.deterministic_settings = lambda: None
run.verify_current_provenance = lambda task: None
run.preflight_resources = lambda: {{'synthetic': True}}
timing = {timing!r}
if timing == 'partial':
    original_open = Path.open
    class SlowStream:
        def __init__(self, stream): self.stream = stream
        def __enter__(self): self.stream.__enter__(); return self
        def __exit__(self,*args): return self.stream.__exit__(*args)
        def write(self, raw):
            self.stream.write(raw[:1]); self.stream.flush(); os.fsync(self.stream.fileno()); time.sleep(0.35)
            return self.stream.write(raw[1:])
        def flush(self): return self.stream.flush()
        def fileno(self): return self.stream.fileno()
    def opened(path,*args,**kwargs):
        stream = original_open(path,*args,**kwargs)
        return SlowStream(stream) if path.name.startswith('worker-error.json') and args and args[0] in {{'wb','xb'}} else stream
    Path.open = opened

def work(task):
    directory = Path(task['work_dir'])
    if timing == 'poll-first':
        progress = run.WorkerProgress(directory,gpu=False)
        def broken(): raise PilotError(ErrorCode.FREEZE_MISMATCH,ErrorSection.SETUP,indices=[17])
        progress.flush = broken
        progress._poll()
        raise PilotError(ErrorCode.CONFIG,ErrorSection.LOAD,indices=[23])
    if timing == 'main-first':
        # worker_entry publishes the main error. Its traceback hook then runs
        # the actual poll error publisher, proving late publication cannot replace it.
        original_print = run.traceback.print_exc
        def printed(*args,**kwargs):
            run.traceback.print_exc = original_print
            progress = run.WorkerProgress(directory,gpu=False)
            progress.stop.wait = lambda seconds: False
            def broken(): raise PilotError(ErrorCode.FREEZE_MISMATCH,ErrorSection.SETUP,indices=[17])
            progress.flush = broken
            progress._poll()
            return original_print(*args,**kwargs)
        run.traceback.print_exc = printed
    raise PilotError(ErrorCode.CONFIG,ErrorSection.LOAD,indices=[23])
run.perform_task = work
run.worker_entry(sys.argv[1])
"""
        monitoring = True
        try:
            return monitor(child, cwd, progress, **kwargs)  # type: ignore[arg-type]
        finally:
            monitoring = False
    monkeypatch.setattr(run, "monitor_worker", launch)
    with pytest.raises(PilotError) as caught:
        controller._task("synthetic-error", "development", "original")
    expected = (ErrorCode.FREEZE_MISMATCH, ErrorSection.SETUP, (17,)) if timing == "poll-first" else (ErrorCode.CONFIG, ErrorSection.LOAD, (23,))
    assert (caught.value.code, caught.value.section, caught.value.indices) == expected
    path = controller.run_dir / "development/original/workers/synthetic-error/worker-error.json"
    record = run._read_worker_error(path)
    assert (record.code, record.section, record.indices) == expected
    assert not path.with_name("result.json").exists()
    assert json.loads(path.with_name("progress.json").read_bytes())["error_code"] == expected[0].value


class _GuardedGpuEnvironment(dict[str, str]):
    def __getitem__(self, key: str) -> str:
        assert key.upper() in {"PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "COMSPEC"}, key
        return super().__getitem__(key)


def _gpu_inherited() -> _GuardedGpuEnvironment:
    return _GuardedGpuEnvironment({
        "Path": "synthetic-path", "SystemRoot": "synthetic-root", "WINDIR": "synthetic-windir",
        "TEMP": "synthetic-temp", "TMP": "synthetic-tmp", "COMSPEC": "synthetic-comspec",
        "PROGRAMFILES": "hostile-folder", "programw6432": "hostile-folder",
        "HF_TOKEN": "synthetic-secret", "USERPROFILE": "synthetic-home",
        "HTTPS_PROXY": "synthetic-proxy", "HF_ENDPOINT": "synthetic-endpoint",
        "PYTHONPATH": "synthetic-override", "PIP_INDEX_URL": "synthetic-index",
    })


def _fake_gpu_folder(monkeypatch: pytest.MonkeyPatch, result: int = 0, folder: str = "C:/Program Files") -> list[bool]:
    import ctypes
    from types import SimpleNamespace

    buffer = ctypes.create_unicode_buffer(folder)
    freed: list[bool] = []
    def lookup(identifier: object, flags: int, token: object, pointer: object) -> int:
        assert ctypes.string_at(cast(ctypes.c_void_p, identifier), 16) == bytes.fromhex("b6635e90bfc14e49b29c65b732d3d21a")
        assert flags == 0 and token is None
        ctypes.cast(cast(ctypes.c_void_p, pointer), ctypes.POINTER(ctypes.c_wchar_p))[0] = ctypes.cast(buffer, ctypes.c_wchar_p)
        return result
    def free(pointer: object) -> None:
        freed.append(bool(pointer))
    def library(name: str) -> SimpleNamespace:
        assert name in {"shell32", "ole32"}
        return SimpleNamespace(SHGetKnownFolderPath=lookup, CoTaskMemFree=free)
    monkeypatch.setattr(ctypes, "WinDLL", library, raising=False)
    return freed


def test_gpu_metadata_environment_excludes_hostile_values_without_reading(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    monkeypatch.setattr(run, "os", SimpleNamespace(name="nt"))
    freed = _fake_gpu_folder(monkeypatch)
    assert run.gpu_metadata_environment(_gpu_inherited()) == {
        "PATH": "synthetic-path", "SystemRoot": "synthetic-root", "WINDIR": "synthetic-windir",
        "TEMP": "synthetic-temp", "TMP": "synthetic-tmp", "COMSPEC": "synthetic-comspec",
        "PROGRAMFILES": "C:/Program Files",
    }
    assert freed == [True]


@pytest.mark.parametrize(("result", "folder"), [(-1, "C:/Program Files"), (1, "C:/Program Files"), (0, ""), (0, "relative")])
def test_gpu_metadata_native_folder_lookup_fails_closed(result: int, folder: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    monkeypatch.setattr(run, "os", SimpleNamespace(name="nt"))
    freed = _fake_gpu_folder(monkeypatch, result, folder)
    with pytest.raises(OSError):
        run.gpu_metadata_environment(_gpu_inherited())
    assert freed == [True]


def test_gpu_metadata_non_windows_preserves_minimal_os_inputs(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    monkeypatch.setattr(run, "os", SimpleNamespace(name="posix"))
    assert run.gpu_metadata_environment(_gpu_inherited()) == {
        "PATH": "synthetic-path", "SystemRoot": "synthetic-root", "WINDIR": "synthetic-windir",
        "TEMP": "synthetic-temp", "TMP": "synthetic-tmp", "COMSPEC": "synthetic-comspec",
    }


def test_model_decoder_worker_environment_retains_exact_allowlist(tmp_path: Path) -> None:
    environment = run.worker_environment(_gpu_inherited(), tmp_path)
    assert set(environment) == {
        "PATH", "SystemRoot", "WINDIR", "TEMP", "TMP", "COMSPEC", "PYTHONDONTWRITEBYTECODE",
        "PYTHONNOUSERSITE", "PYTHONUTF8", "PYTHONIOENCODING", "PYTHONHASHSEED", "HF_HUB_OFFLINE",
        "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE", "HF_HUB_DISABLE_IMPLICIT_TOKEN",
        "HF_HUB_DISABLE_TELEMETRY", "DO_NOT_TRACK", "HF_HOME", "TORCH_HOME", "NETRC",
        "PIP_CONFIG_FILE", "PIP_NO_INPUT", "PIP_DISABLE_PIP_VERSION_CHECK", "CUBLAS_WORKSPACE_CONFIG",
    }
    assert (tmp_path / "empty.netrc").read_bytes() == b""


@pytest.mark.parametrize("consumer", ["driver", "memory"])
@pytest.mark.parametrize("failure", ["none", "utility", "native"])
def test_gpu_metadata_consumers_preserve_required_and_optional_failure_scope(consumer: str, failure: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    import torch

    monkeypatch.setattr(run, "os", SimpleNamespace(name="nt", environ=_gpu_inherited()))
    _fake_gpu_folder(monkeypatch, -1 if failure == "native" else 0)
    monkeypatch.setattr("importlib.metadata.distributions", lambda: [])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: SimpleNamespace(name="synthetic GPU", total_memory=16 * 2**30))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (9 * 2**30, 16 * 2**30))
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda *a: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda *a: None)
    monkeypatch.setattr("psutil.virtual_memory", lambda: SimpleNamespace(total=64 * 2**30, available=20 * 2**30))
    def query(argv: list[str], **kwargs: object) -> bytes:
        environment = cast(dict[str, str], kwargs.get("env"))
        assert environment is not None, "GPU utility inherited its parent environment"
        assert set(environment) == {"PATH", "SystemRoot", "WINDIR", "TEMP", "TMP", "COMSPEC", "PROGRAMFILES"}
        assert environment["PROGRAMFILES"] == "C:/Program Files"
        assert kwargs["timeout"] == 10 and kwargs["stderr"] == subprocess.PIPE
        if failure == "utility":
            raise subprocess.CalledProcessError(255, argv)
        return b"596.52\n" if "--query-gpu=driver_version" in argv else b"7\n"
    monkeypatch.setattr(subprocess, "check_output", query)
    if consumer == "driver" and failure != "none":
        with pytest.raises(PilotError) as error:
            run.observed_runtime()
        assert error.value.code == ErrorCode.CONFIG and error.value.section.value == "setup"
    elif consumer == "driver":
        actual = run.observed_runtime()
        assert actual["driver_version"] == "596.52"
        assert set(actual) == {"python", "packages", "torch", "cuda", "cudnn", "gpu_name", "gpu_total_memory_bytes", "driver_version", "os_family"}
    else:
        actual = run.preflight_resources()
        assert actual["nvidia_smi_used_bytes"] == (7 * 2**20 if failure == "none" else None)
        assert set(actual) == {"ram_total_bytes", "ram_available_bytes", "gpu_total_bytes", "gpu_free_bytes", "allocator_fraction", "nvidia_smi_used_bytes"}


@pytest.mark.parametrize("failure", ["none", "driver", "memory", "native"])
def test_standalone_decoder_gpu_metadata_without_repository_imports(failure: str, tmp_path: Path) -> None:
    expected: Record = {"python": ".".join(str(v) for v in sys.version_info[:3]), "packages": {}, "torch": "synthetic", "cuda": "synthetic", "cudnn": "synthetic", "gpu_name": "synthetic GPU", "gpu_total_memory_bytes": 16 * 2**30, "driver_version": "596.52", "os_family": "nt"}
    prefix = f'''import builtins, ctypes, importlib.metadata, os, pathlib, subprocess, sys
from types import SimpleNamespace
failure = {failure!r}
original_import = builtins.__import__
def guarded_import(name, *args, **kwargs):
    if name.startswith("quantlab"): raise AssertionError("Repository import forbidden")
    return original_import(name, *args, **kwargs)
builtins.__import__ = guarded_import
class GuardedEnvironment(dict):
    def __getitem__(self, name):
        assert name.upper() in {{"PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "COMSPEC"}}
        return super().__getitem__(name)
environment = GuardedEnvironment({{name: os.environ[name] for name in os.environ if name.upper() in {{"PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "COMSPEC"}}}})
environment.update({{"PROGRAMFILES":"hostile", "HF_TOKEN":"synthetic-secret", "PYTHONPATH":"synthetic-override"}})
sys.modules["os"] = SimpleNamespace(name="nt", environ=environment, fsync=os.fsync)
importlib.metadata.distributions = lambda: []
noop = lambda *args, **kwargs: None
sys.modules["torch"] = SimpleNamespace(__version__="synthetic", version=SimpleNamespace(cuda="synthetic"), cuda=SimpleNamespace(get_device_properties=lambda _: SimpleNamespace(name="synthetic GPU", total_memory=16*2**30), mem_get_info=lambda: (9*2**30,16*2**30), set_per_process_memory_fraction=noop, reset_peak_memory_stats=noop), backends=SimpleNamespace(cudnn=SimpleNamespace(version=lambda: "synthetic"), cuda=SimpleNamespace(matmul=SimpleNamespace())), manual_seed=noop, use_deterministic_algorithms=noop)
sys.modules["numpy"] = SimpleNamespace(random=SimpleNamespace(seed=noop))
sys.modules["psutil"] = SimpleNamespace(virtual_memory=lambda: SimpleNamespace(total=64*2**30, available=20*2**30))
buffer = ctypes.create_unicode_buffer("C:/Program Files")
def lookup(identifier, flags, token, pointer):
    assert ctypes.string_at(identifier,16) == bytes.fromhex("b6635e90bfc14e49b29c65b732d3d21a")
    ctypes.cast(pointer,ctypes.POINTER(ctypes.c_wchar_p))[0] = ctypes.cast(buffer,ctypes.c_wchar_p)
    return -1 if failure == "native" else 0
def release_native(pointer): pass
ctypes.WinDLL = lambda name: SimpleNamespace(SHGetKnownFolderPath=lookup, CoTaskMemFree=release_native)
def query(argv, **kwargs):
    env = kwargs.get("env")
    assert env is not None, "GPU utility inherited parent environment"
    assert set(env) == {{"PATH", "SystemRoot", "WINDIR", "TEMP", "TMP", "COMSPEC", "PROGRAMFILES"}}
    assert env["PROGRAMFILES"] == "C:/Program Files"
    assert kwargs["timeout"] == 10 and kwargs["stderr"] == subprocess.PIPE
    driver = "--query-gpu=driver_version" in argv
    if failure == ("driver" if driver else "memory"): raise subprocess.CalledProcessError(255, argv)
    return b"596.52\\n" if driver else b"7\\n"
subprocess.check_output = query
'''
    script = tmp_path / "standalone.py"
    script.write_text(prefix + run.offline_worker_bootstrap(tmp_path, expected), encoding="utf-8", newline="\n")
    environment = run.worker_environment(os.environ, tmp_path)
    result = subprocess.run([sys.executable, "-I", str(script)], cwd=tmp_path, env=environment, capture_output=True, text=True, timeout=30)
    if failure in {"driver", "native"}:
        assert result.returncode != 0
        assert ("CalledProcessError" if failure == "driver" else "Windows public Program Files lookup failed") in result.stderr
        assert run._read_worker_error(tmp_path / "decode-error.json").code == ErrorCode.WORKER_EXIT
        assert not (tmp_path / "resources.json").exists()
    else:
        assert result.returncode == 0, result.stderr
        resources = json.loads((tmp_path / "resources.json").read_bytes())
        assert resources["nvidia_smi_used_bytes"] == (None if failure == "memory" else 7 * 2**20)
        assert not (tmp_path / "decode-error.json").exists()



def _synthetic_worker_family_script(mode: str) -> str:
    """A small actual process family; it never imports the pilot or model stack."""
    payload = f"""import json,os,time,psutil
from pathlib import Path
process = psutil.Process()
Path('payload.tmp').write_text(json.dumps({{'pid':os.getpid(),'create_time':process.create_time(),'rss':process.memory_info().rss}}))
os.replace('payload.tmp','payload.json')
row = {{'completed':3,'total':7,'peak_gpu_allocated_bytes':0,'peak_gpu_reserved_bytes':0}}
if {mode!r} != 'malformed':
    Path('worker-progress.json').write_text(json.dumps(row)+chr(10))
allocation = bytearray(64*2**20)
Path('allocation.json').write_text(json.dumps({{'pid':os.getpid(),'create_time':process.create_time(),'rss':process.memory_info().rss}}))
Path('allocation-ready').touch()
if {mode!r} == 'error':
    Path('worker-error.json').write_text(json.dumps({{'code':'CONFIG','section':'load','indices':[23]}})+chr(10))
elif {mode!r} == 'malformed':
    Path('worker-progress.json').write_text('{{bad json}}')
time.sleep(0.15 if {mode!r} == 'success' else 8)
"""
    return f"""import json,os,psutil,subprocess,sys,time
from pathlib import Path
process = psutil.Process()
Path('parent.json').write_text(json.dumps({{'pid':os.getpid(),'create_time':process.create_time()}}))
payload = subprocess.Popen([sys.executable,'-I','-c',{payload!r}])
if {mode!r} == 'orphan':
    until = time.monotonic()+3
    while not Path('allocation-ready').exists():
        if time.monotonic()>until: raise RuntimeError('Synthetic payload did not start')
        time.sleep(0.01)
else:
    raise SystemExit(payload.wait())
"""


def _fixture_family_survivors(directory: Path, *, cleanup: bool = False) -> list[int]:
    import psutil

    survivors: list[int] = []
    for name in ('parent.json', 'payload.json'):
        path = directory / name
        if not path.exists():
            continue
        row = json.loads(path.read_bytes())
        try:
            process = psutil.Process(row['pid'])
            if process.create_time() != row['create_time'] or not process.is_running():
                continue
            survivors.append(process.pid)
            if cleanup:
                family = [process, *process.children(recursive=True)]
                for member in reversed(family):
                    try:
                        if member.is_running():
                            member.kill()
                    except psutil.NoSuchProcess:
                        pass
                psutil.wait_procs(family, timeout=3)
        except psutil.NoSuchProcess:
            pass
    return survivors


@pytest.mark.parametrize(('mode', 'expected'), [
    ('cap', 'RESOURCE_CAP'), ('timeout', 'TIMEOUT'), ('error', 'CONFIG'),
    ('malformed', 'INTEGRITY'), ('orphan', 'WORKER_EXIT'), ('success', None),
])
def test_actual_worker_family_memory_and_terminal_ownership(mode: str, expected: str | None, tmp_path: Path) -> None:
    # Single-process sampling and launcher-only kills both break this boundary.
    progress = run.ProgressWriter(tmp_path, 'family', 'development', 'prime', 'worker.log')
    try:
        result = run.monitor_worker(
            [sys.executable, '-I', '-c', _synthetic_worker_family_script(mode)], tmp_path, progress,
            timeout_s=1 if mode == 'timeout' else 4,
            rss_cap_bytes=96*2**20 if mode == 'cap' else 40*2**30,
        )
        saved = json.loads((tmp_path/'progress.json').read_bytes())
        payload_path = tmp_path/('allocation.json' if (tmp_path/'allocation-ready').exists() else 'payload.json')
        payload = json.loads(payload_path.read_bytes())
        survivors = _fixture_family_survivors(tmp_path)
        print(json.dumps({'synthetic_actual_process_family': mode, 'status':result,
                          'progress':saved, 'payload':payload, 'survivors':survivors}))
        assert result['error_code'] == expected
        assert saved['state'] == ('complete' if expected is None else 'invalid')
        assert saved['peak_rss_bytes'] >= payload['rss']
        assert saved['peak_rss_bytes'] > 96*2**20 if mode == 'cap' else payload['rss'] >= 64*2**20
        assert (saved['completed'], saved['total']) == ((0, 0) if mode == 'malformed' else (3, 7))
        assert survivors == []
        assert saved['elapsed_s'] < 5
        if mode == 'error':
            failure = run._read_worker_error(tmp_path/'worker-error.json')
            assert (failure.code, failure.section.value, failure.indices) == (ErrorCode.CONFIG, 'load', (23,))
    finally:
        _fixture_family_survivors(tmp_path, cleanup=True)



@pytest.mark.parametrize(('rss', 'peaks', 'expected'), [((80, 100), (200, 250), 250), ((160, 160), (200, 250), 320)])
def test_family_rss_uses_live_sum_and_largest_individual_peak(rss: tuple[int, int], peaks: tuple[int, int], expected: int, monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    family = object.__new__(run._OwnedWorkerFamily)
    processes = [SimpleNamespace(is_running=lambda: True, memory_info=lambda value=value, peak=peak: SimpleNamespace(rss=value, peak_wset=peak)) for value, peak in zip(rss, peaks, strict=True)]
    monkeypatch.setattr(family, '_live', lambda: processes)
    assert family.sample_rss() == expected


@pytest.mark.parametrize('alive', [False, True])
def test_family_memory_exit_race_distinguishes_unobservable_alive_process(alive: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    import psutil

    def missing() -> object:
        raise psutil.NoSuchProcess(123)
    family = object.__new__(run._OwnedWorkerFamily)
    process = SimpleNamespace(memory_info=missing, is_running=lambda: alive)
    monkeypatch.setattr(family, '_live', lambda: [process])
    if alive:
        with pytest.raises(psutil.NoSuchProcess):
            family.sample_rss()
    else:
        assert family.sample_rss() == 0


def test_family_rejects_pid_reuse_during_job_identity_capture(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    checks = iter([True, False])
    family = object.__new__(run._OwnedWorkerFamily)
    family.child = None
    family.members = {}
    family.job = cast(run._WindowsWorkerJob, SimpleNamespace(pids=lambda: [os.getpid()], contains=lambda pid: next(checks)))
    # The unrelated current process must never contribute to this worker's RSS.
    assert family.sample_rss() == 0


@pytest.mark.parametrize('failure', ['denied', 'missing-alive'])
def test_actual_worker_family_unobservable_payload_is_invalid_and_stopped(failure: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import psutil

    memory_info = psutil.Process.memory_info
    def unavailable(process: psutil.Process) -> object:
        path = tmp_path/'payload.json'
        if path.exists() and progress.row['completed'] == 3:
            row = json.loads(path.read_bytes())
            if process.pid == row['pid']:
                raise (psutil.AccessDenied(process.pid) if failure == 'denied' else psutil.NoSuchProcess(process.pid))
        return memory_info(process)
    monkeypatch.setattr(psutil.Process, 'memory_info', unavailable)
    progress = run.ProgressWriter(tmp_path, 'family', 'development', 'prime', 'worker.log')
    try:
        result = run.monitor_worker([sys.executable, '-I', '-c', _synthetic_worker_family_script('timeout')], tmp_path, progress, timeout_s=2)
        assert result['error_code'] == 'WORKER_EXIT'
        saved = json.loads((tmp_path/'progress.json').read_bytes())
        assert saved['state'] == 'invalid' and saved['peak_rss_bytes'] > 0
        assert (saved['completed'], saved['total']) == (3, 7)
        assert _fixture_family_survivors(tmp_path) == []
        assert ('AccessDenied' if failure == 'denied' else 'NoSuchProcess') in (tmp_path/'worker.log').read_text('utf-8')
    finally:
        _fixture_family_survivors(tmp_path, cleanup=True)


@pytest.mark.skipif(os.name != 'nt', reason='Windows native job ownership')
@pytest.mark.parametrize('failure', ['create', 'attach', 'resume'])
def test_actual_worker_job_setup_failure_is_visible_and_cleans_suspended_child(failure: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from subprocess import Popen as PopenType

    popen = subprocess.Popen
    children: list[subprocess.Popen[bytes]] = []
    def launch(*args: object, **kwargs: object) -> subprocess.Popen[bytes]:
        child = cast(PopenType[bytes], popen(*args, **kwargs))  # type: ignore[call-overload]  # Spy forwards exact Popen arguments.
        children.append(child)
        return child
    monkeypatch.setattr(subprocess, 'Popen', launch)
    if failure == 'create':
        def failed_create(job: run._WindowsWorkerJob) -> None:
            raise OSError('synthetic job create failure')
        monkeypatch.setattr(run._WindowsWorkerJob, '__init__', failed_create)
    elif failure == 'attach':
        def failed_attach(job: run._WindowsWorkerJob, child: subprocess.Popen[bytes]) -> None:
            raise OSError('synthetic job attach failure')
        monkeypatch.setattr(run._WindowsWorkerJob, 'attach_and_resume', failed_attach)
    else:
        initialize = run._WindowsWorkerJob.__init__
        def failed_resume(job: run._WindowsWorkerJob) -> None:
            initialize(job)
            monkeypatch.setattr(job.api, 'ResumeThread', lambda thread: 0xFFFFFFFF)
        monkeypatch.setattr(run._WindowsWorkerJob, '__init__', failed_resume)
    progress = run.ProgressWriter(tmp_path, 'family', 'development', 'prime', 'worker.log')
    try:
        with pytest.raises(PilotError) as caught:
            run.monitor_worker([sys.executable, '-I', '-c', _synthetic_worker_family_script('timeout')], tmp_path, progress, timeout_s=2)
        assert caught.value.code == ErrorCode.WORKER_EXIT
        saved = json.loads((tmp_path/'progress.json').read_bytes())
        assert saved['state'] == 'invalid' and saved['error_code'] == 'WORKER_EXIT'
        assert ('synthetic job' if failure != 'resume' else 'could not be resumed') in (tmp_path/'worker.log').read_text('utf-8')
        assert all(child.poll() is not None for child in children)
        assert not (tmp_path/'parent.json').exists() and not (tmp_path/'payload.json').exists()
    finally:
        for child in children:
            if child.poll() is None:
                child.kill()
                child.wait(timeout=3)



@pytest.mark.parametrize('timing', ['observed', 'late'])
def test_cleanup_failure_preserves_recorded_worker_error(timing: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from quantlab import ErrorSection

    cleanup = OSError('synthetic cleanup failure')
    stop = run._OwnedWorkerFamily.stop
    def failed_stop(family: run._OwnedWorkerFamily) -> None:
        stop(family)
        if timing == 'late':
            save(tmp_path/'worker-error.json', {'code':'CONFIG', 'section':'setup', 'indices':[23]})
        raise cleanup
    monkeypatch.setattr(run._OwnedWorkerFamily, 'stop', failed_stop)
    script = "import json,time; from pathlib import Path; Path('worker-progress.json').write_text(json.dumps({'completed':3,'total':7,'peak_gpu_allocated_bytes':0,'peak_gpu_reserved_bytes':0})+chr(10)); "
    if timing == 'observed':
        script += "Path('worker-error.json').write_text(json.dumps({'code':'CONFIG','section':'setup','indices':[23]})+chr(10)); time.sleep(1)"
    else:
        script += "time.sleep(0.1); raise SystemExit(3)"
    progress = run.ProgressWriter(tmp_path, 'cleanup', 'development', 'prime', 'worker.log')
    with pytest.raises(PilotError) as caught:
        run.monitor_worker([sys.executable, '-I', '-c', script], tmp_path, progress, timeout_s=3)
    assert (caught.value.code, caught.value.section, caught.value.indices) == (ErrorCode.CONFIG, ErrorSection.SETUP, (23,))
    assert caught.value.__cause__ is cleanup
    saved = json.loads((tmp_path/'progress.json').read_bytes())
    assert (saved['state'], saved['error_code'], saved['completed'], saved['total']) == ('invalid', 'CONFIG', 3, 7)
    assert 'OSError: synthetic cleanup failure' in (tmp_path/'worker.log').read_text('utf-8')


@pytest.mark.parametrize('primary', ['TIMEOUT', 'RESOURCE_CAP', 'INTEGRITY'])
def test_cleanup_failure_keeps_monitor_failure_over_late_unrelated_error(primary: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from quantlab import ErrorSection

    stop = run._OwnedWorkerFamily.stop
    cleanup = OSError('synthetic cleanup after monitor failure')
    def failed_stop(family: run._OwnedWorkerFamily) -> None:
        stop(family)
        save(tmp_path/'worker-error.json', {'code':'CONFIG', 'section':'setup', 'indices':[23]})
        raise cleanup
    monkeypatch.setattr(run._OwnedWorkerFamily, 'stop', failed_stop)
    script = "import time; from pathlib import Path; "
    if primary == 'INTEGRITY':
        script += "Path('worker-progress.json').write_text('{\"completed\":-1,\"total\":7,\"peak_gpu_allocated_bytes\":0,\"peak_gpu_reserved_bytes\":0}'+chr(10)); "
    script += 'time.sleep(2)'
    progress = run.ProgressWriter(tmp_path, 'cleanup', 'development', 'prime', 'worker.log')
    with pytest.raises(PilotError) as caught:
        run.monitor_worker([sys.executable, '-I', '-c', script], tmp_path, progress,
                           timeout_s=0.5 if primary == 'TIMEOUT' else 3,
                           rss_cap_bytes=1 if primary == 'RESOURCE_CAP' else 40*2**30)
    assert (caught.value.code.value, caught.value.section, caught.value.indices) == (primary, ErrorSection.WORKER, ())
    assert caught.value.__cause__ is cleanup
    assert json.loads((tmp_path/'progress.json').read_bytes())['error_code'] == primary


def test_cleanup_shared_setup_error_halts_remaining_scoring_arms(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    controller = object.__new__(run.PilotController)
    controller.project = controller.protocol = controller.sealed = controller.source = tmp_path
    controller.run_dir = tmp_path/'run'
    controller.run_id = 'cleanup'
    controller.inventory = tmp_path/'inventory.json'
    controller.packages = {arm: tmp_path/arm for arm in ARMS[1:]}
    controller.budgets = {}
    controller.provenance = {'decoded_state_sha256_by_arm': {arm:'a'*64 for arm in ARMS}}
    monkeypatch.setattr(run, 'verify_current_provenance', lambda task: None)
    observed: list[PilotError] = []
    monkeypatch.setattr(controller, '_log_error', lambda raw, safe, *args: observed.append(safe))
    stop = run._OwnedWorkerFamily.stop
    cleanup = OSError('synthetic shared cleanup failure')
    def failed_stop(family: run._OwnedWorkerFamily) -> None:
        stop(family)
        raise cleanup
    monkeypatch.setattr(run._OwnedWorkerFamily, 'stop', failed_stop)
    monitor = run.monitor_worker
    launched: list[str] = []
    def launch(argv: list[str], cwd: Path, progress: run.ProgressWriter, **kwargs: object) -> Record:
        launched.append(cast(str, progress.row['arm']))
        script = f"import json,time; from pathlib import Path; p=Path({str(progress.directory)!r}); (p/'worker-progress.json').write_text(json.dumps({{'completed':3,'total':7,'peak_gpu_allocated_bytes':0,'peak_gpu_reserved_bytes':0}})+chr(10)); (p/'worker-error.json').write_text(json.dumps({{'code':'CONFIG','section':'setup','indices':[23]}})+chr(10)); time.sleep(1)"
        return monitor([sys.executable, '-I', '-c', script], cwd, progress, **kwargs)  # type: ignore[arg-type]  # Forward real monitor options.
    monkeypatch.setattr(run, 'monitor_worker', launch)
    stage: Record = {'reason':None, 'arms':[{'name':arm, 'state':'invalid' if arm == 'original' else 'not_run', 'wikitext':None, 'arc':None, 'partial_evidence':[], 'error_code':None} for arm in ARMS]}
    controller._score_stage('development', stage, {})
    assert launched == ['prime']
    assert len(observed) == 1 and observed[0].section.value == 'setup' and observed[0].indices == (23,)
    assert observed[0].__cause__ is cleanup
    assert stage['reason'] == 'CONFIG'
    assert all(arm['state'] == 'invalid' and arm['error_code'] == 'CONFIG' for arm in cast(list[Record], stage['arms']))
    directory = controller.run_dir/'development/prime/workers/score'
    saved = json.loads((directory/'progress.json').read_bytes())
    assert (saved['completed'], saved['total'], saved['state']) == (3, 7, 'invalid')
    assert controller.budgets[('development', 'prime')] > 0
    assert not (controller.run_dir/'development/fibonacci').exists()
    assert not (controller.run_dir/'development/union').exists()


def test_offline_cleanup_failure_preserves_applicable_decode_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from quantlab import ErrorSection

    controller = object.__new__(run.PilotController)
    controller.project = controller.protocol = tmp_path
    controller.run_dir = tmp_path/'run'
    controller.run_id = 'cleanup'
    controller.packages = {'prime':tmp_path/'package'}
    controller.provenance = {'observed_runtime':{}}
    controller.budgets = {}
    monkeypatch.setattr(run, 'verify_current_provenance', lambda task: None)
    monkeypatch.setattr(run, 'offline_worker_bootstrap', lambda directory, expected: '')
    script = "import json,time; from pathlib import Path; Path('decode-error.json').write_text(json.dumps({'code':'CONFIG','section':'setup','indices':[23]})+chr(10)); time.sleep(0.1); raise SystemExit(3)"
    monkeypatch.setattr(run, 'offline_decoder_argv', lambda *args: [sys.executable, '-I', '-c', script])
    stop = run._OwnedWorkerFamily.stop
    cleanup = OSError('synthetic offline cleanup failure')
    def failed_stop(family: run._OwnedWorkerFamily) -> None:
        stop(family)
        raise cleanup
    monkeypatch.setattr(run._OwnedWorkerFamily, 'stop', failed_stop)
    with pytest.raises(PilotError) as caught:
        controller._offline_decode('prime', 'a'*64)
    assert (caught.value.code, caught.value.section, caught.value.indices) == (ErrorCode.CONFIG, ErrorSection.SETUP, (23,))
    assert caught.value.__cause__ is cleanup
    directory = controller.run_dir/'development/prime/workers/offline-decode'
    assert json.loads((directory/'progress.json').read_bytes())['state'] == 'invalid'
    assert 'synthetic offline cleanup failure' in (directory/'worker.log').read_text('utf-8')



@pytest.mark.skipif(os.name != 'nt', reason='Windows native job ownership')
@pytest.mark.parametrize('secondary', ['none', 'terminate', 'close'])
def test_root_kill_failure_still_terminates_and_observes_owned_family(secondary: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    family = run._OwnedWorkerFamily()
    child: subprocess.Popen[bytes] | None = None
    original_kill: Callable[[], None] | None = None
    cleanup = OSError('synthetic launcher kill failure')
    observed_before_close: list[list[int]] = []
    close = run._WindowsWorkerJob.close
    def closing(job: run._WindowsWorkerJob) -> None:
        observed_before_close.append(job.pids())
        close(job)
        if secondary == 'close':
            raise ValueError('synthetic secondary close failure')
    terminate = run._WindowsWorkerJob.terminate
    def terminating(job: run._WindowsWorkerJob) -> None:
        terminate(job)
        if secondary == 'terminate':
            raise ValueError('synthetic secondary termination failure')
    monkeypatch.setattr(run._WindowsWorkerJob, 'terminate', terminating)
    monkeypatch.setattr(run._WindowsWorkerJob, 'close', closing)
    with (tmp_path/'family.log').open('xb') as stream:
        try:
            child = family.launch([sys.executable, '-I', '-c', _synthetic_worker_family_script('timeout')], tmp_path, run.worker_environment(os.environ, tmp_path), stream)
            deadline = time.monotonic()+3
            while not (tmp_path/'allocation-ready').exists():
                assert child.poll() is None
                assert time.monotonic() < deadline, 'Synthetic payload did not start'
                time.sleep(0.01)
            assert family.sample_rss() > 64*2**20
            def denied() -> None:
                raise cleanup
            original_kill = child.kill
            monkeypatch.setattr(child, 'kill', denied)
            with pytest.raises(OSError) as caught:
                family.stop()
            assert caught.value is cleanup
            assert observed_before_close == [[]], 'Job members must be observed dead before closing ownership'
            assert child.poll() is not None
            assert _fixture_family_survivors(tmp_path) == []
        finally:
            _fixture_family_survivors(tmp_path, cleanup=True)
            if child is not None and child.poll() is None:
                assert original_kill is not None
                original_kill()
                child.wait(timeout=3)
            if family.job is not None and family.job.handle:
                close(family.job)


@pytest.mark.parametrize('exception', [ValueError, TypeError])
@pytest.mark.parametrize('recorded', [False, True])
def test_unexpected_cleanup_exception_has_durable_terminal_progress(exception: type[Exception], recorded: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from quantlab import ErrorSection

    stop = run._OwnedWorkerFamily.stop
    cleanup = exception('synthetic unexpected cleanup failure')
    def failed_stop(family: run._OwnedWorkerFamily) -> None:
        stop(family)
        raise cleanup
    monkeypatch.setattr(run._OwnedWorkerFamily, 'stop', failed_stop)
    script = "import json,time; from pathlib import Path; Path('worker-progress.json').write_text(json.dumps({'completed':3,'total':7,'peak_gpu_allocated_bytes':0,'peak_gpu_reserved_bytes':0})+chr(10)); "
    if recorded:
        script += "Path('worker-error.json').write_text(json.dumps({'code':'CONFIG','section':'setup','indices':[23]})+chr(10)); time.sleep(1)"
    else:
        script += 'time.sleep(0.1)'
    progress = run.ProgressWriter(tmp_path, 'cleanup', 'development', 'prime', 'worker.log')
    synced_log: list[str] = []
    fsync = os.fsync
    def synced(fd: int) -> None:
        # This observes actual persisted traceback bytes at the fsync boundary.
        path = tmp_path/'worker.log'
        if path.exists():
            synced_log.append(path.read_text('utf-8'))
        fsync(fd)
    monkeypatch.setattr(os, 'fsync', synced)
    with pytest.raises(PilotError) as caught:
        run.monitor_worker([sys.executable, '-I', '-c', script], tmp_path, progress, timeout_s=3)
    expected = (ErrorCode.CONFIG, ErrorSection.SETUP, (23,)) if recorded else (ErrorCode.WORKER_EXIT, ErrorSection.WORKER, ())
    assert (caught.value.code, caught.value.section, caught.value.indices) == expected
    assert caught.value.__cause__ is cleanup
    saved = json.loads((tmp_path/'progress.json').read_bytes())
    assert (saved['state'], saved['error_code'], saved['completed'], saved['total']) == ('invalid', expected[0].value, 3, 7)
    raw = (tmp_path/'worker.log').read_text('utf-8')
    assert f'{exception.__name__}: synthetic unexpected cleanup failure' in raw
    assert any(f'{exception.__name__}: synthetic unexpected cleanup failure' in value for value in synced_log)


def _corrupt_worker_record_script(directory: Path, payload: str, origin: str, completed: int) -> str:
    """Publish controlled corrupt local records using a small actual worker."""
    return f"""import json,os,time
from pathlib import Path
p = Path({str(directory)!r})
if {completed}:
    row = {{'completed':3,'total':7,'peak_gpu_allocated_bytes':0,'peak_gpu_reserved_bytes':0}}
    (p/'progress.tmp').write_text(json.dumps(row)+chr(10))
    os.replace(p/'progress.tmp',p/'worker-progress.json')
    deadline = time.monotonic()+3
    while not (p/'sample-observed').exists():
        if time.monotonic()>deadline: raise RuntimeError('Synthetic callback was not observed')
        time.sleep(0.01)
if {origin!r} == 'late-error':
    raise SystemExit(3)
target = 'worker-progress.json' if {origin!r} == 'progress' else 'worker-error.json'
(p/'corrupt.tmp').write_text({payload!r})
os.replace(p/'corrupt.tmp',p/target)
time.sleep(3)
"""


def _observe_corrupt_worker_callback(progress: run.ProgressWriter, monkeypatch: pytest.MonkeyPatch) -> None:
    update = progress.update
    def observed(**fields: object) -> None:
        update(**fields)
        if progress.row['completed'] == 3:
            (progress.directory/'sample-observed').touch()
    monkeypatch.setattr(progress, 'update', observed)


@pytest.mark.parametrize('payload', ['{bad json}\n', '{"completed":3,'], ids=['malformed', 'torn'])
@pytest.mark.parametrize('origin', ['progress', 'observed-error', 'late-error'])
@pytest.mark.parametrize('completed', [0, 3], ids=['no-callback', 'observed-callback'])
def test_corrupt_monitor_record_cleanup_failure_stays_worker_local(payload: str, origin: str, completed: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from quantlab import ErrorSection

    cleanup = OSError('synthetic cleanup after corrupt local record')
    stop = run._OwnedWorkerFamily.stop
    def failed_stop(family: run._OwnedWorkerFamily) -> None:
        stop(family)
        if origin == 'late-error':
            (tmp_path/'worker-error.json').write_text(payload)
        raise cleanup
    monkeypatch.setattr(run._OwnedWorkerFamily, 'stop', failed_stop)
    progress = run.ProgressWriter(tmp_path, 'corrupt', 'development', 'prime', 'worker.log')
    _observe_corrupt_worker_callback(progress, monkeypatch)
    script = _corrupt_worker_record_script(tmp_path, payload, origin, completed)
    with pytest.raises(PilotError) as caught:
        run.monitor_worker([sys.executable, '-I', '-c', script], tmp_path, progress, timeout_s=5)
    assert (caught.value.code, caught.value.section, caught.value.indices) == (ErrorCode.INTEGRITY, ErrorSection.WORKER, ())
    assert caught.value.__cause__ is cleanup
    saved = json.loads((tmp_path/'progress.json').read_bytes())
    assert (saved['state'], saved['error_code'], saved['completed'], saved['total']) == ('invalid', 'INTEGRITY', completed, 7 if completed else 0)
    raw = (tmp_path/'worker.log').read_text('utf-8')
    assert '_read_json' in raw and 'PilotError: INTEGRITY' in raw
    if payload.endswith('\n'):
        assert 'JSONDecodeError' in raw
    assert 'OSError: synthetic cleanup after corrupt local record' in raw


@pytest.mark.parametrize('payload', ['{bad json}\n', '{"completed":3,'], ids=['malformed', 'torn'])
@pytest.mark.parametrize('first_arm', ['original', 'prime'])
def test_corrupt_progress_cleanup_routes_scoring_by_worker_arm(payload: str, first_arm: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from quantlab import ErrorSection

    controller = object.__new__(run.PilotController)
    controller.project = controller.protocol = controller.sealed = controller.source = tmp_path
    controller.run_dir = tmp_path/'run'
    controller.run_id = 'corrupt'
    controller.inventory = tmp_path/'inventory.json'
    controller.packages = {arm: tmp_path/arm for arm in ARMS[1:]}
    controller.budgets = {}
    controller.provenance = {'decoded_state_sha256_by_arm': {arm:'a'*64 for arm in ARMS}}
    monkeypatch.setattr(run, 'verify_current_provenance', lambda task: None)
    observed: list[PilotError] = []
    monkeypatch.setattr(controller, '_log_error', lambda raw, safe, *args: observed.append(safe))
    stop = run._OwnedWorkerFamily.stop
    cleanup = OSError('synthetic scoring cleanup after corrupt progress')
    def failed_stop(family: run._OwnedWorkerFamily) -> None:
        stop(family)
        raise cleanup
    monkeypatch.setattr(run._OwnedWorkerFamily, 'stop', failed_stop)
    monitor = run.monitor_worker
    launched: list[str] = []
    def launch(argv: list[str], cwd: Path, progress: run.ProgressWriter, **kwargs: object) -> Record:
        launched.append(cast(str, progress.row['arm']))
        _observe_corrupt_worker_callback(progress, monkeypatch)
        script = _corrupt_worker_record_script(progress.directory, payload, 'progress', 3)
        return monitor([sys.executable, '-I', '-c', script], cwd, progress, **kwargs)  # type: ignore[arg-type]  # Forward real monitor options.
    monkeypatch.setattr(run, 'monitor_worker', launch)
    stage: Record = {'reason':None, 'arms':[{'name':arm, 'state':'invalid' if first_arm == 'prime' and arm == 'original' else 'not_run', 'wikitext':None, 'arc':None, 'partial_evidence':[], 'error_code':None} for arm in ARMS]}
    controller._score_stage('development', stage, {})
    expected = ['original'] if first_arm == 'original' else ['prime', 'fibonacci', 'union']
    assert launched == expected
    assert len(observed) == len(expected)
    assert all((error.code, error.section, error.indices) == (ErrorCode.INTEGRITY, ErrorSection.WORKER, ()) and error.__cause__ is cleanup for error in observed)
    assert stage['reason'] == ('INTEGRITY' if first_arm == 'original' else None)
    rows = cast(list[Record], stage['arms'])
    for arm in rows:
        if arm['name'] in expected:
            assert arm['state'] == 'invalid' and arm['error_code'] == 'INTEGRITY'
            directory = controller.run_dir/'development'/cast(str, arm['name'])/'workers/score'
            saved = json.loads((directory/'progress.json').read_bytes())
            assert (saved['completed'], saved['total'], saved['state'], saved['error_code']) == (3, 7, 'invalid', 'INTEGRITY')
            assert controller.budgets[('development', cast(str, arm['name']))] > 0
        elif first_arm == 'original':
            assert arm['state'] == 'not_run' and arm['error_code'] is None
            assert not (controller.run_dir/'development'/cast(str, arm['name'])).exists()


@pytest.mark.parametrize('timing', ['observed', 'late'])
def test_cleanup_failure_preserves_successfully_parsed_exposure_record(timing: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from quantlab import ErrorSection

    record = {'code':'INTEGRITY', 'section':'exposure', 'indices':[23]}
    if timing == 'observed':
        save(tmp_path/'worker-error.json', record)
    stop = run._OwnedWorkerFamily.stop
    cleanup = OSError('synthetic cleanup with parsed exposure error')
    def failed_stop(family: run._OwnedWorkerFamily) -> None:
        stop(family)
        if timing == 'late':
            save(tmp_path/'worker-error.json', record)
        raise cleanup
    monkeypatch.setattr(run._OwnedWorkerFamily, 'stop', failed_stop)
    progress = run.ProgressWriter(tmp_path, 'parsed', 'development', 'prime', 'worker.log')
    with pytest.raises(PilotError) as caught:
        run.monitor_worker([sys.executable, '-I', '-c', 'raise SystemExit(3)'], tmp_path, progress, timeout_s=3)
    assert (caught.value.code, caught.value.section, caught.value.indices) == (ErrorCode.INTEGRITY, ErrorSection.EXPOSURE, (23,))
    assert caught.value.__cause__ is cleanup
    saved = json.loads((tmp_path/'progress.json').read_bytes())
    assert (saved['state'], saved['error_code']) == ('invalid', 'INTEGRITY')



def _consumer_origin_controller(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> run.PilotController:
    controller = object.__new__(run.PilotController)
    controller.project = controller.protocol = controller.sealed = controller.source = tmp_path
    controller.run_dir = tmp_path/'run'
    controller.run_id = 'consumer'
    controller.inventory = tmp_path/'inventory.json'
    controller.packages = {arm: tmp_path/arm for arm in ARMS[1:]}
    controller.budgets = {}
    controller.provenance = {'observed_runtime':{}, 'decoded_state_sha256_by_arm': {arm:'a'*64 for arm in ARMS}}
    monkeypatch.setattr(run, 'verify_current_provenance', lambda task: None)
    return controller


def _consumer_status_script(directory: Path, code: str, decode_payload: str | None = None) -> str:
    progress = {'completed':3, 'total':7, 'peak_gpu_allocated_bytes':0, 'peak_gpu_reserved_bytes':0}
    if code == 'RESOURCE_CAP':
        progress['peak_gpu_allocated_bytes'] = 12*2**30+1
    script = f"import json,time; from pathlib import Path; p=Path({str(directory)!r}); "
    if decode_payload is not None:
        script += f"(p/'decode-error.json').write_text({decode_payload!r}); "
    payload = '{bad json}'+chr(10) if code == 'INTEGRITY' else json.dumps(progress)+chr(10)
    script += f"(p/'worker-progress.json').write_text({payload!r}); "
    return script + ('raise SystemExit(3)' if code == 'WORKER_EXIT' else 'time.sleep(3)')


@pytest.mark.parametrize('payload', ['{bad json}'+chr(10), '{"code":'], ids=['malformed', 'torn'])
@pytest.mark.parametrize('origin', ['observed-error', 'late-error', 'result'])
@pytest.mark.parametrize('first_arm', ['original', 'prime'])
def test_consumer_corrupt_local_record_healthy_cleanup_routes_by_arm(payload: str, origin: str, first_arm: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from quantlab import ErrorSection

    controller = _consumer_origin_controller(tmp_path, monkeypatch)
    observed: list[PilotError] = []
    log_error = controller._log_error
    def logged(raw: BaseException, safe: PilotError, relative: str = 'operator.log') -> None:
        observed.append(safe)
        log_error(raw, safe, relative)
    monkeypatch.setattr(controller, '_log_error', logged)
    stop = run._OwnedWorkerFamily.stop
    def healthy_stop(family: run._OwnedWorkerFamily) -> None:
        stop(family)
        if origin == 'late-error':
            (active[0]/'worker-error.json').write_text(payload)
    active: list[Path] = []
    monkeypatch.setattr(run._OwnedWorkerFamily, 'stop', healthy_stop)
    monitor = run.monitor_worker
    launched: list[str] = []
    def launch(argv: list[str], cwd: Path, progress: run.ProgressWriter, **kwargs: object) -> Record:
        launched.append(cast(str, progress.row['arm']))
        active[:] = [progress.directory]
        _observe_corrupt_worker_callback(progress, monkeypatch)
        script = _corrupt_worker_record_script(progress.directory, payload, origin, 3)
        if origin == 'result':
            script = f"import json,time; from pathlib import Path; p=Path({str(progress.directory)!r}); (p/'worker-progress.json').write_text(json.dumps({{'completed':3,'total':7,'peak_gpu_allocated_bytes':0,'peak_gpu_reserved_bytes':0}})+chr(10)); deadline=time.monotonic()+3\nwhile not (p/'sample-observed').exists():\n if time.monotonic()>deadline: raise RuntimeError('Synthetic callback was not observed')\n time.sleep(0.01)\n(p/'result.json').write_text({payload!r})"
        kwargs['timeout_s'] = 5
        return monitor([sys.executable, '-I', '-c', script], cwd, progress, **kwargs)  # type: ignore[arg-type]  # Forward real monitor options.
    monkeypatch.setattr(run, 'monitor_worker', launch)
    stage: Record = {'reason':None, 'arms':[{'name':arm, 'state':'invalid' if first_arm == 'prime' and arm == 'original' else 'not_run', 'wikitext':None, 'arc':None, 'partial_evidence':[], 'error_code':None} for arm in ARMS]}
    controller._score_stage('development', stage, {})
    expected = ['original'] if first_arm == 'original' else ['prime', 'fibonacci', 'union']
    assert launched == expected
    assert len(observed) == len(expected)
    assert all((error.code, error.section, error.indices) == (ErrorCode.INTEGRITY, ErrorSection.WORKER, ()) for error in observed)
    assert stage['reason'] == ('INTEGRITY' if first_arm == 'original' else None)
    for arm in cast(list[Record], stage['arms']):
        name = cast(str, arm['name'])
        directory = controller.run_dir/'development'/name/'workers/score'
        if name in expected:
            assert arm['state'] == 'invalid' and arm['error_code'] == 'INTEGRITY'
            saved = json.loads((directory/'progress.json').read_bytes())
            assert (saved['state'], saved['error_code'], saved['completed'], saved['total']) == ('invalid', 'INTEGRITY', 3, 7)
            raw = (directory/'worker.log').read_text('utf-8')
            assert '_read_json' in raw and 'PilotError: INTEGRITY' in raw
            assert controller.budgets[('development', name)] > 0
        elif first_arm == 'original':
            assert arm['state'] == 'not_run' and arm['error_code'] is None
            assert not directory.exists()


@pytest.mark.parametrize('payload', ['{bad json}'+chr(10), '{"code":', json.dumps({'code':'CONFIG','section':'setup','indices':[23]})+chr(10), json.dumps({'code':'CONFIG','section':'setup','indices':['bad']})+chr(10)], ids=['malformed', 'torn', 'unmatched-valid', 'schema_invalid'])
@pytest.mark.parametrize('code', ['INTEGRITY', 'RESOURCE_CAP', 'TIMEOUT', 'WORKER_EXIT'])
def test_consumer_task_recovery_preserves_actual_status(payload: str, code: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from quantlab import ErrorSection

    controller = _consumer_origin_controller(tmp_path, monkeypatch)
    monitor = run.monitor_worker
    def launch(argv: list[str], cwd: Path, progress: run.ProgressWriter, **kwargs: object) -> Record:
        kwargs['timeout_s'] = 0.3 if code == 'TIMEOUT' else 5
        status = monitor([sys.executable, '-I', '-c', _consumer_status_script(progress.directory, code)], cwd, progress, **kwargs)  # type: ignore[arg-type]  # Forward real monitor options.
        assert status['error_code'] == code
        (progress.directory/'worker-error.json').write_text(payload)
        return status
    monkeypatch.setattr(run, 'monitor_worker', launch)
    with pytest.raises(PilotError) as caught:
        controller._task('score', 'development', 'prime')
    expected = (ErrorCode.CONFIG, ErrorSection.SETUP, (23,)) if code == 'WORKER_EXIT' and payload == json.dumps({'code':'CONFIG','section':'setup','indices':[23]})+chr(10) else (ErrorCode(code), ErrorSection.WORKER, ())
    assert (caught.value.code, caught.value.section, caught.value.indices) == expected
    directory = controller.run_dir/'development/prime/workers/score'
    saved = json.loads((directory/'progress.json').read_bytes())
    assert saved['state'] == 'invalid' and saved['error_code'] == code


@pytest.mark.parametrize('timing', ['observed', 'late'])
@pytest.mark.parametrize('record', [{'code':'CONFIG','section':'setup','indices':[23]}, {'code':'INTEGRITY','section':'exposure','indices':[31]}], ids=['setup', 'exposure'])
def test_consumer_healthy_cleanup_preserves_valid_shared_identity(timing: str, record: Record, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    controller = _consumer_origin_controller(tmp_path, monkeypatch)
    monitor = run.monitor_worker
    launched: list[str] = []
    observed: list[PilotError] = []
    monkeypatch.setattr(controller, '_log_error', lambda raw, safe, *args: observed.append(safe))
    def launch(argv: list[str], cwd: Path, progress: run.ProgressWriter, **kwargs: object) -> Record:
        launched.append(cast(str, progress.row['arm']))
        if timing == 'observed':
            save(progress.directory/'worker-error.json', record)
        kwargs['timeout_s'] = 5
        status = monitor([sys.executable, '-I', '-c', 'raise SystemExit(3)'], cwd, progress, **kwargs)  # type: ignore[arg-type]  # Forward real monitor options.
        if timing == 'late':
            assert status['error_code'] == 'WORKER_EXIT'
            save(progress.directory/'worker-error.json', record)
        return status
    monkeypatch.setattr(run, 'monitor_worker', launch)
    stage: Record = {'reason':None, 'arms':[{'name':arm, 'state':'invalid' if arm == 'original' else 'not_run', 'wikitext':None, 'arc':None, 'partial_evidence':[], 'error_code':None} for arm in ARMS]}
    controller._score_stage('development', stage, {})
    assert launched == ['prime']
    assert len(observed) == 1
    assert (observed[0].code.value, observed[0].section.value, list(observed[0].indices)) == (record['code'], record['section'], record['indices'])
    assert stage['reason'] == record['code']
    assert all(arm['state'] == 'invalid' and arm['error_code'] == record['code'] for arm in cast(list[Record], stage['arms']))


@pytest.mark.parametrize('payload', ['{bad json}'+chr(10), '{"code":', json.dumps({'code':'CONFIG','section':'setup','indices':[23]})+chr(10), json.dumps({'code':'CONFIG','section':'setup','indices':['bad']})+chr(10)], ids=['malformed', 'torn', 'unmatched-valid', 'schema_invalid'])
@pytest.mark.parametrize('code', ['INTEGRITY', 'RESOURCE_CAP', 'TIMEOUT', 'WORKER_EXIT'])
@pytest.mark.parametrize('cleanup_failure', [False, True], ids=['healthy', 'cleanup-failure'])
def test_consumer_offline_error_recovery_preserves_actual_status(payload: str, code: str, cleanup_failure: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from quantlab import ErrorSection

    controller = _consumer_origin_controller(tmp_path, monkeypatch)
    directory = controller.run_dir/'development/prime/workers/offline-decode'
    monkeypatch.setattr(run, 'offline_worker_bootstrap', lambda *args: '')
    monkeypatch.setattr(run, 'offline_decoder_argv', lambda *args: [sys.executable, '-I', '-c', _consumer_status_script(directory, code, payload)])
    monitor = run.monitor_worker
    def launch(argv: list[str], cwd: Path, progress: run.ProgressWriter, **kwargs: object) -> Record:
        kwargs['timeout_s'] = 0.3 if code == 'TIMEOUT' else 5
        return monitor(argv, cwd, progress, **kwargs)  # type: ignore[arg-type]  # Forward real monitor options.
    monkeypatch.setattr(run, 'monitor_worker', launch)
    cleanup = OSError('synthetic consumer decoder cleanup failure')
    stop = run._OwnedWorkerFamily.stop
    if cleanup_failure:
        def failed_stop(family: run._OwnedWorkerFamily) -> None:
            stop(family)
            raise cleanup
        monkeypatch.setattr(run._OwnedWorkerFamily, 'stop', failed_stop)
    with pytest.raises(PilotError) as caught:
        controller._offline_decode('prime', 'a'*64)
    applicable = code == 'WORKER_EXIT' and payload == json.dumps({'code':'CONFIG','section':'setup','indices':[23]})+chr(10)
    expected = (ErrorCode.CONFIG, ErrorSection.SETUP, (23,)) if applicable else (ErrorCode(code), ErrorSection.WORKER if cleanup_failure else ErrorSection.DECODE, ())
    assert (caught.value.code, caught.value.section, caught.value.indices) == expected
    if cleanup_failure:
        assert caught.value.__cause__ is cleanup
        raw = (directory/'worker.log').read_text('utf-8')
        assert 'synthetic consumer decoder cleanup failure' in raw
        if not payload == json.dumps({'code':'CONFIG','section':'setup','indices':[23]})+chr(10):
            assert '_read_worker_error' in raw and 'PilotError: INTEGRITY' in raw
    saved = json.loads((directory/'progress.json').read_bytes())
    assert saved['state'] == 'invalid' and saved['error_code'] == code


@pytest.mark.parametrize('cleanup_failure', [False, True], ids=['healthy', 'cleanup-failure'])
@pytest.mark.parametrize('status', ['matching', 'worker-exit'])
@pytest.mark.parametrize('record', [{'code':'CONFIG','section':'setup','indices':[23]}, {'code':'INTEGRITY','section':'exposure','indices':[31]}], ids=['setup', 'exposure'])
def test_consumer_offline_preserves_valid_applicable_identity(record: Record, status: str, cleanup_failure: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from quantlab import ErrorSection

    controller = _consumer_origin_controller(tmp_path, monkeypatch)
    monkeypatch.setattr(run, 'offline_worker_bootstrap', lambda *args: '')
    monkeypatch.setattr(run, 'offline_decoder_argv', lambda *args: [sys.executable, '-I', '-c', 'raise SystemExit(3)'])
    cleanup = OSError('synthetic valid decoder cleanup failure')
    def monitor(argv: list[str], cwd: Path, progress: run.ProgressWriter, **kwargs: object) -> Record:
        # Inject only the monitor outcome to exercise both reviewed applicability branches.
        save(progress.directory/'decode-error.json', record)
        code = cast(str, record['code']) if status == 'matching' else 'WORKER_EXIT'
        progress.update(state='invalid', error_code=code)
        if cleanup_failure:
            raise PilotError(ErrorCode(code), ErrorSection.WORKER) from cleanup
        return {'error_code':code}
    monkeypatch.setattr(run, 'monitor_worker', monitor)
    with pytest.raises(PilotError) as caught:
        controller._offline_decode('prime', 'a'*64)
    assert (caught.value.code.value, caught.value.section.value, list(caught.value.indices)) == (record['code'], record['section'], record['indices'])
    if cleanup_failure:
        assert caught.value.__cause__ is cleanup


@pytest.mark.parametrize('payload', ['{bad json}'+chr(10), '{"decoded_state_sha256":'], ids=['malformed', 'torn'])
def test_consumer_offline_corrupt_output_stays_decode_local(payload: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from quantlab import ErrorSection

    controller = _consumer_origin_controller(tmp_path, monkeypatch)
    monkeypatch.setattr(run, 'offline_worker_bootstrap', lambda *args: '')
    script = f"from pathlib import Path; Path('decode.json').write_text({payload!r})"
    monkeypatch.setattr(run, 'offline_decoder_argv', lambda *args: [sys.executable, '-I', '-c', script])
    with pytest.raises(PilotError) as caught:
        controller._offline_decode('prime', 'a'*64)
    assert (caught.value.code, caught.value.section, caught.value.indices) == (ErrorCode.INTEGRITY, ErrorSection.DECODE, ())
    assert isinstance(caught.value.__cause__, PilotError)
    directory = controller.run_dir/'development/prime/workers/offline-decode'
    saved = json.loads((directory/'progress.json').read_bytes())
    assert (saved['state'], saved['error_code']) == ('invalid', 'INTEGRITY')
    assert not (controller.run_dir/'development/prime/offline-decode.json').exists()



def _audit_completion_fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *,
    failed_kind: str | None = None, code: ErrorCode = ErrorCode.TIMEOUT,
    payload: str = "complete", source_first: bool = False,
    shared_record: bool = False,
) -> tuple[run.PilotController, Record, Record, list[str]]:
    """Keep controller/task/codec consumers real; inject synthetic monitor outcomes."""
    from quantlab import state_digest
    from quantlab.codec import _encode_fixture
    from quantlab.decoder import _decode_fixture
    from quantlab.validation import _validate_fixture
    from tests.test_codec import fixture

    source, trusted = fixture(tmp_path, [[0x3F80, 0x3F00, 0]], duplicate=True)
    inventory = cast(Record, json.loads(trusted.raw))
    controller = _consumer_origin_controller(tmp_path, monkeypatch)
    controller.source = source
    controller.run_dir.mkdir()
    (controller.run_dir / "packages").mkdir()
    controller.inventory.write_bytes(trusted.raw)
    controller.encodes, controller.validations, controller.sizes = {}, {}, {}
    controller.packages = {arm: controller.run_dir / "packages" / arm for arm in ARMS[1:]}
    controller.provenance = {
        "input_file_hashes": {f"artifacts/original/{path.name}": sha(path.read_bytes()) for path in source.iterdir()},
        "package_file_hashes": {}, "validation_evidence_hashes": {}, "decoded_state_sha256_by_arm": {},
    }
    wiki: Record = {"schema_version": 1, "row_count": 1, "row_order_sha256": "a" * 64,
        "joined_text_sha256": "b" * 64, "token_count": 8193, "target_count": 8192,
        "token_sha256": "c" * 64, "max_targets": 8192}
    arc: Record = {"schema_version": 1, "n": 100,
        "item_order_sha256": sha(canonical_json([str(i) for i in range(100)])),
        "choices_total": 200, "choice_counts": [2] * 100, "tokenization_sha256": "d" * 64,
        "merge_events": 0, "prefix_mismatch_count": 0, "empty_context_count": 0,
        "empty_continuation_count": 0, "overlength_count": 0, "reference_hashes": dict(REFERENCE_HASHES)}
    pair: Record = {"wikitext": wiki, "arc": arc}
    audits: Record = {"full": pair, "development": pair, "smoke": pair}
    events: list[str] = []

    def audit_bytes(path: Path) -> None:
        if payload == "complete":
            save(path, audits)
        elif payload == "torn":
            path.write_bytes(b'{"development":')
        else:
            assert payload == "missing"
            path.unlink(missing_ok=True)

    def monitor(argv: list[str], cwd: Path, progress: run.ProgressWriter, **kwargs: object) -> Record:
        task = cast(Record, json.loads(Path(argv[-1]).read_bytes()))
        kind, arm = cast(str, task["kind"]), cast(str, task["arm"])
        events.append(kind + ":" + arm)
        path = progress.directory / "result.json"
        fails = kind == failed_kind or (source_first and kind == "source")
        if kind == "audit":
            for section in ("full", "development", "smoke"):
                save(controller.run_dir / "development/audit" / section / "audits.json", pair)
            if fails:
                audit_bytes(path)
        if fails:
            if kind == "smoke":
                # The accepted task object must survive later missing/torn result bytes.
                audit_bytes(controller.run_dir / "development/original/workers/audit/result.json")
            if shared_record:
                save(progress.directory / "worker-error.json", {"code": "CONFIG", "section": "setup", "indices": [23]})
            progress.update(state="invalid", error_code=code.value)
            return {"error_code": code.value}
        result: Record
        if kind == "source":
            state = run.verified_source_state(source, controller.inventory, _fixture_authority=trusted)
            result = {"schema_version": 1, "valid": True, "decoded_state_sha256": state_digest(state)}
        elif kind == "audit":
            result = audits
        elif kind == "smoke":
            result = {"passed": True, "repeat_bit_identical": True}
        elif kind == "encode":
            result = _encode_fixture(source, controller.packages[arm], arm, trusted)
        elif kind == "validate":
            result = _validate_fixture(source, controller.packages[arm], trusted)
        else:
            assert kind == "score"
            score_root = tmp_path / "synthetic-score-fixtures"
            wikitext, arc_score = scores(score_root, arm)
            for name in ("nll.npy", "items.jsonl"):
                (controller.run_dir / "development" / arm / name).write_bytes((score_root / "development" / arm / name).read_bytes())
            save(controller.run_dir / "development" / arm / "load.json", {"synthetic": True})
            result = {"wikitext": wikitext, "arc": arc_score}
        save(path, result)
        progress.update(state="complete", error_code=None)
        return {"error_code": None}

    def decode(arm: str, anchor: object) -> None:
        assert state_digest(_decode_fixture(controller.packages[arm], trusted)) == anchor

    monkeypatch.setattr(run, "monitor_worker", monitor)
    monkeypatch.setattr(controller, "_offline_decode", decode)
    return controller, inventory, pair, events


@pytest.mark.parametrize("code", [ErrorCode.TIMEOUT, ErrorCode.RESOURCE_CAP, ErrorCode.WORKER_EXIT])
@pytest.mark.parametrize("payload", ["complete", "torn", "missing"])
@pytest.mark.parametrize("source_first", [False, True], ids=["initial-audit", "fresh-after-source-failure"])
def test_prepare_failed_audit_is_terminal_despite_result_bytes(
    code: ErrorCode, payload: str, source_first: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller, inventory, pair, events = _audit_completion_fixture(tmp_path, monkeypatch,
        failed_kind="audit", code=code, payload=payload, source_first=source_first)
    stage = controller._stage(inventory)
    assert controller._prepare(stage, inventory) is None
    assert events == ["source:original", "audit:original"]
    assert stage["reason"] == code.value
    rows = cast(list[Record], stage["arms"])
    assert all(row["state"] == "invalid" and row["error_code"] == code.value for row in rows)
    assert all(row["wikitext"] is None and row["arc"] is None for row in rows)
    assert controller.encodes == controller.sizes == {}
    assert not any(controller.packages[arm].exists() for arm in ARMS[1:])
    result = controller.run_dir / "development/original/workers/audit/result.json"
    if payload == "missing":
        assert not result.exists()
    else:
        assert result.read_bytes() == (canonical_json({"full": pair, "development": pair, "smoke": pair}) if payload == "complete" else b'{"development":')
    controller._score_stage("development", stage, {})
    assert events == ["source:original", "audit:original"]


@pytest.mark.parametrize("code", [ErrorCode.TIMEOUT, ErrorCode.RESOURCE_CAP, ErrorCode.WORKER_EXIT])
@pytest.mark.parametrize("payload", ["complete", "torn", "missing"])
def test_prepare_successful_audit_survives_original_smoke_failure(
    code: ErrorCode, payload: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller, inventory, pair, events = _audit_completion_fixture(tmp_path, monkeypatch,
        failed_kind="smoke", code=code, payload=payload)
    stage = controller._stage(inventory)
    assert controller._prepare(stage, inventory) == pair
    assert events == ["source:original", "audit:original", "smoke:original",
        "encode:prime", "validate:prime", "encode:fibonacci", "validate:fibonacci", "encode:union", "validate:union"]
    assert stage["reason"] == "BASELINE_UNAVAILABLE"
    assert cast(list[Record], stage["arms"])[0]["error_code"] == code.value
    assert all(cast(Record, row["sizes"])["verification_state"] == "verified" for row in cast(list[Record], stage["arms"]))
    assert cast(Record, stage["cross_arm_checks"])["passed"] is True
    controller._score_stage("development", stage, pair)
    final = run.finalize_stage("development", stage, controller.run_dir)
    assert final["baseline_available"] is False
    for row in cast(list[Record], final["arms"])[1:]:
        assert row["state"] == "complete" and row["error_code"] == "BASELINE_UNAVAILABLE"
        assert row["comparison"] is None and row["outcome"] == "invalid"
        assert cast(Record, row["wikitext"])["target_count"] == 8192
        assert cast(Record, row["arc"])["n"] == 100
        assert (controller.run_dir / "development" / cast(str, row["name"]) / "nll.npy").is_file()
    assert events[-3:] == ["score:prime", "score:fibonacci", "score:union"]


@pytest.mark.parametrize("failed_kind", [None, "source"])
def test_prepare_complete_audit_preserves_success_and_source_failure_path(
    failed_kind: str | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The synthetic source TIMEOUT leaves the cumulative budget available.
    # This case does not establish recovery after a real exhausted timeout.
    controller, inventory, pair, events = _audit_completion_fixture(tmp_path, monkeypatch, failed_kind=failed_kind)
    stage = controller._stage(inventory)
    assert controller._prepare(stage, inventory) == pair
    assert events.count("audit:original") == 1
    assert ("smoke:original" in events) == (failed_kind is None)
    assert cast(Record, stage["cross_arm_checks"])["passed"] is True
    assert set(controller.encodes) == {"prime", "fibonacci", "union"}
    assert all(cast(Record, row["sizes"])["verification_state"] == "verified" for row in cast(list[Record], stage["arms"]))


@pytest.mark.parametrize("failed_kind", ["source", "audit", "smoke"])
def test_prepare_preserves_genuine_shared_failure_identity(
    failed_kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller, inventory, _, events = _audit_completion_fixture(tmp_path, monkeypatch,
        failed_kind=failed_kind, code=ErrorCode.WORKER_EXIT, shared_record=True)
    stage = controller._stage(inventory)
    assert controller._prepare(stage, inventory) is None
    assert stage["reason"] == "CONFIG"
    assert all(row["state"] == "invalid" and row["error_code"] == "CONFIG" for row in cast(list[Record], stage["arms"]))
    assert all(not event.startswith(("encode:", "score:")) for event in events)



def _source_failure_budget_fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: ErrorCode, consumed_s: float,
) -> tuple[run.PilotController, Record, Record, list[str]]:
    controller, inventory, pair, events = _audit_completion_fixture(
        tmp_path, monkeypatch, failed_kind="source", code=code)
    real_task = controller._task

    def task(kind: str, stage_name: str, arm: str, **extra: object) -> Record:
        try:
            return real_task(kind, stage_name, arm, **extra)
        except PilotError as error:
            if kind == "source":
                assert error.code == code
                # Inject the charged cumulative wall-time boundary only after
                # the real _task handles a synthetic monitor's source failure.
                # _task uses monotonic wall time, not status.elapsed_s; its
                # audit budget check and all later preparation remain real.
                controller.budgets[(stage_name, arm)] = consumed_s
            raise

    monkeypatch.setattr(controller, "_task", task)
    return controller, inventory, pair, events


def test_prepare_exhausted_source_budget_halts_shared_audit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller, inventory, _, events = _source_failure_budget_fixture(
        tmp_path, monkeypatch, ErrorCode.TIMEOUT, 43200.0)
    stage = controller._stage(inventory)
    assert controller._prepare(stage, inventory) is None
    assert controller.budgets[("development", "original")] == 43200.0
    assert events == ["source:original"]
    assert stage["reason"] == "TIMEOUT"
    rows = cast(list[Record], stage["arms"])
    assert [row["name"] for row in rows] == list(ARMS)
    assert all(row["state"] == "invalid" and row["error_code"] == "TIMEOUT" for row in rows)
    assert all(row["wikitext"] is None and row["arc"] is None for row in rows)
    assert controller.encodes == controller.sizes == {}
    assert not any(controller.packages[arm].exists() for arm in ARMS[1:])
    audit = controller.run_dir / "development/original/workers/audit"
    assert (audit / "task.json").is_file()
    assert not (audit / "progress.json").exists()
    assert not (audit / "result.json").exists()
    controller._score_stage("development", stage, {})
    assert events == ["source:original"]
    assert not (controller.run_dir / "freeze.json").exists()
    assert not (controller.run_dir / "exposure.json").exists()


@pytest.mark.parametrize("code", [ErrorCode.RESOURCE_CAP, ErrorCode.WORKER_EXIT])
def test_prepare_source_failure_with_budget_keeps_custom_absolutes(
    code: ErrorCode, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller, inventory, pair, events = _source_failure_budget_fixture(
        tmp_path, monkeypatch, code, 1.0)
    stage = controller._stage(inventory)
    assert controller._prepare(stage, inventory) == pair
    assert 1.0 <= controller.budgets[("development", "original")] < 43200.0
    assert events == ["source:original", "audit:original", "encode:prime", "validate:prime",
        "encode:fibonacci", "validate:fibonacci", "encode:union", "validate:union"]
    assert stage["reason"] == "BASELINE_UNAVAILABLE"
    assert cast(list[Record], stage["arms"])[0]["error_code"] == code.value
    assert set(controller.encodes) == {"prime", "fibonacci", "union"}
    assert cast(Record, stage["cross_arm_checks"])["passed"] is True
    assert all(cast(Record, row["sizes"])["verification_state"] == "verified"
        for row in cast(list[Record], stage["arms"]))
    controller._score_stage("development", stage, pair)
    final = run.finalize_stage("development", stage, controller.run_dir)
    assert final["baseline_available"] is False
    for row in cast(list[Record], final["arms"])[1:]:
        assert row["state"] == "complete" and row["error_code"] == "BASELINE_UNAVAILABLE"
        assert row["comparison"] is None and row["outcome"] == "invalid"
        assert cast(Record, row["wikitext"])["target_count"] == 8192
        assert cast(Record, row["arc"])["n"] == 100
    assert events[-3:] == ["score:prime", "score:fibonacci", "score:union"]
    assert not (controller.run_dir / "freeze.json").exists()
    assert not (controller.run_dir / "exposure.json").exists()


@pytest.mark.parametrize("allocation_guard", [False, True])
def test_offline_hash_buffer_matches_hand_framed_stream_without_tobytes(
    allocation_guard: bool, tmp_path: Path,
) -> None:
    from quantlab.codec import _encode_fixture
    from tests.test_codec import fixture
    from tests.test_validation import _hash_memory_hand_framed_stream

    golden = "93d8a8772d42b78e4a7768b4d76a5d2726fa77305f7edd6b7ff514e4c78df16d"
    assert sha(_hash_memory_hand_framed_stream()) == golden
    source, trusted = fixture(tmp_path, [[0x3F80, 0], [0x4000, 0xBF80]])
    package = tmp_path / "package"
    _encode_fixture(source, package, "prime", trusted)
    output = tmp_path / "decode.json"
    argv = run.offline_decoder_argv(package, output, golden, _fixture_authority=trusted)
    # Decode the real synthetic package first. Adapt its returned state only to
    # exercise scalar, empty, alias and noncontiguous physical hash entries.
    # The isolated child retains the production hash and real NumPy buffers.
    prefix = f'''import importlib.machinery, importlib.util
import numpy as np
import torch
assert importlib.util.find_spec("quantlab") is None
original_exec = importlib.machinery.SourceFileLoader.exec_module
original_numpy = torch.Tensor.numpy
observed_bytes = []
class NoBytes(np.ndarray):
    def tobytes(self, *args, **kwargs):
        raise AssertionError("canonical hash materialized ndarray.tobytes")
def numpy_buffer(tensor):
    array = original_numpy(tensor)
    observed_bytes.append(array.nbytes)
    return array.view(NoBytes) if {allocation_guard!r} else array
def observed_exec(loader, module):
    original_exec(loader, module)
    if module.__name__ == "portable_decoder":
        original_decode = module._decode_fixture
        def decoded_hash_fixture(*args, **kwargs):
            state = original_decode(*args, **kwargs)
            alias = state["physical_head"]
            matrix = state["model.layers.0.self_attn.q_proj.weight"].T
            assert not matrix.is_contiguous()
            torch.Tensor.numpy = numpy_buffer
            return {{"é": alias[0], "z": matrix, "empty": alias[:0].reshape(0, 2),
                    "alias-b": alias, "alias-a": alias}}
        module._decode_fixture = decoded_hash_fixture
importlib.machinery.SourceFileLoader.exec_module = observed_exec
'''
    argv[-1] = prefix + argv[-1] + '\nassert observed_bytes == [4, 4, 0, 8, 2]\n'
    result = subprocess.run(argv, cwd=tmp_path, capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, result.stdout + result.stderr
    decoded = json.loads(output.read_bytes())
    assert decoded["decoded_state_sha256"] == golden
    assert decoded["repository_unavailable"] is True
    progress = json.loads((tmp_path / "worker-progress.json").read_bytes())
    assert (progress["completed"], progress["total"]) == (5, 5)
