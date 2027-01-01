"""``cloudrun.score``: the port of ``score_live_arm``, its audits, modes and failing fixtures.

Equivalence runs the archive's ``quantlab.run.score_live_arm`` through the ``reference_root``
wrappers of the decision log (``score_arc`` and ``audit_arc_tokenization`` replaced by
``functools.partial`` with ``reference_root``, ``REAL_PROJECT_ROOT`` rebound to a temp copy that
holds ``artifacts/reference``) and the new stage on the same tiny Qwen3 snapshot, datasets and
BOS-adding tokenizer, and compares bytes. The CUDA tests are device-bound: with
``CLOUDRUN_REQUIRE_A4500=1`` (the WSL gate run) a missing A4500 is an error, not a skip.
Reference files come from ``QUANTLAB_ARTIFACTS_ROOT`` (default ``<repo>/artifacts``); tests that
need them skip only when it is absent.
"""

from __future__ import annotations

import ast
import dataclasses
import functools
import gc
import hashlib
import importlib
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import torch

from cloudrun import arms, inputs, score, status
from quantlab import ErrorCode, ErrorSection, PilotError
from quantlab.evaluate import REFERENCE_HASHES
from quantlab.evaluate import encode_pair as ORIGINAL_ENCODE_PAIR
from quantlab.hf32_contract import QWEN3_06B, Arm, Check, HF32Error, Profile, TensorSpec
from quantlab.hf32_contract import ErrorCode as HF32Code
from tests.cloudrun import conftest as cloudrun_gate
from tests.cloudrun.support import PACKAGE_ROOT, REPO_ROOT
from tests.cloudrun.test_inputs import (
    ARTIFACTS,
    PROJECT,
    TINY_VOCAB,
    Datasets,
    TinyModel,
    needs_artifacts,
    write_byte_tokenizer,
    write_datasets,
    write_snapshot,
    write_tiny_qwen3,
)

NO_PROVENANCE = status.Provenance(
    source_sha=None,
    archive_sha256=None,
    hub_commit_sha=None,
    lock_sha256=None,
    image_digest=None,
    model_revision=None,
    device=None,
    flavor=None,
)
REQUIRE_A4500 = "CLOUDRUN_REQUIRE_A4500"
PINS_HF32 = json.loads((REPO_ROOT / "configs" / "hf32-input-pins.json").read_bytes())
PROTOCOL = PINS_HF32["protocol"]


# --------------------------------------------------------------------------- fixtures


@pytest.fixture(autouse=True)
def _restore_torch_flags() -> Iterator[None]:
    """The stage sets process-wide determinism flags; give the rest of the suite its own back."""
    saved = (
        torch.are_deterministic_algorithms_enabled(),
        torch.is_deterministic_algorithms_warn_only_enabled(),
        torch.backends.cudnn.benchmark,
        torch.backends.cudnn.deterministic,
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32,
        os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    )
    yield
    torch.use_deterministic_algorithms(saved[0], warn_only=saved[1])
    torch.backends.cudnn.benchmark = saved[2]
    torch.backends.cudnn.deterministic = saved[3]
    torch.backends.cuda.matmul.allow_tf32 = saved[4]
    torch.backends.cudnn.allow_tf32 = saved[5]
    if saved[6] is None:
        os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
    else:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = saved[6]
    if torch.cuda.is_initialized():  # type: ignore[no-untyped-call]  # unannotated in torch
        # cuBLAS keeps its workspace (":4096:8", 32 MiB) in the caching allocator, and later
        # suites assert that no CUDA allocation survives (tests/hf32/test_hqq.py); release it.
        gc.collect()
        torch._C._cuda_clearCublasWorkspaces()
        torch.cuda.empty_cache()


@pytest.fixture
def require_a4500() -> str:
    """The RTX A4500 as ``cuda:0``. In the gate run (``CLOUDRUN_REQUIRE_A4500=1``) its absence
    fails the test; elsewhere it skips. The device name is printed for the gate output."""
    required = cloudrun_gate._state.enabled
    if not torch.cuda.is_available():
        if required:
            pytest.fail("CUDA is not available, and this gate run requires the RTX A4500")
        pytest.skip("CUDA is not available")
    name = torch.cuda.get_device_name(0)
    if required and "A4500" not in name:
        pytest.fail(f"this gate run requires the RTX A4500, found {name}")
    print(f"CUDA device: {name}; torch {torch.__version__}; CUDA {torch.version.cuda}")
    return "cuda:0"


def reference_repo(root: Path) -> Path:
    """A temp repo copy holding only ``artifacts/reference``; return the repo root."""
    target = root / "repo" / "artifacts" / "reference"
    target.mkdir(parents=True)
    for name in REFERENCE_HASHES:
        shutil.copyfile(ARTIFACTS / "reference" / name, target / name)
    return root / "repo"


def make_request(
    tiny: TinyModel,
    data: Datasets,
    reference_root: Path,
    out: Path,
    **changes: Any,
) -> score.ScoreRequest:
    fields: dict[str, Any] = {
        "arm": Arm.ORIGINAL,
        "profile": tiny.profile,
        "mode": "dev",
        "allow_test": None,
        "model_dir": tiny.model_dir,
        "data_layout": data.layout,
        "data_roots": data.roots,
        "reference_root": reference_root,
        "out": out,
        "device": "cpu",
        "model_pins": tiny.pins_path,
        "dataset_pins": data.pins_path,
        "dataset_pins_sha256": data.pins_sha256,
    }
    fields.update(changes)
    if fields["mode"] == "final" and "allow_test" not in changes:
        fields["allow_test"] = tiny.profile.name
    return score.ScoreRequest(**fields)


def run_stage(
    request: score.ScoreRequest, provenance: status.Provenance = NO_PROVENANCE
) -> dict[str, Any]:
    return score.run_score(request, provenance)


def archive_run() -> Any:
    """``quantlab.run``, imported untyped: it is Windows-centric archive code (ctypes WinDLL), so
    mypy on Linux must not follow it from here."""
    return importlib.import_module("quantlab.run")


def status_lines(out: Path) -> list[dict[str, object]]:
    lines = (out / status.STATUS_FILE).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def tiny_counts(data: Datasets, tiny: TinyModel, split: str) -> tuple[int, int]:
    """Target and item counts of the tiny datasets under the byte tokenizer."""
    from quantlab.scoring_io import _dataset_rows, _local_tokenizer

    rows, items = _dataset_rows(data.files[("wikitext", split)], data.files[("arc", split)])
    tokenizer = _local_tokenizer(tiny.model_dir)
    return len(tokenizer.encode("\n\n".join(rows), add_special_tokens=False)) - 1, len(items)


@pytest.fixture
def world(tmp_path: Path) -> SimpleNamespace:
    """A tiny Qwen3 snapshot, synthetic datasets (both splits) and a reference repo copy."""
    if not (ARTIFACTS / "reference").is_dir():
        if cloudrun_gate._state.enabled:
            pytest.fail("the gate run requires the artifacts root (reference files)")
        pytest.skip("artifacts root absent")
    tiny = write_tiny_qwen3(tmp_path / "model")
    data = write_datasets(tmp_path / "data")
    repo = reference_repo(tmp_path / "copy")
    return SimpleNamespace(tiny=tiny, data=data, repo=repo, ref=repo / "artifacts" / "reference")


def final_counts(monkeypatch: pytest.MonkeyPatch, world: SimpleNamespace) -> None:
    """Let a tiny final run pass the final-count assertion (the real values are tested apart)."""
    targets, items = tiny_counts(world.data, world.tiny, "test")
    monkeypatch.setattr(score, "FINAL_TARGETS", targets)
    monkeypatch.setattr(score, "FINAL_ITEMS", items)


# --------------------------------------------------------------------------- modes


def test_mode_rules() -> None:
    assert score.check_mode("dev", QWEN3_06B, None) == "validation"
    assert score.check_mode("final", QWEN3_06B, "qwen3-0.6b") == "test"
    with pytest.raises(arms.StageRefused, match="final mode needs --allow-test naming"):
        score.check_mode("final", QWEN3_06B, None)
    with pytest.raises(arms.StageRefused, match="final mode needs --allow-test naming"):
        score.check_mode("final", QWEN3_06B, "qwen3-32b")
    with pytest.raises(arms.StageRefused, match="--allow-test is accepted only in final mode"):
        score.check_mode("dev", QWEN3_06B, "qwen3-0.6b")
    with pytest.raises(arms.StageRefused, match="unknown mode 'confirmation'"):
        score.check_mode("confirmation", QWEN3_06B, None)


@pytest.mark.parametrize("device", ["cuda", "cuda:x", "auto", "cuda:01", "mps"])
def test_device_must_be_one_explicit_device(device: str) -> None:
    with pytest.raises(score.ScoreRefused, match="device must be 'cpu' or 'cuda:<index>'"):
        score.check_device(device)
    assert score.check_device("cpu") == "cpu"
    assert score.check_device("cuda:1") == "cuda:1"


@pytest.mark.requires_real
def test_final_without_matching_allow_test_fails_before_reading_anything(
    world: SimpleNamespace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reads: list[object] = []
    monkeypatch.setattr(inputs, "load_dataset_pins", lambda *args: reads.append(args))
    out = tmp_path / "out"
    request = make_request(world.tiny, world.data, world.ref, out, mode="final", allow_test=None)
    with pytest.raises(arms.StageRefused, match="final mode needs --allow-test naming"):
        run_stage(request, NO_PROVENANCE)
    assert reads == []
    assert [line["ok"] for line in status_lines(out)] == [None, False]
    assert not (out / score.SCORE_DIR / "wikitext").exists()


def test_final_counts_are_the_archived_protocol_counts() -> None:
    assert (score.FINAL_TARGETS, score.FINAL_ITEMS) == (299_077, 2_376)
    audits = PROTOCOL["audits"]
    assert audits["wikitext-audit.json"]["fields"]["target_count"] == score.FINAL_TARGETS
    assert audits["arc-audit.json"]["fields"]["n"] == score.FINAL_ITEMS
    assert (score.DEV_MAX_TARGETS, score.DEV_ARC_ITEMS) == (8192, 100)


@pytest.mark.requires_real
def test_final_counts_that_differ_stop_before_the_model_is_loaded(
    world: SimpleNamespace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    loads: list[object] = []
    monkeypatch.setattr(score, "load_sharded_model", lambda *a, **k: loads.append(a))
    out = tmp_path / "out"
    targets, items = tiny_counts(world.data, world.tiny, "test")
    request = make_request(world.tiny, world.data, world.ref, out, mode="final")
    with pytest.raises(score.ScoreRefused) as failure:
        run_stage(request, NO_PROVENANCE)
    assert str(failure.value) == (
        f"final counts differ: n_targets {targets} (expected 299077), "
        f"n_items {items} (expected 2376)"
    )
    assert loads == []
    assert [line["ok"] for line in status_lines(out)] == [None, False]
    assert status_lines(out)[-1]["refusal_id"] == "score-input-counts"


@pytest.mark.requires_real
@needs_artifacts
def test_real_final_inputs_reproduce_the_archived_test_audits() -> None:
    """The final path on the sealed test files and the real 0.6B tokenizer, up to the model."""
    request = score.ScoreRequest(
        arm=Arm.ORIGINAL,
        profile=QWEN3_06B,
        mode="final",
        allow_test="qwen3-0.6b",
        model_dir=ARTIFACTS / "original",
        data_layout="local",
        data_roots={name: PROJECT for name in inputs.DATASETS},
        reference_root=ARTIFACTS / "reference",
        out=Path("unused"),
        device="cpu",
    )
    prepared = score.prepare(request)
    assert prepared.split == "test" and prepared.max_targets is None
    assert {name: file.path for name, file in prepared.dataset_files.items()} == {
        "wikitext": PROJECT / ".review/four-version-pilot/sealed-inputs/wikitext.bin",
        "arc": PROJECT / ".review/four-version-pilot/sealed-inputs/arc.bin",
    }
    golden = PROTOCOL["audits"]
    assert prepared.audits["audit_wikitext_tokens"] == golden["wikitext-audit.json"]["fields"]
    arc = prepared.audits["audit_arc_tokenization"]
    assert {key: arc[key] for key in golden["arc-audit.json"]["fields"]} == (
        golden["arc-audit.json"]["fields"]
    )
    assert prepared.audits["reference_arc_audit"] == {
        "passed": True,
        "tokenization_sha256": golden["arc-audit.json"]["fields"]["tokenization_sha256"],
    }


@pytest.mark.requires_real
@needs_artifacts
def test_real_dev_inputs_reproduce_the_archived_validation_audits() -> None:
    request = score.ScoreRequest(
        arm=Arm.ORIGINAL,
        profile=QWEN3_06B,
        mode="dev",
        allow_test=None,
        model_dir=ARTIFACTS / "original",
        data_layout="local",
        data_roots={name: PROJECT for name in inputs.DATASETS},
        reference_root=ARTIFACTS / "reference",
        out=Path("unused"),
        device="cpu",
    )
    prepared = score.prepare(request)
    assert prepared.split == "validation" and prepared.max_targets == 8192
    assert len(prepared.items) == 100
    golden = PROTOCOL["validation_smoke_audits"]
    assert prepared.audits["audit_wikitext_tokens"] == golden["wikitext-audit.json"]["fields"]
    from quantlab.evaluate import audit_arc_tokenization

    smoke = audit_arc_tokenization(
        prepared.tokenizer, prepared.items[:10], reference_root=ARTIFACTS / "reference"
    )
    fields = golden["arc-audit.json"]["fields"]
    assert {key: smoke[key] for key in fields} == fields


# --------------------------------------------------------------------------- dev opens no test file

# Child program: records every Python-level open (audit hook) and every pyarrow parquet read,
# then runs one path. Kinds: new-dev / new-final (the stage) and old-wrapped / old-unwrapped
# (the archive's score_live_arm with and without the reference_root wrappers).
_CHILD = r"""
import dataclasses, functools, json, os, sys, traceback
spec = json.loads(sys.argv[1])
opened = []
def hook(event, args):
    if event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
        opened.append(os.path.abspath(os.fsdecode(args[0])))
sys.addaudithook(hook)
import pyarrow.parquet as parquet
real_read = parquet.read_table
def spy(source, *args, **kwargs):
    opened.append(os.path.abspath(os.fsdecode(source)))
    return real_read(source, *args, **kwargs)
parquet.read_table = spy
from pathlib import Path
from quantlab.hf32_contract import Arm, Profile
result = {"error": None}
try:
    if spec["kind"].startswith("new"):
        from cloudrun import score, status
        score.FINAL_TARGETS, score.FINAL_ITEMS = spec["final_counts"]
        mode = spec["kind"].removeprefix("new-")
        profile = Profile(**spec["profile"])
        request = score.ScoreRequest(
            arm=Arm.ORIGINAL, profile=profile, mode=mode,
            allow_test=profile.name if mode == "final" else None,
            model_dir=Path(spec["model_dir"]), data_layout="local",
            data_roots={"wikitext": Path(spec["data_root"]), "arc": Path(spec["data_root"])},
            reference_root=Path(spec["reference_root"]), out=Path(spec["out"]), device="cpu",
            model_pins=Path(spec["model_pins"]), dataset_pins=Path(spec["dataset_pins"]),
            dataset_pins_sha256=spec["dataset_pins_sha256"])
        provenance = status.Provenance(*([None] * 8))
        summary = score.run_score(request, provenance)
        result["ppl"] = summary["ppl"]
    else:
        from quantlab import evaluate, run, state_digest
        from quantlab.load import load_model
        from quantlab.scoring_io import _dataset_rows, _local_tokenizer
        from safetensors.torch import load_file
        if spec["kind"] == "old-wrapped":
            reference = Path(spec["reference_root"])
            run.score_arc = functools.partial(evaluate.score_arc, reference_root=reference)
            run.audit_arc_tokenization = functools.partial(
                evaluate.audit_arc_tokenization, reference_root=reference)
            run.REAL_PROJECT_ROOT = Path(spec["repo"])
        model_dir = Path(spec["model_dir"])
        rows, items = _dataset_rows(Path(spec["wiki"]), Path(spec["arc"]))
        tokenizer = _local_tokenizer(model_dir)
        root = Path(spec["out"])
        root.mkdir(parents=True)
        audits = run._audit_pair(tokenizer, rows, items, 8192, root / "audit", root,
                                 lambda *args: None)
        state = load_file(str(model_dir / "model.safetensors"))
        anchor = state_digest(state)
        model, _ = load_model(state, model_dir, "cpu")
        scored = run.score_live_arm(model, tokenizer, rows, items, audits, root / "score", root,
                                    anchor, max_targets=8192)
        result["ppl"] = scored["wikitext"]["ppl"]
except BaseException as error:
    result["error"] = type(error).__name__ + " " + " ".join(map(str, error.args))
    traceback.print_exc()
result["opened"] = sorted(set(opened))
print("RESULT " + json.dumps(result))
"""


def run_child(spec: dict[str, object]) -> dict[str, Any]:
    child = subprocess.run(
        [sys.executable, "-B", "-c", _CHILD, json.dumps(spec)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    lines = [line for line in child.stdout.splitlines() if line.startswith("RESULT ")]
    assert lines, child.stdout + child.stderr
    parsed: dict[str, Any] = json.loads(lines[-1][len("RESULT ") :])
    parsed["stderr"] = child.stderr
    return parsed


def child_spec(world: SimpleNamespace, kind: str, out: Path) -> dict[str, object]:
    targets, items = tiny_counts(world.data, world.tiny, "test")
    return {
        "kind": kind,
        "final_counts": [targets, items],
        "profile": dataclasses.asdict(world.tiny.profile),
        "model_dir": str(world.tiny.model_dir),
        "model_pins": str(world.tiny.pins_path),
        "data_root": str(world.data.roots["wikitext"]),
        "dataset_pins": str(world.data.pins_path),
        "dataset_pins_sha256": world.data.pins_sha256,
        "reference_root": str(world.ref),
        "repo": str(world.repo),
        "wiki": str(world.data.files[("wikitext", "validation")]),
        "arc": str(world.data.files[("arc", "validation")]),
        "out": str(out),
    }


def _resolved(paths: list[str]) -> set[Path]:
    return {Path(path).resolve() for path in paths}


@pytest.mark.requires_real
def test_dev_mode_opens_no_test_file(world: SimpleNamespace, tmp_path: Path) -> None:
    """Every Python open and every parquet read of a dev run, with both splits on disk."""
    test_files = {world.data.files[(name, "test")].resolve() for name in inputs.DATASETS}
    validation = {world.data.files[(name, "validation")].resolve() for name in inputs.DATASETS}
    dev = run_child(child_spec(world, "new-dev", tmp_path / "dev"))
    assert dev["error"] is None, dev["stderr"]
    opened = _resolved(dev["opened"])
    assert validation <= opened  # The instrument sees the dataset reads.
    assert not opened & test_files
    # Control: the same instrument on a final run sees the test files.
    final = run_child(child_spec(world, "new-final", tmp_path / "final"))
    assert final["error"] is None, final["stderr"]
    assert test_files <= _resolved(final["opened"])


@pytest.mark.requires_real
def test_dev_mode_needs_no_test_file(
    tmp_path: Path, world: SimpleNamespace
) -> None:
    data = write_datasets(tmp_path / "validation-only", splits=("validation",))
    assert not any(data.files[(name, "test")].exists() for name in inputs.DATASETS)
    summary = run_stage(make_request(world.tiny, data, world.ref, tmp_path / "out"),
                              NO_PROVENANCE)
    assert (summary["mode"], summary["split"]) == ("dev", "validation")


# --------------------------------------------------------------------------- equivalence


def _old_path(
    world: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    root: Path,
    split: str,
    device: str,
    max_targets: int | None,
    item_limit: int | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The archive's audit pair and ``score_live_arm`` through the reference_root wrappers."""
    from safetensors.torch import load_file

    from quantlab import evaluate, state_digest
    from quantlab.load import load_model
    from quantlab.scoring_io import _dataset_rows, _local_tokenizer

    run = archive_run()
    monkeypatch.setattr(
        run, "score_arc", functools.partial(evaluate.score_arc, reference_root=world.ref)
    )
    monkeypatch.setattr(
        run,
        "audit_arc_tokenization",
        functools.partial(evaluate.audit_arc_tokenization, reference_root=world.ref),
    )
    monkeypatch.setattr(run, "REAL_PROJECT_ROOT", world.repo)
    rows, items = _dataset_rows(
        world.data.files[("wikitext", split)], world.data.files[("arc", split)]
    )
    if item_limit is not None:
        items = items[:item_limit]
    tokenizer = _local_tokenizer(world.tiny.model_dir)
    root.mkdir(parents=True)
    audits = run._audit_pair(
        tokenizer, rows, items, max_targets, root / "audit", root, lambda *args: None
    )
    state = load_file(str(world.tiny.model_dir / "model.safetensors"))
    anchor = state_digest(state)
    assert anchor == world.tiny.anchor
    model, _ = load_model(state, world.tiny.model_dir, device)
    result = run.score_live_arm(
        model, tokenizer, rows, items, audits, root / "score", root, anchor,
        max_targets=max_targets,
    )
    return audits, result


def _equivalence(
    world: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mode: str,
    device: str,
) -> dict[str, Any]:
    if mode == "final":
        final_counts(monkeypatch, world)
    split = score.SPLITS[mode]
    max_targets = score.DEV_MAX_TARGETS if mode == "dev" else None
    item_limit = score.DEV_ARC_ITEMS if mode == "dev" else None
    old_root = tmp_path / "old"
    audits, old = _old_path(world, monkeypatch, old_root, split, device, max_targets, item_limit)
    new_root = tmp_path / "new"
    summary = run_stage(
        make_request(world.tiny, world.data, world.ref, new_root, mode=mode, device=device),
        NO_PROVENANCE,
    )
    assert summary["wikitext"] == old["wikitext"]
    assert summary["arc"] == old["arc"]
    assert summary["audits"]["audit_wikitext_tokens"] == audits["wikitext"]
    assert summary["audits"]["audit_arc_tokenization"] == audits["arc"]
    for relative in (
        "score/wikitext/nll.npy",
        "score/wikitext/partial-nll.jsonl",
        "score/arc/items.jsonl",
        "score/wikitext-score.json",
        "score/arc-score.json",
    ):
        assert (new_root / relative).read_bytes() == (old_root / relative).read_bytes(), relative
    assert summary["loaded_state_anchor"] == world.tiny.anchor
    assert summary["fingerprint"]["placement"]["device"] == device
    return summary


@pytest.mark.requires_real
@pytest.mark.parametrize("mode", score.MODES)
def test_cpu_score_equals_the_archive_score_live_arm(
    world: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mode: str
) -> None:
    summary = _equivalence(world, monkeypatch, tmp_path, mode, "cpu")
    assert summary["fingerprint"]["device"] == "cpu"


@pytest.mark.requires_real
def test_cpu_score_equals_the_archive_on_an_untied_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, world: SimpleNamespace
) -> None:
    untied = write_tiny_qwen3(tmp_path / "untied", tied=False, seed=77)
    assert untied.profile.tied_groups() == []
    world.tiny = untied
    summary = _equivalence(world, monkeypatch, tmp_path, "dev", "cpu")
    assert summary["load"]["tied_storage_groups"] == []


@pytest.mark.requires_real
@pytest.mark.parametrize("mode", score.MODES)
def test_cuda_score_equals_the_archive_score_live_arm(
    world: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    mode: str,
    require_a4500: str,
) -> None:
    summary = _equivalence(world, monkeypatch, tmp_path, mode, require_a4500)
    assert summary["fingerprint"]["device"] == torch.cuda.get_device_name(0)
    print(f"fingerprint device: {summary['fingerprint']['device']}")


def reference_reads(opened: list[str]) -> list[Path]:
    """Opens of the pinned reference files: their names in a folder named ``reference`` (module
    imports open other files of the same names, such as a package's ``model.py``)."""
    return [
        path
        for path in _resolved(opened)
        if path.name in REFERENCE_HASHES and path.parent.name == "reference"
    ]


@pytest.mark.requires_real
def test_archive_reference_reads_hit_the_copy_only_through_the_wrappers(
    world: SimpleNamespace, tmp_path: Path
) -> None:
    """Decision log, reference_root wrappers: the wrapped archive path reads every reference
    file from the temp copy; the unwrapped control does not (it fails or reads elsewhere)."""
    copy = world.ref.resolve()
    wrapped = run_child(child_spec(world, "old-wrapped", tmp_path / "wrapped"))
    assert wrapped["error"] is None, wrapped["stderr"]
    reads = reference_reads(wrapped["opened"])
    assert {path.name for path in reads} == set(REFERENCE_HASHES)
    assert [path for path in reads if path.parent != copy] == []
    control = run_child(child_spec(world, "old-unwrapped", tmp_path / "unwrapped"))
    elsewhere = [path for path in reference_reads(control["opened"]) if path.parent != copy]
    assert control["error"] is not None or elsewhere
    # The new stage reads references only from its reference_root.
    new = run_child(child_spec(world, "new-dev", tmp_path / "new"))
    assert new["error"] is None, new["stderr"]
    new_reads = reference_reads(new["opened"])
    assert {path.name for path in new_reads} == set(REFERENCE_HASHES)
    assert [path for path in new_reads if path.parent != copy] == []


# --------------------------------------------------------------------------- reference_arc_audit


def _arc_case(world: SimpleNamespace, count: int = 6) -> tuple[Any, list[dict[str, object]]]:
    from quantlab.scoring_io import _dataset_rows, _local_tokenizer

    _, items = _dataset_rows(
        world.data.files[("wikitext", "validation")], world.data.files[("arc", "validation")]
    )
    return _local_tokenizer(world.tiny.model_dir), items[:count]


def _both_reference_audits(
    monkeypatch: pytest.MonkeyPatch, repo: Path, tokenizer: Any, items: list[Any],
    audited: dict[str, object],
) -> tuple[object, object]:
    """(old outcome, new outcome): ``None`` or the derived hash on success, else (code, section)."""
    run = archive_run()
    monkeypatch.setattr(run, "REAL_PROJECT_ROOT", repo)
    outcomes: list[object] = []
    for call in (
        lambda: run.reference_arc_audit(tokenizer, items, audited),
        lambda: score.reference_arc_audit(
            tokenizer, items, audited, reference_root=repo / "artifacts" / "reference"
        ),
    ):
        try:
            outcomes.append(call())
        except PilotError as error:
            outcomes.append((error.code, error.section))
    return outcomes[0], outcomes[1]


@pytest.mark.requires_real
def test_reference_arc_audit_port_equals_the_archive(
    world: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    from quantlab.evaluate import audit_arc_tokenization

    tokenizer, items = _arc_case(world)
    audited = audit_arc_tokenization(tokenizer, items, reference_root=world.ref)
    old, new = _both_reference_audits(monkeypatch, world.repo, tokenizer, items, audited)
    assert old is None and new == audited["tokenization_sha256"]
    changed = dict(audited, tokenization_sha256="0" * 64)
    refused = (ErrorCode.PROTOCOL_INVALID, ErrorSection.ARC)
    assert _both_reference_audits(monkeypatch, world.repo, tokenizer, items, changed) == (
        refused,
        refused,
    )


@pytest.mark.requires_real
def test_reference_arc_audit_refuses_a_changed_model_py_like_the_archive(
    world: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    from quantlab.evaluate import audit_arc_tokenization

    tokenizer, items = _arc_case(world)
    audited = audit_arc_tokenization(tokenizer, items, reference_root=world.ref)
    model_py = world.ref / "model.py"
    model_py.write_bytes(model_py.read_bytes() + b"\n")
    refused = (ErrorCode.PROTOCOL_INVALID, ErrorSection.ARC)
    assert _both_reference_audits(monkeypatch, world.repo, tokenizer, items, audited) == (
        refused,
        refused,
    )


@pytest.mark.requires_real
@needs_artifacts
def test_reference_arc_audit_port_equals_the_archive_on_real_validation_items(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from quantlab.evaluate import audit_arc_tokenization
    from quantlab.scoring_io import _dataset_rows, _local_tokenizer

    repo = reference_repo(tmp_path)
    _, items = _dataset_rows(
        ARTIFACTS / "data" / "wikitext" / "validation.parquet",
        ARTIFACTS / "data" / "arc" / "validation.parquet",
    )
    items = items[:40]
    tokenizer = _local_tokenizer(ARTIFACTS / "original")
    audited = audit_arc_tokenization(tokenizer, items, reference_root=repo / "artifacts/reference")
    old, new = _both_reference_audits(monkeypatch, repo, tokenizer, items, audited)
    assert old is None and new == audited["tokenization_sha256"]


def _bos_in_context(tokenizer: Any, context: str, continuation: str) -> Any:
    """Mutant: the context is encoded with special tokens, as a default ``encode`` would."""
    _, cont, merge, mismatch = ORIGINAL_ENCODE_PAIR(tokenizer, context, continuation)
    return tokenizer.encode(context), cont, merge, mismatch


def _drop_first_continuation_token(tokenizer: Any, context: str, continuation: str) -> Any:
    """Mutant: the split point is one token late, so the continuation loses its first token."""
    ctx, cont, merge, mismatch = ORIGINAL_ENCODE_PAIR(tokenizer, context, continuation)
    return ctx, cont[1:], merge, mismatch


ENCODE_PAIR_MUTANTS = {
    "bos_in_context": _bos_in_context,
    "continuation_one_token_late": _drop_first_continuation_token,
}


@pytest.mark.requires_real
@pytest.mark.parametrize("mutant", sorted(ENCODE_PAIR_MUTANTS))
def test_an_encode_pair_mutation_turns_reference_arc_audit_red(
    world: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mutant: str
) -> None:
    """Required mutation proof: a mutated ``evaluate.encode_pair`` changes the audited
    tokenization, and the independent re-derivation refuses it in the stage."""
    from quantlab import evaluate

    request = make_request(world.tiny, world.data, world.ref, tmp_path / "out")
    clean = score.prepare(request).audits["audit_arc_tokenization"]["tokenization_sha256"]
    monkeypatch.setattr(evaluate, "encode_pair", ENCODE_PAIR_MUTANTS[mutant])
    tokenizer, items = _arc_case(world, score.DEV_ARC_ITEMS)
    mutated = evaluate.audit_arc_tokenization(tokenizer, items, reference_root=world.ref)
    assert mutated["tokenization_sha256"] != clean  # The mutation is not vacuous.
    with pytest.raises(PilotError) as failure:
        score.prepare(request)
    assert (failure.value.code, failure.value.section) == (
        ErrorCode.PROTOCOL_INVALID,
        ErrorSection.ARC,
    )
    out = tmp_path / "stage"
    with pytest.raises(PilotError):
        run_stage(make_request(world.tiny, world.data, world.ref, out), NO_PROVENANCE)
    assert not (out / score.SCORE_DIR / "wikitext").exists()


# --------------------------------------------------------------------------- reference_root rule

REFERENCE_CALLS = frozenset({"score_arc", "audit_arc_tokenization", "_references"})


def reference_root_violations(tree: ast.AST) -> list[tuple[int, str]]:
    """Calls to the reference readers without ``reference_root=``, other uses of them (passing
    them around), and any use of the frozen Windows default ``REFERENCE``."""
    called: set[int] = set()
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = func.id if isinstance(func, ast.Name) else (
            func.attr if isinstance(func, ast.Attribute) else None
        )
        if name in REFERENCE_CALLS:
            called.add(id(func))
            if not any(keyword.arg == "reference_root" for keyword in node.keywords):
                found.append((node.lineno, f"{name} without reference_root"))
    for node in ast.walk(tree):
        name = node.id if isinstance(node, ast.Name) else (
            node.attr if isinstance(node, ast.Attribute) else None
        )
        if name in REFERENCE_CALLS and id(node) not in called:
            found.append((cast(Any, node).lineno, f"{name} used outside a call"))
        if name == "REFERENCE":
            found.append((cast(Any, node).lineno, "REFERENCE default used"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and any(
            alias.name == "REFERENCE" for alias in node.names
        ):
            found.append((node.lineno, "REFERENCE default imported"))
    return sorted(found)


@pytest.mark.parametrize(
    "path", sorted(PACKAGE_ROOT.rglob("*.py")), ids=lambda p: p.relative_to(PACKAGE_ROOT).as_posix()
)
def test_every_cloudrun_reference_reader_call_passes_reference_root(path: Path) -> None:
    assert reference_root_violations(ast.parse(path.read_text(encoding="utf-8"))) == []


def test_score_calls_every_reference_reader() -> None:
    tree = ast.parse((PACKAGE_ROOT / "score.py").read_text(encoding="utf-8"))
    names = {
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert REFERENCE_CALLS <= names


def test_reference_root_rule_detects_planted_omissions() -> None:
    planted = (
        "from quantlab.evaluate import REFERENCE\n"
        "score_arc(model, tokenizer, items, directory, root)\n"
        "evaluate.audit_arc_tokenization(tokenizer, items)\n"
        "_references(root)\n"
        "reader = functools.partial(score_arc, reference_root=x)\n"
        "score_arc(model, tokenizer, items, directory, root, reference_root=x)\n"
        "path = REFERENCE / 'model.py'\n"
    )
    assert reference_root_violations(ast.parse(planted)) == [
        (1, "REFERENCE default imported"),
        (2, "score_arc without reference_root"),
        (3, "audit_arc_tokenization without reference_root"),
        (4, "_references without reference_root"),
        (5, "score_arc used outside a call"),
        (7, "REFERENCE default used"),
    ]


# --------------------------------------------------------------------------- anchor checks


def _position_case(world: SimpleNamespace) -> tuple[Any, Any, list[str], list[Any], Any]:
    from quantlab import state_digest
    from quantlab.evaluate import audit_arc_tokenization, audit_wikitext_tokens
    from tests.test_evaluate import CharacterTokenizer, PositionModel, arc_item

    model, tokenizer = PositionModel(), CharacterTokenizer()
    rows, items = ["x" * 700, "", "é"], [arc_item(i) for i in range(4)]
    audits = {
        "wikitext": audit_wikitext_tokens(tokenizer, rows, None),
        "arc": audit_arc_tokenization(tokenizer, items, reference_root=world.ref),
    }
    return model, tokenizer, rows, items, (audits, state_digest(model.state_dict()))


def _score_arm(world: SimpleNamespace, tmp_path: Path, *, anchor: str | None = None,
               model: Any = None) -> tuple[dict[str, Any], Path]:
    position, tokenizer, rows, items, (audits, real_anchor) = _position_case(world)
    directory = tmp_path / "score"
    directory.mkdir()
    result = score.score_arm(
        position if model is None else model, tokenizer, rows, items, audits, directory, tmp_path,
        real_anchor if anchor is None else anchor, max_targets=None, reference_root=world.ref,
    )
    return result, directory


@pytest.mark.requires_real
def test_score_arm_writes_both_records(world: SimpleNamespace, tmp_path: Path) -> None:
    result, directory = _score_arm(world, tmp_path)
    assert set(result) == {"wikitext", "arc"}
    for name in ("wikitext", "arc"):
        assert json.loads((directory / f"{name}-score.json").read_bytes()) == result[name]


@pytest.mark.requires_real
def test_anchor_mismatch_before_scoring_stops_before_any_scorer(
    world: SimpleNamespace, tmp_path: Path
) -> None:
    with pytest.raises(PilotError) as failure:
        _score_arm(world, tmp_path, anchor="0" * 64)
    assert (failure.value.code, failure.value.section) == (ErrorCode.INTEGRITY, ErrorSection.STATE)
    assert not (tmp_path / "score" / "wikitext").exists()


@pytest.mark.requires_real
@pytest.mark.parametrize("after", ["wikitext", "arc"])
def test_state_changed_after_a_scorer_fails_its_anchor_check(
    world: SimpleNamespace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, after: str
) -> None:
    """A state change between scorers (here: inside the match call that follows a scorer) is
    caught by the anchor check after that scorer."""
    model = _position_case(world)[0]
    calls: list[str] = []
    from quantlab.scoring_io import match_scored_inputs as real

    def match_then_change(wiki: Any, arc: Any, audits: Any) -> None:
        real(wiki, arc, audits)
        calls.append("wikitext" if wiki is not None else "arc")
        if calls[-1] == after:
            with torch.no_grad():
                model.anchor.add_(1)

    monkeypatch.setattr(score, "match_scored_inputs", match_then_change)
    with pytest.raises(PilotError) as failure:
        _score_arm(world, tmp_path, model=model)
    assert (failure.value.code, failure.value.section) == (ErrorCode.INTEGRITY, ErrorSection.STATE)
    assert (tmp_path / "score" / "wikitext-score.json").exists()
    assert (tmp_path / "score" / "arc").exists() == (after == "arc")


@pytest.mark.requires_real
def test_a_failed_match_keeps_the_completed_record(
    world: SimpleNamespace, tmp_path: Path
) -> None:
    position, tokenizer, rows, items, (audits, anchor) = _position_case(world)
    audits["arc"] = dict(audits["arc"], tokenization_sha256="0" * 64)
    directory = tmp_path / "score"
    directory.mkdir()
    with pytest.raises(PilotError) as failure:
        score.score_arm(position, tokenizer, rows, items, audits, directory, tmp_path, anchor,
                        max_targets=None, reference_root=world.ref)
    assert (failure.value.code, failure.value.section) == (
        ErrorCode.FREEZE_MISMATCH,
        ErrorSection.AUDIT,
    )
    assert (directory / "wikitext-score.json").exists() and (directory / "arc-score.json").exists()


# --------------------------------------------------------------------------- summary and status


@pytest.mark.requires_real
def test_summary_fields_counts_and_status(world: SimpleNamespace, tmp_path: Path) -> None:
    out = tmp_path / "out"
    summary = run_stage(make_request(world.tiny, world.data, world.ref, out), NO_PROVENANCE)
    assert json.loads((out / "score" / "score-summary.json").read_bytes()) == summary
    for field in (
        "profile", "arm", "mode", "split", "max_targets", "n_targets", "n_items", "nll", "items",
        "loaded_state_anchor", "input_run_id", "input_manifest_sha256", "fingerprint", "audits",
    ):
        assert field in summary, field
    assert (summary["profile"], summary["arm"], summary["mode"], summary["split"]) == (
        "test-tiny-qwen3", "original", "dev", "validation",
    )
    assert summary["max_targets"] == 8192
    assert summary["input_run_id"] is None and summary["input_manifest_sha256"] is None
    nll = np.load(out / "score/wikitext/nll.npy", allow_pickle=False)
    items_raw = (out / "score/arc/items.jsonl").read_bytes()
    assert summary["nll"] == {
        "path": "score/wikitext/nll.npy",
        "sha256": hashlib.sha256((out / "score/wikitext/nll.npy").read_bytes()).hexdigest(),
        "dtype": "<f8",
        "count": nll.shape[0],
        "nbytes": (out / "score/wikitext/nll.npy").stat().st_size,
    }
    assert nll.dtype == np.float64 and nll.shape[0] == summary["n_targets"]
    assert summary["items"] == {
        "path": "score/arc/items.jsonl",
        "sha256": hashlib.sha256(items_raw).hexdigest(),
        "dtype": "jsonl",
        "count": summary["n_items"],
        "nbytes": len(items_raw),
    }
    assert items_raw.count(b"\n") == summary["n_items"] == 6
    assert tuple(summary["audits"]) == score.AUDIT_NAMES
    assert summary["audits"]["reference_arc_audit"]["tokenization_sha256"] == (
        summary["arc"]["tokenization_sha256"]
    )
    assert summary["loaded_state_anchor"] == world.tiny.anchor
    assert summary["model_revision"] == world.tiny.profile.revision
    assert summary["datasets"]["wikitext"]["split"] == "validation"
    lines = status_lines(out)
    assert [line["ok"] for line in lines] == [None, True]
    assert (lines[1]["stage"], lines[1]["arm"], lines[1]["mode"]) == ("score", "original", "dev")
    assert lines[1]["bytes_written"] == status.bytes_under(out)
    assert lines[1]["process_peak_rss_bytes"] is None  # Not measured by this stage.


@pytest.mark.requires_real
def test_fingerprint_fields_are_exactly_the_listed_ones(
    world: SimpleNamespace, tmp_path: Path
) -> None:
    expected = (
        "device", "flavor", "driver", "torch", "cuda", "cudnn", "attention_implementation",
        "deterministic_flags", "cuda_matmul_allow_tf32", "cudnn_allow_tf32", "reference_hashes",
        "model_dtype", "placement",
    )
    assert score.FINGERPRINT_FIELDS == expected
    summary = run_stage(
        make_request(world.tiny, world.data, world.ref, tmp_path / "out", flavor="local-cpu"),
        NO_PROVENANCE,
    )
    fingerprint = summary["fingerprint"]
    assert tuple(fingerprint) == expected
    assert fingerprint["deterministic_flags"] == dict(score.EXPECTED_FLAGS)
    assert fingerprint["cuda_matmul_allow_tf32"] is False and fingerprint["cudnn_allow_tf32"] is False
    assert fingerprint["reference_hashes"] == REFERENCE_HASHES
    assert (fingerprint["model_dtype"], fingerprint["attention_implementation"]) == (
        "torch.bfloat16", "eager",
    )
    assert fingerprint["placement"] == {"device": "cpu", "single_device": True, "device_map": None}
    assert fingerprint["flavor"] == "local-cpu"
    assert fingerprint["torch"] == str(torch.__version__)


@pytest.mark.requires_real
def test_an_existing_score_folder_is_never_reused(world: SimpleNamespace, tmp_path: Path) -> None:
    out = tmp_path / "out"
    (out / score.SCORE_DIR).mkdir(parents=True)
    with pytest.raises(FileExistsError):
        run_stage(make_request(world.tiny, world.data, world.ref, out), NO_PROVENANCE)
    assert [line["ok"] for line in status_lines(out)] == [None, False]


@pytest.mark.requires_real
def test_a_decoded_arm_scores_the_dense_source_it_is_given(
    world: SimpleNamespace, tmp_path: Path
) -> None:
    dense = inputs.resolve_model(world.tiny.model_dir, world.tiny.profile, world.tiny.pins_path)
    summary = run_stage(
        make_request(
            world.tiny, world.data, world.ref, tmp_path / "out", arm=Arm.MAGNITUDE,
            source=dense.source, anchor=world.tiny.anchor, input_run_id="20261023T000000Z-0a1b2c3d",
            input_manifest_sha256="7" * 64,
        ),
        NO_PROVENANCE,
    )
    assert (summary["arm"], summary["input_run_id"], summary["input_manifest_sha256"]) == (
        "magnitude", "20261023T000000Z-0a1b2c3d", "7" * 64,
    )


@pytest.mark.requires_real
def test_a_decoded_arm_with_a_wrong_anchor_is_refused(
    world: SimpleNamespace, tmp_path: Path
) -> None:
    dense = inputs.resolve_model(world.tiny.model_dir, world.tiny.profile, world.tiny.pins_path)
    out = tmp_path / "out"
    with pytest.raises(PilotError) as failure:
        run_stage(
            make_request(world.tiny, world.data, world.ref, out, arm=Arm.HQQ4,
                         source=dense.source, anchor="0" * 64, input_run_id="run",
                         input_manifest_sha256="7" * 64),
            NO_PROVENANCE,
        )
    assert (failure.value.code, failure.value.section) == (ErrorCode.INTEGRITY, ErrorSection.STATE)
    assert status_lines(out)[-1]["refusal_id"] == "score-state-anchor"
    assert not (out / score.SCORE_DIR / "wikitext").exists()


@pytest.mark.requires_real
@pytest.mark.parametrize(
    ("arm", "changes", "message"),
    [
        (Arm.HQQ8, {}, "a decoded arm needs its dense source, anchor and input package"),
        (Arm.ORIGINAL, {"anchor": "0" * 64}, "the original arm takes no dense source"),
        (Arm.ORIGINAL, {"input_run_id": "run"}, "the original arm takes no dense source"),
    ],
)
def test_arm_inputs_are_checked(
    world: SimpleNamespace, tmp_path: Path, arm: Arm, changes: dict[str, Any], message: str
) -> None:
    request = make_request(world.tiny, world.data, world.ref, tmp_path / "out", arm=arm, **changes)
    with pytest.raises(score.ScoreRefused, match=message):
        run_stage(request, NO_PROVENANCE)


# --------------------------------------------------------------------------- run_command


# score.run_command moved to the P6 stage chain (cloudrun.stages.run_command); its argument
# mapping and the registered-profile check are tested in test_stages.py.


# --------------------------------------------------------------------------- failing fixtures


@pytest.mark.requires_real
def test_a_wrong_dataset_hash_fails_the_stage(world: SimpleNamespace, tmp_path: Path) -> None:
    target = world.data.files[("wikitext", "validation")]
    raw = bytearray(target.read_bytes())
    raw[100] ^= 0x01
    target.write_bytes(bytes(raw))
    out = tmp_path / "out"
    with pytest.raises(inputs.InputRefused, match="wikitext validation: bytes differ from the pin"):
        run_stage(make_request(world.tiny, world.data, world.ref, out), NO_PROVENANCE)
    assert [line["ok"] for line in status_lines(out)] == [None, False]
    assert status_lines(out)[-1]["refusal_id"] == "input-dataset-hash"


@pytest.mark.requires_real
def test_a_wrong_revision_fails_the_stage(world: SimpleNamespace, tmp_path: Path) -> None:
    wrong = dataclasses.replace(world.tiny.profile, revision="2" * 40)
    out = tmp_path / "out"
    with pytest.raises(HF32Error) as failure:
        run_stage(
            make_request(world.tiny, world.data, world.ref, out, profile=wrong), NO_PROVENANCE
        )
    assert (failure.value.code, failure.value.check) == (HF32Code.CONFIG, Check.SOURCE_CONFIG)
    assert status_lines(out)[-1]["refusal_id"] == "input-model-revision"
    assert not (out / score.SCORE_DIR / "wikitext").exists()


@pytest.mark.requires_real
@pytest.mark.parametrize("name", sorted(REFERENCE_HASHES))
def test_a_changed_reference_file_fails_the_stage(
    world: SimpleNamespace, tmp_path: Path, name: str
) -> None:
    path = world.ref / name
    path.write_bytes(path.read_bytes() + b" ")
    out = tmp_path / "out"
    with pytest.raises(PilotError) as failure:
        run_stage(make_request(world.tiny, world.data, world.ref, out), NO_PROVENANCE)
    assert (failure.value.code, failure.value.section) == (ErrorCode.INTEGRITY, ErrorSection.AUDIT)
    assert status_lines(out)[-1]["refusal_id"] == "score-reference-file"
    assert not (out / score.SCORE_DIR / "wikitext").exists()


# --------------------------------------------------------------------------- runtime audit


def flag_mutant(kind: str) -> Callable[[], dict[str, object]]:
    """``deterministic_settings`` followed by one flag change; returns the live flags, so the
    loader's own before/after comparison stays consistent and only the value audit can see it."""
    from quantlab.load import _deterministic_flags, deterministic_settings

    def settings() -> dict[str, object]:
        deterministic_settings()
        if kind == "tf32":
            torch.backends.cuda.matmul.allow_tf32 = True
        else:
            torch.use_deterministic_algorithms(False)
        return _deterministic_flags()

    return settings


FLAG_MUTANTS = {"tf32": "cuda_matmul_allow_tf32", "determinism_off": "deterministic_algorithms"}


def apply_flag_mutant(monkeypatch: pytest.MonkeyPatch, kind: str) -> None:
    from quantlab import hf32_load

    mutant = flag_mutant(kind)
    monkeypatch.setattr(score, "deterministic_settings", mutant)
    monkeypatch.setattr(hf32_load, "deterministic_settings", mutant)


@pytest.mark.requires_real
@pytest.mark.parametrize("kind", sorted(FLAG_MUTANTS))
def test_cpu_flag_mutations_fail_the_runtime_audit(
    world: SimpleNamespace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    apply_flag_mutant(monkeypatch, kind)
    out = tmp_path / "out"
    with pytest.raises(score.ScoreRefused) as failure:
        run_stage(make_request(world.tiny, world.data, world.ref, out), NO_PROVENANCE)
    assert str(failure.value) == (
        "runtime audit: flags differ from the required values: " + FLAG_MUTANTS[kind]
    )
    assert not (out / score.SCORE_DIR / "wikitext").exists()


@pytest.mark.requires_real
def test_a_flag_changed_between_scorers_fails_the_audit_after_scoring(
    world: SimpleNamespace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from quantlab.scoring_io import match_scored_inputs as real

    def match_then_flip(wiki: Any, arc: Any, audits: Any) -> None:
        real(wiki, arc, audits)
        if wiki is not None:
            torch.backends.cuda.matmul.allow_tf32 = True

    monkeypatch.setattr(score, "match_scored_inputs", match_then_flip)
    out = tmp_path / "out"
    with pytest.raises(score.ScoreRefused) as failure:
        run_stage(make_request(world.tiny, world.data, world.ref, out))
    assert str(failure.value) == (
        "runtime audit: flags differ from the required values: cuda_matmul_allow_tf32"
    )
    assert (out / score.SCORE_DIR / "arc-score.json").exists()
    assert not (out / score.SCORE_DIR / score.SUMMARY_NAME).exists()


@pytest.mark.requires_real
def test_a_fingerprint_change_during_scoring_is_refused(
    world: SimpleNamespace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cloudrun import runtime

    drivers = iter(["596.52", "601.00"])
    monkeypatch.setattr(runtime, "_driver_version", lambda: next(drivers))
    out = tmp_path / "out"
    with pytest.raises(score.ScoreRefused, match="runtime audit: the fingerprint changed during"):
        run_stage(make_request(world.tiny, world.data, world.ref, out))
    assert not (out / score.SCORE_DIR / score.SUMMARY_NAME).exists()


class Fp32Toy(torch.nn.Module):
    """BF16 weights used through float32 matmuls of width ``hidden``: TF32 changes their bits."""

    def __init__(self, vocab: int, hidden: int) -> None:
        super().__init__()
        self.config = SimpleNamespace(_attn_implementation="eager")
        self.embed = torch.nn.Parameter(torch.zeros(vocab, hidden, dtype=torch.bfloat16))
        self.head = torch.nn.Parameter(torch.zeros(vocab, hidden, dtype=torch.bfloat16))
        self.mix = torch.nn.Parameter(torch.zeros(hidden, hidden, dtype=torch.bfloat16))

    def tie_weights(self) -> None:
        return None

    def forward(self, input_ids: torch.Tensor) -> SimpleNamespace:
        hidden = torch.tanh(self.embed[input_ids[0]].float() @ self.mix.float())
        return SimpleNamespace(logits=(hidden @ self.head.float().T)[None])


def write_fp32_toy(root: Path, hidden: int = 512) -> TinyModel:
    """A snapshot of ``Fp32Toy`` with its test-only profile and pins (Qwen3 config fields)."""
    from transformers import Qwen3Config

    from quantlab import state_digest
    from tests.hf32.support import synthetic_profile

    model_dir = root / "fp32-toy"
    model_dir.mkdir(parents=True)
    fields: dict[str, Any] = {
        "vocab_size": TINY_VOCAB, "hidden_size": hidden, "intermediate_size": 128,
        "num_hidden_layers": 1, "num_attention_heads": 1, "num_key_value_heads": 1,
        "head_dim": 128, "tie_word_embeddings": False,
    }
    Qwen3Config(**fields).save_pretrained(str(model_dir))  # type: ignore[no-untyped-call]
    write_byte_tokenizer(model_dir)
    generator = torch.Generator().manual_seed(912)
    shapes = {"embed": (TINY_VOCAB, hidden), "head": (TINY_VOCAB, hidden), "mix": (hidden, hidden)}
    state = {
        name: (torch.randn(shape, generator=generator) * 0.05).to(torch.bfloat16)
        for name, shape in shapes.items()
    }
    revision = "3" * 40
    pins_path, pins_sha256 = write_snapshot(
        model_dir, state, model_id="test/fp32-toy", revision=revision
    )
    profile = synthetic_profile(
        {name: TensorSpec(shape, None) for name, shape in shapes.items()},
        name="test-fp32-toy", model_id="test/fp32-toy", revision=revision,
        pins_file="fp32-toy-pins.json", pins_sha256=pins_sha256, shard_count=1,
        single_file="model.safetensors", **fields,
    )
    return TinyModel(model_dir, cast(Profile, profile), pins_path, state, state_digest(state))


def use_fp32_toy(monkeypatch: pytest.MonkeyPatch, hidden: int = 512) -> None:
    from quantlab import hf32_load

    monkeypatch.setattr(
        hf32_load.AutoModelForCausalLM, "from_config",
        lambda config, **kwargs: Fp32Toy(TINY_VOCAB, hidden),
    )


@pytest.mark.requires_real
def test_fp32_toy_scores_through_the_stage_on_cpu(
    world: SimpleNamespace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    toy = write_fp32_toy(tmp_path / "toy")
    use_fp32_toy(monkeypatch)
    summary = run_stage(make_request(toy, world.data, world.ref, tmp_path / "out"),
                              NO_PROVENANCE)
    assert summary["loaded_state_anchor"] == toy.anchor


def _toy_nll(toy: TinyModel, world: SimpleNamespace, root: Path, device: str, tf32: bool) -> bytes:
    """``score_wikitext`` of the toy on ``device`` with deterministic settings and TF32 set."""
    from quantlab.evaluate import score_wikitext
    from quantlab.load import deterministic_settings
    from quantlab.scoring_io import _dataset_rows, _local_tokenizer

    deterministic_settings()
    torch.backends.cuda.matmul.allow_tf32 = tf32
    model = Fp32Toy(TINY_VOCAB, 512)
    model.load_state_dict(toy.state)
    model.to(device).eval()
    rows, _ = _dataset_rows(
        world.data.files[("wikitext", "validation")], world.data.files[("arc", "validation")]
    )
    result = score_wikitext(model, _local_tokenizer(toy.model_dir), rows, None, root / "wiki", root)
    return (root / cast(str, result["nll_file"])).read_bytes()


@pytest.mark.requires_real
@pytest.mark.parametrize("kind", sorted(FLAG_MUTANTS))
def test_cuda_flag_mutations_fail_the_runtime_audit(
    world: SimpleNamespace,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    require_a4500: str,
) -> None:
    """CUDA, with float32 matmuls wide enough that TF32 changes the scored bits: the stage
    scores the toy with the real flags, and refuses it with either flag mutation."""
    toy = write_fp32_toy(tmp_path / "toy")
    off = _toy_nll(toy, world, tmp_path / "tf32-off", require_a4500, tf32=False)
    on = _toy_nll(toy, world, tmp_path / "tf32-on", require_a4500, tf32=True)
    assert off != on  # TF32 changes this model's bits, so the flag matters.
    use_fp32_toy(monkeypatch)
    clean = run_stage(
        make_request(toy, world.data, world.ref, tmp_path / "clean", device=require_a4500),
        NO_PROVENANCE,
    )
    assert (tmp_path / "clean" / "score/wikitext/nll.npy").read_bytes() == off
    assert clean["fingerprint"]["cuda_matmul_allow_tf32"] is False
    apply_flag_mutant(monkeypatch, kind)
    out = tmp_path / "mutated"
    with pytest.raises(score.ScoreRefused) as failure:
        run_stage(make_request(toy, world.data, world.ref, out, device=require_a4500),
                        NO_PROVENANCE)
    assert str(failure.value) == (
        "runtime audit: flags differ from the required values: " + FLAG_MUTANTS[kind]
    )
    print(f"{kind}: refused on {torch.cuda.get_device_name(0)}")


# --------------------------------------------------------------------------- import order


def test_importing_score_leaves_a_visible_hqq_unloaded(tmp_path: Path) -> None:
    """Decision log, "P1b host module": dense imports run before score imports quantlab.load."""
    visible = tmp_path / "visible"
    package = visible / "hqq"
    package.mkdir(parents=True)
    sentinel = tmp_path / "executed"
    (package / "__init__.py").write_text(
        "from pathlib import Path\nPath(" + repr(str(sentinel)) + ").touch()\n", encoding="utf-8"
    )
    metadata = visible / "hqq-0.2.8.post1.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text("Name: hqq\nVersion: 0.2.8.post1\n", encoding="utf-8")
    code = (
        "import importlib, importlib.metadata, importlib.util, sys\n"
        "sys.path[:0] = sys.argv[1:3]\n"
        "assert importlib.util.find_spec('hqq') is not None\n"
        "assert importlib.metadata.version('hqq') == '0.2.8.post1'\n"
        "importlib.import_module(sys.argv[3])\n"
        "print('HQQ', any(n == 'hqq' or n.startswith('hqq.') for n in sys.modules))\n"
    )

    def child(module: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-I", "-B", "-c", code, str(REPO_ROOT), str(visible), module],
            capture_output=True, text=True, timeout=300, check=False,
        )

    clean = child("cloudrun.score")
    assert clean.returncode == 0, clean.stdout + clean.stderr
    assert "HQQ False" in clean.stdout
    assert not sentinel.exists()
    control = child("quantlab.load")  # Without dense imports, transformers loads the hqq.
    assert sentinel.exists(), control.stdout + control.stderr


# --------------------------------------------------------------------------- command line


def test_cli_score_choices_match_their_sources() -> None:
    from cloudrun import arms
    from quantlab.hf32_contract import PROFILES

    assert arms.ARMS == tuple(arm.value for arm in Arm)
    assert arms.PROFILES == tuple(PROFILES)
    assert arms.MODES == score.MODES
    assert arms.DATA_LAYOUTS == inputs.LAYOUTS


@pytest.mark.parametrize(
    ("mode_args", "expected"),
    [(["--dev"], "dev"), (["--mode", "dev"], "dev"), (["--final"], "final"),
     (["--mode", "final"], "final")],
)
def test_cli_score_mode_spellings(mode_args: list[str], expected: str) -> None:
    from cloudrun import cli

    args = cli.build_parser().parse_args(
        ["score", "--arm", "original", "--profile", "qwen3-0.6b", *mode_args, "--inputs",
         "model=m", "wikitext=p", "arc=p", "reference=r", "--data-layout", "local",
         "--out", "o", "--device", "cpu"]
    )
    assert args.mode == expected and args.allow_test is None


@pytest.mark.parametrize("mode_args", [[], ["--dev", "--final"], ["--mode", "dev", "--final"]])
def test_cli_score_needs_exactly_one_mode(
    mode_args: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    from cloudrun import cli

    with pytest.raises(SystemExit) as stop:
        cli.build_parser().parse_args(
            ["score", "--arm", "original", "--profile", "qwen3-0.6b", *mode_args, "--inputs",
             "model=m", "wikitext=p", "arc=p", "reference=r", "--data-layout", "local",
             "--out", "o", "--device", "cpu"]
        )
    assert stop.value.code == 2
    assert "--mode" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("mode_args", "message"),
    [
        (["--final"], "final mode needs --allow-test naming the profile"),
        (["--final", "--allow-test", "qwen3-32b"], "final mode needs --allow-test naming"),
        (["--dev", "--allow-test", "qwen3-0.6b"], "--allow-test is accepted only in final mode"),
    ],
)
def test_cli_score_refuses_test_access_without_its_flag(
    tmp_path: Path, mode_args: list[str], message: str
) -> None:
    from tests.cloudrun.support import run_python

    out = tmp_path / "out"
    result = run_python(
        "-m", "cloudrun", "score", "--arm", "original", "--profile", "qwen3-0.6b", *mode_args,
        "--inputs", f"model={tmp_path / 'model'}", f"wikitext={tmp_path}", f"arc={tmp_path}",
        f"reference={tmp_path / 'reference'}", "--data-layout", "local", "--out", str(out),
        "--device", "cpu",
    )
    assert result.returncode == 1, result.stdout + result.stderr
    # P6: the stage chain checks the request first, inside the score status lines.
    assert f"cloudrun.stages.StageRefused: {message}" in result.stderr
    lines = status_lines(out)
    assert [line["ok"] for line in lines] == [None, False]
    assert (lines[1]["stage"], lines[1]["profile"], lines[1]["model_revision"]) == (
        "score", "qwen3-0.6b", QWEN3_06B.revision,
    )
    assert not (out / score.SCORE_DIR).exists()


@pytest.mark.requires_real
def test_original_accepts_and_records_input_run_binding(world: SimpleNamespace,
                                                      tmp_path: Path) -> None:
    request = make_request(world.tiny, world.data, world.ref, tmp_path / "out",
                           input_run_id="input-run", input_manifest_sha256="a" * 64)
    result = run_stage(request)
    assert result["input_run_id"] == "input-run"
    assert result["input_manifest_sha256"] == "a" * 64


def test_missing_world_artifacts_fails_under_gate(tmp_path: Path,
                                                monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys.modules[__name__], "ARTIFACTS", tmp_path / "absent")
    monkeypatch.setattr(cloudrun_gate._state, "enabled", True)
    monkeypatch.setenv(REQUIRE_A4500, "0")
    try:
        with pytest.raises(pytest.fail.Exception, match="gate run requires the artifacts root"):
            world._get_wrapped_function()(tmp_path)
    except pytest.skip.Exception as error:
        raise AssertionError("missing reference artifacts must fail the gate") from error


@pytest.mark.parametrize("dataset,key", [("wikitext", "token_sha256"),
                                       ("arc", "tokenization_sha256")])
def test_final_token_hashes_must_match_existing_pins(dataset: str, key: str) -> None:
    audits = PROTOCOL["audits"]
    wiki = dict(audits["wikitext-audit.json"]["fields"])
    arc = dict(audits["arc-audit.json"]["fields"])
    score.check_final_tokens(QWEN3_06B, wiki, arc)
    (wiki if dataset == "wikitext" else arc)[key] = "0" * 64
    with pytest.raises(score.ScoreRefused, match="final token hash differs from the pin") as failure:
        score.check_final_tokens(QWEN3_06B, wiki, arc)
    assert failure.value.refusal_id == "score-final-token-pins"


@pytest.mark.requires_real
def test_reordered_arc_items_fail_match_scored_inputs(world: SimpleNamespace) -> None:
    from quantlab.evaluate import audit_arc_tokenization
    from quantlab.scoring_io import match_scored_inputs
    tokenizer, items = _arc_case(world)
    pinned = audit_arc_tokenization(tokenizer, items, reference_root=world.ref)
    reordered = audit_arc_tokenization(tokenizer, list(reversed(items)), reference_root=world.ref)
    with pytest.raises(PilotError) as failure:
        match_scored_inputs(None, reordered, {"arc": pinned})
    assert failure.value.code == ErrorCode.FREEZE_MISMATCH


@pytest.mark.requires_real
def test_reference_arc_audit_reads_model_py_once(world: SimpleNamespace,
                                                monkeypatch: pytest.MonkeyPatch) -> None:
    from quantlab.evaluate import audit_arc_tokenization
    tokenizer, items = _arc_case(world)
    audited = audit_arc_tokenization(tokenizer, items, reference_root=world.ref)
    original = Path.open
    reads: list[Path] = []
    def opened(path: Path, *args: Any, **kwargs: Any) -> Any:
        if path == world.ref / "model.py":
            reads.append(path)
            assert len(reads) == 1, "model.py must be read once for hash and parse"
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, "open", opened)
    assert score.reference_arc_audit(tokenizer, items, audited, reference_root=world.ref) == (
        audited["tokenization_sha256"])
    assert reads == [world.ref / "model.py"]


@pytest.mark.parametrize("key", sorted(score.EXPECTED_FLAGS))
def test_every_expected_flag_is_audited(key: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from quantlab.load import _deterministic_flags, deterministic_settings
    deterministic_settings()
    flags = _deterministic_flags()
    value = flags[key]
    flags[key] = not value if isinstance(value, bool) else ("wrong" if isinstance(value, str) else -1)
    monkeypatch.setattr(score, "_deterministic_flags", lambda: flags)
    with pytest.raises(score.ScoreRefused) as failure:
        score.runtime_fingerprint(torch.nn.Linear(1, 1), "cpu", None, Path("unused"))
    assert str(failure.value) == "runtime audit: flags differ from the required values: " + key
    assert failure.value.refusal_id == "score-runtime-audit"


@pytest.mark.requires_real
@needs_artifacts
def test_real_dev_cli_score_equals_archived_original(tmp_path: Path, require_a4500: str) -> None:
    from tests.cloudrun.support import run_python
    out = tmp_path / "real-score"
    run = run_python("-m", "cloudrun", "score", "--arm", "original", "--profile", "qwen3-0.6b",
        "--dev", "--inputs", f"model={ARTIFACTS / 'original'}", f"wikitext={PROJECT}",
        f"arc={PROJECT}", f"reference={ARTIFACTS / 'reference'}", "--data-layout", "local",
        "--device", require_a4500, "--out", str(out), timeout=600)
    assert run.returncode == 0, run.stdout + run.stderr
    summary = json.loads((out / "score" / score.SUMMARY_NAME).read_bytes())
    archived = ARTIFACTS / "runs/local-pilot-20261014-05/development/original"
    wiki = json.loads((archived / "wikitext-score.json").read_bytes())
    arc = json.loads((archived / "arc-score.json").read_bytes())
    assert summary["ppl"] == wiki["ppl"]
    assert summary["wikitext"]["nll_sha256"] == wiki["nll_sha256"]
    assert summary["wikitext"]["token_sha256"] == wiki["token_sha256"], "WikiText token hash differs from archived Original"
    assert summary["arc"]["items_sha256"] == arc["items_sha256"]
    assert summary["arc"]["tokenization_sha256"] == arc["tokenization_sha256"]


@pytest.mark.requires_real
@needs_artifacts
def test_archived_cli_comparison_detects_planted_token_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test the comparison using archived records; this fixture does not run a model."""
    from tests.cloudrun import support
    archived = ARTIFACTS / "runs/local-pilot-20261014-05/development/original"
    wiki = json.loads((archived / "wikitext-score.json").read_bytes())
    arc = json.loads((archived / "arc-score.json").read_bytes())
    summary = {"ppl": wiki["ppl"], "wikitext": dict(wiki), "arc": arc}
    def recorded(*args: str, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        out = Path(args[args.index("--out") + 1]) / "score"
        out.mkdir(parents=True)
        (out / score.SUMMARY_NAME).write_text(json.dumps(summary))
        return subprocess.CompletedProcess(args, 0, "", "")
    monkeypatch.setattr(support, "run_python", recorded)
    # The real archived fields pass the same comparison first.
    test_real_dev_cli_score_equals_archived_original(tmp_path / "matching", "cuda:0")
    summary["wikitext"]["token_sha256"] = "0" * 64
    with pytest.raises(AssertionError, match="WikiText token hash differs from archived Original"):
        test_real_dev_cli_score_equals_archived_original(tmp_path / "mismatch", "cuda:0")


@pytest.mark.parametrize("field,value,refusal", [
    ("input_run_id", "", "score-input-run-id"),
    ("input_run_id", "bad/id", "score-input-run-id"),
    ("input_run_id", "r" * 65, "score-input-run-id"),
    ("input_manifest_sha256", "A" * 64, "score-input-manifest"),
    ("input_manifest_sha256", "a" * 63, "score-input-manifest"),
    ("input_manifest_sha256", "g" * 64, "score-input-manifest"),
])
def test_score_input_identity_is_checked_inside_status(tmp_path: Path, field: str,
                                                       value: str, refusal: str) -> None:
    request = score.ScoreRequest(Arm.ORIGINAL, QWEN3_06B, "dev", None, Path("unused"),
        "hub", {}, Path("unused"), tmp_path, "cpu", input_run_id="valid-run",
        input_manifest_sha256="a" * 64)
    request = dataclasses.replace(request, **cast(dict[str, Any], {field: value}))
    caught = None
    try:
        run_stage(request)
    except Exception as error:
        caught = error
    assert isinstance(caught, score.ScoreRefused), "identity must fail before any input read"
    end = status_lines(tmp_path)[-1]
    assert (end["error_type"], end["refusal_id"]) == ("ScoreRefused", refusal)


@pytest.mark.parametrize("kind", ["ScoreRefused", "InputRefused"])
def test_score_cli_failure_identity_reaches_mount(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                kind: str) -> None:
    from cloudrun import cli
    out, mount = tmp_path / "out", tmp_path / "mount"
    mount.mkdir()
    cls = score.ScoreRefused if kind == "ScoreRefused" else inputs.InputRefused
    def fail(request: object) -> Any:
        raise cls("planted")
    monkeypatch.setattr(score, "prepare", fail)
    caught = None
    try:
        cli.main(["score", "publish", "--arm", "original", "--profile", "qwen3-0.6b", "--dev",
            "--inputs", "model=m", "wikitext=w", "arc=a", "reference=r", "--data-layout",
            "hub", "--device", "cpu", "--out", str(out), "--publish-to", str(mount)])
    except Exception as error:
        caught = error
    assert type(caught).__name__ == kind
    expected = (kind, "score-refused" if kind == "ScoreRefused" else "input-refused")
    end = status_lines(out)[-1]
    mounted = json.loads((mount / "failed-status.jsonl").read_text().splitlines()[-1])
    assert (end["error_type"], end["refusal_id"]) == expected
    assert (mounted["error_type"], mounted["refusal_id"]) == expected


@pytest.mark.parametrize("fixture", ["score-device", "stages-device", "score-world", "stages-world"])
def test_device_and_world_fixtures_use_latched_gate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                  fixture: str) -> None:
    from tests.cloudrun import test_stages
    monkeypatch.setattr(cloudrun_gate._state, "enabled", True)
    monkeypatch.setenv(REQUIRE_A4500, "0")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index: "other GPU")
    monkeypatch.setattr(sys.modules[__name__], "ARTIFACTS", tmp_path / "absent")
    monkeypatch.setattr(test_stages, "ARTIFACTS", tmp_path / "absent")
    call: Callable[[], Any] = {"score-device": lambda: require_a4500._get_wrapped_function()(),
            "stages-device": lambda: test_stages.a4500(),
            "score-world": lambda: world._get_wrapped_function()(tmp_path),
            "stages-world": lambda: test_stages.world._get_wrapped_function()(tmp_path)}[fixture]
    caught = None
    try:
        call()
    except (pytest.fail.Exception, pytest.skip.Exception) as error:
        caught = error
    assert isinstance(caught, pytest.fail.Exception), "latched gate must still enforce device and artifacts"
    assert ("requires the RTX A4500" if fixture.endswith("device") else
            "gate run requires the artifacts root") in str(caught)
