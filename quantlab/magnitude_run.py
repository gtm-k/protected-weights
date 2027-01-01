"""One immutable matched-magnitude control; historical four-arm authority stays closed.

Only worker orchestration is adapted from the reviewed codebook controller.
Scoring, monitoring, resources, input audits and inference retain shared helpers.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from threading import Lock
from typing import cast

import numpy as np
import torch
from safetensors.torch import load_file

from quantlab import state_digest
from quantlab.codebook_run import (
    ASSETS,
    BASELINE_SHA,
    DECODER_BOOTSTRAP,
    HQQ_PINS,
    TRUSTED_INVENTORY_SHA,
    PreflightFailure,
    SyntheticModel,
    SyntheticTokenizer,
    WorkerFailure,
    assert_score_imports_clean,
    baseline_precheck,
    check_fixture_path,
    copy_evidence,
    failure,
    fixture_authority,
    hqq_precheck,
    inventory,
    read,
    record,
    reference_sizes,
    resource_preflight,
    source_hashes,
    synthetic_assets,
    synthetic_inventory,
    synthetic_rows,
    synthetic_state,
    verify_hashes,
    write,
)
from quantlab.evaluate import Tokenizer, file_sha256
from quantlab.run import ProgressWriter, WorkerProgress, block_worker_network, monitor_worker

Record = dict[str, object]
ROOT = Path(__file__).resolve().parents[1]
ARM = "magnitude-uniform3-fit10"
ARMS = (ARM,)
REFERENCE_ARM = "prime-uniform3-fit10"
RUN_ID = "magnitude-20261015-01"
PLAN_SHA = "a375d182546bcfff21b38ed27d77a4324305f5f6cc54406f6928ef2b37af696d"
BASE = "136082fe67c5a87c37ad2ac7371e2d6048492c9a"
GOLDEN_SUMMARY_SHA = "aca0aad074f2980c951bf8b8191ce71319d27b0b46ad1fa2a9ffe914ee08a09f"
GOLDEN_FREEZE_SHA = "81f8ee67c0cf048eda141e4796771faa456beb56eaea32ab9a7ef0fc30f258df"
REFERENCE_STATE = "4bcc0340800639baa80a6ac74b4df74d543e151375493415b0d315d180483547"
REFERENCE_DENSE = "e3138c9f02ceff8c7583a084028e42f9e08118d9e73ec633408a527e870005a3"
LEGACY_CODEC_SHA = {
    "quantlab/codebook_numerics.py": "ffd2c5e490c18f3e879345cc62852ecc29a0b16d12efd75f245b88c412691d4e",
    "quantlab/codebook.py": "541c3ad2c0580d9267d8ca2dc328cd9664ce2e9d84b5686606b804c6a01338a7",
    "quantlab/codebook_decoder.py": "e65936af9aecbfee460e47d9a998ddbb8d98dd15a5b83ed460b2cd8eee47e00b",
}
OWNED = {
    *LEGACY_CODEC_SHA,
    "quantlab/magnitude_run.py",
    "scripts/run_magnitude.py",
    "tests/test_magnitude.py",
    "tests/test_magnitude_run.py",
}


def git(*args: str) -> bytes:
    return subprocess.check_output(
        ["git", "-C", str(ROOT), *args], stderr=subprocess.PIPE, timeout=30
    )


def source_snapshot() -> Record:
    from quantlab.run import code_snapshot

    source = code_snapshot(ROOT)
    names = git("ls-tree", "-r", "--name-only", BASE).decode("utf-8").splitlines()
    for name in names:
        if name not in LEGACY_CODEC_SHA and (ROOT / name).read_bytes() != git(
            "show", BASE + ":" + name
        ):
            raise RuntimeError("historical tracked source changed: " + name)
    changes = git("diff", "--name-only", BASE, "HEAD").decode("utf-8").splitlines()
    if set(changes) != OWNED or git("status", "--porcelain", "--untracked-files=all"):
        raise RuntimeError("exact seven clean committed magnitude files required")
    source.update(tree=git("rev-parse", "HEAD^{tree}").decode().strip(), historical_source=BASE)
    return source


def authorize(run_id: str, plan: Path) -> None:
    if run_id != RUN_ID:
        raise ValueError("fixed approved attempt ID required")
    if file_sha256(plan) != PLAN_SHA:
        raise ValueError("immutable approved magnitude protocol required")


def codebook_words(arm: str) -> list[str]:
    from quantlab.codebook_run import codebook_words as old_words

    if arm != ARM:
        raise ValueError("intended magnitude arm required")
    return old_words("uniform3-fit10")


def verify_package_identity(package: Path, arm: str) -> Record:
    manifest = read(package / "manifest.json")
    if (
        arm != ARM
        or manifest.get("arm") != ARM
        or manifest.get("format") != "codebook-fit10-v1"
        or manifest.get("group_size") != 128
        or manifest.get("updates") != 10
        or manifest.get("mask_mode") != "magnitude"
        or manifest.get("codebook_hex") != codebook_words(ARM)
    ):
        raise ValueError("honest magnitude package identity required")
    return manifest


def verify_package_freeze(package: Path, arm: str, freeze: Record) -> Record:
    manifest = verify_package_identity(package, arm)
    if (
        file_sha256(package / "codebook_decoder.py") != freeze["decoder_sha256"]
        or file_sha256(package / "source_inventory.json") != freeze["inventory_sha256"]
    ):
        raise ValueError("frozen decoder/source inventory mismatch")
    return manifest


def verify_reference_counts(
    package: Path,
    reference: Path,
    bound_inventory: Mapping[str, object],
    *,
    expected_targets: int = 196,
    expected_total: int | None = 129565858,
) -> Record:
    """Reopen bound named streams; compare every row-major128 group, not totals."""
    from quantlab.codebook_decoder import read_package, unpack

    if inventory(reference) != bound_inventory:
        raise RuntimeError("reference package inventory mismatch")
    ref, ref_payload, _ = read_package(reference)
    new, new_payload, _ = read_package(package)
    if ref["arm"] != REFERENCE_ARM or new["arm"] != ARM:
        raise RuntimeError("matched reference selector identity")
    refs, news = record(ref["tensors"]), record(new["tensors"])
    left = {n for n, v in refs.items() if record(v)["target"] is True}
    right = {n for n, v in news.items() if record(v)["target"] is True}
    if left != right or len(left) != expected_targets:
        raise RuntimeError("reference target name set mismatch")
    total = groups = 0
    for name in sorted(left, key=lambda n: n.encode("utf-8")):
        oldrow, newrow = record(refs[name]), record(news[name])
        shape = cast(list[int], oldrow["shape"])
        if newrow["shape"] != shape or newrow["prefix"] != oldrow["prefix"]:
            raise RuntimeError("reference named shape/prefix mismatch")
        count = shape[0] * shape[1]
        am = ref_payload[str(oldrow["prefix"]) + ".mask"]
        bm = new_payload[str(newrow["prefix"]) + ".mask"]
        if am.dtype != torch.uint8 or bm.dtype != torch.uint8:
            raise RuntimeError("reference mask dtype")
        ac = unpack(am.numpy(), count, 1).reshape(-1, 128).sum(axis=1)
        bc = unpack(bm.numpy(), count, 1).reshape(-1, 128).sum(axis=1)
        if not np.array_equal(ac, bc):
            raise RuntimeError("reference per-group count mismatch: " + name)
        subtotal = int(ac.sum())
        if subtotal != oldrow["protected_elements"] or subtotal != newrow["protected_elements"]:
            raise RuntimeError("reference named protected count mismatch")
        total += subtotal
        groups += len(ac)
    if (
        total != ref["protected_elements"]
        or total != new["protected_elements"]
        or (expected_total is not None and total != expected_total)
    ):
        raise RuntimeError("reference summed group budget mismatch")
    if inventory(reference) != bound_inventory:
        raise RuntimeError("reference package inventory changed")
    return {
        "every_group_equal": True,
        "groups": groups,
        "protected_elements": total,
        "target_names": sorted(left, key=lambda n: n.encode("utf-8")),
        "order": "UTF8 tensor names; row-major128 groups",
        "reference_inventory": bound_inventory,
    }


def verify_reference_sources(project: Path, freeze: Record) -> None:
    names = git("ls-tree", "-r", "--name-only", BASE).decode("utf-8").splitlines()
    required = {
        str(project / name)
        for name in names
        if name in {"pyproject.toml", "requirements.txt"}
        or (name.endswith(".py") and name.split("/")[0] in {"quantlab", "scripts", "tests"})
    }
    if set(record(freeze["source_hashes"])) != required:
        raise RuntimeError("incompatible-reference frozen source set mismatch")
    for absolute, expected in record(freeze["source_hashes"]).items():
        relative = Path(absolute).relative_to(project).as_posix()
        old = git("show", BASE + ":" + relative)
        if hashlib.sha256(old).hexdigest() != expected:
            raise RuntimeError("incompatible-reference frozen source/Git blob: " + relative)
        if relative in LEGACY_CODEC_SHA:
            if expected != LEGACY_CODEC_SHA[relative]:
                raise RuntimeError("incompatible-reference codec arithmetic")
        elif file_sha256(ROOT / relative) != expected:
            raise RuntimeError("incompatible-reference shared source changed: " + relative)
    frozen_sources = record(freeze["source_hashes"])
    if any(
        frozen_sources.get(str(project / name)) != expected
        for name, expected in LEGACY_CODEC_SHA.items()
    ):
        raise RuntimeError("incompatible-reference three legacy codec bindings")


def verify_reference_load(project: Path, load: Record) -> None:
    flags: Record = {
        "seed": 2129,
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        "deterministic_algorithms": True,
        "warn_only": False,
        "cudnn_benchmark": False,
        "cudnn_deterministic": True,
        "cuda_matmul_allow_tf32": False,
        "cudnn_allow_tf32": False,
    }
    if (
        load.get("state_sha256_before") != REFERENCE_STATE
        or load.get("state_sha256_after") != REFERENCE_STATE
        or load.get("strict_state_bits") is not True
        or load.get("attention") != "eager"
        or load.get("all_params_bf16") is not True
        or load.get("config_sha256") != file_sha256(project / "artifacts/original/config.json")
        or load.get("tied_storage_groups") != [["lm_head.weight", "model.embed_tokens.weight"]]
        or load.get("deterministic_flags") != flags
    ):
        raise RuntimeError("incompatible-reference scorer load/config/tied/deterministic settings")


def verify_owned_records(
    run: Path,
    arm: str,
    action: str,
    saved: Record,
    *,
    freeze_sha: str,
    run_id: str,
    authority: Record,
    anchor: str,
    dense_sha: str,
    decoder_sha: str,
) -> Record:
    """Reopen an owned success and bind its task to the expected controller inputs."""
    directory = run / "workers" / (arm + "-" + action)
    task = read(directory / "task.json")
    owned = record(saved["owned_worker"])
    monitor = read(directory / "owned-exit.json")
    heartbeat = read(directory / "worker-progress.json")
    progress = read(directory / "progress.json")
    if (
        task.get("authority") != authority
        or task.get("arm") != arm
        or task.get("action") != action
        or task.get("freeze_sha256") != freeze_sha
        or Path(str(task.get("run_dir"))).resolve() != run.resolve()
        or Path(str(task.get("freeze"))).resolve() != (run / "freeze.json").resolve()
        or Path(str(task.get("worker_dir"))).resolve() != directory.resolve()
        or Path(str(owned.get("directory"))).resolve() != directory.resolve()
        or owned.get("monitor") != monitor
        or owned.get("progress") != heartbeat
        or monitor.get("exit_code") != 0
        or monitor.get("error_code") is not None
        or type(monitor.get("pid")) is not int
        or {k: v for k, v in saved.items() if k != "owned_worker"}
        != read(directory / "result.json")
        or progress.get("state") != "complete"
        or progress.get("error_code") is not None
        or progress.get("run_id") != run_id
        or progress.get("arm") != arm
        or progress.get("stage") != action
        or type(heartbeat.get("total")) is not int
        or cast(int, heartbeat["total"]) < 1
        or heartbeat.get("completed") != heartbeat["total"]
        or progress.get("completed") != heartbeat["total"]
        or progress.get("total") != heartbeat["total"]
        or cast(float, progress["elapsed_s"]) > 43200
        or cast(int, progress["peak_rss_bytes"]) > 40 * 2**30
        or any(
            cast(int, progress[key]) > 12 * 2**30
            for key in ("peak_gpu_allocated_bytes", "peak_gpu_reserved_bytes")
        )
    ):
        raise RuntimeError("bound owned worker records mismatch: " + action)
    if action != "convert" and task.get("anchor") != anchor:
        raise RuntimeError("bound owned worker anchor mismatch: " + action)
    if action in ("smoke", "score") and task.get("dense_sha256") != dense_sha:
        raise RuntimeError("bound owned worker dense mismatch: " + action)
    if action == "decode":
        package = run / "packages" / arm
        if (
            Path(str(task.get("package"))).resolve() != package.resolve()
            or Path(str(task.get("decoder"))).resolve()
            != (package / "codebook_decoder.py").resolve()
            or Path(str(task.get("dense"))).resolve()
            != (run / (arm + "-dense.safetensors")).resolve()
            or task.get("decoder_sha256") != decoder_sha
            or task.get("synthetic") != (authority["kind"] == "synthetic-v1")
        ):
            raise RuntimeError("bound owned decoder paths mismatch")
    return task


def original_confirmation(prior: Record) -> Record:
    rows = [
        record(row)
        for row in cast(list[object], record(prior["confirmation"])["arms"])
        if record(row).get("name") == "original"
    ]
    if len(rows) != 1 or rows[0].get("state") != "complete":
        raise RuntimeError("independently verified Original confirmation row required")
    return rows[0]


def golden_precheck(project: Path, golden: Path, original: Record) -> Record:
    """Compatibility with immutable completed Golden evidence, not new tree equality."""
    from quantlab.evaluate import _arc_records, _validated_nll
    from quantlab.run import match_scored_inputs, observed_runtime

    if (
        file_sha256(golden / "summary.json") != GOLDEN_SUMMARY_SHA
        or file_sha256(golden / "freeze.json") != GOLDEN_FREEZE_SHA
    ):
        raise RuntimeError("incompatible-reference Golden summary/freeze")
    summary, freeze = read(golden / "summary.json"), read(golden / "freeze.json")
    if (
        summary.get("status") != "complete"
        or record(freeze["source"])["code_commit"] != BASE
        or freeze["observed_runtime"] != observed_runtime()
    ):
        raise RuntimeError("incompatible-reference Golden source/runtime/status")
    verify_reference_sources(project, freeze)
    verify_hashes(record(freeze["input_hashes"]))
    row = record(summary[REFERENCE_ARM])
    conversion = record(row["convert"])
    decode = record(row["decode"])
    package = golden / "packages" / REFERENCE_ARM
    actual = inventory(package)
    manifest = read(package / "manifest.json")
    if (
        manifest != conversion["manifest"]
        or manifest["arm"] != REFERENCE_ARM
        or manifest["mask_mode"] != "prime"
        or manifest["state_sha256"] != REFERENCE_STATE
        or manifest["files"] != {n: v for n, v in actual.items() if n != "manifest.json"}
        or actual != conversion["package_inventory"]
        or actual != decode["package_inventory"]
        or record(conversion["sizes"])["complete_bytes"] != 1083119942
        or sum(cast(int, v["bytes"]) for v in actual.values()) != 1083119942
        or file_sha256(package / "codebook_decoder.py")
        != LEGACY_CODEC_SHA["quantlab/codebook_decoder.py"]
        or decode["state_sha256"] != REFERENCE_STATE
        or decode["dense_sha256"] != REFERENCE_DENSE
        or decode["package_unchanged"] is not True
        or decode["forbidden_modules"] != []
        or file_sha256(golden / (REFERENCE_ARM + "-dense.safetensors")) != REFERENCE_DENSE
        or record(conversion["validation"])["expected_state_sha256"] != REFERENCE_STATE
        or record(conversion["validation"])["diagnostics"] != manifest["diagnostics"]
    ):
        raise RuntimeError("incompatible-reference Prime Uniform package/decode")
    barrier = read(golden / "development-barrier.json")
    if (
        barrier.get("all_four_integrity") is not True
        or record(barrier["package_inventories"]).get(REFERENCE_ARM) != actual
    ):
        raise RuntimeError("incompatible-reference development barrier")
    for action in ("convert", "decode", "smoke", "score"):
        verify_owned_records(
            golden,
            REFERENCE_ARM,
            action,
            record(row[action]),
            freeze_sha=GOLDEN_FREEZE_SHA,
            run_id="golden-20261015-01",
            authority={"kind": "production", "project": str(project)},
            anchor=REFERENCE_STATE,
            dense_sha=REFERENCE_DENSE,
            decoder_sha=LEGACY_CODEC_SHA["quantlab/codebook_decoder.py"],
        )
    scores = record(record(row["score"])["scores"])
    load = read(golden / "scores" / REFERENCE_ARM / "load.json")
    verify_reference_load(project, load)
    if record(row["score"])["forbidden_modules_absent"] is not True:
        raise RuntimeError("incompatible-reference scorer imports")
    _validated_nll(record(scores["wikitext"]), golden)
    _arc_records(record(scores["arc"]), golden)
    match_scored_inputs(record(scores["wikitext"]), record(scores["arc"]), original)
    match_scored_inputs(
        record(read(golden / "scores" / REFERENCE_ARM / "audits.json")["wikitext"]),
        record(read(golden / "scores" / REFERENCE_ARM / "audits.json")["arc"]),
        original,
    )
    return {
        "scores": scores,
        "sizes": conversion["sizes"],
        "diagnostics": manifest["diagnostics"],
        "protected_elements": manifest["protected_elements"],
        "package_root": str(package),
        "package_inventory": actual,
        "validation": conversion["validation"],
        "provenance": {
            "source_commit": BASE,
            "source_hashes": freeze["source_hashes"],
            "summary_sha256": GOLDEN_SUMMARY_SHA,
            "freeze_sha256": GOLDEN_FREEZE_SHA,
        },
    }


class MagnitudeProgress(ProgressWriter):
    def __init__(self, directory: Path, run_id: str, arm: str, action: str) -> None:
        if arm not in ARMS or action not in {"convert", "decode", "smoke", "score"}:
            raise ValueError("worker identity")
        self.directory, self.started, self.mutex = directory, time.monotonic(), Lock()
        self.row = {
            "run_id": run_id,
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


def verify_frozen(task: Record) -> Record:
    authority = record(task["authority"])
    synthetic = fixture_authority(authority)
    expected = (
        Path(str(authority["root"])) / "run"
        if synthetic
        else Path(str(authority["project"])) / "artifacts/runs" / RUN_ID
    ).resolve()
    path = Path(str(task["freeze"]))
    if (
        path.resolve() != expected / "freeze.json"
        or Path(str(task["run_dir"])).resolve() != expected
    ):
        raise RuntimeError("frozen attempt path mismatch")
    if file_sha256(path) != task["freeze_sha256"]:
        raise RuntimeError("freeze hash mismatch")
    freeze = read(path)
    if freeze.get("source_hashes") != source_hashes():
        raise RuntimeError("frozen whole source set/bytes mismatch")
    if synthetic:
        root = Path(str(authority["root"]))
        names = {str(root / "source-inventory.json"), *(str(root / "assets" / n) for n in ASSETS)}
        if set(record(freeze["input_hashes"])) != names or freeze.get("synthetic_only") is not True:
            raise RuntimeError("frozen synthetic input authority mismatch")
    verify_hashes(record(freeze["source_hashes"]))
    verify_hashes(record(freeze["input_hashes"]))
    if freeze["decoder_sha256"] != file_sha256(ROOT / "quantlab/codebook_decoder.py"):
        raise RuntimeError("frozen decoder bytes mismatch")
    return freeze


def bind_task(task: Record, freeze: Record, synthetic: bool) -> None:
    """A worker cannot switch run, arm, action or authority at the CLI seam."""
    authority = record(task["authority"])
    arm, action = str(task["arm"]), str(task["action"])
    if arm not in ARMS or action not in {"convert", "decode", "smoke", "score"}:
        raise RuntimeError("closed attempt worker identity required")
    expected = (
        Path(str(authority["root"])) / "run"
        if synthetic
        else Path(str(authority["project"])) / "artifacts/runs" / RUN_ID
    ).resolve()
    if (
        Path(str(task["run_dir"])).resolve() != expected
        or Path(str(task["freeze"])).resolve() != expected / "freeze.json"
        or Path(str(task["worker_dir"])).resolve() != expected / "workers" / (arm + "-" + action)
        or freeze.get("run_id") != ("synthetic-magnitude-probe" if synthetic else RUN_ID)
    ):
        raise RuntimeError("worker is not bound to the frozen attempt")
    if not synthetic and (
        freeze.get("plan_sha256") != PLAN_SHA
        or freeze.get("source_hashes") != source_hashes()
        or freeze.get("inventory_sha256") != TRUSTED_INVENTORY_SHA
        or freeze.get("decoder_sha256") != file_sha256(ROOT / "quantlab/codebook_decoder.py")
        or freeze.get("arms") != list(ARMS)
        or freeze.get("codebook_hex") != {name: codebook_words(name) for name in ARMS}
    ):
        raise RuntimeError("production attempt authorization/frozen method mismatch")


def launch(task: Record, directory: Path) -> Record:
    directory.mkdir(parents=True, exist_ok=False)
    task = dict(task, worker_dir=str(directory))
    freeze = verify_frozen(task)
    synthetic = fixture_authority(record(task["authority"]))
    bind_task(task, freeze, synthetic)
    action, arm = str(task["action"]), str(task["arm"])
    run = Path(str(task["run_dir"]))
    package = run / "packages" / arm
    if action == "decode":
        verify_package_freeze(package, arm, freeze)
        task.update(
            package=str(package),
            decoder=str(package / "codebook_decoder.py"),
            decoder_sha256=freeze["decoder_sha256"],
            synthetic=synthetic,
            dense=str(run / (arm + "-dense.safetensors")),
        )
        argv = [sys.executable, "-I", "-B", "-c", DECODER_BOOTSTRAP, str(directory / "task.json")]
        write(
            directory / "bootstrap.json",
            {
                "code": DECODER_BOOTSTRAP,
                "sha256": hashlib.sha256(DECODER_BOOTSTRAP.encode()).hexdigest(),
                "argv": argv,
            },
        )
    else:
        argv = [
            sys.executable,
            "-B",
            "-m",
            "scripts.run_magnitude",
            "--worker",
            str(directory / "task.json"),
        ]
    write(directory / "task.json", task)

    def before() -> None:
        verify_frozen(task)
        if not synthetic:
            write(
                directory / "preflight.json",
                resource_preflight(run, record(freeze["input_hashes"])),
            )

    try:
        outcome = monitor_worker(
            argv,
            Path.cwd() if synthetic else ROOT,
            MagnitudeProgress(directory, str(freeze["run_id"]), arm, action),
            before_launch=before,
        )
        write(directory / "owned-exit.json", outcome)
        if outcome["exit_code"] != 0 or outcome["error_code"] is not None:
            raise WorkerFailure(
                {
                    "directory": str(directory),
                    "monitor": outcome,
                    "worker_error": read(directory / "codebook-error.json")
                    if (directory / "codebook-error.json").is_file()
                    else None,
                }
            )
        result = read(directory / "result.json")
        heartbeat = read(directory / "worker-progress.json")
        if (
            type(heartbeat.get("completed")) is not int
            or heartbeat.get("completed") != heartbeat.get("total")
            or cast(int, heartbeat["total"]) < 1
        ):
            raise WorkerFailure({"directory": str(directory), "category": "missing final progress"})
        if action == "decode":
            if (
                result.get("state_sha256") != task["anchor"]
                or result.get("package_unchanged") is not True
                or result.get("package_inventory") != inventory(package)
                or result.get("forbidden_modules") != []
                or Path(str(result.get("decoder_module_path"))).resolve()
                != (package / "codebook_decoder.py").resolve()
                or file_sha256(Path(str(task["dense"]))) != result.get("dense_sha256")
            ):
                raise WorkerFailure({"directory": str(directory), "category": "decode integrity"})
        result["owned_worker"] = {
            "directory": str(directory),
            "monitor": outcome,
            "progress": heartbeat,
        }
        return result
    except BaseException as error:
        if not (directory / "launch-error.json").exists():
            write(directory / "launch-error.json", failure(error, action))
        raise


def score_worker(task: Record, freeze: Record, progress: WorkerProgress, synthetic: bool) -> Record:
    assert_score_imports_clean()
    from quantlab.comparison_run import scoring_inputs
    from quantlab.load import load_model
    from quantlab.run import (
        _audit_pair,
        _dataset_rows,
        _local_tokenizer,
        match_scored_inputs,
        score_live_arm,
    )

    run, authority = Path(str(task["run_dir"])), record(task["authority"])
    arm, action, anchor = str(task["arm"]), str(task["action"]), str(task["anchor"])
    verify_package_freeze(run / "packages" / arm, arm, freeze)
    dense = run / (arm + "-dense.safetensors")
    if file_sha256(dense) != task["dense_sha256"]:
        raise RuntimeError("dense file hash mismatch")
    state = load_file(str(dense), device="cpu")
    if state_digest(state) != anchor:
        raise RuntimeError("independent expected state anchor mismatch")
    smoke = action == "smoke"
    if not smoke:
        verify_barrier(run, task, freeze)
    tokenizer: Tokenizer
    maximum: int | None
    if synthetic:
        rows, items = synthetic_rows()
        tokenizer, maximum = SyntheticTokenizer(), 32
        model: torch.nn.Module = SyntheticModel(state)
        load: Record = {
            "synthetic_only": True,
            "state_sha256_before": state_digest(model.state_dict()),
            "state_sha256_after": state_digest(model.state_dict()),
            "strict_state_bits": True,
        }
    else:
        project = Path(str(authority["project"]))
        wiki, arc, maximum, limit, smoke = scoring_inputs(project, action)
        rows, items = _dataset_rows(wiki, arc)
        if limit is not None:
            items = items[:limit]
        tokenizer = _local_tokenizer(project / "artifacts/original")
        if len(items) != (10 if smoke else 2376):
            raise RuntimeError("ARC scoring count mismatch")
        model, load = load_model(state, project / "artifacts/original", "cuda:0")
    directory = run / ("smoke" if smoke else "scores") / arm
    directory.mkdir(parents=True, exist_ok=False)
    write(directory / "load.json", load)
    audits = _audit_pair(tokenizer, rows, items, maximum, directory, run, progress)
    expected = read(run / ("baseline-smoke-inputs.json" if smoke else "baseline-inputs.json"))
    match_scored_inputs(record(audits["wikitext"]), record(audits["arc"]), expected)
    if record(audits["wikitext"])["target_count"] != (
        32 if synthetic else 8192 if smoke else 299077
    ):
        raise RuntimeError("WikiText scoring count mismatch")
    scores = score_live_arm(
        model,
        tokenizer,
        rows,
        items,
        audits,
        directory,
        run,
        anchor,
        max_targets=maximum,
        progress=progress,
        smoke=smoke,
    )
    assert_score_imports_clean()
    return {
        "scores": scores,
        "anchor": anchor,
        "forbidden_modules_absent": True,
        "synthetic_only": synthetic,
    }


def worker(task: Record) -> Record:
    block_worker_network()
    freeze = verify_frozen(task)
    authority = record(task["authority"])
    synthetic = fixture_authority(authority)
    bind_task(task, freeze, synthetic)
    from quantlab.load import deterministic_settings

    deterministic_settings()
    directory, run = Path(str(task["worker_dir"])), Path(str(task["run_dir"]))
    if not synthetic:
        observed = resource_preflight(run, record(freeze["input_hashes"]))
        fraction = 12 * 2**30 / cast(int, observed["gpu_total_bytes"])
        observed["allocator_fraction"] = fraction
        try:
            torch.cuda.set_per_process_memory_fraction(fraction, 0)
            torch.cuda.reset_peak_memory_stats(0)
        except Exception as error:
            record(observed["unavailable"])["gpu"] = type(error).__name__ + ": " + str(error)
            raise PreflightFailure("gpu", observed) from error
    with WorkerProgress(directory, gpu=not synthetic) as progress:
        if task["action"] == "convert":
            from quantlab.codebook import build_package, package_size, validate_package

            arm = str(task["arm"])
            if synthetic:
                state, targets = synthetic_state()
                assets = Path(str(authority["root"])) / "assets"
                source_inventory = Path(str(authority["root"])) / "source-inventory.json"
            else:
                from quantlab.decoder import parse_inventory
                from quantlab.run import verified_source_state

                project = Path(str(authority["project"]))
                assets = project / "artifacts/original"
                source_inventory = project / "artifacts/environment/source-inventory.json"
                trusted = parse_inventory(source_inventory.read_bytes(), TRUSTED_INVENTORY_SHA)
                state = verified_source_state(assets, source_inventory, progress=progress)
                targets = {tensor.name for tensor in trusted.tensors if tensor.target}
                if (
                    len(targets) != 196
                    or sum(state[name].numel() for name in targets) != 440401920
                    or any(state[name].shape[1] % 128 for name in targets)
                ):
                    raise RuntimeError("exact target coverage required")
            package = run / "packages" / arm
            manifest = build_package(
                state,
                targets,
                package,
                arm,
                assets=assets,
                source_inventory=source_inventory,
                progress=progress,
            )
            verify_package_freeze(package, arm, freeze)
            validation = validate_package(state, targets, package, assets=assets, progress=progress)
            if not synthetic and (
                manifest["untouched_elements"] != 311230464
                or manifest["protected_elements"] != 129565858
            ):
                raise RuntimeError("untouched/protected coverage mismatch")
            reference = (
                Path(str(authority["root"])) / "reference"
                if synthetic
                else Path(str(freeze["reference_package"]))
            )
            validation["reference_group_counts"] = verify_reference_counts(
                package,
                reference,
                record(freeze["reference_inventory"]),
                expected_targets=1 if synthetic else 196,
                expected_total=None if synthetic else 129565858,
            )
            return {
                "manifest": manifest,
                "validation": validation,
                "sizes": package_size(package),
                "package_inventory": inventory(package),
            }
        if task["action"] in ("smoke", "score"):
            return score_worker(task, freeze, progress, synthetic)
    raise ValueError("closed worker action required")


def development_hashes(run: Path) -> dict[str, str]:
    names = [
        "workers/" + ARM + "-" + action + "/" + name
        for action in ("convert", "decode", "smoke")
        for name in (
            "task.json",
            "result.json",
            "owned-exit.json",
            "progress.json",
            "worker-progress.json",
        )
    ]
    names.extend(
        path.relative_to(run).as_posix()
        for path in (run / "smoke" / ARM).rglob("*")
        if path.is_file()
    )
    return {name: file_sha256(run / name) for name in sorted(names)}


def verify_development(run: Path, status: Record, freeze: Record) -> None:
    from quantlab.evaluate import _arc_records, _validated_nll
    from quantlab.run import match_scored_inputs

    arms = record(status["arms"])
    if set(arms) != set(ARMS) or any(arms[arm] not in ("developed", "complete") for arm in ARMS):
        raise RuntimeError("one-arm development barrier not met")
    for arm in ARMS:
        try:
            row = record(status[arm])
            manifest = verify_package_freeze(run / "packages" / arm, arm, freeze)
            converted, decoded, smoke = (record(row[a]) for a in ("convert", "decode", "smoke"))
            expected = record(converted["validation"])["expected_state_sha256"]
            dense = run / (arm + "-dense.safetensors")
            if (
                manifest != converted["manifest"]
                or manifest["state_sha256"] != expected
                or decoded["state_sha256"] != expected
                or decoded["package_unchanged"] is not True
                or decoded["forbidden_modules"] != []
                or Path(str(decoded["decoder_module_path"])).resolve()
                != (run / "packages" / arm / "codebook_decoder.py").resolve()
                or file_sha256(dense) != decoded["dense_sha256"]
                or smoke["anchor"] != expected
                or smoke["forbidden_modules_absent"] is not True
                or converted["package_inventory"] != inventory(run / "packages" / arm)
                or decoded["package_inventory"] != converted["package_inventory"]
                or record(converted["validation"])["diagnostics"] != manifest["diagnostics"]
                or record(record(converted["validation"])["reference_group_counts"])[
                    "every_group_equal"
                ]
                is not True
            ):
                raise RuntimeError("development independent state/package integrity mismatch")
            authority: Record | None = None
            for action in ("convert", "decode", "smoke"):
                directory = run / "workers" / (arm + "-" + action)
                saved = record(row[action])
                owned = record(saved["owned_worker"])
                monitor = read(directory / "owned-exit.json")
                task = read(directory / "task.json")
                if task["freeze_sha256"] != file_sha256(run / "freeze.json"):
                    raise RuntimeError("development task freeze mismatch")
                current_authority = record(task["authority"])
                synthetic = fixture_authority(current_authority)
                bind_task(task, freeze, synthetic)
                if authority is not None and authority != current_authority:
                    raise RuntimeError("development worker authority mismatch")
                authority = current_authority
                heartbeat = read(directory / "worker-progress.json")
                progress = read(directory / "progress.json")
                if (
                    task["arm"] != arm
                    or task["action"] != action
                    or Path(str(owned["directory"])).resolve() != directory.resolve()
                    or owned["monitor"] != monitor
                    or owned["progress"] != heartbeat
                    or monitor.get("exit_code") != 0
                    or monitor.get("error_code") is not None
                    or type(monitor.get("pid")) is not int
                    or {k: v for k, v in saved.items() if k != "owned_worker"}
                    != read(directory / "result.json")
                    or progress.get("state") != "complete"
                    or progress.get("error_code") is not None
                    or progress.get("run_id") != freeze["run_id"]
                    or progress.get("arm") != arm
                    or progress.get("stage") != action
                    or type(heartbeat.get("total")) is not int
                    or cast(int, heartbeat["total"]) < 1
                    or heartbeat.get("completed") != heartbeat["total"]
                    or progress.get("completed") != heartbeat["total"]
                    or progress.get("total") != heartbeat["total"]
                    or cast(float, progress["elapsed_s"]) > 43200
                    or cast(int, progress["peak_rss_bytes"]) > 40 * 2**30
                    or any(
                        cast(int, progress[key]) > 12 * 2**30
                        for key in ("peak_gpu_allocated_bytes", "peak_gpu_reserved_bytes")
                    )
                ):
                    raise RuntimeError("development actual worker records mismatch")
                if action != "convert" and task.get("anchor") != expected:
                    raise RuntimeError("development task anchor mismatch")
                if action == "smoke" and task.get("dense_sha256") != decoded["dense_sha256"]:
                    raise RuntimeError("development task dense mismatch")
            scores = record(smoke["scores"])
            wiki, arc = record(scores["wikitext"]), record(scores["arc"])
            _validated_nll(wiki, run)
            _arc_records(arc, run)
            audits = read(run / "smoke" / arm / "audits.json")
            baseline = read(run / "baseline-smoke-inputs.json")
            match_scored_inputs(wiki, arc, baseline)
            match_scored_inputs(record(audits["wikitext"]), record(audits["arc"]), baseline)
            synthetic = freeze.get("synthetic_only") is True
            if wiki["target_count"] != (32 if synthetic else 8192) or arc["n"] != 10:
                raise RuntimeError("development smoke counts mismatch")
            if any(
                record(score["alignment_check"]).get("passed") is not True for score in (wiki, arc)
            ):
                raise RuntimeError("development smoke alignment mismatch")
            load = read(run / "smoke" / arm / "load.json")
            if (
                load.get("state_sha256_before") != expected
                or load.get("state_sha256_after") != expected
                or load.get("strict_state_bits") is not True
            ):
                raise RuntimeError("development smoke load anchor mismatch")
        except Exception as error:
            raise WorkerFailure(
                {
                    "arm": arm,
                    "category": "development-barrier integrity failure",
                    "cause": failure(error, "development-barrier"),
                }
            ) from error


def verify_barrier(run: Path, task: Record, freeze: Record) -> None:
    try:
        path = run / "development-barrier.json"
        if file_sha256(path) != task["barrier_sha256"]:
            raise RuntimeError("barrier hash mismatch")
        barrier = read(path)
        if (
            barrier.get("one_arm_integrity") is not True
            or barrier.get("freeze_sha256") != file_sha256(run / "freeze.json")
            or barrier.get("records") != development_hashes(run)
            or barrier.get("events") != [ARM + ":" + a for a in ("convert", "decode", "smoke")]
            or barrier.get("package_inventories") != {ARM: inventory(run / "packages" / ARM)}
        ):
            raise RuntimeError("barrier bound records mismatch")
        development = record(barrier["development"])
        verify_development(run, development, freeze)
        converted, decoded = (record(record(development[ARM])[a]) for a in ("convert", "decode"))
        if (
            task.get("anchor") != record(converted["validation"])["expected_state_sha256"]
            or task.get("dense_sha256") != decoded["dense_sha256"]
        ):
            raise RuntimeError("barrier score anchor/dense mismatch")
    except Exception as error:
        raise RuntimeError("one-arm development barrier rejected: " + str(error)) from error


def run_family(authority: Record, run: Path, baselines: Record) -> Record:
    freeze = read(run / "freeze.json") if (run / "freeze.json").is_file() else {}
    status: Record = {
        "status": "running",
        "synthetic_only": authority["kind"] == "synthetic-v1",
        "arms": dict.fromkeys(ARMS, "not-run"),
        "events": [],
        "baselines": baselines,
    }
    states, events = record(status["arms"]), cast(list[str], status["events"])
    base: Record = {
        "authority": authority,
        "run_dir": str(run),
        "freeze": str(run / "freeze.json"),
        "freeze_sha256": file_sha256(run / "freeze.json") if freeze else "missing",
    }
    current_arm: str | None = ARMS[0]
    action = "convert"
    try:
        for current_arm in ARMS:
            row: Record = {}
            status[current_arm] = row
            for action in ("convert", "decode", "smoke"):
                extra: Record = {}
                if action != "convert":
                    extra["anchor"] = record(record(row["convert"])["validation"])[
                        "expected_state_sha256"
                    ]
                if action == "smoke":
                    extra["dense_sha256"] = record(row["decode"])["dense_sha256"]
                events.append(current_arm + ":" + action)
                row[action] = launch(
                    dict(base, arm=current_arm, action=action, **extra),
                    run / "workers" / (current_arm + "-" + action),
                )
            states[current_arm] = "developed"
        current_arm, action = None, "development-barrier"
        verify_development(run, status, freeze)
        write(
            run / "development-barrier.json",
            {
                "one_arm_integrity": True,
                "freeze_sha256": file_sha256(run / "freeze.json"),
                "records": development_hashes(run),
                "development": {"arms": dict(states), ARM: status[ARM]},
                "events": events.copy(),
                "package_inventories": {arm: inventory(run / "packages" / arm) for arm in ARMS},
            },
        )
        for current_arm in ARMS:
            action = "score"
            row = record(status[current_arm])
            events.append(current_arm + ":score")
            row["score"] = launch(
                dict(
                    base,
                    action=action,
                    arm=current_arm,
                    barrier_sha256=file_sha256(run / "development-barrier.json"),
                    anchor=record(record(row["convert"])["validation"])["expected_state_sha256"],
                    dense_sha256=record(row["decode"])["dense_sha256"],
                ),
                run / "workers" / (current_arm + "-score"),
            )
            states[current_arm] = "complete"
        current_arm, action = None, "completion-integrity"
        verify_final_inventories(status, run)
        status["status"] = "complete"
        if authority["kind"] == "production":
            action = "summary"
            status["descriptive_results"] = summarize(status, run, freeze)
    except BaseException as error:
        if isinstance(error, WorkerFailure) and error.evidence.get("arm") in ARMS:
            current_arm = str(error.evidence["arm"])
        if action != "summary" and current_arm is not None:
            states[current_arm] = "failed"
        status.update(status="stopped", failure=failure(error, action), failed_arm=current_arm)
    write(run / "summary.json", status)
    return status


def verify_final_inventories(status: Record, root: Path) -> None:
    barrier = read(root / "development-barrier.json")
    if barrier.get("one_arm_integrity") is not True:
        raise RuntimeError("final development barrier missing")
    bound = record(barrier["package_inventories"])
    for arm in ARMS:
        current = inventory(root / "packages" / arm)
        converted = record(record(status[arm])["convert"])["package_inventory"]
        if current != converted or current != bound.get(arm) or "manifest.json" not in current:
            raise WorkerFailure({"arm": arm, "category": "final package inventory mismatch"})


def synthetic_probe(output: Path) -> Record:
    check_fixture_path(output)
    output.mkdir(parents=True, exist_ok=False)
    synthetic_assets(output / "assets")
    (output / "source-inventory.json").write_bytes(synthetic_inventory())
    authority: Record = {"kind": "synthetic-v1", "root": str(output.resolve())}
    fixture_authority(authority)
    from quantlab.codebook import build_package

    state, targets = synthetic_state()
    build_package(state, targets, output / "reference", REFERENCE_ARM, assets=output / "assets")
    run = output / "run"
    run.mkdir()
    from quantlab.evaluate import audit_arc_tokenization, audit_wikitext_tokens

    rows, items = synthetic_rows()
    audits = {
        "wikitext": audit_wikitext_tokens(SyntheticTokenizer(), rows, 32),
        "arc": audit_arc_tokenization(SyntheticTokenizer(), items),
    }
    write(run / "baseline-inputs.json", audits)
    write(run / "baseline-smoke-inputs.json", audits)
    inputs = {
        str(output / "source-inventory.json"): file_sha256(output / "source-inventory.json"),
        **{str(output / "assets" / name): file_sha256(output / "assets" / name) for name in ASSETS},
    }
    from quantlab.run import observed_runtime

    freeze: Record = {
        "authority": authority,
        "observed_runtime": observed_runtime(),
        "run_id": "synthetic-magnitude-probe",
        "synthetic_only": True,
        "source_hashes": source_hashes(),
        "input_hashes": inputs,
        "decoder_sha256": file_sha256(ROOT / "quantlab/codebook_decoder.py"),
        "inventory_sha256": file_sha256(output / "source-inventory.json"),
        "bootstrap_sha256": hashlib.sha256(DECODER_BOOTSTRAP.encode()).hexdigest(),
        "reference_inventory": inventory(output / "reference"),
        "arms": ARMS,
        "codebook_hex": {arm: codebook_words(arm) for arm in ARMS},
    }
    write(run / "freeze.json", freeze)
    status = run_family(authority, run, {})
    probe: Record = {
        "synthetic_only": True,
        "source_hashes": source_hashes(),
        "one_arm_supervised": status["status"] == "complete",
        "run": str(run),
        "summary_sha256": file_sha256(run / "summary.json"),
        "bootstrap_sha256": freeze["bootstrap_sha256"],
    }
    write(output / "probe.json", probe)
    return probe


def verify_probe(probe_path: Path) -> None:
    """Completed development AND owned full score authorize the current source only."""
    from quantlab.evaluate import _arc_records, _validated_nll
    from quantlab.run import match_scored_inputs, observed_runtime

    probe = read(probe_path)
    if (
        probe.get("synthetic_only") is not True
        or probe.get("one_arm_supervised") is not True
        or probe.get("source_hashes") != source_hashes()
        or probe.get("bootstrap_sha256") != hashlib.sha256(DECODER_BOOTSTRAP.encode()).hexdigest()
    ):
        raise RuntimeError("successful source-matching supervised synthetic CLI probe required")
    run = Path(str(probe["run"]))
    authority: Record = {"kind": "synthetic-v1", "root": str(run.parent.resolve())}
    fixture_authority(authority)
    if run.resolve() != run.parent.resolve() / "run":
        raise RuntimeError("synthetic probe run path mismatch")
    status, freeze = read(run / "summary.json"), read(run / "freeze.json")
    if (
        file_sha256(run / "summary.json") != probe["summary_sha256"]
        or status.get("status") != "complete"
        or status.get("arms") != {ARM: "complete"}
        or status.get("synthetic_only") is not True
        or status.get("events") != [ARM + ":" + a for a in ("convert", "decode", "smoke", "score")]
        or freeze.get("authority") != authority
        or freeze.get("observed_runtime") != observed_runtime()
        or freeze.get("bootstrap_sha256") != probe["bootstrap_sha256"]
        or freeze.get("arms") != list(ARMS)
        or freeze.get("codebook_hex") != {ARM: codebook_words(ARM)}
    ):
        raise RuntimeError("synthetic probe summary/runtime/authority mismatch")
    row = record(status[ARM])
    anchor = str(record(record(row["convert"])["validation"])["expected_state_sha256"])
    decoded = record(row["decode"])
    score = record(row["score"])
    task = verify_owned_records(
        run,
        ARM,
        "score",
        score,
        freeze_sha=file_sha256(run / "freeze.json"),
        run_id="synthetic-magnitude-probe",
        authority=authority,
        anchor=anchor,
        dense_sha=str(decoded["dense_sha256"]),
        decoder_sha=str(freeze["decoder_sha256"]),
    )
    if verify_frozen(task) != freeze:
        raise RuntimeError("synthetic probe frozen inputs mismatch")
    bind_task(task, freeze, True)
    verify_development(run, status, freeze)
    verify_barrier(run, task, freeze)
    verify_final_inventories(status, run)
    if (
        score.get("anchor") != anchor
        or score.get("synthetic_only") is not True
        or score.get("forbidden_modules_absent") is not True
    ):
        raise RuntimeError("synthetic probe full-score identity mismatch")
    scores = record(score["scores"])
    wiki, arc = record(scores["wikitext"]), record(scores["arc"])
    _validated_nll(wiki, run)
    _arc_records(arc, run)
    audits = read(run / "scores" / ARM / "audits.json")
    expected = read(run / "baseline-inputs.json")
    match_scored_inputs(wiki, arc, expected)
    match_scored_inputs(record(audits["wikitext"]), record(audits["arc"]), expected)
    load = read(run / "scores" / ARM / "load.json")
    if (
        wiki.get("target_count") != 32
        or arc.get("n") != 10
        or load.get("state_sha256_before") != anchor
        or load.get("state_sha256_after") != anchor
        or load.get("strict_state_bits") is not True
    ):
        raise RuntimeError("synthetic probe full-score counts/load mismatch")


def precheck(
    project: Path,
    plan: Path,
    probe_path: Path,
    baseline: Path,
    hqq: Path,
    golden: Path,
    *,
    run_id: str = RUN_ID,
) -> Record:
    """Read-only and non-consuming: no reservation, run directory or evidence writes."""
    authorize(run_id, plan)
    project = project.resolve()
    source = source_snapshot()
    verify_probe(probe_path)
    prior = baseline_precheck(project, baseline)
    hqq_row = hqq_precheck(project, hqq, baseline)
    golden_row = golden_precheck(project, golden, original_confirmation(prior))
    inputs: Record = {
        str(project / name): expected
        for name, expected in record(record(prior["provenance"])["input_file_hashes"]).items()
    }
    inputs.update(
        {
            str(plan): PLAN_SHA,
            str(probe_path): file_sha256(probe_path),
            str(baseline / "report.json"): BASELINE_SHA,
            str(project / "artifacts/environment/source-inventory.json"): TRUSTED_INVENTORY_SHA,
        }
    )
    for name in ASSETS:
        path = project / "artifacts/original" / name
        inputs[str(path)] = file_sha256(path)
    for name, expected in HQQ_PINS.items():
        inputs[str(hqq / name)] = expected
    # Freeze all reference evidence after the exact pinned compatibility checks.
    # Dense reference is hashed by golden_precheck; its bytes are not recopied.
    for path in golden.rglob("*"):
        if path.is_symlink():
            raise RuntimeError("linked reference evidence")
        if path.is_file() and (
            path.name.endswith(".json")
            or path.name.endswith(".npy")
            or path.name.endswith(".jsonl")
        ):
            inputs[str(path)] = file_sha256(path)
    for name, row in record(golden_row["package_inventory"]).items():
        inputs[str(Path(str(golden_row["package_root"])) / name)] = record(row)["sha256"]
    observations = resource_preflight(project, inputs)
    return {
        "source": source,
        "source_hashes": source_hashes(),
        "input_hashes": inputs,
        "prior": prior,
        "hqq": hqq_row,
        "golden": golden_row,
        "resource_preflight": observations,
        "observed_runtime": record(prior["provenance"])["observed_runtime"],
    }


def summarize(status: Record, root: Path, freeze: Record) -> Record:
    from quantlab.codebook import package_size
    from quantlab.comparison_run import descriptive_comparison, reference_limits

    verify_final_inventories(status, root)
    baseline = record(status["baselines"])
    original = record(baseline["original"])
    hqq = record(baseline["hqq4"])
    reference = record(baseline[REFERENCE_ARM])
    original["sizes"] = reference_sizes("original", record(original["sizes"]))
    hqq["sizes"] = reference_sizes("hqq4", record(hqq["sizes"]))
    reference["sizes"] = package_size(Path(str(reference["package_root"])))
    completed = record(status[ARM])
    manifest = verify_package_freeze(root / "packages" / ARM, ARM, freeze)
    scores = record(record(completed["score"])["scores"])
    rows: Record = {
        "original": original,
        "hqq4": hqq,
        REFERENCE_ARM: reference,
        ARM: {
            "status": "complete",
            "scores": scores,
            "sizes": package_size(root / "packages" / ARM),
            "diagnostics": manifest["diagnostics"],
            "protected_elements": manifest["protected_elements"],
            "validation": record(completed["convert"])["validation"],
            "worker_provenance": completed,
        },
    }
    original_bytes = cast(int, record(original["sizes"])["complete_bytes"])
    for name in ("hqq4", REFERENCE_ARM, ARM):
        row = record(rows[name])
        comparison = descriptive_comparison(original, record(row["scores"]), root)
        reference_limits(comparison, original_bytes, record(row["sizes"]))
        row["comparison_to_original"] = comparison
    contrast = descriptive_comparison(record(reference["scores"]), scores, root)
    contrast.update(
        left=REFERENCE_ARM,
        right=ARM,
        ppl_direction="right/left",
        arc_direction="right-left percentage points",
        complete_byte_delta_right_minus_left=cast(
            int, record(record(rows[ARM])["sizes"])["complete_bytes"]
        )
        - cast(int, record(reference["sizes"])["complete_bytes"]),
    )
    return {
        "rows": rows,
        "contrasts": {"matched-selector": contrast},
        "target_elements": 440401920,
        "untouched_elements": 311230464,
        "stored_elements": 751632384,
        "target_matrices": 196,
        "tied_copies": "both stored; no deduplication credit",
        "interpretation": "Exploratory matched local control on exposed tasks. Packaging includes actual decoder/manifest overhead. No generalization, novelty, independent holdout or runtime claim.",
    }


def run_production(args: argparse.Namespace) -> int:
    project = Path(args.project_root).resolve()
    terminal = Path(args.terminal_status).resolve()
    run = project / "artifacts/runs" / RUN_ID
    reservation = project / ".review" / RUN_ID
    if (
        not terminal.is_relative_to(project / ".review")
        or terminal.is_relative_to(run)
        or terminal.exists()
        or reservation.exists()
        or run.exists()
    ):
        raise ValueError("exclusive fixed attempt and external .review terminal required")
    # Atomic ownership starts before precheck and lasts through terminal publication.
    # A contender must fail outside the owner's error-publication path.
    try:
        reservation.mkdir(parents=True, exist_ok=False)
    except FileExistsError as error:
        raise ValueError("exclusive fixed attempt already reserved") from error
    action = "precheck"
    created = False
    try:
        checked = precheck(
            project,
            Path(args.plan).resolve(),
            Path(args.probe).resolve(),
            Path(args.baseline).resolve(),
            Path(args.hqq4).resolve(),
            Path(args.golden).resolve(),
            run_id=args.run_id,
        )
        action = "exclusive-attempt-creation"
        run.mkdir(parents=True, exist_ok=False)
        created = True
        from quantlab.comparison_run import baseline_snapshot

        baselines = baseline_snapshot(project, Path(args.baseline).resolve(), run)
        baselines.pop("prime", None)
        baselines["hqq4"] = copy_evidence(
            checked["hqq"], Path(args.hqq4).resolve(), run, "hqq4-evidence"
        )
        baselines[REFERENCE_ARM] = copy_evidence(
            checked["golden"], Path(args.golden).resolve(), run, "golden-evidence"
        )
        inputs = dict(record(checked["input_hashes"]))
        for path in run.rglob("*"):
            if path.is_file():
                inputs[str(path)] = file_sha256(path)
        reference = record(checked["golden"])
        freeze: Record = {
            "run_id": RUN_ID,
            "plan_sha256": PLAN_SHA,
            "protocol_prd_pin": "26beb012dd5c8d7ebc4df2ac641f190de227b911",
            "source": checked["source"],
            "source_hashes": checked["source_hashes"],
            "input_hashes": inputs,
            "observed_runtime": checked["observed_runtime"],
            "precreation_preflight": checked["resource_preflight"],
            "decoder_sha256": file_sha256(ROOT / "quantlab/codebook_decoder.py"),
            "inventory_sha256": TRUSTED_INVENTORY_SHA,
            "bootstrap_sha256": hashlib.sha256(DECODER_BOOTSTRAP.encode()).hexdigest(),
            "arms": ARMS,
            "codebook_hex": {ARM: codebook_words(ARM)},
            "reference_package": reference["package_root"],
            "reference_inventory": reference["package_inventory"],
            "smoke": {
                "wiki_targets": 8192,
                "arc_first": 10,
                "criteria": "finite/count/hash/state/alignment/normalization mechanics; no quality threshold",
            },
            "full": {"wiki_targets": 299077, "arc_questions": 2376},
            "caps": {
                "timeout_seconds": 43200,
                "rss_bytes": 40 * 2**30,
                "gpu_each_bytes": 12 * 2**30,
            },
        }
        write(run / "freeze.json", freeze)
        action = "owned-workers"
        status = run_family({"kind": "production", "project": str(project)}, run, baselines)
        result: Record = {
            "run_id": RUN_ID,
            "status": status["status"],
            "arms": status["arms"],
            "summary": str(run / "summary.json"),
            "summary_sha256": file_sha256(run / "summary.json"),
        }
    except BaseException as error:
        result = {
            "run_id": RUN_ID,
            "status": "stopped",
            "run_directory_created": created,
            "reservation_created": True,
            "arms": {ARM: "not-run"},
            "failure": failure(error, action),
        }
        if created and not (run / "summary.json").exists():
            write(run / "summary.json", result)
    # Only the invocation that claimed the fixed attempt can publish its terminal.
    canonical = reservation / "terminal-status.json"
    write(canonical, result)
    if terminal != canonical:
        terminal.parent.mkdir(parents=True, exist_ok=True)
        write(terminal, result)
    return 0 if result["status"] == "complete" else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    parser.add_argument("--synthetic-output")
    parser.add_argument(
        "--precheck", action="store_true", help="read-only; does not reserve or consume attempt"
    )
    parser.add_argument("--project-root")
    parser.add_argument("--run-id", default=RUN_ID)
    parser.add_argument("--plan")
    parser.add_argument("--probe")
    parser.add_argument("--baseline")
    parser.add_argument("--hqq4")
    parser.add_argument("--golden")
    parser.add_argument("--terminal-status")
    args = parser.parse_args(argv)
    if args.worker:
        task = read(Path(args.worker))
        directory = Path(str(task["worker_dir"]))
        try:
            write(directory / "result.json", worker(task))
            return 0
        except BaseException as error:
            write(directory / "codebook-error.json", failure(error, str(task.get("action"))))
            raise
    if args.synthetic_output:
        if any(
            (
                args.project_root,
                args.plan,
                args.probe,
                args.baseline,
                args.hqq4,
                args.golden,
                args.terminal_status,
                args.precheck,
            )
        ):
            parser.error("synthetic and production authority are distinct")
        probe = synthetic_probe(Path(args.synthetic_output).resolve())
        print(
            json.dumps({"synthetic_only": True, "one_arm_supervised": probe["one_arm_supervised"]})
        )
        return 0 if probe["one_arm_supervised"] else 1
    if not all((args.project_root, args.plan, args.probe, args.baseline, args.hqq4, args.golden)):
        parser.error("--project-root --plan --probe --baseline --hqq4 --golden required")
    if args.precheck:
        if args.terminal_status:
            parser.error("read-only precheck has no terminal output file")
        try:
            checked = precheck(
                Path(args.project_root).resolve(),
                Path(args.plan).resolve(),
                Path(args.probe).resolve(),
                Path(args.baseline).resolve(),
                Path(args.hqq4).resolve(),
                Path(args.golden).resolve(),
                run_id=args.run_id,
            )
            print(
                json.dumps(
                    {"status": "ready", "non_consuming": True, "checks": checked}, allow_nan=False
                )
            )
            return 0
        except BaseException as error:
            print(
                json.dumps(
                    {
                        "status": "rejected",
                        "non_consuming": True,
                        "failure": failure(error, "precheck"),
                    },
                    allow_nan=False,
                )
            )
            return 1
    if not args.terminal_status:
        parser.error("production requires --terminal-status")
    return run_production(args)


if __name__ == "__main__":
    raise SystemExit(main())
