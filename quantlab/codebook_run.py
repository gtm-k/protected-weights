"""One immutable four-arm attempt and a structurally distinct synthetic CLI probe."""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path
from threading import Lock
from types import SimpleNamespace
from typing import cast

import psutil  # type: ignore[import-untyped]  # Existing fixed runtime has no psutil stubs.
import torch
from safetensors.torch import load_file

from quantlab import state_digest
from quantlab.evaluate import Tokenizer, canonical_json, file_sha256
from quantlab.run import ProgressWriter, WorkerProgress, block_worker_network, monitor_worker

Record = dict[str, object]
ARMS = ("uniform3-fit10", "golden3-fit10", "prime-uniform3-fit10", "prime-golden3-fit10")
RUN_ID = "golden-20261015-01"
PLAN_SHA = "0a4fd919d3645ceb077e7e7672c5f013c34afc8c4d7b534f4abf5e7ded44aeab"
OLD_SOURCE = "50c607000cf942c7f51038c6b060ce82b4510e2e"
A1_DECODER_SHA = "e65936af9aecbfee460e47d9a998ddbb8d98dd15a5b83ed460b2cd8eee47e00b"
BASELINE_SHA = "183021e9df647ed71fd52845562f72e7626106251b89ef4f58ad9378a032311b"
TRUSTED_INVENTORY_SHA = "ffa622919918271f7ea0dd759fe845f6ee729fdc2e86ab967f85a3baabf0944d"
HQQ_ANCHOR = "7a887170c27201ced0fbf1db2c65b564dd706544961e05494d093e94ca57cf52"
HQQ_PINS = {
    "summary.json": "4d503ee8689dee1675e3864fba9212972cc78325f17c218a20dda96bdb085f73",
    "freeze.json": "fc47999b735df5e9e808317ba11e289db597764f7ab8e4d28bc966543db5f7c3",
    "packages/hqq4/manifest.json": "7c257eed346eed5924e7669822b5a66faabac636a91d06c56ec3267ae84c1ec3",
    "scores/hqq4/load.json": "bb519dc39d5ae416779e518a2241edf300d1ac99ed7b1b380aa6936dcc263488",
    "scores/hqq4/audits.json": "ddd832d3f4bcaa09b57c97b466c94844ae2435b9710c9df8e73d29bd359d89f7",
    "scores/hqq4/wikitext-score.json": "b809beffff060b7a8d7c66c1f5e0d8e0dc13aabd109d92968ce1915f487bb4cd",
    "scores/hqq4/arc-score.json": "df9c7c22b54b0cd604f28d0243bade486005c804074db38efa64f1edc77cccc6",
    "workers/hqq4-score/task.json": "319790098ea20759e1045005f486b0f7e52fc02c43d3f21d92fb2d61f7502f78",
    "workers/hqq4-score/result.json": "8f7d55b57c1ba45cc8383d151f196ae83fb0451522fee37f56c69bba042cec63",
    "workers/hqq4-score/progress.json": "f51ad6693c2a776a8c8b950e2e95e2abcc9c4b2241a8ed2cb989078c9b2f50d5",
    "scores/hqq4/wikitext/nll.npy": "a4b200a90be3ea9abe25a41b024ac3174a1c6a4305d402bc54e81784e4b72944",
    "scores/hqq4/arc/items.jsonl": "5a5c4d859bc6e1d2f43d3aa4cc42bcf0bce7fa95b6d37c87b314ad18eec9a783",
}
ASSETS = ("config.json", "generation_config.json", "merges.txt", "tokenizer_config.json",
          "tokenizer.json", "vocab.json")
ROOT = Path(__file__).resolve().parents[1]
ALLOWED_NEW = {"quantlab/codebook_numerics.py", "quantlab/codebook.py",
               "quantlab/codebook_decoder.py", "tests/test_codebook_numerics.py",
               "tests/test_codebook.py", "quantlab/codebook_run.py", "scripts/run_codebook.py",
               "tests/test_codebook_run.py"}


def record(value: object) -> Record:
    if not isinstance(value, dict) or any(type(key) is not str for key in value):
        raise ValueError("JSON object required")
    return cast(Record, value)


def read(path: Path) -> Record:
    return record(json.loads(path.read_bytes()))


def write(path: Path, value: object) -> None:
    with path.open("xb") as stream:
        stream.write(canonical_json(value))
        stream.flush()
        os.fsync(stream.fileno())


def source_hashes() -> dict[str, str]:
    paths = [*ROOT.glob("quantlab/*.py"), *ROOT.glob("tests/*.py"), *ROOT.glob("scripts/*.py"),
             ROOT / "pyproject.toml", ROOT / "requirements.txt"]
    return {str(path.resolve()): file_sha256(path) for path in sorted(paths)}


def source_snapshot() -> Record:
    from quantlab.run import code_snapshot
    source = code_snapshot(ROOT)

    def git(*args: str) -> bytes:
        return subprocess.check_output(["git", "-C", str(ROOT), *args], stderr=subprocess.PIPE,
                                       timeout=30)
    for name in git("ls-tree", "-r", "--name-only", OLD_SOURCE).decode().splitlines():
        if (ROOT / name).read_bytes() != git("show", OLD_SOURCE + ":" + name):
            raise RuntimeError("historical tracked source bytes changed: " + name)
    changes = git("diff", "--name-status", OLD_SOURCE, "HEAD").decode().splitlines()
    if set(changes) != {"A\t" + name for name in ALLOWED_NEW}:
        raise RuntimeError("only the eight approved new study files may differ")
    if git("status", "--porcelain", "--untracked-files=all"):
        raise RuntimeError("clean committed whole source required")
    if file_sha256(ROOT / "quantlab/codebook_decoder.py") != A1_DECODER_SHA:
        raise RuntimeError("reviewed A1 decoder bytes changed")
    source["tree"] = git("rev-parse", "HEAD^{tree}").decode().strip()
    source["historical_source"] = OLD_SOURCE
    return source


def authorize(run_id: str, plan: Path) -> None:
    if run_id != RUN_ID:
        raise ValueError("fixed approved attempt ID required")
    if file_sha256(plan) != PLAN_SHA:
        raise ValueError("immutable approved protocol required")


def host_commit() -> Record:
    """Read GetPerformanceInfo; convert page counts to bytes exactly once."""
    if os.name != "nt":
        raise RuntimeError("Windows committed-memory observation required")

    class Performance(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), *[(name, ctypes.c_size_t) for name in (
            "CommitTotal", "CommitLimit", "CommitPeak", "PhysicalTotal", "PhysicalAvailable",
            "SystemCache", "KernelTotal", "KernelPaged", "KernelNonpaged", "PageSize")],
            ("HandleCount", ctypes.c_ulong), ("ProcessCount", ctypes.c_ulong),
            ("ThreadCount", ctypes.c_ulong)]
    counters = Performance()
    counters.cb = ctypes.sizeof(counters)
    api = ctypes.WinDLL("psapi", use_last_error=True).GetPerformanceInfo
    api.argtypes = [ctypes.POINTER(Performance), ctypes.c_ulong]
    api.restype = ctypes.c_int
    if not api(ctypes.byref(counters), counters.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    page = int(counters.PageSize)
    total, limit = int(counters.CommitTotal) * page, int(counters.CommitLimit) * page
    if page < 1 or not 0 <= total <= limit:
        raise RuntimeError("invalid host commit counters")
    return {"api": "GetPerformanceInfo", "units": "bytes", "page_size_bytes": page,
            "committed_bytes": total, "limit_bytes": limit, "headroom_bytes": limit - total}


def require_commit(observation: Record, *, minimum: int = 12 * 2**30) -> None:
    value = observation.get("headroom_bytes")
    if type(value) is not int or value < minimum:
        raise RuntimeError("shared host commit headroom unavailable")


def verify_hashes(hashes: Record) -> None:
    for name, expected in hashes.items():
        if file_sha256(Path(name)) != expected:
            raise RuntimeError("frozen file hash mismatch: " + name)


class PreflightFailure(RuntimeError):
    def __init__(self, resource: str, observations: Record) -> None:
        self.resource, self.observations = resource, observations
        super().__init__("shared " + resource + " headroom unavailable; inspect measured preflight evidence")


def resource_preflight(directory: Path, hashes: Record) -> Record:
    # Read-only observations: collect all available counters before rejection.
    verify_hashes(hashes)
    observations: Record = {"units": "bytes", "minimum_physical_bytes": 16 * 2**30,
        "minimum_commit_bytes": 12 * 2**30, "minimum_gpu_free_bytes": 8 * 2**30,
        "minimum_gpu_total_bytes": 12 * 2**30, "minimum_disk_free_bytes": 8 * 2**30}
    unavailable: Record = {}
    try:
        observations["host_commit"] = host_commit()
    except Exception as error:
        unavailable["commit"] = type(error).__name__ + ": " + str(error)
        observations["host_commit"] = {"api": "GetPerformanceInfo", "units": "bytes",
            "status": "unavailable", "error": unavailable["commit"]}
    try:
        ram = psutil.virtual_memory()
        observations.update(ram_available_bytes=ram.available, ram_total_bytes=ram.total)
    except Exception as error:
        unavailable["ram"] = type(error).__name__ + ": " + str(error)
    try:
        observations["disk_free_bytes"] = shutil.disk_usage(directory).free
    except Exception as error:
        unavailable["disk"] = type(error).__name__ + ": " + str(error)
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        free, total = torch.cuda.mem_get_info()
        observations.update(gpu_free_bytes=free, gpu_total_bytes=total)
    except Exception as error:
        unavailable["gpu"] = type(error).__name__ + ": " + str(error)
    observations["unavailable"] = unavailable
    checks = (("commit", record(observations["host_commit"]).get("headroom_bytes"), 12 * 2**30),
        ("ram", observations.get("ram_available_bytes"), 16 * 2**30),
        ("disk", observations.get("disk_free_bytes"), 8 * 2**30),
        ("gpu", observations.get("gpu_free_bytes"), 8 * 2**30),
        ("gpu", observations.get("gpu_total_bytes"), 12 * 2**30))
    for resource, measured, minimum in checks:
        if resource in unavailable or type(measured) is not int or measured < minimum:
            raise PreflightFailure(resource, observations)
    return observations


def inventory(root: Path) -> dict[str, Record]:
    result: dict[str, Record] = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError("linked package file")
        if path.is_file():
            result[path.relative_to(root).as_posix()] = {
                "bytes": path.stat().st_size, "sha256": file_sha256(path)}
    return result


def codebook_words(arm: str) -> list[str]:
    if arm not in ARMS:
        raise ValueError("intended arm required")
    a, b = ((float.fromhex("0x1.8722191a02d61p-2"), float.fromhex("0x1.3c6ef372fe94fp-1"))
            if "golden" in arm else
            (float.fromhex("0x1.5555555555555p-2"), float.fromhex("0x1.5555555555555p-1")))
    return [value.hex() for value in (-1.0, -b, -a, 0.0, a, b, 1.0)]


def verify_package_identity(package: Path, arm: str) -> Record:
    manifest = read(package / "manifest.json")
    if arm not in ARMS or manifest.get("arm") != arm:
        raise ValueError("package intended arm mismatch")
    if (manifest.get("format") != "codebook-fit10-v1" or manifest.get("group_size") != 128
            or manifest.get("updates") != 10
            or manifest.get("mask_mode") != ("prime" if arm.startswith("prime-") else "implicit-none")
            or manifest.get("codebook_hex") != codebook_words(arm)):
        raise ValueError("expected mask/codebook/version mismatch")
    return manifest


def verify_package_freeze(package: Path, arm: str, freeze: Record) -> Record:
    manifest = verify_package_identity(package, arm)
    if file_sha256(package / "codebook_decoder.py") != freeze["decoder_sha256"]:
        raise ValueError("counted decoder differs from reviewed frozen bytes")
    if file_sha256(package / "source_inventory.json") != freeze["inventory_sha256"]:
        raise ValueError("copied source inventory differs from frozen trusted bytes")
    return manifest


def assert_score_imports_clean() -> None:
    banned = {"hqq", "termcolor", "einops", "quantlab.comparison_decoder", "comparison_decoder",
              "quantlab.comparison", "quantlab.comparison_numerics", "quantlab.codebook",
              "quantlab.codebook_numerics", "quantlab.codebook_decoder", "codebook_decoder"}
    files = {str((ROOT / "quantlab" / name).resolve()).casefold() for name in (
        "codebook.py", "codebook_numerics.py", "codebook_decoder.py", "comparison.py",
        "comparison_numerics.py", "comparison_decoder.py")}
    for name, module in list(sys.modules.items()):
        path = getattr(module, "__file__", None)
        if (any(name == prefix or name.startswith(prefix + ".") for prefix in banned)
                or (isinstance(path, str) and (str(Path(path).resolve()).casefold() in files
                    or Path(path).name in {"codebook.py", "codebook_numerics.py", "codebook_decoder.py"}))):
            raise RuntimeError("quantizer/decoder imported in scoring process: " + name)


def copy_evidence(value: object, old: Path, new: Path, prefix: str) -> object:
    """Copy referenced evidence and rebase it, verifying actual copied hashes."""
    if isinstance(value, dict):
        return {key: copy_evidence(item, old, new, prefix) for key, item in value.items()}
    if isinstance(value, list):
        return [copy_evidence(item, old, new, prefix) for item in value]
    if isinstance(value, str) and len(value) < 240 and (old / value).is_file():
        source = (old / value).resolve()
        if not source.is_relative_to(old.resolve()) or Path(value).is_absolute() or ".." in Path(value).parts:
            raise ValueError("baseline evidence path")
        destination = new / prefix / value
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            shutil.copyfile(source, destination)
        if file_sha256(source) != file_sha256(destination):
            raise ValueError("baseline evidence copy hash")
        return destination.relative_to(new).as_posix()
    return value


def baseline_precheck(project: Path, baseline: Path) -> Record:
    """Read-only equivalent of baseline_snapshot, before exclusive creation."""
    if file_sha256(baseline / "report.json") != BASELINE_SHA:
        raise RuntimeError("baseline report mismatch; baseline decision required")
    report = read(baseline / "report.json")
    verify_baseline_evidence(project, baseline, report)
    return report


def verify_baseline_evidence(project: Path, baseline: Path, report: Record) -> None:
    """Pure checked evidence seam; production separately requires exact report pin."""
    from quantlab.evaluate import _arc_records, _validated_nll
    from quantlab.run import _size_files_valid, observed_runtime
    provenance = record(report["provenance"])
    for name, expected in record(provenance["code_file_hashes"]).items():
        if file_sha256(ROOT / name) != expected:
            raise RuntimeError("baseline historical source mismatch")
    if observed_runtime() != provenance["observed_runtime"]:
        raise RuntimeError("baseline runtime mismatch")
    for name, expected in record(provenance["input_file_hashes"]).items():
        if file_sha256(project / name) != expected:
            raise RuntimeError("baseline input mismatch")
    for name, expected in record(provenance["validation_evidence_hashes"]).items():
        if file_sha256(baseline / name) != expected:
            raise RuntimeError("baseline evidence mismatch")
    selected: Record = {}
    for value in cast(list[object], record(report["confirmation"])["arms"]):
        row = record(value)
        name = str(row["name"])
        if name not in ("original", "prime"):
            continue
        hashes = record(record(provenance["package_file_hashes"])[name])
        sizes = record(row["sizes"])
        if not _size_files_valid(sizes, hashes, project):
            raise RuntimeError("baseline actual package file set/size/hash mismatch")
        verified = cast(list[Record], sizes["verified_files"])
        if sizes["complete_bytes"] != sum(cast(int, item["nbytes"]) for item in verified):
            raise RuntimeError("baseline complete bytes mismatch")
        if name == "prime":
            package = (baseline / "packages/prime").resolve()
            if any((project / path).resolve().parent != package for path in hashes):
                raise RuntimeError("baseline actual Prime package path mismatch")
            by_name = {str(item["path"]): item for item in verified}
            for filename in ("payload.bin", "untouched.safetensors", "manifest.json"):
                if filename not in by_name or (package / filename).stat().st_size != by_name[filename]["nbytes"]:
                    raise RuntimeError("baseline actual Prime payload bytes mismatch")
            tensors = cast(list[object], read(package / "manifest.json")["tensors"])
            counts = [record(tensor).get("protected_count") for tensor in tensors]
            if (any(type(count) is not int or count < 0 for count in counts)
                    or sum(cast(list[int], counts)) != 129565858):
                raise RuntimeError("baseline Prime protected count mismatch")
        anchor = record(provenance["decoded_state_sha256_by_arm"])[name]
        load = read(baseline / "confirmation" / name / "load.json")
        if (row["state"] != "complete" or load["state_sha256_before"] != anchor
                or load["state_sha256_after"] != anchor or load.get("strict_state_bits") is not True
                or load.get("attention") != "eager" or load.get("all_params_bf16") is not True):
            raise RuntimeError("baseline state/load mismatch")
        _validated_nll(record(row["wikitext"]), baseline)
        _arc_records(record(row["arc"]), baseline)
        selected[name] = row
    if set(selected) != {"original", "prime"}:
        raise RuntimeError("baseline rows missing")
    read(baseline / "confirmation-inputs.json")
    read(baseline / "development/audit/smoke/audits.json")


def hqq_precheck(project: Path, old: Path, baseline: Path) -> Record:
    from quantlab.evaluate import _arc_records, _validated_nll
    from quantlab.run import match_scored_inputs, observed_runtime
    for name, expected in HQQ_PINS.items():
        if file_sha256(old / name) != expected:
            raise RuntimeError("HQQ4 pinned evidence mismatch: " + name)
    freeze, summary = read(old / "freeze.json"), read(old / "summary.json")
    if freeze["source_commit"] != OLD_SOURCE or summary.get("status") != "complete":
        raise RuntimeError("HQQ4 historical source/status mismatch")
    for name, source_expected in record(record(freeze["source_snapshot"])["code_file_hashes"]).items():
        if file_sha256(ROOT / name) != source_expected:
            raise RuntimeError("HQQ4 historical source bytes mismatch")
    for group in ("input_hashes", "dependency_hashes", "source_hashes"):
        verify_hashes(record(freeze[group]))
    bound_report = read(baseline / "report.json")
    if (file_sha256(baseline / "report.json") != BASELINE_SHA
            or BASELINE_SHA not in record(freeze["input_hashes"]).values()
            or observed_runtime() != record(bound_report["provenance"])["observed_runtime"]):
        raise RuntimeError("HQQ4 bound baseline runtime mismatch")
    row = record(summary["hqq4"])
    scores = record(record(row["score"])["scores"])
    load = read(old / "scores/hqq4/load.json")
    if (load.get("state_sha256_before") != HQQ_ANCHOR or load.get("state_sha256_after") != HQQ_ANCHOR
            or load.get("attention") != "eager" or load.get("strict_state_bits") is not True
            or load.get("all_params_bf16") is not True
            or load.get("config_sha256") != file_sha256(project / "artifacts/original/config.json")
            or load.get("tied_storage_groups") != [["lm_head.weight", "model.embed_tokens.weight"]]):
        raise RuntimeError("HQQ4 load/state compatibility mismatch")
    flags = record(load["deterministic_flags"])
    if (flags.get("cuda_matmul_allow_tf32") is not False or flags.get("cudnn_allow_tf32") is not False
            or flags.get("deterministic_algorithms") is not True):
        raise RuntimeError("HQQ4 deterministic settings mismatch")
    progress = read(old / "workers/hqq4-score/progress.json")
    if progress.get("state") != "complete" or progress.get("error_code") is not None:
        raise RuntimeError("HQQ4 owned worker did not complete")
    manifest = read(old / "packages/hqq4/manifest.json")
    actual = inventory(old / "packages/hqq4")
    if manifest.get("format") != "comparison-v1" or manifest.get("arm") != "hqq4":
        raise RuntimeError("HQQ4 package identity mismatch")
    if record(manifest["files"]) != {name: value for name, value in actual.items() if name != "manifest.json"}:
        raise RuntimeError("HQQ4 actual package file set/bytes/hash mismatch")
    complete = sum(cast(int, item["bytes"]) for item in actual.values())
    if complete != 873034928 or record(row["decode"])["state_sha256"] != HQQ_ANCHOR:
        raise RuntimeError("HQQ4 actual package bytes/anchor mismatch")
    if (record(row["decode"])["dense_sha256"] != "4972c6dc410005fd29de0c2ec7989a8ca786aff1eb71b56bd51dcd679425f4fa"
            or record(scores["wikitext"])["ppl"] != 24.22705146056321
            or record(scores["arc"])["n"] != 2376 or record(scores["arc"])["correct_norm_count"] != 1125):
        raise RuntimeError("HQQ4 score identity mismatch")
    _validated_nll(record(scores["wikitext"]), old)
    _arc_records(record(scores["arc"]), old)
    match_scored_inputs(record(scores["wikitext"]), record(scores["arc"]),
                        record(record(summary["baselines"])["original"]))
    sizes = record(record(row["conversion"])["sizes"])
    if sizes.get("complete_bytes") != complete or sizes.get("files") != actual:
        raise RuntimeError("HQQ4 recorded versus actual package bytes mismatch")
    reference_sizes("hqq4", sizes)
    target = sum(cast(int, actual[str(record(tensor)["file"])]["bytes"])
        for tensor in record(manifest["tensors"]).values() if record(tensor)["target"] is True)
    payload = sum(cast(int, value["bytes"]) for name, value in actual.items() if name.startswith("tensor-"))
    if (sizes["target_payload_bytes"] != target or sizes["untouched_payload_bytes"] != payload - target
            or sizes.get("payload_bytes") != payload):
        raise RuntimeError("HQQ4 measured target/untouched payload bytes mismatch")
    return {"scores": scores, "sizes": sizes,
            "provenance": {"source_commit": OLD_SOURCE, "evidence_hashes": HQQ_PINS,
                           "state_sha256": HQQ_ANCHOR, "package_root": str(old / "packages/hqq4")},
            "evidence_files": list(HQQ_PINS), "worker": progress}


class GoldenProgress(ProgressWriter):
    def __init__(self, directory: Path, run_id: str, arm: str, action: str) -> None:
        if arm not in ARMS or action not in {"convert", "decode", "smoke", "score"}:
            raise ValueError("worker identity")
        self.directory, self.started, self.mutex = directory, time.monotonic(), Lock()
        self.row = {"run_id": run_id, "stage": action, "arm": arm, "state": "running",
                    "completed": 0, "total": 0, "elapsed_s": 0.0, "peak_rss_bytes": 0,
                    "peak_gpu_allocated_bytes": 0, "peak_gpu_reserved_bytes": 0,
                    "error_code": None, "log_path": "worker.log"}


class WorkerFailure(RuntimeError):
    def __init__(self, evidence: Record) -> None:
        self.evidence = evidence
        super().__init__(str(evidence.get("category", "worker failed; inspect local owned-worker evidence")))


def failure(error: BaseException, action: str) -> Record:
    result: Record = {"action": action, "category": type(error).__name__,
                      "message": str(error), "traceback": "".join(traceback.format_exception(error))}
    if isinstance(error, WorkerFailure):
        result["worker"] = error.evidence
    if isinstance(error, PreflightFailure):
        result.update(failed_resource=error.resource, resource_preflight=error.observations)
    return result


def check_fixture_path(path: Path) -> None:
    if "artifacts" in {part.casefold() for part in path.resolve().parts}:
        raise ValueError("synthetic authority cannot access real artifacts paths")


def synthetic_assets(path: Path) -> Path:
    check_fixture_path(path)
    path.mkdir(parents=True, exist_ok=False)
    for name in ASSETS:
        (path / name).write_bytes(b"# synthetic merges\n" if name == "merges.txt" else
                                  b'{"synthetic_only":true}\n')
    return path


def synthetic_state() -> tuple[dict[str, torch.Tensor], set[str]]:
    return {"weight": torch.linspace(-1, 1, 16 * 128).reshape(16, 128).bfloat16(),
            "anchor": torch.tensor([-0.0, 0.5], dtype=torch.bfloat16)}, {"weight"}


def synthetic_inventory() -> bytes:
    state, _ = synthetic_state()
    return canonical_json({"kind": "synthetic-v1", "state_sha256": state_digest(state)})


def fixture_authority(authority: Record) -> bool:
    if authority.get("kind") == "production":
        if set(authority) != {"kind", "project"}:
            raise ValueError("closed production authority")
        return False
    if set(authority) != {"kind", "root"} or authority["kind"] != "synthetic-v1":
        raise ValueError("structurally distinct synthetic authority required")
    root = Path(str(authority["root"])).resolve()
    check_fixture_path(root)
    if (root / "source-inventory.json").read_bytes() != synthetic_inventory():
        raise ValueError("synthetic source identity mismatch")
    if hashlib.sha256(synthetic_inventory()).hexdigest() == TRUSTED_INVENTORY_SHA:
        raise ValueError("real inventory forbidden for synthetic authority")
    for name in ASSETS:
        expected = b"# synthetic merges\n" if name == "merges.txt" else b'{"synthetic_only":true}\n'
        if (root / "assets" / name).read_bytes() != expected:
            raise ValueError("synthetic assets required")
    return True


# Stdlib orchestration only: reconstruction stays in the counted A1 decoder.
DECODER_BOOTSTRAP = r'''
import hashlib, importlib.util, json, os, pathlib, socket, ssl, sys, threading, traceback
T=json.loads(pathlib.Path(sys.argv[1]).read_bytes()); D=pathlib.Path(T["worker_dir"])
P=pathlib.Path(T["package"]); F=pathlib.Path(T["decoder"])
def denied(*a, **k): raise OSError("Network disabled")
socket.socket=denied; socket.create_connection=denied
sys.dont_write_bytecode=True
if hashlib.sha256(F.read_bytes()).hexdigest()!=T["decoder_sha256"]: raise ValueError("decoder hash")
S=importlib.util.spec_from_file_location("counted_codebook_decoder",F)
M=importlib.util.module_from_spec(S); S.loader.exec_module(M)
L=threading.Lock(); stop=threading.Event(); errors=[]
row={"completed":0,"total":0,"peak_gpu_allocated_bytes":0,"peak_gpu_reserved_bytes":0}
def flush():
    with L:
        if not T["synthetic"]:
            row["peak_gpu_allocated_bytes"]=max(row["peak_gpu_allocated_bytes"],M.torch.cuda.max_memory_allocated(0))
            row["peak_gpu_reserved_bytes"]=max(row["peak_gpu_reserved_bytes"],M.torch.cuda.max_memory_reserved(0))
        raw=M.canonical(row)
        for attempt in range(20):
            try:
                temp=D/".decoder-progress.tmp"
                with temp.open("wb") as stream: stream.write(raw); stream.flush(); os.fsync(stream.fileno())
                os.replace(temp,D/"worker-progress.json"); break
            except PermissionError:
                if attempt==19: raise
                stop.wait(.05)
        if max(row["peak_gpu_allocated_bytes"],row["peak_gpu_reserved_bytes"])>12*2**30:
            raise RuntimeError("GPU resource cap")
def poll():
    try:
        while not stop.wait(.05): flush()
    except BaseException as e: errors.append(e); stop.set(); traceback.print_exc()
def progress(n,total,section):
    if errors: raise errors[0]
    if type(n)!=int or type(total)!=int or not 0<=n<=total: raise ValueError("progress counts")
    with L: row.update(completed=n,total=total)
    flush()
if not T["synthetic"]:
    observed={"units":"bytes","minimum_gpu_free_bytes":8*2**30,
              "minimum_gpu_total_bytes":12*2**30,"unavailable":{}}
    try:
        try:
            free,total=M.torch.cuda.mem_get_info()
            observed.update(gpu_free_bytes=free,gpu_total_bytes=total)
        except Exception as e:
            observed["unavailable"]["gpu"]=type(e).__name__+": "+str(e)
            raise
        if free<8*2**30 or total<12*2**30: raise RuntimeError("shared GPU headroom")
        observed["allocator_fraction"]=12*2**30/total
        try:
            M.torch.cuda.set_per_process_memory_fraction(observed["allocator_fraction"],0)
            M.torch.cuda.reset_peak_memory_stats(0)
        except Exception as e:
            observed["unavailable"]["gpu"]=type(e).__name__+": "+str(e)
            raise
    except BaseException as e:
        evidence={"action":T["action"],"category":type(e).__name__,"message":str(e),
                  "traceback":"".join(traceback.format_exception(e)),
                  "failed_resource":"gpu","resource_preflight":observed}
        raw=(json.dumps(evidence,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode("utf-8")
        with (D/"codebook-error.json").open("xb") as stream:
            stream.write(raw); stream.flush(); os.fsync(stream.fileno())
        raise
flush(); thread=threading.Thread(target=poll,daemon=True); thread.start()
try:
    before=M.inventory_files(P)
    state=M.decode_package(P,expected_anchor=T["anchor"],progress=progress)
    forbidden=[name for name in sys.modules if name=="quantlab" or name.startswith(("quantlab.","hqq"))]
    if forbidden or M.inventory_files(P)!=before: raise ValueError("decoder isolation/package changed")
    output=pathlib.Path(T["dense"])
    if output.exists() or output.is_relative_to(P): raise ValueError("exclusive dense destination")
    M.save_file(state,str(output))
    evidence={"state_sha256":M.state_hash(state),"dense_sha256":M.file_hash(output),
              "package_inventory":before,"package_unchanged":M.inventory_files(P)==before,
              "forbidden_modules":forbidden,"decoder_module_path":str(pathlib.Path(M.__file__).resolve())}
    with (D/"result.json").open("xb") as stream: stream.write(M.canonical(evidence))
finally:
    stop.set(); thread.join(10)
    if thread.is_alive(): raise RuntimeError("decoder heartbeat did not stop")
    if errors: raise errors[0]
    flush()
'''


def verify_frozen(task: Record) -> Record:
    path = Path(str(task["freeze"]))
    if file_sha256(path) != task["freeze_sha256"]:
        raise RuntimeError("freeze hash mismatch")
    freeze = read(path)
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
    expected = (Path(str(authority["root"])) / "run" if synthetic else
                Path(str(authority["project"])) / "artifacts/runs" / RUN_ID).resolve()
    if (Path(str(task["run_dir"])).resolve() != expected
            or Path(str(task["freeze"])).resolve() != expected / "freeze.json"
            or Path(str(task["worker_dir"])).resolve() != expected / "workers" / (arm + "-" + action)
            or freeze.get("run_id") != ("synthetic-golden-probe" if synthetic else RUN_ID)):
        raise RuntimeError("worker is not bound to the frozen attempt")
    if not synthetic and (freeze.get("plan_sha256") != PLAN_SHA
            or freeze.get("source_hashes") != source_hashes()
            or freeze.get("inventory_sha256") != TRUSTED_INVENTORY_SHA
            or freeze.get("decoder_sha256") != A1_DECODER_SHA
            or freeze.get("arms") != list(ARMS)
            or freeze.get("codebook_hex") != {name: codebook_words(name) for name in ARMS}):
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
        task.update(package=str(package), decoder=str(package / "codebook_decoder.py"),
                    decoder_sha256=freeze["decoder_sha256"], synthetic=synthetic,
                    dense=str(run / (arm + "-dense.safetensors")))
        argv = [sys.executable, "-I", "-B", "-c", DECODER_BOOTSTRAP, str(directory / "task.json")]
        write(directory / "bootstrap.json", {"code": DECODER_BOOTSTRAP,
              "sha256": hashlib.sha256(DECODER_BOOTSTRAP.encode()).hexdigest(), "argv": argv})
    else:
        argv = [sys.executable, "-B", "-m", "scripts.run_codebook", "--worker", str(directory / "task.json")]
    write(directory / "task.json", task)

    def before() -> None:
        verify_frozen(task)
        if not synthetic:
            write(directory / "preflight.json", resource_preflight(run, record(freeze["input_hashes"])))
    try:
        outcome = monitor_worker(argv, Path.cwd() if synthetic else ROOT, GoldenProgress(directory, str(freeze["run_id"]), arm, action),
                                 before_launch=before)
        write(directory / "owned-exit.json", outcome)
        if outcome["exit_code"] != 0 or outcome["error_code"] is not None:
            raise WorkerFailure({"directory": str(directory), "monitor": outcome,
                                 "worker_error": read(directory / "codebook-error.json")
                                 if (directory / "codebook-error.json").is_file() else None})
        result = read(directory / "result.json")
        heartbeat = read(directory / "worker-progress.json")
        if (type(heartbeat.get("completed")) is not int or heartbeat.get("completed") != heartbeat.get("total")
                or cast(int, heartbeat["total"]) < 1):
            raise WorkerFailure({"directory": str(directory), "category": "missing final progress"})
        if action == "decode":
            if (result.get("state_sha256") != task["anchor"] or result.get("package_unchanged") is not True
                    or result.get("package_inventory") != inventory(package)
                    or result.get("forbidden_modules") != []
                    or Path(str(result.get("decoder_module_path"))).resolve() != (package / "codebook_decoder.py").resolve()
                    or file_sha256(Path(str(task["dense"]))) != result.get("dense_sha256")):
                raise WorkerFailure({"directory": str(directory), "category": "decode integrity"})
        result["owned_worker"] = {"directory": str(directory), "monitor": outcome, "progress": heartbeat}
        return result
    except BaseException as error:
        if not (directory / "launch-error.json").exists():
            write(directory / "launch-error.json", failure(error, action))
        raise


class SyntheticTokenizer:
    """Closed synthetic-only tokenizer for the source-matching integration probe."""
    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        if add_special_tokens:
            raise ValueError("synthetic template forbidden")
        return [ord(char) % 16 for char in text]


class SyntheticModel(torch.nn.Module):
    """Tiny actual forward consumes each decoded arm's BF16 state."""
    def __init__(self, state: dict[str, torch.Tensor]) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(state["weight"].clone(), requires_grad=False)
        self.anchor = torch.nn.Parameter(state["anchor"].clone(), requires_grad=False)

    def forward(self, input_ids: torch.Tensor) -> SimpleNamespace:
        positions = torch.arange(input_ids.shape[1], device=input_ids.device) % 128
        logits = self.weight.float()[:, positions].T + self.weight.float()[input_ids[0], :16] / 8
        return SimpleNamespace(logits=logits[None, :, :])


def synthetic_rows() -> tuple[list[str], list[Record]]:
    return ["synthetic text with 33 characters!"], [
        {"id": "synthetic-" + str(index), "question": "Which?",
         "choices": {"text": ["a", "bb", "ccc", "dddd"], "label": ["A", "B", "C", "D"]},
         "answerKey": "A"} for index in range(10)]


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
        barrier = read(run / "development-barrier.json")
        if (barrier.get("all_four_integrity") is not True or barrier.get("package_inventories") !=
                {name: inventory(run / "packages" / name) for name in ARMS}):
            raise RuntimeError("all-four development barrier not met in score worker")
    tokenizer: Tokenizer
    maximum: int | None
    if synthetic:
        rows, items = synthetic_rows()
        tokenizer, maximum = SyntheticTokenizer(), 32
        model: torch.nn.Module = SyntheticModel(state)
        load: Record = {"synthetic_only": True, "state_sha256_before": state_digest(model.state_dict()),
                        "state_sha256_after": state_digest(model.state_dict()), "strict_state_bits": True}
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
    if record(audits["wikitext"])["target_count"] != (32 if synthetic else 8192 if smoke else 299077):
        raise RuntimeError("WikiText scoring count mismatch")
    scores = score_live_arm(model, tokenizer, rows, items, audits, directory, run, anchor,
                            max_targets=maximum, progress=progress, smoke=smoke)
    assert_score_imports_clean()
    return {"scores": scores, "anchor": anchor, "forbidden_modules_absent": True,
            "synthetic_only": synthetic}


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
                if (len(targets) != 196 or sum(state[name].numel() for name in targets) != 440401920
                        or any(state[name].shape[1] % 128 for name in targets)):
                    raise RuntimeError("exact target coverage required")
            package = run / "packages" / arm
            manifest = build_package(state, targets, package, arm, assets=assets,
                                     source_inventory=source_inventory, progress=progress)
            verify_package_freeze(package, arm, freeze)
            validation = validate_package(state, targets, package, assets=assets, progress=progress)
            if not synthetic and (manifest["untouched_elements"] != 311230464
                    or manifest["protected_elements"] != (129565858 if arm.startswith("prime-") else 0)):
                raise RuntimeError("untouched/protected coverage mismatch")
            return {"manifest": manifest, "validation": validation, "sizes": package_size(package),
                    "package_inventory": inventory(package)}
        if task["action"] in ("smoke", "score"):
            return score_worker(task, freeze, progress, synthetic)
    raise ValueError("closed worker action required")


def verify_development(run: Path, status: Record, freeze: Record) -> None:
    arms = record(status["arms"])
    if any(arms.get(arm) != "developed" for arm in ARMS):
        raise RuntimeError("all-four development barrier not met")
    prime_masks: list[Record] = []
    for arm in ARMS:
        try:
            row = record(status[arm])
            manifest = verify_package_freeze(run / "packages" / arm, arm, freeze)
            converted, decoded = record(row["convert"]), record(row["decode"])
            expected = record(converted["validation"])["expected_state_sha256"]
            if (manifest["state_sha256"] != expected or decoded["state_sha256"] != expected
                    or converted["package_inventory"] != inventory(run / "packages" / arm)
                    or decoded["package_inventory"] != converted["package_inventory"]):
                raise RuntimeError("development independent state/package integrity mismatch")
            for action in ("convert", "decode", "smoke"):
                monitor = record(record(record(row[action])["owned_worker"])["monitor"])
                if monitor.get("exit_code") != 0 or monitor.get("error_code") is not None:
                    raise RuntimeError("development actual worker exit mismatch")
            if arm.startswith("prime-"):
                tensors = record(manifest["tensors"])
                prime_masks.append({name: record(value).get("protected_elements") for name, value in tensors.items()})
        except Exception as error:
            raise WorkerFailure({"arm": arm, "category": "development-barrier integrity failure",
                                 "cause": failure(error, "development-barrier")}) from error
    if prime_masks[0] != prime_masks[1]:
        raise RuntimeError("matched Prime mask counts mismatch")
    # Exhaustive A1 verification checks masks against the SAME original words.


def run_family(authority: Record, run: Path, baselines: Record) -> Record:
    freeze = read(run / "freeze.json") if (run / "freeze.json").is_file() else {}
    status: Record = {"status": "running", "synthetic_only": authority["kind"] == "synthetic-v1",
                      "arms": dict.fromkeys(ARMS, "not-run"), "events": [], "baselines": baselines}
    states, events = record(status["arms"]), cast(list[str], status["events"])
    base: Record = {"authority": authority, "run_dir": str(run), "freeze": str(run / "freeze.json"),
                    "freeze_sha256": file_sha256(run / "freeze.json") if freeze else "missing"}
    current_arm: str | None = ARMS[0]
    action = "convert"
    try:
        for current_arm in ARMS:
            row: Record = {}
            status[current_arm] = row
            for action in ("convert", "decode", "smoke"):
                extra: Record = {}
                if action != "convert":
                    extra["anchor"] = record(record(row["convert"])["validation"])["expected_state_sha256"]
                if action == "smoke":
                    extra["dense_sha256"] = record(row["decode"])["dense_sha256"]
                events.append(current_arm + ":" + action)
                row[action] = launch(dict(base, arm=current_arm, action=action, **extra),
                                     run / "workers" / (current_arm + "-" + action))
            states[current_arm] = "developed"
        current_arm, action = None, "development-barrier"
        verify_development(run, status, freeze)
        write(run / "development-barrier.json", {"all_four_integrity": True, "events": events.copy(),
            "package_inventories": {arm: inventory(run / "packages" / arm) for arm in ARMS}})
        for current_arm in ARMS:
            action = "score"
            row = record(status[current_arm])
            events.append(current_arm + ":score")
            row["score"] = launch(dict(base, action=action, arm=current_arm,
                anchor=record(record(row["convert"])["validation"])["expected_state_sha256"],
                dense_sha256=record(row["decode"])["dense_sha256"]), run / "workers" / (current_arm + "-score"))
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


def reference_sizes(name: str, sizes: Record) -> Record:
    """Expose physical container bytes without inventing an Original header split."""
    result = dict(sizes)
    complete = cast(int, result["complete_bytes"])
    files = {str(row["path"]): cast(int, row["nbytes"])
             for row in cast(list[Record], sizes.get("verified_files", []))}
    if name == "original":
        payload = files["model.safetensors"]
        target: int | None = None
        untouched: int | None = None
        result["target_file_reason"] = "target and untouched share model.safetensors; no header allocation"
    elif name == "prime":
        target, untouched = files["payload.bin"], files["untouched.safetensors"]
        payload = target + untouched
    elif name == "hqq4":
        fields = ("target_payload_bytes", "untouched_payload_bytes", "decoder_vendor_asset_bytes", "complete_bytes")
        if any(type(sizes.get(field)) is not int or cast(int, sizes[field]) < 0 for field in fields):
            raise ValueError("HQQ4 integer package bytes required")
        if sum(cast(int, sizes[field]) for field in fields[:3]) != complete:
            raise ValueError("HQQ4 package bytes do not sum to complete bytes")
        target, untouched = cast(int, sizes["target_payload_bytes"]), cast(int, sizes["untouched_payload_bytes"])
        payload = target + untouched
    else:
        raise ValueError("reference identity")
    result.update(payload_bytes=payload, nonpayload_bytes=complete - payload,
                  target_file_bytes=target, untouched_file_bytes=untouched,
                  target_file_effective_bits=8 * target / 440401920 if target is not None else None,
                  whole_package_effective_bits=8 * complete / 751632384)
    return result


def verify_final_inventories(status: Record, root: Path) -> None:
    barrier = read(root / "development-barrier.json")
    if barrier.get("all_four_integrity") is not True:
        raise RuntimeError("final development barrier missing")
    bound = record(barrier["package_inventories"])
    for arm in ARMS:
        current = inventory(root / "packages" / arm)
        converted = record(record(status[arm])["convert"])["package_inventory"]
        if current != converted or current != bound.get(arm) or "manifest.json" not in current:
            raise WorkerFailure({"arm": arm, "category": "final package inventory mismatch"})


def summarize(status: Record, root: Path, freeze: Record) -> Record:
    from quantlab.codebook import package_size
    from quantlab.comparison_run import descriptive_comparison, reference_limits
    verify_final_inventories(status, root)
    baselines = record(status["baselines"])
    original, prime, hqq = (record(baselines[name]) for name in ("original", "prime", "hqq4"))
    rows: Record = {"original": original, "prime": prime, "hqq4": hqq}
    for name in ("original", "prime", "hqq4"):
        row = record(rows[name])
        row["sizes"] = reference_sizes(name, record(row["sizes"]))
        if name == "prime":
            if type(row.get("protected_elements")) is not int or row["protected_elements"] != 129565858:
                raise RuntimeError("baseline Prime protected count mismatch")
        else:
            row["protected_elements"] = 440401920 if name == "original" else 0
        row["protected_target_percent"] = 100 * cast(int, row["protected_elements"]) / 440401920
        row["historical_source_commit"] = OLD_SOURCE
    original_bytes = cast(int, record(original["sizes"])["complete_bytes"])
    for name in ("prime", "hqq4"):
        row = record(rows[name])
        scores = record(row["scores"]) if "scores" in row else row
        comparison = descriptive_comparison(original, scores, root)
        reference_limits(comparison, original_bytes, record(row["sizes"]))
        row["comparison_to_original"] = comparison
    for arm in ARMS:
        completed = record(status[arm])
        manifest = verify_package_freeze(root / "packages" / arm, arm, freeze)
        scores = record(record(completed["score"])["scores"])
        sizes = package_size(root / "packages" / arm)
        sizes["target_file_bytes"] = sizes["target_payload_bytes"]
        sizes["untouched_file_bytes"] = sizes["untouched_payload_bytes"]
        sizes["target_file_effective_bits"] = 8 * cast(int, sizes["target_payload_bytes"]) / 440401920
        sizes["whole_package_effective_bits"] = 8 * cast(int, sizes["complete_bytes"]) / 751632384
        comparison = descriptive_comparison(original, scores, root)
        reference_limits(comparison, original_bytes, sizes)
        rows[arm] = {"status": "complete", "scores": scores, "sizes": sizes,
            "protected_elements": manifest["protected_elements"],
            "protected_target_percent": 100 * cast(int, manifest["protected_elements"]) / 440401920,
            "diagnostics": manifest["diagnostics"], "validation": record(completed["convert"])["validation"],
            "comparison_to_original": comparison, "worker_provenance": completed}
    contrasts: Record = {}
    for label, left_name, right_name in (("no-mask-ruler", ARMS[0], ARMS[1]),
            ("Prime-ruler", ARMS[2], ARMS[3]), ("bundle change, not ruler effect", "prime", ARMS[2])):
        left, right = record(rows[left_name]), record(rows[right_name])
        left_score = record(left["scores"]) if "scores" in left else left
        comparison = descriptive_comparison(left_score, record(right["scores"]), root)
        comparison.update(left=left_name, right=right_name,
            ppl_direction="right/left", arc_direction="right-left percentage points",
            complete_byte_delta_right_minus_left=cast(int, record(right["sizes"])["complete_bytes"]) - cast(int, record(left["sizes"])["complete_bytes"]))
        contrasts[label] = comparison
    return {"rows": rows, "contrasts": contrasts, "interpretation": "Descriptive fixed exposed tasks; fixed-text block sensitivity only; no ARC interval, population, novelty or packed-runtime claim.",
            "target_elements": 440401920, "untouched_elements": 311230464,
            "stored_elements": 751632384, "target_matrices": 196,
            "tied_copies": "both stored; no deduplication credit", "nonpayload_label": "nonpayload_bytes"}


def synthetic_probe(output: Path) -> Record:
    check_fixture_path(output)
    output.mkdir(parents=True, exist_ok=False)
    synthetic_assets(output / "assets")
    (output / "source-inventory.json").write_bytes(synthetic_inventory())
    authority: Record = {"kind": "synthetic-v1", "root": str(output.resolve())}
    fixture_authority(authority)
    run = output / "run"
    run.mkdir()
    from quantlab.evaluate import audit_arc_tokenization, audit_wikitext_tokens
    rows, items = synthetic_rows()
    audits = {"wikitext": audit_wikitext_tokens(SyntheticTokenizer(), rows, 32),
              "arc": audit_arc_tokenization(SyntheticTokenizer(), items)}
    write(run / "baseline-inputs.json", audits)
    write(run / "baseline-smoke-inputs.json", audits)
    inputs = {str(output / "source-inventory.json"): file_sha256(output / "source-inventory.json"),
              **{str(output / "assets" / name): file_sha256(output / "assets" / name) for name in ASSETS}}
    freeze: Record = {"run_id": "synthetic-golden-probe", "synthetic_only": True,
                      "source_hashes": source_hashes(), "input_hashes": inputs,
                      "decoder_sha256": file_sha256(ROOT / "quantlab/codebook_decoder.py"),
                      "inventory_sha256": file_sha256(output / "source-inventory.json"),
                      "bootstrap_sha256": hashlib.sha256(DECODER_BOOTSTRAP.encode()).hexdigest(),
                      "arms": ARMS, "codebook_hex": {arm: codebook_words(arm) for arm in ARMS}}
    write(run / "freeze.json", freeze)
    status = run_family(authority, run, {})
    probe: Record = {"synthetic_only": True, "source_hashes": source_hashes(),
                     "all_four_supervised": status["status"] == "complete", "run": str(run),
                     "summary_sha256": file_sha256(run / "summary.json"),
                     "bootstrap_sha256": freeze["bootstrap_sha256"]}
    write(output / "probe.json", probe)
    return probe


def run_production(args: argparse.Namespace) -> int:
    project, plan = Path(args.project_root).resolve(), Path(args.plan).resolve()
    run = project / "artifacts/runs" / RUN_ID
    terminal = Path(args.terminal_status).resolve()
    if terminal.is_relative_to(run) or not terminal.is_relative_to(project / ".review") or terminal.exists():
        raise ValueError("exclusive external terminal record under project .review required")
    reservation = project / ".review" / RUN_ID
    reservation.mkdir(parents=True, exist_ok=False)
    canonical_terminal = reservation / "terminal-status.json"

    def terminal_record(value: Record) -> None:
        write(canonical_terminal, value)
        if terminal != canonical_terminal:
            terminal.parent.mkdir(parents=True, exist_ok=True)
            write(terminal, value)

    action, created = "authorization", False
    try:
        authorize(args.run_id, plan)
        action = "source"
        source = source_snapshot()
        action = "same-source-synthetic-probe"
        probe_path = Path(args.probe).resolve()
        probe = read(probe_path)
        if (probe.get("synthetic_only") is not True or probe.get("all_four_supervised") is not True
                or probe.get("source_hashes") != source_hashes()
                or probe.get("bootstrap_sha256") != hashlib.sha256(DECODER_BOOTSTRAP.encode()).hexdigest()):
            raise RuntimeError("successful source-matching supervised synthetic CLI probe required")
        synthetic_summary = Path(str(probe["run"])) / "summary.json"
        if file_sha256(synthetic_summary) != probe["summary_sha256"] or read(synthetic_summary)["status"] != "complete":
            raise RuntimeError("synthetic probe summary mismatch")
        baseline, hqq = Path(args.baseline).resolve(), Path(args.hqq4).resolve()
        action = "baseline-compatibility"
        prior = baseline_precheck(project, baseline)
        hqq_row = hqq_precheck(project, hqq, baseline)
        inputs: Record = {str(project / name): expected for name, expected in
                          record(record(prior["provenance"])["input_file_hashes"]).items()}
        inputs.update({str(plan): PLAN_SHA, str(probe_path): file_sha256(probe_path),
                       str(baseline / "report.json"): BASELINE_SHA,
                       str(project / "artifacts/environment/source-inventory.json"): TRUSTED_INVENTORY_SHA})
        for name in ASSETS:
            path = project / "artifacts/original" / name
            inputs[str(path)] = file_sha256(path)
        for name, expected in HQQ_PINS.items():
            inputs[str(hqq / name)] = expected
        action = "resource-preflight"
        preflight = resource_preflight(run.parent, inputs)
        action = "exclusive-attempt-creation"
        run.mkdir(exist_ok=False)
        created = True
        from quantlab.comparison_run import baseline_snapshot
        action = "verified-baseline-copy"
        baselines = baseline_snapshot(project, baseline, run)
        baselines["hqq4"] = copy_evidence(hqq_row, hqq, run, "hqq4-evidence")
        for path in run.rglob("*"):
            if path.is_file():
                inputs[str(path)] = file_sha256(path)
        freeze: Record = {"run_id": RUN_ID, "plan_sha256": PLAN_SHA, "protocol_prd_pin": "db5979c08fa3703c343186a18635b1726054174a",
            "source": source, "source_hashes": source_hashes(), "input_hashes": inputs,
            "observed_runtime": record(prior["provenance"])["observed_runtime"],
            "decoder_sha256": A1_DECODER_SHA, "inventory_sha256": TRUSTED_INVENTORY_SHA,
            "bootstrap_sha256": hashlib.sha256(DECODER_BOOTSTRAP.encode()).hexdigest(),
            "arms": ARMS, "codebook_hex": {arm: codebook_words(arm) for arm in ARMS},
            "precreation_preflight": preflight, "smoke": {"wiki_targets": 8192, "arc_first": 10,
            "criteria": "finite/count/hash/state/alignment/normalization mechanics; no quality threshold"},
            "full": {"wiki_targets": 299077, "arc_questions": 2376},
            "caps": {"timeout_seconds": 43200, "rss_bytes": 40 * 2**30, "gpu_each_bytes": 12 * 2**30}}
        write(run / "freeze.json", freeze)
        status = run_family({"kind": "production", "project": str(project)}, run, baselines)
        terminal_record({"run_id": RUN_ID, "status": status["status"], "arms": status["arms"],
                         "summary": str(run / "summary.json"), "summary_sha256": file_sha256(run / "summary.json")})
        return 0 if status["status"] == "complete" else 1
    except BaseException as error:
        status = {"run_id": RUN_ID, "status": "stopped", "run_directory_created": created,
                  "arms": dict.fromkeys(ARMS, "not-run"), "failure": failure(error, action)}
        if created and not (run / "summary.json").exists():
            write(run / "summary.json", status)
        if not canonical_terminal.exists():
            terminal_record(status)
        return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    parser.add_argument("--synthetic-output")
    parser.add_argument("--project-root")
    parser.add_argument("--run-id", default=RUN_ID)
    parser.add_argument("--plan")
    parser.add_argument("--probe")
    parser.add_argument("--baseline")
    parser.add_argument("--hqq4")
    parser.add_argument("--terminal-status", help="exclusive external report copy; fixed .review/RUN_ID reservation remains authoritative")
    args = parser.parse_args(argv)
    if args.worker:
        task = read(Path(args.worker))
        directory = Path(str(task["worker_dir"]))
        try:
            result = worker(task)
            write(directory / "result.json", result)
            return 0
        except BaseException as error:
            write(directory / "codebook-error.json", failure(error, str(task.get("action"))))
            raise
    if args.synthetic_output:
        if any((args.project_root, args.plan, args.probe, args.baseline, args.hqq4, args.terminal_status)):
            parser.error("synthetic probe and production arguments are distinct")
        probe = synthetic_probe(Path(args.synthetic_output).resolve())
        print(json.dumps({"synthetic_only": True, "all_four_supervised": probe["all_four_supervised"]}))
        return 0 if probe["all_four_supervised"] else 1
    if not all((args.project_root, args.plan, args.probe, args.baseline, args.hqq4, args.terminal_status)):
        parser.error("run requires --project-root --plan --probe --baseline --hqq4 --terminal-status")
    return run_production(args)


if __name__ == "__main__":
    raise SystemExit(main())
