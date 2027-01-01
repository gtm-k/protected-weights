"""The laptop evidence boundary: named paths, pinned bucket objects, schemas and scrub.

Downloads use the listed BucketFile (Xet hash and size), never a mutable remote path. Raw small
objects live only in the caller's transfer directory and are removed in finally. Saved text is
scrubbed. Package payloads, model files and dataset rows are never selected.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import struct
from collections.abc import Sequence
from pathlib import Path, PurePosixPath
from typing import Any, cast

from cloudrun import arms, scrub
from cloudrun.launcher import launch
from cloudrun.launcher import schema_check as S

JSON_CAP = 1_000_000
JSONL_CAP = 5_000_000
NPY_CAP = 3_000_000
PATHS = {
    "aggregate.json": "comparison", "parity.json": "parity",
    "hqq8-reference.json": "hqq8", arms.SCORE_SUMMARY: "score",
    arms.VALIDATION_SUMMARY: "validation", arms.STATUS_FILE: "status",
    arms.FAILURE_NAMES[arms.STATUS_FILE]: "status", arms.TERMINAL_FILE: "status",
    arms.PROGRESS_FILE: "progress", arms.FAILURE_NAMES[arms.PROGRESS_FILE]: "progress",
    arms.PROBE_FILE: "probe", arms.FAILURE_NAMES[arms.PROBE_FILE]: "probe",
    arms.PUBLISH_RECORD: "receipt", arms.FAILURE_RECORD: "receipt",
    "plumbing/plumbing.json": "plumbing", str(PurePosixPath("plumbing") / arms.STATUS_FILE): "status",
    "score/arc/items.jsonl": "items", "score/wikitext/nll.npy": "nll",
}
EXCEPTION_PATHS = ("score/arc/items.jsonl", "score/wikitext/nll.npy")
BINDINGS_DIR = "input-bindings"


class PullRefused(ValueError):
    """A requested object cannot cross the laptop boundary."""


def check_name(name: str) -> None:
    path = PurePosixPath(name)
    if (not name or path.is_absolute() or "\\" in name or ":" in name
            or any(p in ("", ".", "..") for p in name.split("/"))):
        raise PullRefused("pull path is not a clean relative path")
    if name not in PATHS:
        raise PullRefused("pull path is outside the allow-list")


def cap(name: str) -> int:
    return NPY_CAP if name.endswith(".npy") else JSONL_CAP if name.endswith(".jsonl") else JSON_CAP


def check_local_path(root: Path, name: str) -> Path:
    check_name(name)
    path = root / name
    for item in (root, *path.parents, path):
        if item.is_symlink():
            raise PullRefused("symlink in pull path")
    if not path.resolve().is_relative_to(root.resolve()):
        raise PullRefused("pull path escapes output root")
    return path


def validate_bytes(name: str, raw: bytes) -> object:
    check_name(name)
    if len(raw) > cap(name):
        raise PullRefused("pull object exceeds size cap")
    kind = PATHS[name]
    if kind == "nll":
        return npy_count(raw)
    records = ([json.loads(line) for line in raw.splitlines()] if name.endswith(".jsonl")
               else [json.loads(raw)])
    schemas = {"score": S.SCORE, "validation": S.VALIDATION, "status": S.STATUS,
               "progress": S.PROGRESS, "probe": S.PROBE, "receipt": S.RECEIPT,
               "items": S.ITEM, "plumbing": S.PLUMBING, "parity": S.PARITY, "hqq8": S.HQQ8_REFERENCE}
    for record in records:
        if kind == "comparison":
            if not isinstance(record, dict):
                raise S.SchemaRefused("aggregate: expected object")
            S.require(record, ("format",), name)
            S.comparison_tree(record)
        else:
            S.validate(record, schemas[kind], name)
        if kind == "score":
            S.check_score(record)
        if kind == "validation":
            S.require(record, tuple(S.VALIDATION), name)
        if kind == "status":
            S.require(record, status_names(), name)
        if kind == "parity":
            S.require(record, tuple(S.PARITY), name)
        if kind == "hqq8" and (record.get("profile") != "qwen3-0.6b"
                or record.get("n_items", 2_377) > 2_376
                or len(record.get("per_item_predictions", [])) != record.get("n_items")):
            raise PullRefused("HQQ8 per-item reference is restricted to 0.6B")
    return records if name.endswith(".jsonl") else records[0]


def status_names() -> tuple[str, ...]:
    return tuple(S.STATUS)


def npy_count(raw: bytes) -> int:
    """Read the frozen little-endian float64 format without adding NumPy to the launcher lock."""
    if not raw.startswith(b"\x93NUMPY\x01\x00") or len(raw) < 10:
        raise PullRefused("npy header is not the frozen v1 format")
    length = struct.unpack("<H", raw[8:10])[0]
    if length > 4096 or len(raw) < 10 + length:
        raise PullRefused("npy header size differs")
    header = ast.literal_eval(raw[10:10 + length].decode("ascii").strip())
    shape = header.get("shape") if isinstance(header, dict) else None
    if (not isinstance(header, dict) or set(header) != {"descr", "fortran_order", "shape"}
            or header.get("descr") != "<f8" or header.get("fortran_order") is not False
            or not isinstance(shape, tuple) or len(shape) != 1 or type(shape[0]) is not int
            or not 0 <= shape[0] <= 299_077 or len(raw) != 10 + length + shape[0] * 8):
        raise PullRefused("npy dtype, shape or byte count differs")
    if any(not math.isfinite(cell[0]) for cell in struct.iter_unpack("<d", raw[10 + length:])):
        raise PullRefused("npy has a non-finite value")
    return int(shape[0])


def check_exception_binding(name: str, summary: dict[str, Any], record: dict[str, Any],
                            raw: bytes | None = None) -> None:
    if summary.get("profile") != "qwen3-0.6b" or record.get("profile") != "qwen3-0.6b":
        raise PullRefused("per-item files require matching 0.6B summary and resolved spec")
    key = "nll" if name.endswith(".npy") else "items"
    descriptor = summary.get(key)
    if not isinstance(descriptor, dict):
        raise PullRefused("per-item binding descriptor is missing")
    S.require(descriptor, tuple(S.DESCRIPTOR), "per-item binding")
    S.validate(descriptor, S.DESCRIPTOR)
    expected_dtype = "<f8" if key == "nll" else "jsonl"
    maximum = 299_077 if key == "nll" else 2_376
    if (descriptor["path"] != name or descriptor["dtype"] != expected_dtype
            or not 0 <= descriptor["count"] <= maximum):
        raise PullRefused("per-item binding path, dtype or count differs")
    if raw is not None:
        if (hashlib.sha256(raw).hexdigest() != descriptor["sha256"]
                or len(raw) != descriptor["nbytes"]):
            raise PullRefused("per-item binding hash or bytes differs")
        count = npy_count(raw) if key == "nll" else len(raw.splitlines())
        if count != descriptor["count"]:
            raise PullRefused("per-item binding count differs")
        if key == "items" and raw and not raw.endswith(b"\n"):
            raise PullRefused("per-item binding has a truncated JSONL line")


def inventory(hub: Any, *, jobs_file: Path = launch.JOBS_FILE) -> list[dict[str, object]]:
    settings, _ = launch.load_jobs(jobs_file)
    totals: dict[str, int] = {}
    prefix = settings.runs_prefix + "/"
    for entry in hub.list_bucket_tree(settings.runs_bucket, prefix=prefix, recursive=True):
        if entry.type != "file" or not entry.path.startswith(prefix):
            continue
        run_id = entry.path[len(prefix):].split("/")[0]
        if launch._RUN_ID.fullmatch(run_id) is not None:
            totals[run_id] = totals.get(run_id, 0) + int(entry.size)
    return [{"run_id": key, "nbytes": size} for key, size in sorted(totals.items())]


def binding_path(ledger_dir: Path, run_id: str) -> Path:
    if launch._RUN_ID.fullmatch(run_id) is None:
        raise PullRefused("invalid input run id")
    return ledger_dir / BINDINGS_DIR / f"{run_id}.json"


def producer_receipt(hub: Any, record: dict[str, Any]) -> dict[str, Any]:
    """Read digest evidence from the recorded producer's authenticated log, never the bucket."""
    if record.get("state") != launch.SUBMITTED or not isinstance(record.get("hf_job_id"), str):
        raise PullRefused("producer receipt needs a submitted job id")
    namespace = str(record["runs_bucket"]).split("/", 1)[0]
    receipts: dict[str, dict[str, Any]] = {}
    for chunk in hub.fetch_job_logs(job_id=record["hf_job_id"], namespace=namespace, follow=False, tail=200):
        for line in chunk.splitlines():
            if not line.startswith(launch.OUTPUT_RECEIPT_PREFIX):
                continue
            if len(line) > 10_000:
                raise PullRefused("producer receipt exceeds size cap")
            receipt = json.loads(line[len(launch.OUTPUT_RECEIPT_PREFIX):])
            S.validate(receipt, S.OUTPUT_BINDING, "producer receipt")
            S.require(receipt, tuple(S.OUTPUT_BINDING), "producer receipt")
            if receipt["format"] != launch.OUTPUT_RECEIPT_FORMAT or any(
                receipt[key] != record.get(key) for key in (
                    "run_id", "source_sha", "archive_sha256", "hub_commit_sha")):
                raise PullRefused("producer receipt differs from launcher record")
            receipts[json.dumps(receipt, sort_keys=True)] = receipt
    if len(receipts) != 1:
        raise PullRefused("need one distinct output binding receipt in the producer job log")
    return next(iter(receipts.values()))


def save_binding(ledger_dir: Path, record: dict[str, Any], summary: dict[str, Any], raw: bytes,
                  receipt: dict[str, Any]) -> None:
    """Pin successful producer evidence once in the trusted, laptop-side ledger.

    The independent job-log receipt anchors first acquisition. Later jobs must match the immutable
    laptop record, rather than a rewritten co-located summary.
    """
    if record.get("state") != launch.SUBMITTED or not record.get("hf_job_id"):
        raise PullRefused("input binding needs a submitted producer record")
    for key in ("run_id", "arm", "profile", "mode"):
        if summary.get(key) != record.get(key):
            raise PullRefused("input binding differs from producer identity")
    for key in ("source_sha", "archive_sha256", "hub_commit_sha", "lock_sha256", "image_digest"):
        if summary["provenance"].get(key) != record.get(key):
            raise PullRefused("input binding differs from producer provenance")
    if hashlib.sha256(raw).hexdigest() != receipt["summary_sha256"] or any(
        summary[key] != receipt[key] for key in ("manifest_sha256", "manifest_nbytes", "validated_anchor")
    ):
        raise PullRefused("bucket summary differs from the authenticated producer receipt")
    binding = {key: record[key] for key in ("run_id", "hf_job_id", "arm", "profile", "mode",
                                           "archive_sha256", "hub_commit_sha", "source_sha")}
    binding.update(summary_sha256=hashlib.sha256(raw).hexdigest(),
                   manifest_sha256=summary["manifest_sha256"], manifest_nbytes=summary["manifest_nbytes"],
                   validated_anchor=summary["validated_anchor"])
    binding["job_receipt"] = receipt
    path = binding_path(ledger_dir, str(record["run_id"]))
    if path.exists():
        if launch.read_job_record(path) != binding:
            raise PullRefused("input binding changed after first acquisition")
    else:
        launch._create_record(path, binding)


def pull_run(run_id: str, *, ledger_dir: Path, out: Path, work_dir: Path, hub: Any,
             names: Sequence[str] = (), jobs_file: Path = launch.JOBS_FILE) -> list[str]:
    settings, _ = launch.load_jobs(jobs_file)
    if launch._RUN_ID.fullmatch(run_id) is None:
        raise PullRefused("invalid run id")
    record = launch.read_job_record(launch.job_record_path(ledger_dir, run_id))
    if record.get("run_id") != run_id or record.get("runs_bucket") != settings.runs_bucket:
        raise PullRefused("resolved spec names another run or bucket")
    prefix = launch.own_prefix(settings, run_id) + "/"
    entries = {entry.path[len(prefix):]: entry for entry in hub.list_bucket_tree(
        settings.runs_bucket, prefix=prefix, recursive=True)
        if entry.type == "file" and entry.path.startswith(prefix)}
    selected = list(names) if names else sorted(set(entries) & (set(PATHS) - set(EXCEPTION_PATHS)))
    for name in selected:
        check_name(name)
    if any(name in EXCEPTION_PATHS for name in selected) and arms.SCORE_SUMMARY not in selected:
        selected.insert(0, arms.SCORE_SUMMARY)
    selected.sort(key=lambda name: name != arms.SCORE_SUMMARY)
    for name in selected:
        if name not in entries or type(entries[name].size) is not int or not 0 <= entries[name].size <= cap(name):
            raise PullRefused("missing pull object or size cap exceeded")
    receipt = (producer_receipt(hub, record) if arms.VALIDATION_SUMMARY in selected
               and arms.FAILURE_RECORD not in entries else None)
    if work_dir.exists() or work_dir.is_symlink():
        raise PullRefused("transfer directory must be new")
    work_dir.mkdir(parents=True)
    saved: list[str] = []
    summary: dict[str, Any] = {}
    raw_validation: bytes | None = None
    validation: dict[str, Any] | None = None
    try:
        for number, name in enumerate(selected):
            if name in EXCEPTION_PATHS:
                check_exception_binding(name, summary, record)
            target = check_local_path(out / run_id, name)
            if target.exists():
                raise PullRefused("pull destination already exists")
            transfer = work_dir / f"{number:04d}"
            # BucketFile pins the Xet object and size; using a path here would re-resolve it.
            hub.download_bucket_files(settings.runs_bucket, [(entries[name], transfer)],
                                      raise_on_missing_files=True)
            if transfer.is_symlink() or transfer.stat().st_size != entries[name].size:
                raise PullRefused("download object size or symlink differs")
            with transfer.open("rb") as handle:
                raw = handle.read(cap(name) + 1)
            value = validate_bytes(name, raw)
            if name == arms.SCORE_SUMMARY:
                summary = cast(dict[str, Any], value)
                if any(summary.get(key) != record.get(key) for key in ("profile", "arm", "mode", "run_id")):
                    raise PullRefused("score summary differs from resolved spec")
            if name in EXCEPTION_PATHS:
                check_exception_binding(name, summary, record, raw)
            if name == arms.VALIDATION_SUMMARY:
                validation, raw_validation = cast(dict[str, Any], value), raw
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as handle:
                handle.write(raw if name.endswith(".npy") else scrub.redact(raw.decode("utf-8")).encode("utf-8"))
            transfer.unlink()
            saved.append(name)
        # A failure receipt wins over a publish-end receipt; failed evidence never becomes input.
        if validation is not None and raw_validation is not None and arms.FAILURE_RECORD not in entries:
            terminal_path = out / run_id / arms.TERMINAL_FILE
            if terminal_path.is_file() and json.loads(terminal_path.read_bytes()).get("ok") is True:
                if receipt is None:
                    raise PullRefused("input binding has no authenticated producer receipt")
                save_binding(ledger_dir, record, validation, raw_validation, receipt)
        terminal_path = out / run_id / arms.TERMINAL_FILE
        terminal = json.loads(terminal_path.read_bytes()) if terminal_path.is_file() else None
        if arms.FAILURE_RECORD in entries or (terminal is not None and terminal.get("ok") is False):
            outcome = "failed"
            probe_path = out / run_id / arms.FAILURE_NAMES[arms.PROBE_FILE]
            if (record.get("kind") == "probe" and probe_path.is_file()
                    and json.loads(probe_path.read_bytes()).get("comparison", {}).get("agreement") is False):
                outcome = "probe-result"
            launch.append_jsonl(ledger_dir / "outcomes.jsonl", {"run_id": run_id,
                "hf_job_id": record.get("hf_job_id"), "outcome": outcome, "utc": launch.utc_now()})
        elif terminal is not None and terminal.get("ok") is True:
            launch.append_jsonl(ledger_dir / "outcomes.jsonl", {"run_id": run_id,
                "hf_job_id": record.get("hf_job_id"), "outcome": "completed", "utc": launch.utc_now()})
        launch.append_jsonl(ledger_dir / "pulls.jsonl", {"run_id": run_id, "files": saved,
            "scrubbed": True, "failed_publish": arms.FAILURE_RECORD in entries, "utc": launch.utc_now()})
    finally:
        for path in work_dir.iterdir():
            if path.is_file() or path.is_symlink():
                path.unlink()
        work_dir.rmdir()
    return saved


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m cloudrun.launcher.pull")
    parser.add_argument("run_id", nargs="?")
    parser.add_argument("names", nargs="*")
    parser.add_argument("--ledger-dir", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--work-dir", type=Path)
    parser.add_argument("--inventory", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None, *, hub: Any = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.inventory and any(value is None for value in (args.run_id, args.ledger_dir, args.out, args.work_dir)):
        parser.error("pull needs RUN_ID, --ledger-dir, --out and --work-dir")
    client = launch.launcher_hub() if hub is None else hub
    if args.inventory:
        print(json.dumps(inventory(client), sort_keys=True))
    else:
        pull_run(args.run_id, ledger_dir=args.ledger_dir, out=args.out,
                 work_dir=args.work_dir, hub=client, names=args.names)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
