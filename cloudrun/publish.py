"""``publish``: copy a run's outputs to the job's own mounted prefix and re-hash them there.

Only the names in ``arms.PUBLISHED`` are copied (``status.jsonl``, ``package/``,
``validation-summary.json``, ``score/``, ``encode-progress.jsonl``, ``probe.json``), when they
exist; ``dense/`` and the HQQ scratch stay job-local (amendment A2). Every file is created
exclusively, so a prefix is never overwritten, and fsynced. After all copies, a second pass reads
every file back from the mount and compares size and SHA-256 with the bytes that were copied. The
record (``publish.json``, written to the mount and to ``--out``) lists each file. The mounted
``status.jsonl`` is a hash-bound snapshot at publish start; ``publish-end.json`` carries its
terminal status. Failure evidence uses distinct ``failed-*`` names and its own hash record.
"""

from __future__ import annotations

import hashlib
import os
import stat
import sys
import threading
from collections.abc import Sequence
from pathlib import Path

from cloudrun import arms
from quantlab.hf32_contract import canonical_json

RECORD_FORMAT = "cloudrun-publish-v1"
CHUNK_BYTES = 8 * 1024 * 1024
TERMINAL_FILE = arms.TERMINAL_FILE
FAILURE_RECORD = arms.FAILURE_RECORD
FAILURE_NAMES = arms.FAILURE_NAMES


class PublishRefused(Exception):
    """The output or the mount breaks a publish rule, or a re-hash differs."""

    refusal_id = "publish-refused"


def _regular_files(base: Path, name: str) -> list[str]:
    """Regular files at or under ``base/name``, as sorted POSIX paths relative to ``base``."""
    top = base / name
    if not os.path.lexists(top):
        return []
    found: list[str] = []
    pending = [top]
    while pending:
        path = pending.pop()
        info = path.lstat()
        if stat.S_ISLNK(info.st_mode):
            raise PublishRefused(f"refusing a symbolic link: {path.relative_to(base).as_posix()}")
        if stat.S_ISDIR(info.st_mode):
            pending.extend(sorted(path.iterdir()))
        elif stat.S_ISREG(info.st_mode):
            found.append(path.relative_to(base).as_posix())
        else:
            raise PublishRefused(f"refusing a non-regular file: {path.relative_to(base).as_posix()}")
    return sorted(found, key=str.encode)


def _sha256(path: Path) -> tuple[int, str]:
    checksum = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        while chunk := handle.read(CHUNK_BYTES):
            checksum.update(chunk)
            size += len(chunk)
    return size, checksum.hexdigest()


def _copy(source: Path, target: Path) -> tuple[int, str]:
    """Exclusive create, copy while hashing, flush and fsync; return (bytes, SHA-256)."""
    checksum = hashlib.sha256()
    size = 0
    target.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as reader, target.open("xb") as writer:
        while chunk := reader.read(CHUNK_BYTES):
            writer.write(chunk)
            checksum.update(chunk)
            size += len(chunk)
        writer.flush()
        os.fsync(writer.fileno())
    return size, checksum.hexdigest()


def check_output_separation(out: Path, mount: Path) -> None:
    """Reject overlap before a caller can write a job-local journal onto the mount."""
    local, remote = out.resolve(), mount.resolve()
    if local == remote or local in remote.parents or remote in local.parents:
        raise PublishRefused("--publish-to and --out must not contain each other")


def _check_mount(out: Path, mount: Path) -> None:
    check_output_separation(out, mount)
    if not mount.is_dir():
        raise PublishRefused("--publish-to is not a folder")


def _exclusive_record(path: Path, record: dict[str, object]) -> None:
    _exclusive_bytes(path, canonical_json(record))


def _exclusive_bytes(path: Path, raw: bytes) -> None:
    with path.open("xb") as handle:
        handle.write(raw)
        handle.flush()
        os.fsync(handle.fileno())
    if _sha256(path) != (len(raw), hashlib.sha256(raw).hexdigest()):
        raise PublishRefused("re-hash from the mount differs: " + path.name)


def publish_terminal(out: Path, mount: Path, *, record: dict[str, object] | None = None) -> None:
    """The completed publish status, exclusively created and read back from the mount."""
    import json

    _check_mount(out, mount)
    end = (json.loads((out / arms.STATUS_FILE).read_text(encoding="utf-8").splitlines()[-1])
           if record is None else record)
    _exclusive_record(mount / TERMINAL_FILE, end)


def publish_failure(out: Path, mount: Path, *, run_id: str | None,
                    records: Sequence[dict[str, object]] = ()) -> dict[str, object]:
    """Failure evidence uses distinct names even after a partial normal publish.

    Retained status records survive a failed local journal. Probe evidence is copied byte for
    byte, and every file is re-hashed from the mount before the receipt is written.
    """
    _check_mount(out, mount)
    rows: list[dict[str, object]] = []
    for source, target in FAILURE_NAMES.items():
        if source == arms.STATUS_FILE and records:
            raw = b"".join(canonical_json(record) for record in records)
            _exclusive_bytes(mount / target, raw)
            size, digest = len(raw), hashlib.sha256(raw).hexdigest()
        elif _regular_files(out, source):
            size, digest = _copy(out / source, mount / target)
        else:
            continue
        if _sha256(mount / target) != (size, digest):
            raise PublishRefused("re-hash from the mount differs: " + target)
        rows.append({"path": target, "nbytes": size, "sha256": digest})
    record: dict[str, object] = {"format": RECORD_FORMAT, "run_id": run_id, "files": rows,
                                "rehashed_from_mount": True}
    _exclusive_record(mount / FAILURE_RECORD, record)
    return record


class FailurePublisher:
    """Start before stage work; the finalizer only releases and boundedly joins the helper.

    A publish exception stays in the helper, including a silent SystemExit (the fixed no-result
    line still records it). A blocked mount cannot prevent the stage's traceback or grace exit.
    """

    def __init__(self, out: Path, mount: Path, *, run_id: str | None,
                 timeout: float | None = None,
                 records: list[dict[str, object]] | None = None) -> None:
        if timeout is None:
            from cloudrun.watchdog import GRACE_SECONDS

            timeout = GRACE_SECONDS
        self.out, self.mount, self.run_id, self.timeout = out, mount, run_id, timeout
        self.records = [] if records is None else records
        self.release = threading.Event()
        self.failed = False
        self.result: dict[str, object] | None = None
        self.worker = threading.Thread(target=self._run, name="cloudrun-failure-publish",
                                       daemon=True)

    def _run(self) -> None:
        self.release.wait()
        if self.failed:
            self.result = publish_failure(self.out, self.mount, run_id=self.run_id,
                                          records=self.records)

    def start(self) -> None:
        self.worker.start()

    def finish(self, failed: bool, *, timeout: float | None = None) -> None:
        if self.release.is_set():
            return
        self.failed = failed
        self.release.set()
        if self.worker.ident is not None:
            self.worker.join(self.timeout if timeout is None else min(self.timeout, timeout))
        if failed and self.result is None:
            print("CLOUDRUN-FAILURE-PUBLISH no result", file=sys.stderr, flush=True)


def failure_evidence(out: Path, mount: Path | None, *, run_id: str | None,
                     timeout: float | None = None) -> None:
    """Standalone failure publication for callers without a chain's prestarted helper."""
    if mount is not None:
        publisher = FailurePublisher(out, mount, run_id=run_id, timeout=timeout)
        publisher.start()
        publisher.finish(True)


def publish(
    out: Path, mount: Path, *, run_id: str | None, names: Sequence[str] = arms.PUBLISHED
) -> dict[str, object]:
    """Copy ``names`` from ``out`` to ``mount``, re-hash from the mount, write the record."""
    _check_mount(out, mount)
    if set(names) & set(arms.JOB_LOCAL_ONLY):
        raise PublishRefused("job-local directories are never published")
    paths = [path for name in names for path in _regular_files(out, name)]
    if not paths:
        raise PublishRefused("nothing to publish")
    rows: list[dict[str, object]] = []
    for relative in paths:
        size, digest = _copy(out / relative, mount / relative)
        rows.append({"path": relative, "nbytes": size, "sha256": digest})
    differing = [
        str(row["path"])
        for row in rows
        if _sha256(mount / str(row["path"])) != (row["nbytes"], row["sha256"])
    ]
    if differing:
        raise PublishRefused("re-hash from the mount differs: " + ", ".join(differing))
    record: dict[str, object] = {
        "format": RECORD_FORMAT,
        "run_id": run_id,
        "files": rows,
        "file_count": len(rows),
        "total_bytes": sum(int(str(row["nbytes"])) for row in rows),
        "rehashed_from_mount": True,
    }
    raw = canonical_json(record)
    for folder in (mount, out):
        with (folder / arms.PUBLISH_RECORD).open("xb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
    return record
