"""Build the allow-listed code archive in a local directory and write ``ARCHIVE.json``.

``ARCHIVE.json`` holds the source SHA (the git commit) and the sorted file list with each file's
size and SHA-256. The archive hash is the SHA-256 of that file list (:func:`file_list_sha256`);
``ARCHIVE.json`` itself is never in the list. Tracked files are read from the commit's blobs, not
from the working tree, so the bytes always belong to the source SHA. Inputs that git ignores (for
example ``artifacts/reference``) enter only through ``untracked`` and are read from disk.

P7 rehearses the job bootstrap against this local archive. P8a's ``upload.py`` calls
:func:`build_archive` with the real allow-list and adds the scans and the Hub upload.
:func:`tree_records` and :func:`file_list_sha256` are embedded verbatim in the job bootstrap.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

ARCHIVE_JSON = "ARCHIVE.json"
ARCHIVE_FORMAT = "cloudrun-archive-v1"
_BLOB_MODES = frozenset({"100644", "100755"})


class ArchiveError(Exception):
    """The archive cannot be built or a tree does not match its records."""


@dataclass(frozen=True)
class ArchiveResult:
    out_dir: Path
    source_sha: str
    archive_sha256: str
    files: tuple[dict[str, object], ...]


def tree_records(root: Path) -> list[dict[str, object]]:
    """Return ``{path, nbytes, sha256}`` for every regular file under ``root`` except ARCHIVE.json.

    Paths are relative POSIX paths, sorted. A symlink anywhere in the tree is refused.
    """
    records: list[dict[str, object]] = []
    for directory, dirnames, filenames in os.walk(root):
        base = Path(directory)
        for name in sorted(dirnames + filenames):
            path = base / name
            relative = path.relative_to(root).as_posix()
            if path.is_symlink():
                raise ArchiveError(f"symlink in archive tree: {relative}")
            if name not in filenames:
                continue
            if not path.is_file():
                raise ArchiveError(f"not a regular file: {relative}")
            if relative == "ARCHIVE.json":
                continue
            data = path.read_bytes()
            records.append(
                {"path": relative, "nbytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
            )
    return sorted(records, key=lambda record: str(record["path"]))


def file_list_sha256(files: Sequence[Mapping[str, object]]) -> str:
    """SHA-256 of the canonical JSON of the file list sorted by path (the archive hash)."""
    ordered = sorted((dict(entry) for entry in files), key=lambda entry: str(entry["path"]))
    canonical = json.dumps(ordered, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_archive(
    repo_root: Path,
    out_dir: Path,
    *,
    tracked: Sequence[str],
    untracked: Sequence[str] = (),
    exclude: Sequence[str] = (),
    revision: str = "HEAD",
) -> ArchiveResult:
    """Write the allow-listed files of ``revision`` into ``out_dir`` and add ``ARCHIVE.json``.

    ``tracked`` and ``untracked`` are relative POSIX paths of files or directories. ``exclude``
    removes path prefixes (directory granularity) from both. Every path in the archive must be
    named once; overlaps are refused.
    """
    for entry in (*tracked, *untracked, *exclude):
        _check_entry(entry)
    if not tracked and not untracked:
        raise ArchiveError("the allow-list is empty")
    if out_dir.exists() and any(out_dir.iterdir()):
        raise ArchiveError("output directory is not empty")
    source_sha = _git(repo_root, "rev-parse", "--verify", f"{revision}^{{commit}}").decode().strip()

    files: dict[str, bytes] = {}

    def add(path: str, data: bytes) -> None:
        if any(path == prefix or path.startswith(prefix + "/") for prefix in exclude):
            return
        if path == ARCHIVE_JSON:
            raise ArchiveError(f"{ARCHIVE_JSON} is reserved and cannot be archived")
        if path in files:
            raise ArchiveError(f"duplicate archive path: {path}")
        files[path] = data

    for entry in tracked:
        blobs = _tracked_blobs(repo_root, source_sha, entry)
        if not blobs:
            raise ArchiveError(f"tracked entry is not in commit {source_sha}: {entry}")
        for path, data in zip(blobs, _read_blobs(repo_root, list(blobs.values())), strict=True):
            add(path, data)
    for entry in untracked:
        if _tracked_blobs(repo_root, source_sha, entry):
            raise ArchiveError(f"untracked entry is tracked in commit {source_sha}: {entry}")
        for path, data in _disk_files(repo_root, entry):
            add(path, data)
    if not files:
        raise ArchiveError("the allow-list selects no file")

    out_dir.mkdir(parents=True, exist_ok=True)
    for path, data in files.items():
        target = out_dir / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    records = sorted(
        (
            {"path": path, "nbytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
            for path, data in files.items()
        ),
        key=lambda record: str(record["path"]),
    )
    if tree_records(out_dir) != records:
        raise ArchiveError("written archive tree differs from its records")
    archive_sha256 = file_list_sha256(records)
    manifest = {
        "format": ARCHIVE_FORMAT,
        "source_sha": source_sha,
        "archive_sha256": archive_sha256,
        "files": records,
    }
    (out_dir / ARCHIVE_JSON).write_bytes(
        (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    )
    return ArchiveResult(
        out_dir=out_dir,
        source_sha=source_sha,
        archive_sha256=archive_sha256,
        files=tuple(records),
    )


def _check_entry(entry: str) -> None:
    parts = entry.split("/")
    if (
        not entry
        or "\\" in entry
        or ":" in entry
        or entry.startswith("/")
        or any(part in ("", ".", "..") for part in parts)
    ):
        raise ArchiveError(f"archive entry is not a clean relative POSIX path: {entry!r}")


def _git(repo_root: Path, *args: str, stdin: bytes | None = None) -> bytes:
    return subprocess.run(
        ["git", "-C", str(repo_root), *args],
        input=stdin,
        check=True,
        capture_output=True,
    ).stdout


def _tracked_blobs(repo_root: Path, commit: str, entry: str) -> dict[str, str]:
    """Map each path under ``entry`` in ``commit`` to its blob id; refuse links and submodules."""
    listing = _git(repo_root, "ls-tree", "-r", "-z", "--full-tree", commit, "--", entry)
    blobs: dict[str, str] = {}
    for item in listing.split(b"\0"):
        if not item:
            continue
        meta, _, raw_path = item.partition(b"\t")
        mode, kind, oid = meta.decode().split(" ")
        path = raw_path.decode("utf-8")
        if kind != "blob" or mode not in _BLOB_MODES:
            raise ArchiveError(f"not a regular file in commit (mode {mode}, {kind}): {path}")
        blobs[path] = oid
    return dict(sorted(blobs.items()))


def _read_blobs(repo_root: Path, oids: list[str]) -> list[bytes]:
    """Read raw blob bytes with ``git cat-file --batch`` (no filters, no line-ending changes)."""
    if not oids:
        return []
    output = _git(repo_root, "cat-file", "--batch", stdin=("\n".join(oids) + "\n").encode())
    contents: list[bytes] = []
    offset = 0
    for oid in oids:
        newline = output.index(b"\n", offset)
        header = output[offset:newline].decode()
        match = re.fullmatch(r"([0-9a-f]+) blob (\d+)", header)
        if match is None or match.group(1) != oid:
            raise ArchiveError(f"unexpected git cat-file header for blob {oid}")
        size = int(match.group(2))
        start = newline + 1
        contents.append(output[start : start + size])
        offset = start + size + 1
    return contents


def _disk_files(repo_root: Path, entry: str) -> list[tuple[str, bytes]]:
    path = repo_root / entry
    if path.is_symlink():
        raise ArchiveError(f"symlink in untracked entry: {entry}")
    if path.is_file():
        return [(entry, path.read_bytes())]
    if not path.is_dir():
        raise ArchiveError(f"untracked entry does not exist: {entry}")
    found: list[tuple[str, bytes]] = []
    for directory, dirnames, filenames in os.walk(path):
        base = Path(directory)
        for name in sorted(dirnames + filenames):
            item = base / name
            relative = item.relative_to(repo_root).as_posix()
            if item.is_symlink():
                raise ArchiveError(f"symlink in untracked entry: {relative}")
            if name in filenames:
                if not item.is_file():
                    raise ArchiveError(f"not a regular file: {relative}")
                found.append((relative, item.read_bytes()))
    return sorted(found)
