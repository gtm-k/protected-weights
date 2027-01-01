"""Export the frozen HQQ dependency tree to the committed ``vendor/hqq-0.2.8.post1/``.

The export copies every regular file of ``artifacts/environment/comparison-deps/`` byte for
byte, except bytecode (``__pycache__/`` and ``*.pyc``) and every ``*.dist-info/direct_url.json``
(a machine-local install record that nothing reads at run time). The destination must not
exist, so a re-run never keeps a stale file. Links and other non-regular entries are refused.

Usage, from the repo root: ``python -m scripts.export_vendor [--source DIR] [--dest DIR]``
"""

from __future__ import annotations

import argparse
import hashlib
import os
import stat
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = REPO / "artifacts" / "environment" / "comparison-deps"
DEFAULT_DEST = REPO / "vendor" / "hqq-0.2.8.post1"
_REPARSE_POINT = 0x400  # FILE_ATTRIBUTE_REPARSE_POINT (junctions and symlinks on Windows)


class ExportError(Exception):
    """The source tree or the destination is not in the expected state."""


def excluded(relative: str) -> bool:
    """True for the paths the export leaves out (POSIX-style relative path)."""
    parts = relative.split("/")
    if "__pycache__" in parts or relative.endswith(".pyc"):
        return True
    return (
        len(parts) == 2 and parts[0].endswith(".dist-info") and parts[1] == "direct_url.json"
    )


def _linked(info: os.stat_result) -> bool:
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & _REPARSE_POINT
    )


def regular_files(root: Path) -> list[str]:
    """Every regular file under ``root`` as a sorted POSIX relative path; refuse anything else."""
    info = root.lstat()
    if _linked(info) or not stat.S_ISDIR(info.st_mode):
        raise ExportError(f"not a plain directory: {root.name}")
    found: list[str] = []

    def visit(directory: Path) -> None:
        with os.scandir(directory) as entries:
            for entry in entries:
                path = Path(entry.path)
                item = path.lstat()
                relative = path.relative_to(root).as_posix()
                if _linked(item):
                    raise ExportError(f"link refused: {relative}")
                if stat.S_ISDIR(item.st_mode):
                    visit(path)
                elif stat.S_ISREG(item.st_mode):
                    found.append(relative)
                else:
                    raise ExportError(f"not a regular file: {relative}")

    visit(root)
    return sorted(found)


def export(source: Path, dest: Path) -> list[str]:
    """Copy the kept files from ``source`` to the new directory ``dest``; return their paths."""
    if dest.exists() or dest.is_symlink():
        raise ExportError(f"destination already exists: {dest.name}")
    kept = [relative for relative in regular_files(source) if not excluded(relative)]
    if not kept:
        raise ExportError("the source holds no file to export")
    dest.mkdir(parents=True)
    for relative in kept:
        target = dest / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        # Binary read and write: no newline or encoding conversion of any byte.
        target.write_bytes((source / relative).read_bytes())
    return kept


def tree_differences(actual: Path, expected: Path) -> list[str]:
    """Every file missing from, extra in, or different in ``actual``; empty when byte-equal."""
    have, want = set(regular_files(actual)), set(regular_files(expected))
    problems = [f"missing: {relative}" for relative in sorted(want - have)]
    problems += [f"extra: {relative}" for relative in sorted(have - want)]
    problems += [
        f"content differs: {relative}"
        for relative in sorted(have & want)
        if (actual / relative).read_bytes() != (expected / relative).read_bytes()
    ]
    return problems


def tree_sha256(root: Path) -> str:
    """SHA-256 over the sorted ``path NUL size NUL sha256`` lines of every regular file."""
    lines = []
    for relative in regular_files(root):
        raw = (root / relative).read_bytes()
        lines.append(f"{relative}\0{len(raw)}\0{hashlib.sha256(raw).hexdigest()}\n")
    return hashlib.sha256("".join(lines).encode("utf-8")).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export the frozen HQQ dependency tree.")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    args = parser.parse_args(argv)
    kept = export(args.source, args.dest)
    total = sum((args.dest / relative).stat().st_size for relative in kept)
    print(f"exported {len(kept)} files, {total} bytes, tree sha256 {tree_sha256(args.dest)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
