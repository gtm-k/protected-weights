"""Build, scan and upload one pinned source archive (P8a), preserving P1c's upload ledger flow.

The allow-list holds job-side cloudrun, its computed quantlab import closure, configs, the pinned
vendor export, reference files and the job lock. Launcher modules never ship. Path, link, scrub,
Python constant, protected-file, vendor and lock checks precede every Hub call. Only the frozen
evaluate REFERENCE assignment is exempt from the path scan. Dry-run makes no Hub call.

The code repo is private; its commit is recorded with source SHA, archive hash and closure.
"""

from __future__ import annotations

import argparse
import ast
import fnmatch
import hashlib
import json
import re
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from cloudrun import archive, load_checker, runtime, scrub
from cloudrun.launcher import launch

# Explicit seeds include the import-time protected check and the decoder files executed as scripts.
PROTECTED = load_checker(launch.REPO_ROOT / "quantlab" / "protected.py")
QUANTLAB_SEEDS = (*PROTECTED.checked_files(), "quantlab/protected.py",
                  "quantlab/hf32_decoder.py", "quantlab/hf32_hqq_decoder.py")
TRACKED = ("cloudrun", *QUANTLAB_SEEDS, "quantlab/decoder.py", "quantlab/dense_imports.py",
           "quantlab/hf32_hqq.py", "quantlab/hf32_load.py", "quantlab/hf32_source.py",
           "quantlab/load.py", "quantlab/scoring_io.py", "quantlab/validation.py",
           "configs", runtime.VENDOR_DIR)
UNTRACKED = ("artifacts/reference",)
EXCLUDE = ("cloudrun/launcher",)
TOKEN_PATTERNS = launch.TOKEN_PATTERNS
HUB_KEEPS = (".gitattributes",)

_HEX40 = re.compile(r"[0-9a-f]{40}")
DENY_PREFIXES = ("artifacts/runs", ".review", ".remember", "prd", "tests")
DENY_NAMES = (".netrc", ".env*", "*.log", "*.pem", "*.key", "*.pfx", "*.pyc", "__pycache__")
ABSOLUTE = re.compile(r"^(?:[A-Za-z]:|/Us" + r"ers/|/ho" + r"me/|/m" + r"nt/|\\\\)")


def check_path(name: str) -> None:
    parts = name.split("/")
    if (not name or "\\" in name or ":" in name or name.startswith("/")
            or any(part in ("", ".", "..") for part in parts)):
        raise UploadRefused("archive path is not a clean relative path")
    if any(name == p or name.startswith(p + "/") for p in DENY_PREFIXES):
        raise UploadRefused("archive path has a refused prefix")
    if any(fnmatch.fnmatchcase(part.lower(), pattern) for part in parts for pattern in DENY_NAMES):
        raise UploadRefused("archive path has a refused filename")
    if scrub.findings(name):
        raise UploadRefused("archive path matches a scrub pattern")


def quantlab_closure(sources: dict[str, bytes]) -> tuple[str, ...]:
    """Compute first-party quantlab imports from the pinned commit, without importing torch."""
    found = set(QUANTLAB_SEEDS)
    pending = [p for p in sources if p.startswith("cloudrun/") and not p.startswith("cloudrun/launcher/")]
    pending += list(found)
    visited: set[str] = set()
    while pending:
        path = pending.pop()
        if path in visited or not path.endswith(".py") or path not in sources:
            continue
        visited.add(path)
        tree = ast.parse(sources[path])
        modules: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules.update(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                base = node.module or ""
                if node.level and path.startswith("quantlab/"):
                    base = "quantlab" + ("." + base if base else "")
                modules.add(base)
                modules.update(base + "." + a.name for a in node.names)
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                if re.fullmatch(r"quantlab\.[A-Za-z_][A-Za-z_0-9]*(?::[A-Za-z_][A-Za-z_0-9]*)?", node.value):
                    modules.add(node.value.split(":")[0])
        for module in modules:
            candidate = ("quantlab/__init__.py" if module == "quantlab"
                         else module.replace(".", "/") + ".py")
            if candidate.startswith("quantlab/") and candidate in sources and candidate not in found:
                found.add(candidate)
                pending.append(candidate)
    return tuple(sorted(found))


def scan_tree(root: Path) -> None:
    """Check names, links, scrub patterns and first-party Python constants."""
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise UploadRefused("symlink in archive")
        relative = path.relative_to(root).as_posix()
        check_path(relative)
        if not path.is_file() or relative.startswith(runtime.VENDOR_DIR + "/"):
            continue
        raw = path.read_bytes()
        text = raw.decode("utf-8", errors="replace")
        exempt = (relative == "quantlab/evaluate.py"
                  and hashlib.sha256(raw).hexdigest() == PROTECTED.FROZEN_FILES[relative])
        # Exactly the frozen REFERENCE assignment; no other line or file is exempt.
        lines = text.splitlines(keepends=True)
        if exempt:
            lines[23] = "\n"
        if scrub.findings("".join(lines)):
            raise UploadRefused(f"archive files match a pattern: {relative}")
        if relative.endswith(".py") and relative.split("/")[0] in ("cloudrun", "quantlab"):
            for node in ast.walk(ast.parse(text)):
                if (isinstance(node, ast.Constant) and isinstance(node.value, str)
                        and ABSOLUTE.match(node.value) and not (exempt and node.lineno == 24)):
                    raise UploadRefused(f"absolute-path constant: {relative}:{node.lineno}")


class UploadRefused(Exception):
    """An upload check failed. The message never holds a matched secret."""


def require_clean(repo_root: Path) -> None:
    """Refuse a checkout whose tracked files differ from its HEAD (staged or not)."""
    changes = subprocess.run(
        ["git", "-C", str(repo_root), "status", "--porcelain", "--untracked-files=no"],
        check=True,
        capture_output=True,
    ).stdout
    if changes.strip():
        raise UploadRefused("the checkout has uncommitted changes to tracked files")


def build(repo_root: Path, work_dir: Path, revision: str) -> archive.ArchiveResult:
    source_sha = archive._git(repo_root, "rev-parse", "--verify", f"{revision}^{{commit}}").decode().strip()
    blobs = archive._tracked_blobs(repo_root, source_sha, "cloudrun")
    blobs.update(archive._tracked_blobs(repo_root, source_sha, "quantlab"))
    sources = dict(zip(blobs, archive._read_blobs(repo_root, list(blobs.values())), strict=True))
    closure = quantlab_closure(sources)
    if not set(PROTECTED.checked_files()) <= set(closure):
        raise UploadRefused("allow-list omits protected files")
    return archive.build_archive(
        repo_root,
        work_dir,
        tracked=("cloudrun", *closure, "configs", runtime.VENDOR_DIR),
        untracked=UNTRACKED,
        exclude=EXCLUDE,
        revision=revision,
    )


def archive_paths(root: Path) -> list[str]:
    """Every file of the built archive, ``ARCHIVE.json`` included, as sorted POSIX paths."""
    return sorted(path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file())


def token_findings(root: Path) -> list[tuple[str, scrub.Finding]]:
    """Token-pattern hits in every archive file: (archive path, finding without the text)."""
    hits: list[tuple[str, scrub.Finding]] = []
    for relative in archive_paths(root):
        if relative.startswith(runtime.VENDOR_DIR + "/"):
            continue
        text = (root / relative).read_bytes().decode("utf-8", errors="replace")
        hits.extend(
            (relative, hit) for hit in scrub.findings(text) if hit.pattern in TOKEN_PATTERNS
        )
    return hits


def check_archive(result: archive.ArchiveResult) -> None:
    names = {str(row["path"]) for row in result.files}
    if not set(PROTECTED.checked_files()) <= names or "quantlab/protected.py" not in names:
        raise UploadRefused("archive omits protected files")
    hits = token_findings(result.out_dir)
    if hits:
        raise UploadRefused(
            "archive files match a token pattern: "
            + "; ".join(f"{path} {hit.line}:{hit.column} {hit.pattern}" for path, hit in hits)
        )
    scan_tree(result.out_dir)
    PROTECTED.check_tree(result.out_dir)
    rows = runtime.read_hqq_deps(result.out_dir / runtime.HQQ_DEPS)
    vendor = result.out_dir / runtime.VENDOR_DIR
    actual = archive.tree_records(vendor)
    if actual != rows:
        raise UploadRefused("vendor tree differs from hqq-deps.json")
    lock = result.out_dir / runtime.JOB_LOCK
    if not lock.is_file() or hashlib.sha256(lock.read_bytes()).hexdigest() != runtime.JOB_LOCK_SHA256:
        raise UploadRefused("the archive's job lock differs from runtime.JOB_LOCK_SHA256")


def push(result: archive.ArchiveResult, *, repo_id: str, hub: Any) -> tuple[str, str]:
    """Commit the archive on top of the repo head; return (Hub commit SHA, parent commit)."""
    hub.create_repo(repo_id, private=True, exist_ok=True)
    info = hub.model_info(repo_id)
    if info.private is not True:
        raise UploadRefused("code repo is not private")
    head = info.sha
    if not isinstance(head, str) or _HEX40.fullmatch(head) is None:
        raise UploadRefused("code repo head is not a 40-hex commit SHA")
    local = archive_paths(result.out_dir)
    remote = {str(sibling.rfilename) for sibling in (info.siblings or [])}
    stale = sorted(remote - set(local) - set(HUB_KEEPS))
    operations = [
        hub.CommitOperationAdd(path_in_repo=path, path_or_fileobj=str(result.out_dir / path))
        for path in local
    ]
    operations.extend(hub.CommitOperationDelete(path_in_repo=path) for path in stale)
    commit = hub.create_commit(
        repo_id,
        operations,
        commit_message=(
            f"cloudrun archive {result.archive_sha256[:12]} (source {result.source_sha[:12]})"
        ),
        parent_commit=head,
    )
    oid = commit.oid
    if not isinstance(oid, str) or _HEX40.fullmatch(oid) is None:
        raise UploadRefused("create_commit returned no 40-hex commit SHA")
    return oid, head


def upload(
    repo_root: Path,
    work_dir: Path,
    ledger_dir: Path,
    *,
    revision: str = "HEAD",
    dry_run: bool = False,
    hub: Any = None,
    jobs_file: Path = launch.JOBS_FILE,
) -> dict[str, object]:
    settings, _ = launch.load_jobs(jobs_file)
    require_clean(repo_root)
    result = build(repo_root, work_dir, revision)
    check_archive(result)
    files = [str(record["path"]) for record in result.files]
    summary: dict[str, object] = {
        "repo_id": settings.code_repo,
        "source_sha": result.source_sha,
        "archive_sha256": result.archive_sha256,
        "files": files,
        "quantlab_closure": [p for p in files if p.startswith("quantlab/")],
    }
    if dry_run:
        print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
        return summary
    if hub is None:
        raise UploadRefused("an upload needs the huggingface_hub client (>= 1.8)")
    oid, parent = push(result, repo_id=settings.code_repo, hub=hub)
    record: dict[str, object] = {
        "utc": launch.utc_now(),
        "repo_id": settings.code_repo,
        "hub_commit_sha": oid,
        "source_sha": result.source_sha,
        "archive_sha256": result.archive_sha256,
        "parent_commit": parent,
        "files": files,
        "quantlab_closure": summary["quantlab_closure"],
    }
    launch.append_jsonl(ledger_dir / launch.UPLOADS, record)
    print(oid, flush=True)
    return record


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m cloudrun.launcher.upload",
        description="Build, scan and upload the code archive (launcher only).",
    )
    parser.add_argument("--repo-root", type=Path, required=True, metavar="DIR")
    parser.add_argument("--work-dir", type=Path, required=True, metavar="DIR", help="new empty dir")
    parser.add_argument("--ledger-dir", type=Path, required=True, metavar="DIR")
    parser.add_argument("--revision", default="HEAD", help="source commit (default HEAD)")
    parser.add_argument("--dry-run", action="store_true", help="build and scan; no Hub call")
    return parser


def main(argv: Sequence[str] | None = None, *, hub: Any = None) -> int:
    args = build_parser().parse_args(argv)
    client = hub if hub is not None or args.dry_run else launch.launcher_hub()
    upload(
        args.repo_root,
        args.work_dir,
        args.ledger_dir,
        revision=args.revision,
        dry_run=args.dry_run,
        hub=client,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
