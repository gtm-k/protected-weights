"""Minimal upload (PLAN.md P1c): allow-list, token scan, privacy and the ledger's three identities.

Every hub call goes to a fake. The fixture repository holds the real job-side ``cloudrun`` sources
and job lock, stand-in ``quantlab`` modules, a launcher subpackage and an untracked reference folder.
"""

from __future__ import annotations

import ast
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from cloudrun import archive, runtime, scrub
from cloudrun.launcher import launch, upload
from tests.cloudrun.support import REPO_ROOT, commit_all, copy_cloudrun_package, git, init_repo

HEAD = "9" * 40
OID = "8" * 40
REFERENCE_NAMES = ("arc_easy.yaml", "huggingface.py", "model.py", "task.py")
# One text per token pattern, built from fragments so this file never matches.
TOKEN_TEXTS = {
    "hf-token": "h" + "f_A1b2C3d4E5f6G7h8I9j0K1",
    "authorization-header": "Author" + "ization: x",
    "bearer": "Bear" + "er abc",
    "token-assignment": "tok" + "en = 'abc'",
}


@dataclass(frozen=True)
class Add:
    path_in_repo: str
    path_or_fileobj: str


@dataclass(frozen=True)
class Delete:
    path_in_repo: str


class FakeHub:
    """Stands in for huggingface_hub: answers ``model_info`` and records commits."""

    def __init__(
        self, *, private: object = True, siblings: tuple[str, ...] = (".gitattributes",)
    ) -> None:
        self.CommitOperationAdd = Add
        self.CommitOperationDelete = Delete
        self.private = private
        self.siblings = siblings
        self.info_calls: list[str] = []
        self.commits: list[dict[str, Any]] = []
        self.creates: list[dict[str, Any]] = []

    def create_repo(self, repo_id: str, **kwargs: Any) -> None:
        self.creates.append({"repo_id": repo_id, **kwargs})

    def model_info(self, repo_id: str) -> SimpleNamespace:
        self.info_calls.append(repo_id)
        siblings = [SimpleNamespace(rfilename=name) for name in self.siblings]
        return SimpleNamespace(private=self.private, sha=HEAD, siblings=siblings)

    def create_commit(self, repo_id: str, operations: Any, **kwargs: Any) -> SimpleNamespace:
        self.commits.append({"repo_id": repo_id, "operations": list(operations), **kwargs})
        return SimpleNamespace(oid=OID)


def _repo(tmp_path: Path, extra: dict[str, str] | None = None) -> Path:
    repo = tmp_path / "repo"
    init_repo(repo)
    copy_cloudrun_package(repo)
    shutil.copyfile(REPO_ROOT / runtime.HQQ_DEPS, repo / runtime.HQQ_DEPS)
    (repo / "cloudrun" / "launcher").mkdir()
    (repo / "cloudrun" / "launcher" / "__init__.py").write_bytes(b'"""Never uploaded."""\n')
    (repo / "cloudrun" / "launcher" / "jobs.toml").write_bytes(b"# never uploaded\n")
    for folder in ("quantlab", "configs", "vendor"):
        shutil.copytree(REPO_ROOT / folder, repo / folder,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (repo / "pyproject.toml").write_bytes(b"[project]\nname = 'fixture'\n")
    (repo / ".gitignore").write_bytes(b"artifacts/\n")
    for relative, text in (extra or {}).items():
        (repo / relative).write_text(text, encoding="utf-8")
    commit_all(repo)
    reference = repo / "artifacts" / "reference"
    reference.mkdir(parents=True)
    for name in REFERENCE_NAMES:
        (reference / name).write_bytes(f"# reference {name}\n".encode())
    return repo


def _upload(repo: Path, tmp_path: Path, hub: Any, **kwargs: Any) -> dict[str, object]:
    return upload.upload(repo, tmp_path / "archive", tmp_path / "ledger", hub=hub, **kwargs)


def test_upload_records_the_three_identities(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = _repo(tmp_path)
    hub = FakeHub()
    record = _upload(repo, tmp_path, hub)
    assert capsys.readouterr().out.splitlines() == [OID]
    manifest = json.loads((tmp_path / "archive" / archive.ARCHIVE_JSON).read_text("utf-8"))
    source_sha = git(repo, "rev-parse", "HEAD").decode().strip()
    (line,) = launch.read_jsonl(tmp_path / "ledger" / launch.UPLOADS)
    assert line == json.loads(json.dumps(record))
    assert (line["hub_commit_sha"], line["source_sha"], line["archive_sha256"]) == (
        OID,
        source_sha,
        manifest["archive_sha256"],
    )
    assert line["parent_commit"] == HEAD
    settings, _ = launch.load_jobs()
    assert line["repo_id"] == settings.code_repo == hub.info_calls[0]
    assert hub.creates == [{"repo_id": settings.code_repo, "private": True, "exist_ok": True}]
    found = launch.find_upload(tmp_path / "ledger", OID, settings.code_repo)
    assert (found.source_sha, found.archive_sha256) == (source_sha, manifest["archive_sha256"])
    (commit,) = hub.commits
    assert commit["parent_commit"] == HEAD
    added = sorted(op.path_in_repo for op in commit["operations"] if isinstance(op, Add))
    assert added == sorted([*manifest_paths(manifest), archive.ARCHIVE_JSON])
    assert not [op for op in commit["operations"] if isinstance(op, Delete)]


def manifest_paths(manifest: dict[str, Any]) -> list[str]:
    return [str(entry["path"]) for entry in manifest["files"]]


def test_archive_holds_only_the_p1c_allow_list(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    record = _upload(repo, tmp_path, FakeHub())
    result = json.loads((tmp_path / "archive" / archive.ARCHIVE_JSON).read_text("utf-8"))
    assert record["files"] == manifest_paths(result)
    assert "quantlab/run.py" not in result["files"]
    assert "cloudrun/launcher/jobs.toml" not in manifest_paths(result)
    assert "quantlab/protected.py" in manifest_paths(result)



@pytest.mark.parametrize("private", [False, None])
def test_public_repo_is_refused(tmp_path: Path, private: object) -> None:
    hub = FakeHub(private=private)
    with pytest.raises(upload.UploadRefused, match="^code repo is not private$"):
        _upload(_repo(tmp_path), tmp_path, hub)
    assert hub.commits == []
    assert not (tmp_path / "ledger").exists()


@pytest.mark.parametrize("pattern", sorted(TOKEN_TEXTS))
def test_token_pattern_in_a_tracked_file_is_refused(tmp_path: Path, pattern: str) -> None:
    text = TOKEN_TEXTS[pattern]
    repo = _repo(tmp_path, {"cloudrun/leak.py": f"X = 1\nY = {text!r}\n"})
    hub = FakeHub()
    with pytest.raises(upload.UploadRefused) as refused:
        _upload(repo, tmp_path, hub)
    message = str(refused.value)
    assert message.startswith("archive files match a token pattern: cloudrun/leak.py 2:")
    assert message.endswith(f" {pattern}")
    assert text not in message
    assert hub.info_calls == [] and hub.commits == []


def test_token_pattern_in_an_untracked_reference_file_is_refused(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    (repo / "artifacts" / "reference" / "task.py").write_text(
        TOKEN_TEXTS["hf-token"] + "\n", encoding="utf-8"
    )
    with pytest.raises(upload.UploadRefused, match=r"artifacts/reference/task.py 1:1 hf-token$"):
        _upload(repo, tmp_path, FakeHub())


def test_uncommitted_change_is_refused_before_the_build(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    (repo / "quantlab" / "load.py").write_bytes(b"# changed\n")
    with pytest.raises(upload.UploadRefused, match="uncommitted changes to tracked files"):
        _upload(repo, tmp_path, FakeHub())
    assert not (tmp_path / "archive").exists()


def test_job_lock_differing_from_the_pin_is_refused(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    lock = repo / runtime.JOB_LOCK
    lock.write_bytes(lock.read_bytes() + b"\n")
    commit_all(repo, "change the lock")
    hub = FakeHub()
    with pytest.raises(upload.UploadRefused, match="job lock differs"):
        _upload(repo, tmp_path, hub)
    assert hub.info_calls == []


def test_stale_hub_files_are_deleted_and_gitattributes_kept(tmp_path: Path) -> None:
    hub = FakeHub(siblings=(".gitattributes", "README.md", "cloudrun/old.py", "cloudrun/cli.py"))
    _upload(_repo(tmp_path), tmp_path, hub)
    (commit,) = hub.commits
    deleted = [op.path_in_repo for op in commit["operations"] if isinstance(op, Delete)]
    assert deleted == ["README.md", "cloudrun/old.py"]
    added = [op.path_in_repo for op in commit["operations"] if isinstance(op, Add)]
    assert "cloudrun/cli.py" in added and ".gitattributes" not in added


def test_dry_run_builds_and_scans_without_any_hub_call(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = _repo(tmp_path)
    argv = [
        "--repo-root",
        str(repo),
        "--work-dir",
        str(tmp_path / "archive"),
        "--ledger-dir",
        str(tmp_path / "ledger"),
        "--dry-run",
    ]
    assert upload.main(argv) == 0
    summary = json.loads(capsys.readouterr().out)
    manifest = json.loads((tmp_path / "archive" / archive.ARCHIVE_JSON).read_text("utf-8"))
    assert summary["archive_sha256"] == manifest["archive_sha256"]
    assert summary["files"] == manifest_paths(manifest)
    assert not (tmp_path / "ledger").exists()


def test_main_uploads_with_an_injected_hub(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = _repo(tmp_path)
    argv = [
        "--repo-root",
        str(repo),
        "--work-dir",
        str(tmp_path / "archive"),
        "--ledger-dir",
        str(tmp_path / "ledger"),
    ]
    assert upload.main(argv, hub=FakeHub()) == 0
    assert capsys.readouterr().out.splitlines() == [OID]


def _quantlab_imports(path: Path) -> set[str]:
    """Modules of the ``quantlab`` package a source file imports, anywhere in the file."""
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names if alias.name.startswith("quantlab"))
        elif isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("quantlab"):
            found.add(node.module)
            for alias in node.names:
                if (REPO_ROOT / "quantlab" / f"{alias.name}.py").is_file():
                    found.add(f"{node.module}.{alias.name}")
    return found


def _module_file(module: str) -> str:
    parts = module.split(".")
    if parts == ["quantlab"]:
        return "quantlab/__init__.py"
    return "/".join(parts) + ".py"


def test_quantlab_entries_are_the_computed_cloudrun_closure() -> None:
    sources = {p.relative_to(REPO_ROOT).as_posix(): p.read_bytes()
               for folder in ("cloudrun", "quantlab")
               for p in (REPO_ROOT / folder).rglob("*.py") if "__pycache__" not in p.parts}
    assert set(upload.quantlab_closure(sources)) == {
        entry for entry in upload.TRACKED if entry.startswith("quantlab/")}


def test_real_tracked_sources_pass_the_token_scan() -> None:
    paths: list[Path] = []
    for entry in upload.TRACKED:
        root = REPO_ROOT / entry
        paths.extend(sorted(p for p in root.rglob("*") if p.is_file()) if root.is_dir() else [root])
    shipped = [
        path
        for path in paths
        if not any(
            path.relative_to(REPO_ROOT).as_posix().startswith(prefix + "/")
            for prefix in upload.EXCLUDE
        )
        and "__pycache__" not in path.parts
    ]
    assert len(shipped) > 10
    hits = [
        (path.name, hit.pattern)
        for path in shipped
        for hit in scrub.findings(path.read_bytes().decode("utf-8", errors="replace"))
        if hit.pattern in upload.TOKEN_PATTERNS
    ]
    assert hits == []


def test_token_patterns_name_scrub_patterns() -> None:
    names = {name for name, _ in scrub.PATTERNS}
    assert set(upload.TOKEN_PATTERNS) <= names
    assert set(TOKEN_TEXTS) == set(upload.TOKEN_PATTERNS)
