"""Allow-listed archive builder and ``ARCHIVE.json``."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

from cloudrun import archive
from tests.cloudrun.support import commit_all, git, init_repo


def _repo(tmp_path: Path) -> tuple[Path, str]:
    repo = tmp_path / "repo"
    init_repo(repo)
    (repo / "pkg/sub").mkdir(parents=True)
    (repo / "pkg/a.py").write_bytes(b"A = 1\nB = 2\n")
    (repo / "pkg/sub/b.txt").write_bytes(b"line one\nline two\n")
    (repo / "pkg/sub/skip.txt").write_bytes(b"excluded\n")
    (repo / "other.txt").write_bytes(b"not allow-listed\n")
    (repo / ".gitignore").write_bytes(b"inputs/\n")
    sha = commit_all(repo)
    (repo / "inputs").mkdir()
    (repo / "inputs/ref.json").write_bytes(b'{"k": 1}\n')
    return repo, sha


def _record(path: str, data: bytes) -> dict[str, object]:
    return {"path": path, "nbytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def test_builds_allow_listed_archive_with_archive_json(tmp_path: Path) -> None:
    repo, sha = _repo(tmp_path)
    out = tmp_path / "archive"
    result = archive.build_archive(
        repo, out, tracked=["pkg"], untracked=["inputs"], exclude=["pkg/sub/skip.txt"]
    )
    expected = [
        _record("inputs/ref.json", b'{"k": 1}\n'),
        _record("pkg/a.py", b"A = 1\nB = 2\n"),
        _record("pkg/sub/b.txt", b"line one\nline two\n"),
    ]
    assert list(result.files) == expected
    assert result.source_sha == sha
    manifest = json.loads((out / archive.ARCHIVE_JSON).read_text(encoding="utf-8"))
    assert manifest == {
        "format": archive.ARCHIVE_FORMAT,
        "source_sha": sha,
        "archive_sha256": archive.file_list_sha256(expected),
        "files": expected,
    }
    assert result.archive_sha256 == manifest["archive_sha256"]
    assert sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()) == [
        "ARCHIVE.json",
        "inputs/ref.json",
        "pkg/a.py",
        "pkg/sub/b.txt",
    ]
    assert archive.tree_records(out) == expected


def test_archive_hash_is_the_sha256_of_the_canonical_sorted_list() -> None:
    files = [
        {"path": "b.txt", "nbytes": 2, "sha256": "bb"},
        {"path": "a.txt", "nbytes": 1, "sha256": "aa"},
    ]
    canonical = (
        '[{"nbytes":1,"path":"a.txt","sha256":"aa"},{"nbytes":2,"path":"b.txt","sha256":"bb"}]'
    )
    assert archive.file_list_sha256(files) == hashlib.sha256(canonical.encode()).hexdigest()


def test_archive_json_is_not_in_its_own_list_or_hash(tmp_path: Path) -> None:
    repo, _ = _repo(tmp_path)
    out = tmp_path / "archive"
    result = archive.build_archive(repo, out, tracked=["pkg/a.py"])
    (out / archive.ARCHIVE_JSON).write_bytes(b"anything at all")
    assert archive.tree_records(out) == list(result.files)
    assert archive.file_list_sha256(archive.tree_records(out)) == result.archive_sha256


def test_bytes_come_from_the_commit_not_the_working_tree(tmp_path: Path) -> None:
    repo, sha = _repo(tmp_path)
    (repo / "pkg/a.py").write_bytes(b"A = 1\r\nB = 2\r\nDIRTY = True\r\n")
    result = archive.build_archive(repo, tmp_path / "archive", tracked=["pkg/a.py"])
    assert (tmp_path / "archive/pkg/a.py").read_bytes() == b"A = 1\nB = 2\n"
    assert result.source_sha == sha


def test_build_is_deterministic(tmp_path: Path) -> None:
    repo, _ = _repo(tmp_path)
    first = archive.build_archive(repo, tmp_path / "one", tracked=["pkg"], untracked=["inputs"])
    second = archive.build_archive(repo, tmp_path / "two", tracked=["pkg"], untracked=["inputs"])
    assert first.archive_sha256 == second.archive_sha256
    assert (tmp_path / "one/ARCHIVE.json").read_bytes() == (
        tmp_path / "two/ARCHIVE.json"
    ).read_bytes()


def test_revision_argument_selects_the_commit(tmp_path: Path) -> None:
    repo, first_sha = _repo(tmp_path)
    (repo / "pkg/a.py").write_bytes(b"A = 3\n")
    commit_all(repo, "second")
    result = archive.build_archive(
        repo, tmp_path / "archive", tracked=["pkg/a.py"], revision=first_sha
    )
    assert result.source_sha == first_sha
    assert (tmp_path / "archive/pkg/a.py").read_bytes() == b"A = 1\nB = 2\n"


@pytest.mark.parametrize(
    "entry",
    ["", "/abs/path", "pkg/../other.txt", "./pkg", "pkg//a.py", "pkg\\a.py", "C:pkg", "pkg/"],
)
def test_refuses_unclean_entries(tmp_path: Path, entry: str) -> None:
    repo, _ = _repo(tmp_path)
    with pytest.raises(archive.ArchiveError, match="not a clean relative POSIX path"):
        archive.build_archive(repo, tmp_path / "archive", tracked=[entry])


def test_refuses_non_empty_output_directory(tmp_path: Path) -> None:
    repo, _ = _repo(tmp_path)
    out = tmp_path / "archive"
    out.mkdir()
    (out / "stale.txt").write_bytes(b"x")
    with pytest.raises(archive.ArchiveError, match="output directory is not empty"):
        archive.build_archive(repo, out, tracked=["pkg"])


def test_refuses_missing_tracked_entry(tmp_path: Path) -> None:
    repo, _ = _repo(tmp_path)
    with pytest.raises(archive.ArchiveError, match="tracked entry is not in commit"):
        archive.build_archive(repo, tmp_path / "archive", tracked=["inputs"])


def test_refuses_untracked_entry_that_is_tracked(tmp_path: Path) -> None:
    repo, _ = _repo(tmp_path)
    with pytest.raises(archive.ArchiveError, match="untracked entry is tracked in commit"):
        archive.build_archive(repo, tmp_path / "archive", tracked=["other.txt"], untracked=["pkg"])


def test_refuses_missing_untracked_entry(tmp_path: Path) -> None:
    repo, _ = _repo(tmp_path)
    with pytest.raises(archive.ArchiveError, match="untracked entry does not exist"):
        archive.build_archive(repo, tmp_path / "archive", tracked=["pkg"], untracked=["nothing"])


def test_refuses_overlapping_entries(tmp_path: Path) -> None:
    repo, _ = _repo(tmp_path)
    with pytest.raises(archive.ArchiveError, match="duplicate archive path: pkg/a.py"):
        archive.build_archive(repo, tmp_path / "archive", tracked=["pkg", "pkg/a.py"])


def test_refuses_archive_json_as_a_file(tmp_path: Path) -> None:
    repo, _ = _repo(tmp_path)
    (repo / "ARCHIVE.json").write_bytes(b"{}")
    commit_all(repo, "reserved name")
    with pytest.raises(archive.ArchiveError, match="ARCHIVE.json is reserved"):
        archive.build_archive(repo, tmp_path / "archive", tracked=["ARCHIVE.json"])


def test_refuses_symlink_committed_to_git(tmp_path: Path) -> None:
    repo, _ = _repo(tmp_path)
    oid = git(repo, "hash-object", "-w", "--stdin", stdin=b"pkg/a.py").decode().strip()
    git(repo, "update-index", "--add", "--cacheinfo", f"120000,{oid},pkg/link")
    git(repo, "commit", "-q", "-m", "link")
    with pytest.raises(archive.ArchiveError, match="not a regular file in commit .mode 120000"):
        archive.build_archive(repo, tmp_path / "archive", tracked=["pkg"])


def test_refuses_symlink_in_untracked_entry(tmp_path: Path) -> None:
    repo, _ = _repo(tmp_path)
    try:
        os.symlink(repo / "other.txt", repo / "inputs/link.txt")
    except OSError as error:
        pytest.skip(f"symlink creation unavailable: {error.errno}")
    with pytest.raises(archive.ArchiveError, match="symlink in untracked entry: inputs/link.txt"):
        archive.build_archive(repo, tmp_path / "archive", tracked=["pkg"], untracked=["inputs"])


def test_tree_records_refuse_symlinks(tmp_path: Path) -> None:
    (tmp_path / "t").mkdir()
    (tmp_path / "t/file").write_bytes(b"x")
    try:
        os.symlink(tmp_path / "t/file", tmp_path / "t/link")
    except OSError as error:
        pytest.skip(f"symlink creation unavailable: {error.errno}")
    with pytest.raises(archive.ArchiveError, match="symlink in archive tree: link"):
        archive.tree_records(tmp_path / "t")


def test_refuses_empty_allow_list(tmp_path: Path) -> None:
    repo, _ = _repo(tmp_path)
    with pytest.raises(archive.ArchiveError, match="the allow-list is empty"):
        archive.build_archive(repo, tmp_path / "archive", tracked=[])


def test_refuses_allow_list_that_selects_nothing(tmp_path: Path) -> None:
    repo, _ = _repo(tmp_path)
    with pytest.raises(archive.ArchiveError, match="the allow-list selects no file"):
        archive.build_archive(repo, tmp_path / "archive", tracked=["pkg/a.py"], exclude=["pkg"])
