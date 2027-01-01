"""P8a archive refusal classes; all inputs are local fixtures."""
from __future__ import annotations

import ast
import hashlib
import subprocess
import sys
from pathlib import Path

import pytest

from cloudrun import archive, load_checker
from cloudrun.launcher import upload
from tests.cloudrun.support import REPO_ROOT

BAD_PATHS = (
    "artifacts/runs/x", ".review/x", ".remember/x", "prd/x", "tests/x",
    "cloudrun/.netrc", "cloudrun/.env.local", "cloudrun/x.log", "cloudrun/x.pem",
    "cloudrun/x.key", "cloudrun/x.pfx", "cloudrun/x.pyc", "cloudrun/__pycache__/x",
    "cloudrun/../x",
)
SCRUB_TEXTS = {
    "hf-token": "h" + "f_" + "X" * 24,
    "authorization-header": "Author" + "ization: x",
    "bearer": "Bear" + "er x",
    "token-assignment": "tok" + "en='x'",
    "windows-user-path": "C" + ":/Us" + "ers/x",
    "wsl-user-path": "/" + "mnt/c/Us" + "ers/x",
    "username": "gow" + "th",
}


def canonical_checkout() -> Path:
    """The canonical checkout, which holds the untracked reference inputs.

    In WSL a Windows worktree's ``.git`` file holds a Windows path that git cannot follow. Upload
    runs only on the launcher host, and that gate allows no skip, so only this case skips.
    """
    found = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "--path-format=absolute", "--git-common-dir"],
        capture_output=True,
        check=False,
    )
    if found.returncode != 0 and sys.platform != "win32":
        pytest.skip("git here cannot read a Windows worktree; the launcher gate runs this test")
    assert found.returncode == 0, found.stderr
    return Path(found.stdout.decode().strip()).parent


@pytest.mark.parametrize("name", BAD_PATHS)
def test_path_refusal_class(name: str) -> None:
    with pytest.raises(upload.UploadRefused, match="archive path"):
        upload.check_path(name)


def test_symlink_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Stand in the filesystem answer, so Windows needs no symlink privilege.
    (tmp_path / "link").write_text("x", encoding="utf-8")
    monkeypatch.setattr(Path, "is_symlink", lambda self: self.name == "link")
    with pytest.raises(upload.UploadRefused, match="symlink"):
        upload.scan_tree(tmp_path)


@pytest.mark.parametrize("value", ["D:/data", "/Users/x", "/home/x", "/mnt/x", "\\\\host\\share"])
def test_absolute_constant_refused(tmp_path: Path, value: str) -> None:
    path = tmp_path / "cloudrun" / "bad.py"
    path.parent.mkdir()
    path.write_text(f"VALUE = {value!r}\n", encoding="utf-8")
    with pytest.raises(upload.UploadRefused, match="absolute-path constant"):
        upload.scan_tree(tmp_path)


@pytest.mark.parametrize("pattern", SCRUB_TEXTS)
def test_scrub_pattern_refused(tmp_path: Path, pattern: str) -> None:
    text = SCRUB_TEXTS[pattern]
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "x.txt").write_text(text, encoding="utf-8")
    with pytest.raises(upload.UploadRefused, match="pattern"):
        upload.scan_tree(tmp_path)


def test_real_archive_and_protected_coverage(tmp_path: Path) -> None:
    canonical = canonical_checkout()
    result = upload.build(canonical, tmp_path / "archive", "HEAD")
    upload.check_archive(result)
    names = {str(row["path"]) for row in result.files}
    checker = load_checker(REPO_ROOT / "quantlab" / "protected.py")
    assert set(checker.checked_files()) <= names
    assert "quantlab/protected.py" in upload.TRACKED
    assert "quantlab/run.py" not in names and "quantlab/report.py" not in names
    assert any(name.startswith("vendor/") for name in names)
    assert any(name.startswith("configs/") for name in names)


def test_evaluate_exemption_is_hash_bound(tmp_path: Path) -> None:
    root = tmp_path / "quantlab"
    root.mkdir()
    raw = (REPO_ROOT / "quantlab" / "evaluate.py").read_bytes()
    checker = load_checker(REPO_ROOT / "quantlab" / "protected.py")
    assert hashlib.sha256(raw).hexdigest() == checker.FROZEN_FILES["quantlab/evaluate.py"]
    path = root / "evaluate.py"
    path.write_bytes(raw)
    upload.scan_tree(tmp_path)
    path.write_bytes(raw + b"\n# changed\n")
    with pytest.raises(upload.UploadRefused, match="pattern|absolute-path"):
        upload.scan_tree(tmp_path)


def test_copied_reference_constant_is_refused(tmp_path: Path) -> None:
    tree = ast.parse((REPO_ROOT / "quantlab" / "evaluate.py").read_bytes())
    value = next(n.value for n in ast.walk(tree) if isinstance(n, ast.Constant)
                 and isinstance(n.value, str) and n.lineno == 24)
    target = tmp_path / "cloudrun" / "copied.py"
    target.parent.mkdir()
    target.write_text(f"VALUE = {value!r}\n", encoding="utf-8")
    with pytest.raises(upload.UploadRefused, match="pattern|absolute-path"):
        upload.scan_tree(tmp_path)


def test_vendor_hash_refuses_changed_file(tmp_path: Path) -> None:
    canonical = canonical_checkout()
    result = upload.build(canonical, tmp_path / "archive", "HEAD")
    vendor_file = result.out_dir / "vendor" / "hqq-0.2.8.post1" / ".lock"
    vendor_file.write_bytes(b"changed")
    with pytest.raises(upload.UploadRefused, match="vendor tree"):
        upload.check_archive(result)


def test_missing_protected_file_refused(tmp_path: Path) -> None:
    result = archive.ArchiveResult(tmp_path, "1" * 40, "2" * 64, ())
    with pytest.raises(upload.UploadRefused, match="protected"):
        upload.check_archive(result)
