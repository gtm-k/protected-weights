"""Shared helpers for the cloudrun tests."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PACKAGE_ROOT = REPO_ROOT / "cloudrun"

# Test-only identity for throwaway fixture repositories in tmp_path; never the user's repo.
_FIXTURE_GIT_ENV = {
    "GIT_AUTHOR_NAME": "cloudrun-fixture",
    "GIT_AUTHOR_EMAIL": "cloudrun-fixture@example.invalid",
    "GIT_COMMITTER_NAME": "cloudrun-fixture",
    "GIT_COMMITTER_EMAIL": "cloudrun-fixture@example.invalid",
    "GIT_CONFIG_NOSYSTEM": "1",
}


def run_python(
    *args: str,
    cwd: Path = REPO_ROOT,
    env: dict[str, str] | None = None,
    timeout: float = 300,
) -> subprocess.CompletedProcess[str]:
    """Run the current interpreter with ``args`` and capture text output."""
    return subprocess.run(
        [sys.executable, *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def git(repo: Path, *args: str, stdin: bytes | None = None) -> bytes:
    """Run git in a fixture repository with a fixed test identity and no autocrlf."""
    env = {**os.environ, **_FIXTURE_GIT_ENV}
    return subprocess.run(
        ["git", "-c", "core.autocrlf=false", "-c", "commit.gpgsign=false", "-C", str(repo), *args],
        input=stdin,
        env=env,
        check=True,
        capture_output=True,
    ).stdout


def init_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    git(repo, "init", "-q")


def commit_all(repo: Path, message: str = "fixture") -> str:
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", message)
    return git(repo, "rev-parse", "HEAD").decode().strip()


def copy_cloudrun_package(dest_repo: Path) -> None:
    """Copy the job-side cloudrun package and the job lock into a fixture repository."""
    target = dest_repo / "cloudrun"
    target.mkdir(parents=True, exist_ok=True)
    for source in sorted(PACKAGE_ROOT.glob("*.py")):
        shutil.copyfile(source, target / source.name)
    shutil.copyfile(PACKAGE_ROOT / "requirements-job.lock", target / "requirements-job.lock")


FAKE_UV = '''\
"""Fake uv for bootstrap tests: logs each call; venv makes a folder; pip install and pip sync
do nothing, after failing the number of times FAKE_UV_PIP_FAILS gives for each; run executes the
command after "python" with the current interpreter."""
import json
import os
import subprocess
import sys

LOG = {log!r}
args = sys.argv[1:]
# Presence only, never values, so a token never lands in the log.
seen = {{name: name in os.environ for name in ("HF_TOKEN", "UV_INDEX_URL", "PIP_INDEX_URL")}}
with open(LOG, "a", encoding="utf-8") as handle:
    handle.write(json.dumps({{"args": args, "cwd": os.getcwd(), "env": seen}}) + "\\n")
if args[:1] == ["venv"]:
    os.makedirs(args[-1])
    sys.exit(0)
if args[:2] in (["pip", "sync"], ["pip", "install"]):
    fails = json.loads(os.environ.get("FAKE_UV_PIP_FAILS", "{{}}")).get(args[1], 0)
    with open(LOG, encoding="utf-8") as handle:
        calls = sum(json.loads(line)["args"][:2] == args[:2] for line in handle)
    if calls <= fails:
        # A failed attempt leaves its venv dirty, as a real install stopped partway can.
        open(os.path.join(args[args.index("--python") + 1], "partial-marker"), "w").close()
        sys.exit(1)
    sys.exit(0)
if args[:1] == ["run"]:
    rest = args[args.index("python") + 1 :]
    sys.exit(subprocess.run([sys.executable, *rest], check=False).returncode)
sys.exit(97)
'''


def write_fake_uv(directory: Path) -> tuple[list[str], Path]:
    """Write the fake uv script; return its command prefix and its call log path."""
    directory.mkdir(parents=True, exist_ok=True)
    log = directory / "uv-calls.jsonl"
    script = directory / "fake_uv.py"
    script.write_text(FAKE_UV.format(log=str(log)), encoding="utf-8")
    return [sys.executable, str(script)], log
