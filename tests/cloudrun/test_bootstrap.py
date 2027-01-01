"""Job bootstrap: stage 0 (hashed bootstrap lock), the inline program and the generated command."""

from __future__ import annotations

import hashlib
import inspect
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from cloudrun import archive, bootstrap, load_checker, runtime
from tests.cloudrun.support import (
    REPO_ROOT,
    commit_all,
    copy_cloudrun_package,
    init_repo,
    run_python,
    write_fake_uv,
)

TOKEN_SENTINEL = "h" + "f_BootstrapSentinelTokenNeverPrinted0002"
REVISION = "9" * 40
REQUIREMENT_SPEC = re.compile(r"^[A-Za-z0-9_.-]+(\[[^\]]*\])?\s*(==|>=|<=|~=|!=|===|>|<|@)")
# The flags of both bootstrap installs (stage 0 pip install, job pip sync); the fake-uv argv
# assertions and the real-uv sdist test share this tuple so the two cannot drift.
INSTALL_FLAGS = ("--no-config", "--require-hashes", "--only-binary", ":all:")
FIXTURE_AGGREGATE = """\
import json
import os
import sys
from pathlib import Path

record = Path(os.environ["CLOUDRUN_BOOTSTRAP_RECORD"]).resolve()
print("AGGREGATE-FIXTURE " + json.dumps({
    "record_exists": record.is_file(),
    "record_in_workdir": record.parent == Path.cwd().resolve().parent,
    "cwd_is_code": Path.cwd().name == "code",
    "no_bytecode": sys.dont_write_bytecode,
    "env_no_bytecode": os.environ.get("PYTHONDONTWRITEBYTECODE") == "1",
    "argv": sys.argv[1:],
}))
"""


@dataclass(frozen=True)
class StandIn:
    path: Path
    source_sha: str
    archive_sha256: str
    lock_sha256: str


@pytest.fixture(scope="module")
def stand_in_template(tmp_path_factory: pytest.TempPathFactory) -> StandIn:
    root = tmp_path_factory.mktemp("bootstrap-archive")
    repo = root / "repo"
    init_repo(repo)
    copy_cloudrun_package(repo)
    (repo / "cloudrun/aggregate.py").write_text(FIXTURE_AGGREGATE, encoding="utf-8")
    # `import cloudrun` checks the frozen and protected files (PLAN.md P2b), so a job archive
    # carries them; the stand-in carries exactly those quantlab files.
    checker = load_checker(REPO_ROOT / "quantlab/protected.py")
    for label in checker.checked_files():
        (repo / label).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO_ROOT / label, repo / label)
    commit_all(repo)
    result = archive.build_archive(repo, root / "archive", tracked=["cloudrun", "quantlab"])
    lock = root / "archive" / runtime.JOB_LOCK
    return StandIn(
        path=root / "archive",
        source_sha=result.source_sha,
        archive_sha256=result.archive_sha256,
        lock_sha256=hashlib.sha256(lock.read_bytes()).hexdigest(),
    )


@pytest.fixture
def stand_in(stand_in_template: StandIn, tmp_path: Path) -> StandIn:
    copy = tmp_path / "stand-in"
    shutil.copytree(stand_in_template.path, copy)
    return StandIn(
        copy,
        stand_in_template.source_sha,
        stand_in_template.archive_sha256,
        stand_in_template.lock_sha256,
    )


def _job_env(stand_in: StandIn) -> dict[str, str]:
    return bootstrap.job_environment(
        REPO_ROOT,
        revision=REVISION,
        archive_sha256=stand_in.archive_sha256,
        source_sha=stand_in.source_sha,
    )


@dataclass(frozen=True)
class Run:
    code: int
    stdout: str
    stderr: str
    workdir: Path
    uv_calls: list[list[str]]
    uv_cwds: list[str]
    environment: dict[str, str]
    uv_envs: list[dict[str, bool]]


def _run_local(
    tmp_path: Path,
    stand_in: StandIn,
    argv: tuple[str, ...] = ("cloudrun", "--help"),
    lock_bytes: bytes | None = None,
    **overrides: str | None,
) -> Run:
    uv, log = write_fake_uv(tmp_path / "uv")
    workdir = tmp_path / "work"
    config = {**bootstrap.local_config(str(stand_in.path), workdir=str(workdir), uv=uv),
              "install_retry_seconds": 0}
    environment = {**os.environ, **_job_env(stand_in), "HF_TOKEN": TOKEN_SENTINEL}
    if lock_bytes is not None:
        environment["CLOUDRUN_BOOTSTRAP_LOCK"] = bootstrap.encode_lock(lock_bytes)
    for name, value in overrides.items():
        if value is None:
            environment.pop(name, None)
        else:
            environment[name] = value
    result = run_python("-I", "-c", bootstrap.stage0_program(config), *argv, env=environment)
    entries = (
        [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
        if log.exists()
        else []
    )
    return Run(
        result.returncode,
        result.stdout,
        result.stderr,
        workdir,
        [entry["args"] for entry in entries],
        [entry["cwd"] for entry in entries],
        environment,
        [entry["env"] for entry in entries],
    )


def _assert_no_environment_value_printed(run: Run) -> None:
    printed = run.stdout + run.stderr
    for name in (
        "HF_TOKEN",
        "CLOUDRUN_REVISION",
        "CLOUDRUN_ARCHIVE_SHA256",
        "CLOUDRUN_SOURCE_SHA",
        "CLOUDRUN_LOCK_SHA256",
        "CLOUDRUN_BOOTSTRAP_LOCK",
        "CLOUDRUN_BOOTSTRAP_LOCK_SHA256",
    ):
        value = run.environment.get(name)
        if value:
            assert value not in printed, name
    # Tracebacks name standard-library files; a value inside the interpreter's own install path
    # (for example a home directory) is not a printed environment value.
    interpreter_paths = (sys.base_prefix, sys.prefix, sys.executable)
    leaked = sorted(
        name
        for name, value in run.environment.items()
        if len(value) >= 12
        and value in printed
        and not any(value in path for path in interpreter_paths)
    )
    assert leaked == []


STAGE0_CALLS = [["venv", "--no-config"], ["pip", "install"], ["run", "--no-config"]]


def _refused(run: Run, message: str, *, before_install: bool) -> None:
    assert run.code != 0
    assert f"BootstrapRefused: {message}" in run.stderr, run.stderr
    assert not (run.workdir / bootstrap.RECORD_NAME).exists()
    expected = [] if before_install else STAGE0_CALLS
    assert [call[:2] for call in run.uv_calls] == expected
    _assert_no_environment_value_printed(run)


def _exec_program(program: str) -> dict[str, Any]:
    namespace: dict[str, Any] = {"__name__": "cloudrun_bootstrap_under_test"}
    exec(compile(program, "<bootstrap>", "exec"), namespace)
    return namespace


def _bootstrap_lock() -> bytes:
    return (REPO_ROOT / runtime.BOOTSTRAP_LOCK).read_bytes()


# --- the generated command and environment ------------------------------------------------------


def test_job_command_shape_and_programs() -> None:
    command = bootstrap.job_command(
        "owner/code-repo", workdir="work", entry="cloudrun", args=["score", "--mode", "final"]
    )
    assert command[:3] == ["python3", "-I", "-c"]
    assert command[4:] == ["cloudrun", "score", "--mode", "final"]
    stage0 = _exec_program(command[3])
    inner = _exec_program(stage0["CONFIG"]["inner"])
    assert inner["CONFIG"]["source"] == {"kind": "hub", "repo_id": "owner/code-repo"}
    assert "path" not in inner["CONFIG"]["source"]
    assert inner["CONFIG"]["uv"] == ["uv"] == stage0["CONFIG"]["uv"]
    assert inner["CONFIG"]["python"] == runtime.IMAGE_PYTHON_VERSION
    assert inner["CONFIG"]["image_digest"] == runtime.IMAGE_DIGEST
    assert inner["CONFIG"]["hub_version"] == runtime.JOB_HUB_VERSION
    assert len(command[3]) < 30000


def test_command_has_no_with_and_no_package_spec() -> None:
    command = bootstrap.job_command("owner/repo", workdir="w", entry="cloudrun", args=["score"])
    assert not any("--with" in part for part in command)
    stage0 = _exec_program(command[3])
    assert "--with" not in stage0["CONFIG"]["inner"]
    arguments = [part for index, part in enumerate(command) if index != 3]
    assert [part for part in arguments if REQUIREMENT_SPEC.match(part)] == []


def test_job_command_refuses_other_entries() -> None:
    with pytest.raises(bootstrap.BootstrapRefused, match="entry must be one of: cloudrun, "):
        bootstrap.job_command("owner/repo", workdir="w", entry="quantlab.run", args=[])


def test_programs_embed_the_archive_helpers_verbatim() -> None:
    inner_text = bootstrap.program(bootstrap.hub_config("owner/repo", workdir="w"))
    for helper in (archive.ArchiveError, archive.tree_records, archive.file_list_sha256):
        assert inspect.getsource(helper) in inner_text
    namespace = _exec_program(inner_text)
    files = [{"path": "z", "nbytes": 1, "sha256": "00"}, {"path": "a", "nbytes": 2, "sha256": "11"}]
    assert namespace["file_list_sha256"](files) == archive.file_list_sha256(files)


def test_job_environment_carries_the_hashed_bootstrap_lock() -> None:
    env = bootstrap.job_environment(
        REPO_ROOT, revision=REVISION, archive_sha256="a" * 64, source_sha="b" * 40
    )
    assert set(env) == {
        "CLOUDRUN_REVISION",
        "CLOUDRUN_ARCHIVE_SHA256",
        "CLOUDRUN_SOURCE_SHA",
        "CLOUDRUN_LOCK_SHA256",
        "CLOUDRUN_BOOTSTRAP_LOCK",
        "CLOUDRUN_BOOTSTRAP_LOCK_SHA256",
    }
    assert "HF_TOKEN" not in env
    assert env["CLOUDRUN_LOCK_SHA256"] == runtime.JOB_LOCK_SHA256
    assert env["CLOUDRUN_BOOTSTRAP_LOCK_SHA256"] == runtime.BOOTSTRAP_LOCK_SHA256
    decoded = bootstrap._decode_lock(
        env["CLOUDRUN_BOOTSTRAP_LOCK"], bootstrap.BOOTSTRAP_LOCK_MAX_BYTES, "CLOUDRUN_BOOTSTRAP_LOCK"
    )
    assert decoded == _bootstrap_lock()
    assert len(env["CLOUDRUN_BOOTSTRAP_LOCK"]) < 32767


def test_job_environment_refuses_a_launcher_lock_that_differs(tmp_path: Path) -> None:
    lock = tmp_path / runtime.BOOTSTRAP_LOCK
    lock.parent.mkdir(parents=True)
    lock.write_bytes(_bootstrap_lock() + b"\n")
    with pytest.raises(bootstrap.BootstrapRefused, match="launcher's bootstrap lock differs"):
        bootstrap.job_environment(
            tmp_path, revision=REVISION, archive_sha256="a" * 64, source_sha="b" * 40
        )


def test_job_environment_refuses_malformed_identities() -> None:
    with pytest.raises(bootstrap.BootstrapRefused, match="CLOUDRUN_REVISION is not 40 lowercase"):
        bootstrap.job_environment(REPO_ROOT, revision="main", archive_sha256="a" * 64, source_sha="b" * 40)


def test_no_token_value_in_command_or_environment() -> None:
    command = bootstrap.job_command("owner/repo", workdir="w", entry="cloudrun", args=["score"])
    env = bootstrap.job_environment(
        REPO_ROOT, revision=REVISION, archive_sha256="a" * 64, source_sha="b" * 40
    )
    for text in (*command, *env.values()):
        assert TOKEN_SENTINEL not in text
        assert re.search("h" + "f_[A-Za-z0-9]{20,}", text) is None


# --- stage 0 and the inline program, real `python -I -c`, local stand-in, fake uv ---------------


def test_local_run_installs_hashed_bootstrap_env_then_runs_the_entry(
    tmp_path: Path, stand_in: StandIn
) -> None:
    run = _run_local(tmp_path, stand_in)
    assert run.code == 0, run.stderr
    assert "usage: python -m cloudrun" in run.stdout
    steps = [
        json.loads(line[len(bootstrap.PREFIX) :])["step"]
        for line in run.stdout.splitlines()
        if line.startswith(bootstrap.PREFIX)
    ]
    assert steps == ["bootstrap-env", "fetch", "archive", "lock", "sync", "exit"]
    work = run.workdir
    boot_venv = str(work / "bootstrap/venv")
    boot_lock = str(work / "bootstrap/requirements-bootstrap.lock")
    job_venv = str(work / "venv")
    python = runtime.IMAGE_PYTHON_VERSION
    calls = run.uv_calls
    assert calls[0] == ["venv", "--no-config", "--offline", "--python", python, boot_venv]
    assert calls[1] == [
        "pip", "install", *INSTALL_FLAGS, "--python", boot_venv, "-r", boot_lock
    ]
    assert calls[2][:9] == [
        "run", "--no-config", "--offline", "--no-project", "--python", boot_venv, "python", "-I", "-c"
    ]
    assert calls[2][10:] == ["cloudrun", "--help"]
    assert calls[3] == ["venv", "--no-config", "--offline", "--python", python, job_venv]
    assert calls[4] == [
        "pip",
        "sync",
        *INSTALL_FLAGS,
        "--index-strategy",
        "unsafe-best-match",
        "--python",
        job_venv,
        str(work / "code" / runtime.JOB_LOCK),
    ]
    assert calls[5] == [
        "run", "--no-config", "--offline", "--no-project", "--python", job_venv,
        "python", "-B", "-m", "cloudrun", "--help",
    ]
    assert len(calls) == 6
    assert Path(run.uv_cwds[5]).resolve() == (work / "code").resolve()
    assert Path(boot_lock).read_bytes() == _bootstrap_lock()
    record = runtime.read_bootstrap_record(work / bootstrap.RECORD_NAME)
    assert record["source"] == "local"
    assert record["hub_commit_sha"] is None and record["private"] is None
    assert record["source_sha"] == stand_in.source_sha
    assert record["archive_sha256"] == stand_in.archive_sha256
    assert record["lock_sha256"] == stand_in.lock_sha256 == runtime.JOB_LOCK_SHA256
    assert record["unlisted"] == []
    assert record["entry"] == "cloudrun"
    _assert_no_environment_value_printed(run)


def test_no_uv_call_resolves_an_unhashed_package(tmp_path: Path, stand_in: StandIn) -> None:
    run = _run_local(tmp_path, stand_in)
    assert run.code == 0, run.stderr
    for call in run.uv_calls:
        assert "--with" not in call and "--no-config" in call
        if call[0] == "pip":
            assert call[1] in ("install", "sync") and "--require-hashes" in call
            only_binary = call.index("--only-binary")
            assert call[only_binary + 1] == ":all:"
        else:
            assert call[0] in ("venv", "run") and "--offline" in call
        before_command = call[: call.index("python")] if call[0] == "run" else call
        assert [part for part in before_command if REQUIREMENT_SPEC.match(part)] == []


def test_install_steps_get_no_token_and_no_uv_or_pip_variables(
    tmp_path: Path, stand_in: StandIn
) -> None:
    run = _run_local(
        tmp_path,
        stand_in,
        UV_INDEX_URL="https://index.invalid/simple",
        PIP_INDEX_URL="https://index.invalid/simple",
    )
    assert run.code == 0, run.stderr
    steps = [call[:2] for call in run.uv_calls]
    assert steps == [
        ["venv", "--no-config"],
        ["pip", "install"],
        ["run", "--no-config"],
        ["venv", "--no-config"],
        ["pip", "sync"],
        ["run", "--no-config"],
    ]
    for call, seen in zip(run.uv_calls, run.uv_envs, strict=True):
        assert seen["UV_INDEX_URL"] is False and seen["PIP_INDEX_URL"] is False, call[:2]
        assert seen["HF_TOKEN"] is (call[0] == "run"), call[:2]


def _steps(run: Run) -> list[dict[str, Any]]:
    return [json.loads(line[len(bootstrap.PREFIX) :]) for line in run.stdout.splitlines()
            if line.startswith(bootstrap.PREFIX)]


def _pip_calls(run: Run, name: str) -> list[list[str]]:
    return [call for call in run.uv_calls if call[:2] == ["pip", name]]


@pytest.mark.parametrize("name,install_label", [("sync", "job"), ("install", "bootstrap")])
@pytest.mark.parametrize("fails", [1, 2])
def test_a_failed_install_is_tried_again_with_the_same_hashed_command(
    tmp_path: Path, stand_in: StandIn, name: str, install_label: str, fails: int
) -> None:
    run = _run_local(tmp_path, stand_in, UV_INDEX_URL="https://index.invalid/simple",
                     FAKE_UV_PIP_FAILS=json.dumps({name: fails}))
    assert run.code == 0, run.stderr
    calls = _pip_calls(run, name)
    assert len(calls) == fails + 1 and all(call == calls[0] for call in calls)
    assert "--require-hashes" in calls[0] and "--no-config" in calls[0]
    retries = [row for row in _steps(run) if row["step"] == "install-retry"]
    assert retries == [{"step": "install-retry", "install": install_label, "failed_attempt": attempt}
                       for attempt in range(1, fails + 1)]
    for call, seen in zip(run.uv_calls, run.uv_envs, strict=True):
        assert seen["UV_INDEX_URL"] is False, call[:2]
        assert seen["HF_TOKEN"] is (call[0] == "run"), call[:2]
    assert "usage: python -m cloudrun" in run.stdout
    venv_name = "venv" if name == "sync" else "bootstrap/venv"
    assert [call[-1] for call in run.uv_calls if call[0] == "venv"].count(str(run.workdir / venv_name)) == fails + 1
    assert not (run.workdir / venv_name / "partial-marker").exists(), "a retry must start from a new venv"
    _assert_no_environment_value_printed(run)


def test_a_job_install_that_keeps_failing_stops_before_the_entry_runs(
    tmp_path: Path, stand_in: StandIn
) -> None:
    run = _run_local(tmp_path, stand_in, FAKE_UV_PIP_FAILS=json.dumps({"sync": bootstrap.INSTALL_ATTEMPTS}))
    assert run.code != 0
    assert "CalledProcessError" in run.stderr
    assert len(_pip_calls(run, "sync")) == bootstrap.INSTALL_ATTEMPTS
    # Stage 0's own `run` of the inner program is the only `run`: the entry never started.
    assert [call[:2] for call in run.uv_calls].count(["run", "--no-config"]) == 1
    steps = [row["step"] for row in _steps(run)]
    assert "sync" not in steps and "exit" not in steps
    assert steps.count("install-retry") == bootstrap.INSTALL_ATTEMPTS - 1
    assert "usage: python -m cloudrun" not in run.stdout
    _assert_no_environment_value_printed(run)


def test_a_bootstrap_install_that_keeps_failing_stops_before_the_inner_program(
    tmp_path: Path, stand_in: StandIn
) -> None:
    run = _run_local(tmp_path, stand_in, FAKE_UV_PIP_FAILS=json.dumps({"install": bootstrap.INSTALL_ATTEMPTS}))
    assert run.code != 0
    assert "CalledProcessError" in run.stderr
    assert len(_pip_calls(run, "install")) == bootstrap.INSTALL_ATTEMPTS
    assert [call[:2] for call in run.uv_calls if call[0] == "run"] == []
    assert _pip_calls(run, "sync") == []
    assert "bootstrap-env" not in [row["step"] for row in _steps(run)]
    assert not (run.workdir / bootstrap.RECORD_NAME).exists()
    _assert_no_environment_value_printed(run)


def test_install_retry_limits_are_fixed_and_reach_the_job_program() -> None:
    assert bootstrap.INSTALL_ATTEMPTS == 3 and bootstrap.INSTALL_RETRY_SECONDS == 15
    config = bootstrap.hub_config("owner/repo", workdir="/tmp/cloudrun")
    assert config["install_attempts"] == 3 and config["install_retry_seconds"] == 15
    for program in (bootstrap.program(config), bootstrap.stage0_program(config)):
        namespace = _exec_program(program)
        assert namespace["_install"].__name__ == "_install"
        assert namespace["CONFIG"]["install_attempts"] == 3


def test_install_waits_between_attempts_and_raises_the_last_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    venv = tmp_path / "venv"
    pip_checks: list[bool] = []
    waits: list[float] = []

    def fake_run(command: Any, *, check: bool, env: Any) -> Any:
        assert env == {"A": "1"}
        if command[:2] == ["uv", "venv"]:
            venv.mkdir()
            return subprocess.CompletedProcess(command, 0)
        assert command == ["uv", "pip", "sync"]
        pip_checks.append(check)
        if check:
            raise subprocess.CalledProcessError(1, command)
        return subprocess.CompletedProcess(command, 1)

    monkeypatch.setattr("subprocess.run", fake_run)
    monkeypatch.setattr("time.sleep", waits.append)
    config = {"install_attempts": 3, "install_retry_seconds": 15, "prefix": bootstrap.PREFIX,
              "uv": ["uv"], "python": "3.11"}
    with pytest.raises(subprocess.CalledProcessError):
        bootstrap._install(config, "job", venv, ["uv", "pip", "sync"], {"A": "1"})
    assert pip_checks == [False, False, True] and waits == [15.0, 15.0]


# The wrapper stands in for an install stopped partway: real uv installs, then one payload file goes
# while the package metadata stays, and the call fails. Later calls are plain real uv.
PARTIAL_UV = """\
import os, subprocess, sys
uv, count, payload_name = sys.argv[1:4]
args = sys.argv[4:]
done = int(open(count, encoding="utf-8").read())
code = subprocess.run([uv, *args], check=False).returncode
if args[:2] == ["pip", "sync"]:
    open(count, "w", encoding="utf-8").write(str(done + 1))
    if done == 0:
        python = args[args.index("--python") + 1]
        for folder, _, files in os.walk(python):
            if payload_name in files:
                os.remove(os.path.join(folder, payload_name))
        sys.exit(1)
sys.exit(code)
"""


def _small_wheel(directory: Path) -> Path:
    """A real wheel with one module beside ``__init__``, so one payload file can go missing."""
    wheel = directory / "partialpkg-0.1-py3-none-any.whl"
    info = "partialpkg-0.1.dist-info"
    files = {
        "partialpkg/__init__.py": "",
        "partialpkg/payload.py": "VALUE = 41\n",
        f"{info}/METADATA": "Metadata-Version: 2.1\nName: partialpkg\nVersion: 0.1\n",
        f"{info}/WHEEL": "Wheel-Version: 1.0\nGenerator: fixture\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
    }
    records = [f"{name},," for name in files] + [f"{info}/RECORD,,"]
    files[f"{info}/RECORD"] = "\n".join(records) + "\n"
    with zipfile.ZipFile(wheel, "w") as handle:
        for name, content in files.items():
            handle.writestr(name, content)
    return wheel


def test_real_uv_retry_recovers_a_partial_install_that_a_same_venv_retry_leaves_broken(tmp_path: Path) -> None:
    uv = _real_uv()
    wheel = _small_wheel(tmp_path)
    digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
    lock = tmp_path / "lock.txt"
    lock.write_text(f"partialpkg @ {wheel.as_uri()} --hash=sha256:{digest}\n", encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("UV_", "PIP_"))}
    env["UV_CACHE_DIR"] = str(tmp_path / "uv-cache")
    wrapper = tmp_path / "partial_uv.py"
    wrapper.write_text(PARTIAL_UV, encoding="utf-8")
    count = tmp_path / "count"
    wrapped = [sys.executable, str(wrapper), uv, str(count), "payload.py"]

    def sync_command(venv: Path) -> list[str]:
        return [*wrapped, "pip", "sync", *INSTALL_FLAGS, "--offline", "--python", str(venv), str(lock)]

    def imported(venv: Path) -> subprocess.CompletedProcess[str]:
        return subprocess.run([str(venv / "bin/python"), "-c", "import partialpkg.payload as p; print(p.VALUE)"],
                              capture_output=True, text=True, check=False)

    # Control: on the same venv, a plain second sync reports success and the package stays broken.
    same = tmp_path / "same-venv"
    count.write_text("0", encoding="utf-8")
    subprocess.run([uv, "venv", "--no-config", "--offline", "--python", sys.executable, str(same)],
                   check=True, capture_output=True, env=env)
    assert subprocess.run(sync_command(same), check=False, env=env, capture_output=True).returncode == 1
    second = subprocess.run(sync_command(same), check=False, env=env, capture_output=True, text=True)
    print("same venv: second sync returncode", second.returncode, "import:", imported(same).returncode)
    assert second.returncode == 0 and imported(same).returncode != 0

    # The bootstrap's helper recovers the same fault with a new venv.
    fresh = tmp_path / "fresh-venv"
    count.write_text("0", encoding="utf-8")
    config = {"uv": wrapped, "python": sys.executable, "install_attempts": 3, "install_retry_seconds": 0,
              "prefix": bootstrap.PREFIX}
    bootstrap._install(config, "job", fresh, sync_command(fresh), env)
    assert count.read_text(encoding="utf-8") == "2"
    result = imported(fresh)
    assert result.returncode == 0 and result.stdout.strip() == "41", result.stderr


SDIST_BACKEND = """\
from pathlib import Path

Path({marker!r}).write_text("backend executed\\n", encoding="utf-8")


def get_requires_for_build_wheel(config_settings=None):
    return []


def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    raise RuntimeError("fixture backend never builds a wheel")
"""


def _real_uv() -> str:
    uv = shutil.which("uv")
    if uv is None:
        pytest.skip(
            f"real uv {runtime.IMAGE_UV_VERSION} is not on PATH; this test runs in the WSL job env"
        )
    version = subprocess.run(
        [uv, "--version"], capture_output=True, text=True, check=True
    ).stdout.split()[1]
    if version != runtime.IMAGE_UV_VERSION:
        pytest.skip(
            f"found uv {version}, not the image's uv {runtime.IMAGE_UV_VERSION}; "
            "this test runs in the WSL job env"
        )
    return uv


def _marker_sdist(directory: Path, marker: Path) -> Path:
    """An sdist whose in-tree build backend writes ``marker`` as soon as any hook imports it."""
    root = "markerpkg-0.1"
    texts = {
        f"{root}/PKG-INFO": "Metadata-Version: 2.1\nName: markerpkg\nVersion: 0.1\n",
        f"{root}/pyproject.toml": (
            '[build-system]\nrequires = []\nbuild-backend = "backend"\nbackend-path = ["."]\n\n'
            '[project]\nname = "markerpkg"\nversion = "0.1"\n'
        ),
        f"{root}/backend.py": SDIST_BACKEND.format(marker=str(marker)),
    }
    sdist = directory / f"{root}.tar.gz"
    with tarfile.open(sdist, "w:gz") as archive_file:
        for name, text in texts.items():
            data = text.encode("utf-8")
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive_file.addfile(info, io.BytesIO(data))
    return sdist


def test_real_uv_refuses_an_sdist_before_its_backend_runs(tmp_path: Path) -> None:
    uv = _real_uv()
    marker = tmp_path / "backend-ran.txt"
    sdist = _marker_sdist(tmp_path, marker)
    digest = hashlib.sha256(sdist.read_bytes()).hexdigest()
    requirements = tmp_path / "requirements.txt"
    requirements.write_text(
        f"markerpkg @ {sdist.as_uri()} --hash=sha256:{digest}\n", encoding="utf-8"
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith(("UV_", "PIP_"))}
    env["UV_CACHE_DIR"] = str(tmp_path / "uv-cache")
    venv = tmp_path / "venv"
    subprocess.run(
        [uv, "venv", "--no-config", "--offline", "--python", sys.executable, str(venv)],
        check=True,
        capture_output=True,
        env=env,
    )

    def install(flags: tuple[str, ...]) -> subprocess.CompletedProcess[str]:
        command = [uv, "pip", "install", *flags, "--offline", "--python", str(venv)]
        return subprocess.run(
            [*command, "-r", str(requirements)], capture_output=True, text=True, env=env
        )

    refused = install(INSTALL_FLAGS)
    print("stage-0 flags: returncode", refused.returncode, "stderr:", refused.stderr.strip())
    assert refused.returncode != 0
    assert not marker.exists()
    assert "Building source distributions is disabled, but attempted to build `markerpkg`" in (
        refused.stderr
    )

    # Control: the same install without --only-binary :all: runs the backend, so the refusal
    # above is due to the flag and not to the fixture.
    control = install(tuple(flag for flag in INSTALL_FLAGS if flag not in ("--only-binary", ":all:")))
    print("control: returncode", control.returncode, "marker exists:", marker.exists())
    assert marker.exists()


def test_second_entry_gets_record_path_and_no_bytecode(tmp_path: Path, stand_in: StandIn) -> None:
    run = _run_local(tmp_path, stand_in, argv=("cloudrun.aggregate", "--input-run", "R1"))
    assert run.code == 0, run.stderr
    line = next(x for x in run.stdout.splitlines() if x.startswith("AGGREGATE-FIXTURE "))
    assert json.loads(line[len("AGGREGATE-FIXTURE ") :]) == {
        "record_exists": True,
        "record_in_workdir": True,
        "cwd_is_code": True,
        "no_bytecode": True,
        "env_no_bytecode": True,
        "argv": ["--input-run", "R1"],
    }
    _assert_no_environment_value_printed(run)


# Stage 0 refusals happen before any uv call.


def test_refuses_tampered_bootstrap_lock_before_any_install(
    tmp_path: Path, stand_in: StandIn
) -> None:
    lock = bytearray(_bootstrap_lock())
    lock[len(lock) // 2] ^= 0x01
    run = _run_local(tmp_path, stand_in, lock_bytes=bytes(lock))
    _refused(
        run,
        "bootstrap lock SHA-256 differs from CLOUDRUN_BOOTSTRAP_LOCK_SHA256",
        before_install=True,
    )
    assert not (run.workdir / "bootstrap").exists()


def test_refuses_missing_bootstrap_lock_hash(tmp_path: Path, stand_in: StandIn) -> None:
    run = _run_local(tmp_path, stand_in, CLOUDRUN_BOOTSTRAP_LOCK_SHA256=None)
    _refused(run, "CLOUDRUN_BOOTSTRAP_LOCK_SHA256 is not set", before_install=True)


def test_refuses_missing_bootstrap_lock(tmp_path: Path, stand_in: StandIn) -> None:
    run = _run_local(tmp_path, stand_in, CLOUDRUN_BOOTSTRAP_LOCK=None)
    _refused(run, "CLOUDRUN_BOOTSTRAP_LOCK is not set", before_install=True)


def test_refuses_malformed_bootstrap_lock_hash(tmp_path: Path, stand_in: StandIn) -> None:
    run = _run_local(tmp_path, stand_in, CLOUDRUN_BOOTSTRAP_LOCK_SHA256="ABC")
    _refused(
        run,
        "CLOUDRUN_BOOTSTRAP_LOCK_SHA256 is not 64 lowercase hex characters",
        before_install=True,
    )


def test_refuses_oversized_bootstrap_lock(tmp_path: Path, stand_in: StandIn) -> None:
    big = b"x" * (bootstrap.BOOTSTRAP_LOCK_MAX_BYTES + 1)
    run = _run_local(
        tmp_path,
        stand_in,
        lock_bytes=big,
        CLOUDRUN_BOOTSTRAP_LOCK_SHA256=hashlib.sha256(big).hexdigest(),
    )
    _refused(
        run,
        "CLOUDRUN_BOOTSTRAP_LOCK is not one complete compressed lock within the size cap",
        before_install=True,
    )


def test_bad_base64_raises_before_any_install(tmp_path: Path, stand_in: StandIn) -> None:
    run = _run_local(tmp_path, stand_in, CLOUDRUN_BOOTSTRAP_LOCK="!!not-base64!!")
    assert run.code != 0
    assert "binascii.Error" in run.stderr
    assert run.uv_calls == []
    _assert_no_environment_value_printed(run)


def test_refuses_entry_outside_the_two_entries(tmp_path: Path, stand_in: StandIn) -> None:
    run = _run_local(tmp_path, stand_in, argv=("quantlab.run",))
    _refused(run, "entry must be one of: cloudrun, cloudrun.aggregate", before_install=True)
    assert not run.workdir.exists()


def test_refuses_a_used_bootstrap_directory(tmp_path: Path, stand_in: StandIn) -> None:
    (tmp_path / "work/bootstrap").mkdir(parents=True)
    run = _run_local(tmp_path, stand_in)
    _refused(run, "work directory already holds a bootstrap environment", before_install=True)


# Inline-program refusals happen after the hashed bootstrap install, before the job sync.


def test_refuses_job_lock_whose_sha256_differs(tmp_path: Path, stand_in: StandIn) -> None:
    other = hashlib.sha256(b"a different lock").hexdigest()
    run = _run_local(tmp_path, stand_in, CLOUDRUN_LOCK_SHA256=other)
    _refused(run, "job lock SHA-256 differs from CLOUDRUN_LOCK_SHA256", before_install=False)


def test_refuses_source_revision_mismatch(tmp_path: Path, stand_in: StandIn) -> None:
    run = _run_local(tmp_path, stand_in, CLOUDRUN_SOURCE_SHA="0" * 40)
    _refused(
        run, "ARCHIVE.json source_sha differs from CLOUDRUN_SOURCE_SHA", before_install=False
    )


def test_refuses_archive_hash_mismatch(tmp_path: Path, stand_in: StandIn) -> None:
    run = _run_local(tmp_path, stand_in, CLOUDRUN_ARCHIVE_SHA256="0" * 64)
    _refused(
        run,
        "ARCHIVE.json file list does not hash to CLOUDRUN_ARCHIVE_SHA256",
        before_install=False,
    )


def test_refuses_changed_file_with_original_archive_json(
    tmp_path: Path, stand_in: StandIn
) -> None:
    target = stand_in.path / "cloudrun/cli.py"
    target.write_bytes(target.read_bytes() + b"# tampered\n")
    run = _run_local(tmp_path, stand_in)
    _refused(
        run,
        "fetched files differ from ARCHIVE.json: missing none; changed cloudrun/cli.py",
        before_install=False,
    )


def test_refuses_missing_file(tmp_path: Path, stand_in: StandIn) -> None:
    (stand_in.path / "cloudrun/status.py").unlink()
    run = _run_local(tmp_path, stand_in)
    _refused(
        run,
        "fetched files differ from ARCHIVE.json: missing cloudrun/status.py",
        before_install=False,
    )


def test_refuses_unlisted_file(tmp_path: Path, stand_in: StandIn) -> None:
    (stand_in.path / "cloudrun/extra.py").write_bytes(b"print('extra')\n")
    run = _run_local(tmp_path, stand_in)
    _refused(run, "fetched tree holds unlisted files: cloudrun/extra.py", before_install=False)


def test_refuses_rewritten_archive_json(tmp_path: Path, stand_in: StandIn) -> None:
    target = stand_in.path / "cloudrun/cli.py"
    target.write_bytes(target.read_bytes() + b"# tampered\n")
    manifest_path = stand_in.path / archive.ARCHIVE_JSON
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"] = archive.tree_records(stand_in.path)
    manifest["archive_sha256"] = archive.file_list_sha256(manifest["files"])
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    run = _run_local(tmp_path, stand_in)
    _refused(
        run,
        "ARCHIVE.json file list does not hash to CLOUDRUN_ARCHIVE_SHA256",
        before_install=False,
    )


def test_hub_gitattributes_is_allowed_and_recorded(tmp_path: Path, stand_in: StandIn) -> None:
    (stand_in.path / ".gitattributes").write_bytes(b"*.bin filter=lfs\n")
    run = _run_local(tmp_path, stand_in)
    assert run.code == 0, run.stderr
    record = runtime.read_bootstrap_record(run.workdir / bootstrap.RECORD_NAME)
    assert record["unlisted"] == [".gitattributes"]


def test_refuses_nested_gitattributes(tmp_path: Path, stand_in: StandIn) -> None:
    (stand_in.path / "cloudrun/.gitattributes").write_bytes(b"* -text\n")
    run = _run_local(tmp_path, stand_in)
    _refused(
        run, "fetched tree holds unlisted files: cloudrun/.gitattributes", before_install=False
    )


def test_refuses_missing_and_malformed_environment(tmp_path: Path, stand_in: StandIn) -> None:
    _refused(
        _run_local(tmp_path / "a", stand_in, CLOUDRUN_SOURCE_SHA=None),
        "CLOUDRUN_SOURCE_SHA is not set",
        before_install=False,
    )
    _refused(
        _run_local(tmp_path / "b", stand_in, CLOUDRUN_LOCK_SHA256="ABC"),
        "CLOUDRUN_LOCK_SHA256 is not 64 lowercase hex characters",
        before_install=False,
    )


def test_refuses_a_used_work_directory(tmp_path: Path, stand_in: StandIn) -> None:
    (tmp_path / "work/code").mkdir(parents=True)
    run = _run_local(tmp_path, stand_in)
    _refused(
        run,
        "work directory already holds a code tree or a bootstrap record",
        before_install=False,
    )


# --- hub path of the inline program, in process, with a fake hub module -------------------------


class _FakeHub:
    def __init__(
        self,
        snapshots: Path,
        archive_dir: Path,
        *,
        sha: str,
        private: bool,
        snapshot_name: str | None,
        version: str,
    ) -> None:
        self.snapshots = snapshots
        self.archive_dir = archive_dir
        self.sha = sha
        self.private = private
        self.snapshot_name = snapshot_name
        self.__version__ = version
        self.calls: list[tuple[str, dict[str, object]]] = []

    def HfApi(self, token: str) -> SimpleNamespace:  # noqa: N802 - mirrors huggingface_hub
        self.calls.append(("HfApi", {"token": token}))
        return SimpleNamespace(model_info=self._model_info)

    def _model_info(self, repo_id: str, revision: str) -> SimpleNamespace:
        self.calls.append(("model_info", {"repo_id": repo_id, "revision": revision}))
        return SimpleNamespace(private=self.private, sha=self.sha)

    def snapshot_download(self, **kwargs: object) -> str:
        self.calls.append(("snapshot_download", dict(kwargs)))
        folder = self.snapshots / (self.snapshot_name or str(kwargs["revision"]))
        shutil.copytree(self.archive_dir, folder)
        return str(folder)


def _hub_run(
    tmp_path: Path,
    stand_in: StandIn,
    *,
    sha: str = REVISION,
    private: bool = True,
    snapshot_name: str | None = None,
    version: str = runtime.JOB_HUB_VERSION,
    **overrides: str | None,
) -> tuple[Callable[[], int], _FakeHub, dict[str, Any], Path]:
    uv, _ = write_fake_uv(tmp_path / "uv")
    workdir = tmp_path / "work"
    config = {**bootstrap.hub_config("owner/code-repo", workdir=str(workdir)), "uv": uv}
    namespace = _exec_program(bootstrap.program(config))
    hub = _FakeHub(
        tmp_path / "snapshots",
        stand_in.path,
        sha=sha,
        private=private,
        snapshot_name=snapshot_name,
        version=version,
    )
    environment = {**os.environ, **_job_env(stand_in), "HF_TOKEN": TOKEN_SENTINEL}
    for name, value in overrides.items():
        if value is None:
            environment.pop(name, None)
        else:
            environment[name] = value

    def call() -> int:
        result: int = namespace["_bootstrap_main"](
            namespace["CONFIG"], ["cloudrun", "--help"], environment, hub
        )
        return result

    return call, hub, namespace, workdir


def test_hub_path_checks_privacy_and_revision_then_runs(
    tmp_path: Path, stand_in: StandIn, capfd: pytest.CaptureFixture[str]
) -> None:
    call, hub, _, workdir = _hub_run(tmp_path, stand_in)
    assert call() == 0
    names = [name for name, _ in hub.calls]
    assert names == ["HfApi", "model_info", "snapshot_download"]
    assert hub.calls[0][1] == {"token": TOKEN_SENTINEL}
    assert hub.calls[1][1] == {"repo_id": "owner/code-repo", "revision": REVISION}
    download = hub.calls[2][1]
    assert (download["repo_id"], download["revision"], download["token"]) == (
        "owner/code-repo",
        REVISION,
        TOKEN_SENTINEL,
    )
    record = runtime.read_bootstrap_record(workdir / bootstrap.RECORD_NAME)
    assert (record["source"], record["repo_id"], record["private"]) == (
        "hub",
        "owner/code-repo",
        True,
    )
    assert record["hub_commit_sha"] == REVISION
    printed = "".join(capfd.readouterr())
    for value in (*_job_env(stand_in).values(), TOKEN_SENTINEL):
        assert value not in printed


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"sha": "8" * 40}, "Hub commit of the requested revision differs from CLOUDRUN_REVISION"),
        ({"private": False}, "code repo is not private"),
        ({"snapshot_name": "7" * 40}, "downloaded snapshot is not the requested Hub commit"),
        ({"version": "1.8.0"}, "huggingface_hub in the bootstrap environment is not the locked one"),
        ({"CLOUDRUN_REVISION": "main"}, "CLOUDRUN_REVISION is not 40 lowercase hex characters"),
        ({"CLOUDRUN_REVISION": None}, "CLOUDRUN_REVISION is not set"),
        ({"HF_TOKEN": None}, "HF_TOKEN is not set"),
    ],
)
def test_hub_path_refusals(
    tmp_path: Path,
    stand_in: StandIn,
    capfd: pytest.CaptureFixture[str],
    kwargs: dict[str, Any],
    message: str,
) -> None:
    call, _, namespace, workdir = _hub_run(tmp_path, stand_in, **kwargs)
    with pytest.raises(namespace["BootstrapRefused"], match=message):
        call()
    assert not (workdir / bootstrap.RECORD_NAME).exists()
    printed = "".join(capfd.readouterr())
    assert TOKEN_SENTINEL not in printed


# --- signatures of the job-side huggingface_hub (0.34.4) --------------------------------------


@pytest.fixture
def job_hub() -> Any:
    hub = pytest.importorskip("huggingface_hub")
    major, minor = (int(part) for part in hub.__version__.split(".")[:2])
    if (major, minor) >= (1, 8):
        pytest.skip("launcher environment; job-side signatures are checked in the job environment")
    return hub


def test_job_hub_version_matches_the_bootstrap_pin(job_hub: Any) -> None:
    assert job_hub.__version__ == runtime.JOB_HUB_VERSION


def test_job_hub_download_signatures(job_hub: Any) -> None:
    snapshot = inspect.signature(job_hub.snapshot_download).parameters
    assert {"repo_id", "revision", "token", "cache_dir", "repo_type", "local_dir"} <= set(snapshot)
    download = inspect.signature(job_hub.hf_hub_download).parameters
    assert {"repo_id", "filename", "revision", "repo_type", "token", "local_dir", "cache_dir"} <= set(
        download
    )
    model_info = inspect.signature(job_hub.HfApi.model_info).parameters
    assert {"repo_id", "revision", "token"} <= set(model_info)
    assert "token" in inspect.signature(job_hub.HfApi).parameters
    fields = set(getattr(job_hub.ModelInfo, "__dataclass_fields__", {}))
    assert {"private", "sha"} <= fields
