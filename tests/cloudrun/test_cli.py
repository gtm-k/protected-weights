"""``python -m cloudrun`` command layout, unimplemented handlers and lazy imports."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from cloudrun import cli
from tests.cloudrun.support import run_python


@pytest.mark.parametrize("command", ["encode", "probe", "plumbing"])
@pytest.mark.parametrize("value", ["", "a/b", "a\\b", "a b", "a" * 65, "x\n"])
def test_run_id_is_validated_at_parse_time(command: str, value: str) -> None:
    vectors = {
        "encode": ["encode", "--arm", "original", "--profile", "qwen3-0.6b", "--dev", "--out", "out"],
        "probe": ["probe", "--arm", "magnitude", "--profile", "qwen3-0.6b", "--out", "out",
                  "--inputs", "model=m", "--configuration", "thread:1:60", "--shared", "a", "b", "c", "d"],
        "plumbing": ["plumbing", "--check", "basic", "--flavor", "cpu-basic", "--out", "out",
                     "--own-prefix", "mount"],
    }
    refused = False
    try:
        cli.build_parser().parse_args([*vectors[command], "--run-id", value])
    except SystemExit as error:
        refused = error.code == 2
    assert refused, "unsafe run id must be refused by every parser"


def test_validate_chain_requires_run_id_before_work() -> None:
    args = ["encode", "validate", "decode", "--arm", "original", "--profile", "qwen3-0.6b",
            "--dev", "--out", "out", "--inputs", "model=missing"]
    refused = False
    try:
        cli.build_parser().parse_args(args)
    except SystemExit as error:
        refused = error.code == 2
    assert refused, "validation producer needs run id before any work"
    parsed = cli.build_parser().parse_args([*args, "--run-id", "a_Z-9.0"])
    assert parsed.run_id == "a_Z-9.0"


def test_plumbing_new_flags_are_optional() -> None:
    vector = ["plumbing", "--check", "basic", "--run-id", "r", "--flavor", "cpu-basic",
              "--out", "out", "--own-prefix", "mount"]
    plain = None
    try:
        plain = cli.build_parser().parse_args(vector)
    except SystemExit:
        pass
    assert plain is not None, "plumbing launcher arguments remain accepted"
    assert plain.cgroup_root is None and plain.no_inputs is False
    opted = cli.build_parser().parse_args([*vector, "--cgroup-root", "controller", "--no-inputs"])
    assert str(opted.cgroup_root) == "controller" and opted.no_inputs is True

EXPECTED_COMMANDS = (
    "plumbing",
    "encode",
    "validate",
    "decode",
    "publish",
    "score",
    "probe",
    "oracle-compare",
    "pull",
    "upload",
    "launch",
    "scrub",
)
IMPLEMENTED = ("plumbing", "encode", "validate", "decode", "publish", "score", "probe", "scrub",
               "oracle-compare", "pull", "upload", "launch")

# Runs `python -m cloudrun <args>` in a fresh interpreter with huggingface_hub, the launcher
# package and scrub made unimportable, then reports which watched modules were loaded.
_BLOCKED_RUN = """
import json, runpy, sys
BLOCKED = ("huggingface_hub", "cloudrun.launcher", "cloudrun.scrub")
class Blocker:
    def find_spec(self, name, path=None, target=None):
        if any(name == b or name.startswith(b + ".") for b in BLOCKED):
            raise ImportError("blocked for this test: " + name)
        return None
sys.meta_path.insert(0, Blocker())
sys.argv = ["cloudrun", *json.loads(sys.argv[1])]
code = 0
try:
    runpy.run_module("cloudrun", run_name="__main__", alter_sys=True)
except SystemExit as stop:
    code = stop.code
watched = ("huggingface_hub", "cloudrun.launcher", "cloudrun.scrub", "torch", "numpy", "quantlab")
loaded = sorted(n for n in sys.modules if any(n == w or n.startswith(w + ".") for w in watched))
print("RESULT " + json.dumps({"code": code, "loaded": loaded}))
"""


def _blocked(*args: str) -> dict[str, object]:
    result = run_python("-c", _BLOCKED_RUN, json.dumps(list(args)))
    lines = [line for line in result.stdout.splitlines() if line.startswith("RESULT ")]
    assert lines, result.stdout + result.stderr
    parsed: dict[str, object] = json.loads(lines[-1][len("RESULT ") :])
    return parsed


def test_help_lists_every_command() -> None:
    result = run_python("-m", "cloudrun", "--help")
    assert result.returncode == 0, result.stderr
    for name in EXPECTED_COMMANDS:
        assert name in result.stdout
    assert [name for name, _ in cli.COMMANDS] == list(EXPECTED_COMMANDS)


def test_score_help_works() -> None:
    result = run_python("-m", "cloudrun", "score", "--help")
    assert result.returncode == 0, result.stderr
    assert "usage: python -m cloudrun score" in result.stdout


def test_unknown_command_is_a_usage_error() -> None:
    result = run_python("-m", "cloudrun", "no-such-command")
    assert result.returncode == 2
    assert "invalid choice" in result.stderr


@pytest.mark.parametrize(
    "args",
    [("--help",), ("score", "--help"), ("plumbing", "--help"), ("encode", "--help"),
     ("probe", "--help"), ("oracle-compare", "--help")],
)
def test_help_needs_no_hub_no_launcher_and_no_scrub(args: tuple[str, ...]) -> None:
    result = _blocked(*args)
    assert result == {"code": 0, "loaded": []}


@pytest.mark.parametrize("name", ["score"])
def test_handlers_import_nothing_heavy(name: str) -> None:
    result = _blocked(name)
    assert result == {"code": 2, "loaded": []}


@pytest.mark.parametrize("name", ["pull", "upload", "launch"])
def test_launcher_dispatch_forwards_argv_lazily(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[list[str]] = []

    def handler(argv: list[str]) -> int:
        calls.append(list(argv))
        return 17

    monkeypatch.setitem(
        sys.modules, f"cloudrun.launcher.{name}", SimpleNamespace(main=handler)
    )
    assert cli.main([name, "--sentinel"]) == 17
    assert calls == [["--sentinel"]]


@pytest.mark.parametrize("name", ["pull", "upload", "launch"])
def test_launcher_help_needs_no_hub_sdk(name: str) -> None:
    code = (
        "import sys; sys.modules['huggingface_hub'] = None; "
        "from cloudrun.cli import main; "
        f"main([{name!r}, '--help'])"
    )
    result = run_python("-B", "-c", code)
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout


def test_scrub_is_imported_only_by_its_handler() -> None:
    result = run_python("-c", _BLOCKED_RUN, json.dumps(["scrub", "--check", __file__]))
    assert result.returncode != 0
    assert "ImportError: blocked for this test: cloudrun.scrub" in result.stderr


def test_installed_hub_is_below_launcher_version_in_job_environment() -> None:
    """In the job environment huggingface_hub is 0.34.4, below the launcher's >= 1.8."""
    hub = pytest.importorskip("huggingface_hub")
    major, minor = (int(part) for part in hub.__version__.split(".")[:2])
    if (major, minor) >= (1, 8):
        pytest.skip("launcher environment: huggingface_hub >= 1.8 is installed")
    result = run_python("-m", "cloudrun", "score", "--help")
    assert result.returncode == 0, result.stderr


def test_entry_point_sets_no_bytecode() -> None:
    code = (
        "import os, runpy, sys\n"
        "sys.argv = ['cloudrun', '--help']\n"
        "try:\n"
        "    runpy.run_module('cloudrun', run_name='__main__', alter_sys=True)\n"
        "except SystemExit:\n"
        "    pass\n"
        "print('FLAGS', sys.dont_write_bytecode, os.environ.get('PYTHONDONTWRITEBYTECODE'))\n"
    )
    env = dict(os.environ)
    env.pop("PYTHONDONTWRITEBYTECODE", None)
    result = run_python("-c", code, env=env)
    assert "FLAGS True 1" in result.stdout, result.stdout + result.stderr


def test_oracle_compare_requires_explicit_out(tmp_path: Path) -> None:
    from cloudrun import cli

    vector = ["oracle-compare", "--run-folder", str(tmp_path), "--oracle", str(tmp_path / "oracle.json"),
              "--artifacts-root", str(tmp_path), "--model", str(tmp_path), "--hqq4-repeat", str(tmp_path),
              "--ppl-relative-tolerance", "0.001", "--arc-disagreements-max", "4"]
    refused = False
    try:
        cli.build_parser().parse_args(vector)
    except SystemExit as error:
        refused = error.code == 2
    assert refused, "oracle comparison must require an explicit output file"
    assert cli.build_parser().parse_args([*vector, "--out", str(tmp_path / "new.json")]).out == tmp_path / "new.json"
