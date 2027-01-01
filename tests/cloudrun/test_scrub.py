"""Scrub pattern table (minimal P1 version) and ``scrub --check``."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

from cloudrun import cli, scrub
from tests.cloudrun.support import PACKAGE_ROOT

# Fixtures are assembled from fragments too, so this test file never matches the table itself.
_D = "C" + ":"
_U = "Us" + "ers"
_NAME = "gow" + "th"
_TOKEN = "h" + "f_" + "AbCdEfGhIjKlMnOpQrStUvWxYz01234567"

POSITIVE: tuple[tuple[str, str], ...] = (
    ("hf-token", f"export X={_TOKEN}"),
    ("hf-token", f"value {_TOKEN.upper()}"),
    ("authorization-header", "Authoriz" + "ation: something"),
    ("authorization-header", "authoriz" + "ation:x"),
    ("bearer", "Bear" + "er abc"),
    ("bearer", "BEAR" + "ER abc"),
    ("token-assignment", "tok" + 'en="abc123"'),
    ("token-assignment", "tok" + "en = 'abc123'"),
    ("token-assignment", "TOK" + 'EN="abc"'),
    ("windows-user-path", _D + "/" + _U + "/someone/file"),
    ("windows-user-path", _D + "\\" + _U + "\\someone\\file"),
    ("windows-user-path", '{"p": "' + _D + "\\\\" + _U + '\\\\someone"}'),
    ("windows-user-path", _D.lower() + "/" + _U.lower() + "/someone"),
    ("wsl-user-path", "/" + "mnt/c/" + _U + "/someone"),
    ("wsl-user-path", "/" + "MNT/C/" + _U.upper() + "/someone"),
    ("username", "home of " + _NAME),
    ("username", _NAME.upper()),
)

NEGATIVE: tuple[str, ...] = (
    "from huggingface_hub import hf_hub_download",
    "os.environ['HF_TOKEN']",
    "HF_HUB_ENABLE_HF_TRANSFER=1",
    "hf32_codec.KERNEL_HASHES",
    "tok" + "en=token",
    "tok" + 'en=""',
    "bearer",
    _D + "/Windows/System32",
    "/" + "mnt/d/data",
    "/tmp/cloudrun",
)


@pytest.mark.parametrize(("name", "text"), POSITIVE)
def test_each_pattern_form_matches(name: str, text: str) -> None:
    assert name in {hit.pattern for hit in scrub.findings(text)}


@pytest.mark.parametrize("text", NEGATIVE)
def test_ordinary_identifiers_do_not_match(text: str) -> None:
    assert scrub.findings(text) == []


def test_every_pattern_has_a_positive_fixture() -> None:
    assert {name for name, _ in scrub.PATTERNS} == {name for name, _ in POSITIVE}


def test_patterns_are_case_insensitive() -> None:
    assert all(pattern.flags & re.IGNORECASE for _, pattern in scrub.PATTERNS)


def test_findings_report_line_and_column() -> None:
    text = "clean line\nprefix " + "Bear" + "er abc\n"
    assert scrub.findings(text) == [scrub.Finding(pattern="bearer", line=2, column=8)]


def test_scrub_module_does_not_match_its_own_table() -> None:
    text = (PACKAGE_ROOT / "scrub.py").read_text(encoding="utf-8")
    assert scrub.findings(text) == []


def test_scrub_module_has_no_constant_starting_with_a_drive_or_user_path() -> None:
    tree = ast.parse((PACKAGE_ROOT / "scrub.py").read_text(encoding="utf-8"))
    constants = [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    ]
    assert not [
        value
        for value in constants
        if re.match(r"[A-Za-z]:|/Users/|/home/|/mnt/|\\\\", value)
    ]


def test_literal_pattern_copied_into_another_file_is_found(tmp_path: Path) -> None:
    copied = tmp_path / "copied.py"
    copied.write_text("PATH = '" + _D + "/" + _U + "/x'\n", encoding="utf-8")
    assert [hit.pattern for hit in scrub.findings(copied.read_text(encoding="utf-8"))] == [
        "windows-user-path"
    ]


def test_check_cli_reports_without_matched_text(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    clean = tmp_path / "clean.log"
    dirty = tmp_path / "dirty.log"
    clean.write_text("all good\n", encoding="utf-8")
    dirty.write_text(f"ok\nleak {_TOKEN}\n", encoding="utf-8")
    assert cli.main(["scrub", "--check", str(clean), str(dirty)]) == 1
    output = capsys.readouterr().out
    assert "[2] 2:6: hf-token" in output
    assert _TOKEN not in output
    assert str(tmp_path) not in output


def test_check_cli_never_prints_a_secret_file_name(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    secret_name = "h" + "f_" + "FileNameSecretToken0123456789abcdef"
    named = tmp_path / f"{secret_name}.log"
    named.write_text("line\nprefix " + "Bear" + "er abc\n", encoding="utf-8")
    assert cli.main(["scrub", "--check", str(named)]) == 1
    captured = capsys.readouterr()
    assert "[1] 2:8: bearer" in captured.out
    assert secret_name not in captured.out
    assert secret_name not in captured.err


def test_check_cli_clean_files_exit_zero(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    clean = tmp_path / "clean.log"
    clean.write_text("all good\n", encoding="utf-8")
    assert cli.main(["scrub", "--check", str(clean)]) == 0
    assert "scrub: clean (1 file(s))" in capsys.readouterr().out


def test_check_requires_files() -> None:
    with pytest.raises(SystemExit) as raised:
        cli.main(["scrub"])
    assert raised.value.code == 2


def test_process_executor_failure_log_is_scrubbed(tmp_path: Path) -> None:
    text = ('concurrent.futures.process._RemoteTraceback:\n  File "' + _D +
            '/'+ _U + '/' + _NAME + '/project/codec.py", line 123\n'
            'BrokenProcessPool: a process terminated abruptly\n'
            '  Authorization' + ': Bear' + 'er ' + _TOKEN + '\n')
    assert {"windows-user-path", "username", "authorization-header", "bearer", "hf-token"} <= {
        hit.pattern for hit in scrub.findings(text)}
    clean = scrub.redact(text)
    assert scrub.findings(clean) == []
    assert "BrokenProcessPool" in clean and _TOKEN not in clean
    path = tmp_path / "scrubbed.log"
    path.write_text(clean, encoding="utf-8")
    assert scrub.check_files([path]) == 0
