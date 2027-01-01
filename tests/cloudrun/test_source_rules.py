"""Shared rules over every ``cloudrun`` source file (PLAN.md, "Shared rules for every phase").

- Paths enter by argument: no absolute path, drive letter or ``sys.platform`` branch.
- No catch-and-reclassify: the one allowed ``try`` is a ``finally`` without handlers.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

from tests.cloudrun.support import PACKAGE_ROOT

SOURCES = sorted(PACKAGE_ROOT.rglob("*.py"))
ABSOLUTE = re.compile(r"^(?:[A-Za-z]:[\\/]|[A-Za-z]:$|\\\\|/[A-Za-z0-9._~-])")
PLATFORM_ATTRIBUTES = {("sys", "platform"), ("os", "name"), ("platform", "system")}


def _id(path: Path) -> str:
    return path.relative_to(PACKAGE_ROOT).as_posix()


@pytest.mark.parametrize("path", SOURCES, ids=_id)
def test_no_absolute_path_or_drive_letter_constant(path: Path) -> None:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found = [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and "\n" not in node.value
        and ABSOLUTE.match(node.value)
    ]
    assert found == []


@pytest.mark.parametrize("path", SOURCES, ids=_id)
def test_no_platform_branch(path: Path) -> None:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found = [
        (node.value.id, node.attr)
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and (node.value.id, node.attr) in PLATFORM_ATTRIBUTES
    ]
    assert found == []


@pytest.mark.parametrize("path", SOURCES, ids=_id)
def test_only_try_finally(path: Path) -> None:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    tries = [node for node in ast.walk(tree) if isinstance(node, ast.Try | ast.TryStar)]
    assert [node.lineno for node in tries if node.handlers or node.orelse] == []


def test_rule_detects_planted_violations() -> None:
    planted = (
        "import sys\n"
        "P = '" + "C" + ":" + "/x'\n"
        "Q = '/" + "tmp/x'\n"
        "if sys.platform == 'win32':\n"
        "    pass\n"
        "try:\n"
        "    pass\n"
        "except ValueError:\n"
        "    pass\n"
    )
    tree = ast.parse(planted)
    constants = [
        n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)
    ]
    assert [value for value in constants if ABSOLUTE.match(value)] == ["C" + ":" + "/x", "/tmp/x"]
    assert any(
        isinstance(n, ast.Attribute) and n.attr == "platform" for n in ast.walk(tree)
    )
    assert any(isinstance(n, ast.Try) and n.handlers for n in ast.walk(tree))


def test_sources_were_found() -> None:
    names = {_id(path) for path in SOURCES}
    assert {"cli.py", "status.py", "bootstrap.py", "archive.py", "scrub.py"} <= names
