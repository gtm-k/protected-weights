"""The committed HQQ vendor export, its inventory and the tree comparison it relies on.

Decision log "Vendor export" (PLAN.md): ``scripts/export_vendor.py`` writes
``vendor/hqq-0.2.8.post1/`` from ``artifacts/environment/comparison-deps/`` without bytecode or
``direct_url.json``; ``scripts/gen_hqq_deps.py`` writes ``cloudrun/hqq-deps.json`` from it.
Tests that read the real source skip only when the artifacts root is absent
(set ``QUANTLAB_ARTIFACTS_ROOT``).
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from quantlab.hf32_contract import FileRecord, HF32Error
from quantlab.hf32_hqq import verify_dependencies
from scripts.export_vendor import (
    ExportError,
    excluded,
    export,
    regular_files,
    tree_differences,
)
from scripts.gen_hqq_deps import records, render

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "vendor" / "hqq-0.2.8.post1"
DEPS_JSON = ROOT / "cloudrun" / "hqq-deps.json"
ARTIFACTS = Path(os.environ.get("QUANTLAB_ARTIFACTS_ROOT", str(ROOT / "artifacts")))
SOURCE = ARTIFACTS / "environment" / "comparison-deps"
real_source = pytest.mark.skipif(
    not ARTIFACTS.is_dir(), reason="artifacts root absent (set QUANTLAB_ARTIFACTS_ROOT)"
)


@pytest.fixture(autouse=True)
def _no_bytecode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")


def _copy_tree(source: Path, dest: Path) -> Path:
    for relative in regular_files(source):
        target = dest / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((source / relative).read_bytes())
    return dest


def _source_difference(source: Path, exported: Path) -> list[str]:
    """Problems with ``source − export`` and the shared files; empty when the export is right."""
    problems: list[str] = []
    source_files, export_files = set(regular_files(source)), set(regular_files(exported))
    problems += [f"not in source: {path}" for path in sorted(export_files - source_files)]
    for path in sorted(source_files - export_files):
        parts = path.split("/")
        bytecode = "__pycache__" in parts or path.endswith(".pyc")
        install_record = (
            len(parts) == 2 and parts[0].endswith(".dist-info") and parts[1] == "direct_url.json"
        )
        if not (bytecode or install_record):
            problems.append(f"left out but not bytecode or direct_url.json: {path}")
    for path in sorted(source_files & export_files):
        if hashlib.sha256((source / path).read_bytes()).hexdigest() != hashlib.sha256(
            (exported / path).read_bytes()
        ).hexdigest():
            problems.append(f"sha256 differs: {path}")
    return problems


# --- real source -------------------------------------------------------------------------


@real_source
def test_export_rerun_is_byte_equal_to_the_committed_tree(tmp_path: Path) -> None:
    fresh = tmp_path / "export"
    kept = export(SOURCE, fresh)
    assert tree_differences(fresh, VENDOR) == []
    assert kept == regular_files(VENDOR)


@real_source
def test_source_minus_export_is_exactly_bytecode_and_direct_url() -> None:
    assert _source_difference(SOURCE, VENDOR) == []
    left_out = sorted(set(regular_files(SOURCE)) - set(regular_files(VENDOR)))
    assert left_out == [path for path in regular_files(SOURCE) if excluded(path)]
    assert sum(path.endswith(".pyc") for path in left_out) == 8
    assert [path for path in left_out if not path.endswith(".pyc")] == [
        "hqq-0.2.8.post1.dist-info/direct_url.json"
    ]


@real_source
def test_source_difference_refuses_one_changed_source_byte(tmp_path: Path) -> None:
    source = _copy_tree(SOURCE, tmp_path / "source")
    path = source / "hqq/core/quantize.py"
    raw = path.read_bytes()
    path.write_bytes(raw[:100] + bytes([raw[100] ^ 1]) + raw[101:])
    assert _source_difference(source, VENDOR) == ["sha256 differs: hqq/core/quantize.py"]


# --- committed export --------------------------------------------------------------------


def test_committed_export_holds_no_excluded_file() -> None:
    files = regular_files(VENDOR)
    assert len(files) == 89
    assert not [path for path in files if excluded(path)]
    assert ".lock" in files and "hqq-0.2.8.post1.dist-info/METADATA" in files


def test_hqq_deps_json_is_generated_from_the_export() -> None:
    assert render(records(VENDOR)) == DEPS_JSON.read_bytes()


def _deps_records() -> tuple[FileRecord, ...]:
    rows = json.loads(DEPS_JSON.read_bytes())
    assert [list(row) for row in rows] == [["path", "nbytes", "sha256"]] * len(rows)
    return tuple(FileRecord(row["path"], row["nbytes"], row["sha256"]) for row in rows)


def test_verify_dependencies_accepts_the_export_with_hqq_deps_records() -> None:
    expected = _deps_records()
    assert len(expected) == 89
    verify_dependencies(VENDOR, expected)


def test_verify_dependencies_control_refuses_a_changed_copy(tmp_path: Path) -> None:
    copy = _copy_tree(VENDOR, tmp_path / "vendor")
    verify_dependencies(copy, _deps_records())
    path = copy / "hqq/core/bitpack.py"
    raw = path.read_bytes()
    path.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    with pytest.raises(HF32Error) as refused:
        verify_dependencies(copy, _deps_records())
    assert refused.value.code.value == "FREEZE_MISMATCH"


def test_vendor_tree_is_binary_in_git_and_committed_byte_for_byte() -> None:
    probe = "vendor/hqq-0.2.8.post1/hqq-0.2.8.post1.dist-info/METADATA"
    attributes = subprocess.run(
        ["git", "-C", str(ROOT), "check-attr", "binary", "text", "diff", "--", probe],
        capture_output=True, text=True, check=True,
    ).stdout.splitlines()
    assert attributes == [f"{probe}: binary: set", f"{probe}: text: unset",
                          f"{probe}: diff: unset"]
    listed = subprocess.run(
        ["git", "-C", str(ROOT), "ls-files", "-s", "--", "vendor/hqq-0.2.8.post1"],
        capture_output=True, text=True, check=True,
    ).stdout.splitlines()
    index = {line.split("\t", 1)[1]: line.split()[1] for line in listed}
    expected = {}
    for relative in regular_files(VENDOR):
        raw = (VENDOR / relative).read_bytes()
        oid = hashlib.sha1(b"blob %d\0" % len(raw) + raw, usedforsecurity=False).hexdigest()
        expected["vendor/hqq-0.2.8.post1/" + relative] = oid
    assert index == expected
    # METADATA keeps its CRLF bytes, which a text conversion would have changed.
    assert b"\r\n" in (VENDOR / "hqq-0.2.8.post1.dist-info/METADATA").read_bytes()


# --- the comparison and the export on synthetic trees -----------------------------------


@pytest.mark.parametrize("change", ["none", "changed-byte", "missing-file", "extra-file"])
def test_tree_comparison_detects_each_change(tmp_path: Path, change: str) -> None:
    copy = _copy_tree(VENDOR, tmp_path / "copy")
    if change == "changed-byte":
        path = copy / "termcolor/termcolor.py"
        raw = path.read_bytes()
        path.write_bytes(raw[:10] + bytes([raw[10] ^ 1]) + raw[11:])
    elif change == "missing-file":
        (copy / "einops/py.typed").unlink()
    elif change == "extra-file":
        (copy / "hqq/extra.txt").write_bytes(b"")
    expected = {
        "none": [],
        "changed-byte": ["content differs: termcolor/termcolor.py"],
        "missing-file": ["missing: einops/py.typed"],
        "extra-file": ["extra: hqq/extra.txt"],
    }[change]
    assert tree_differences(copy, VENDOR) == expected


@pytest.mark.parametrize("bytecode", ["unset", "set"])
def test_imports_without_pythondontwritebytecode_turn_the_comparison_red(
    tmp_path: Path, bytecode: str
) -> None:
    copy = _copy_tree(VENDOR, tmp_path / "copy")
    env = {key: value for key, value in os.environ.items()
           if key not in ("PYTHONDONTWRITEBYTECODE", "PYTHONPYCACHEPREFIX")}
    if bytecode == "set":
        env["PYTHONDONTWRITEBYTECODE"] = "1"
    # No -B, -E or -I: the child must honour (or lack) the environment variable.
    result = subprocess.run(
        [sys.executable, "-c", "import sys; sys.path.insert(0, sys.argv[1]); import termcolor",
         str(copy)],
        env=env, capture_output=True, text=True, timeout=120, check=False,
    )
    assert result.returncode == 0, result.stderr
    differences = tree_differences(copy, VENDOR)
    if bytecode == "set":
        assert differences == []
    else:
        assert differences
        assert all(line.startswith("extra: termcolor/__pycache__/") for line in differences)


def _synthetic_source(root: Path) -> Path:
    files = {
        ".lock": b"",
        "pkg/__init__.py": b"VALUE = 1\r\n",  # CRLF must survive the copy
        "pkg/__pycache__/__init__.cpython-311.pyc": b"\x00bytecode",
        "pkg/stray.pyc": b"\x00bytecode",
        "pkg/data/direct_url.json": b"{}",  # not under *.dist-info: kept
        "pkg-1.0.dist-info/METADATA": b"Name: pkg\r\n",
        "pkg-1.0.dist-info/direct_url.json": b'{"url": "file:///somewhere"}',
    }
    for relative, raw in files.items():
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        (root / relative).write_bytes(raw)
    return root


def test_export_keeps_every_byte_except_bytecode_and_install_records(tmp_path: Path) -> None:
    source = _synthetic_source(tmp_path / "source")
    kept = export(source, tmp_path / "dest")
    assert kept == [".lock", "pkg-1.0.dist-info/METADATA", "pkg/__init__.py",
                    "pkg/data/direct_url.json"]
    assert regular_files(tmp_path / "dest") == kept
    for relative in kept:
        assert (tmp_path / "dest" / relative).read_bytes() == (source / relative).read_bytes()


def test_export_refuses_an_existing_destination(tmp_path: Path) -> None:
    source = _synthetic_source(tmp_path / "source")
    (tmp_path / "dest").mkdir()
    with pytest.raises(ExportError, match="destination already exists: dest"):
        export(source, tmp_path / "dest")


def test_gen_hqq_deps_refuses_a_tree_with_bytecode(tmp_path: Path) -> None:
    copy = _copy_tree(VENDOR, tmp_path / "copy")
    (copy / "hqq/__pycache__").mkdir()
    (copy / "hqq/__pycache__/__init__.cpython-311.pyc").write_bytes(b"\x00")
    with pytest.raises(ExportError, match=r"excluded file present\): hqq/__pycache__/"):
        records(copy)


def test_export_runs_as_a_module(tmp_path: Path) -> None:
    source = _synthetic_source(tmp_path / "source")
    result = subprocess.run(
        [sys.executable, "-B", "-m", "scripts.export_vendor", "--source", str(source),
         "--dest", str(tmp_path / "dest")],
        cwd=ROOT, capture_output=True, text=True, timeout=120, check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith("exported 4 files, ")
    export(source, tmp_path / "again")
    assert tree_differences(tmp_path / "dest", tmp_path / "again") == []
