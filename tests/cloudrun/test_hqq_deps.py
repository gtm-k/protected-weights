"""``cloudrun/hqq-deps.json``: pinned in ``runtime.py``, accepted on the export, failing fixtures.

The records list every file of the committed export ``vendor/hqq-0.2.8.post1/`` (P1b). A job
verifies the vendored tree it runs with ``quantlab.hf32_hqq.verify_dependencies`` against these
records. In the WSL gate the copy below lands on Linux-local disk (``--basetemp``), which is the
tree as unpacked on Linux.
"""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

import pytest

from cloudrun import runtime
from quantlab.hf32_contract import Check, ErrorCode, FileRecord, HF32Error
from quantlab.hf32_hqq import verify_dependencies
from tests.cloudrun.support import REPO_ROOT

DEPS = REPO_ROOT / runtime.HQQ_DEPS
VENDOR = REPO_ROOT / runtime.VENDOR_DIR


def records(path: Path = DEPS) -> tuple[FileRecord, ...]:
    return tuple(
        FileRecord(str(row["path"]), int(str(row["nbytes"])), str(row["sha256"]))
        for row in runtime.read_hqq_deps(path)
    )


def refused(call: object) -> None:
    with pytest.raises(HF32Error) as caught:
        call()  # type: ignore[operator]
    assert (caught.value.code, caught.value.check) == (ErrorCode.FREEZE_MISMATCH, Check.RUNTIME)
    assert str(caught.value) == ErrorCode.FREEZE_MISMATCH.value


def test_hqq_deps_sha256_is_pinned_in_runtime() -> None:
    assert hashlib.sha256(DEPS.read_bytes()).hexdigest() == runtime.HQQ_DEPS_SHA256
    rows = records()
    assert len(rows) == 89
    assert [row.path for row in rows] == sorted(row.path for row in rows)
    assert not any(row.path.endswith(".pyc") or "__pycache__" in row.path for row in rows)


def test_a_changed_hqq_deps_file_is_refused(tmp_path: Path) -> None:
    copy = tmp_path / "hqq-deps.json"
    raw = bytearray(DEPS.read_bytes())
    raw[-3] ^= 1
    copy.write_bytes(bytes(raw))
    with pytest.raises(runtime.DependencyPinMismatch, match="SHA-256 differs from the pinned"):
        runtime.read_hqq_deps(copy)


def test_verify_dependencies_accepts_the_committed_export() -> None:
    verify_dependencies(VENDOR, records())


def test_verify_dependencies_accepts_the_tree_as_unpacked(tmp_path: Path) -> None:
    unpacked = tmp_path / "vendor"
    shutil.copytree(VENDOR, unpacked)
    verify_dependencies(unpacked, records())


@pytest.fixture
def unpacked(tmp_path: Path) -> Path:
    tree = tmp_path / "vendor"
    shutil.copytree(VENDOR, tree)
    verify_dependencies(tree, records())  # control: the copy passes before the change
    return tree


def test_a_one_byte_change_is_refused(unpacked: Path) -> None:
    target = unpacked / "hqq" / "core" / "quantize.py"
    raw = bytearray(target.read_bytes())
    raw[100] ^= 1
    target.write_bytes(bytes(raw))
    refused(lambda: verify_dependencies(unpacked, records()))


def test_an_extra_file_is_refused(unpacked: Path) -> None:
    (unpacked / "hqq" / "core" / "extra.py").write_bytes(b"x = 1\n")
    refused(lambda: verify_dependencies(unpacked, records()))


def test_a_missing_file_is_refused(unpacked: Path) -> None:
    (unpacked / "hqq" / "core" / "bitpack.py").unlink()
    refused(lambda: verify_dependencies(unpacked, records()))


def test_an_extra_bytecode_cache_is_ignored_by_the_runtime_check(unpacked: Path) -> None:
    """``verify_dependencies`` skips unlisted ``__pycache__/*.pyc`` (it never imports them); the
    vendor byte-equality test after the stages (``test_stages.py``) is what refuses them."""
    cache = unpacked / "hqq" / "core" / "__pycache__"
    cache.mkdir()
    (cache / "quantize.cpython-311.pyc").write_bytes(b"\0" * 16)
    verify_dependencies(unpacked, records())
