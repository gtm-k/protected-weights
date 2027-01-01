"""Direct tests of the kept ``hf32_source.audit_pinned_files`` (P1b repair 1, review finding B1).

Brought over from the retired ``tests/hf32/test_inputs.py`` at ``d011a5b``: the five tests that
call ``audit_pinned_files`` directly. Changes from the originals:
- every refusal asserts the exact exception type, message, check and shard (was a bare
  ``pytest.raises(HF32Error)``);
- the wrong-size test traps ``Path.open``, ``builtins.open``, ``io.open`` and ``os.open`` (was
  ``Path.open`` only), and a new control test shows the same trap fires when the size is right;
- the path-type test runs under the same trap, and its directory case pins the directory's own
  size, so only the regular-file check can refuse it before an open.
The retired ``hf32_inputs`` dataset wrappers are not covered here. These fixtures are opaque
bytes, not dataset rows.
"""

from __future__ import annotations

import builtins
import hashlib
import io
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

from quantlab.hf32_contract import Check, ErrorCode, HF32Error


def _assert_refused(
    caught: pytest.ExceptionInfo[HF32Error], *, check: Check, shard_id: str | None
) -> None:
    error = caught.value
    assert type(error) is HF32Error
    assert str(error) == "INTEGRITY"
    assert error.code is ErrorCode.INTEGRITY
    assert error.check is check
    assert error.shard_id == shard_id


class OpenTrapped(AssertionError):
    """An input file was opened while the trap was active."""


@contextmanager
def _no_open(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Fail on any file open, through every route the standard library offers."""

    def trapped(*args: object, **kwargs: object) -> object:
        raise OpenTrapped("input opened before rejection")

    with monkeypatch.context() as patch:
        for owner, name in ((Path, "open"), (builtins, "open"), (io, "open"), (os, "open")):
            patch.setattr(owner, name, trapped)
        yield


def test_file_audit_checks_real_sha_and_git_blob_framing(tmp_path: Path) -> None:
    from quantlab.hf32_source import audit_pinned_files

    raw = b"opaque-test-bytes\0"
    (tmp_path / "test.parquet").write_bytes(raw)
    git = hashlib.sha1(b"blob 18\0" + raw).hexdigest()
    pin = {"path": "test.parquet", "nbytes": len(raw), "sha256": None, "git_blob_oid": git}
    observed = audit_pinned_files(tmp_path, [pin])
    assert observed[0].sha256 == hashlib.sha256(raw).hexdigest()
    for changed, check, shard in (
        ({**pin, "nbytes": True}, Check.SOURCE_FILE, "test.parquet"),
        ({**pin, "git_blob_oid": "0" * 40}, Check.SOURCE_FILE, "test.parquet"),
        ({**pin, "sha256": "0" * 64}, Check.SOURCE_FILE, "test.parquet"),
        ({**pin, "path": "../test.parquet"}, Check.SCHEMA, None),
    ):
        with pytest.raises(HF32Error) as caught:
            audit_pinned_files(tmp_path, [changed])
        _assert_refused(caught, check=check, shard_id=shard)


def test_file_audit_rejects_hash_swaps_and_ignores_unlisted_files(tmp_path: Path) -> None:
    from quantlab.hf32_source import audit_pinned_files

    path = tmp_path / "one"
    path.write_bytes(b"a")
    pin = {
        "path": "one",
        "nbytes": 1,
        "git_blob_oid": "0" * 40,
        "sha256": hashlib.sha256(b"b").hexdigest(),
    }
    with pytest.raises(HF32Error) as caught:
        audit_pinned_files(tmp_path, [pin])
    _assert_refused(caught, check=Check.SOURCE_FILE, shard_id="one")
    pin["sha256"] = hashlib.sha256(b"a").hexdigest()
    (tmp_path / "unlisted").write_bytes(b"")
    assert [row.path for row in audit_pinned_files(tmp_path, [pin])] == ["one"]


@pytest.mark.parametrize("entry", ["train.parquet", "cache/opaque.bin"])
def test_input_audit_never_opens_unlisted_train_or_cache_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, entry: str
) -> None:
    from quantlab.hf32_source import audit_pinned_files, file_digests

    allowed = {tmp_path / "validation.parquet", tmp_path / "test.parquet"}
    pins = []
    for path in allowed:
        path.write_bytes(b"opaque")
        size, sha, oid = file_digests(path)
        pins.append({"path": path.name, "nbytes": size, "sha256": sha, "git_blob_oid": oid})
    unlisted = tmp_path / entry
    unlisted.parent.mkdir(parents=True, exist_ok=True)
    unlisted.write_bytes(b"NEVER-READ-THIS-SYNTHETIC-FILE")
    original = Path.open
    opened: list[Path] = []

    def traced(self: Path, *args: object, **kwargs: object) -> object:
        assert self in allowed, "unlisted input file opened"
        opened.append(self)
        return original(self, *args, **kwargs)  # type: ignore[call-overload]

    monkeypatch.setattr(Path, "open", traced)
    result = audit_pinned_files(tmp_path, pins)
    assert {row.path for row in result} == {"validation.parquet", "test.parquet"}
    assert set(opened) == allowed


def test_input_audit_rejects_wrong_size_before_opening(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from quantlab.hf32_source import audit_pinned_files

    (tmp_path / "known").write_bytes(b"oversized")
    pin = {"path": "known", "nbytes": 1, "sha256": "0" * 64, "git_blob_oid": "0" * 40}
    with _no_open(monkeypatch), pytest.raises(HF32Error) as caught:
        audit_pinned_files(tmp_path, [pin])
    _assert_refused(caught, check=Check.SOURCE_FILE, shard_id="known")


def test_open_trap_fires_when_the_size_is_right(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Control for the test above: with the right size the audit opens the file, and the trap
    catches that open, so the wrong-size refusal really happened before any open."""
    from quantlab.hf32_source import audit_pinned_files

    raw = b"oversized"
    (tmp_path / "known").write_bytes(raw)
    pin = {"path": "known", "nbytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest(),
           "git_blob_oid": "0" * 40}
    with _no_open(monkeypatch), pytest.raises(OpenTrapped, match="input opened before rejection"):
        audit_pinned_files(tmp_path, [pin])
    assert audit_pinned_files(tmp_path, [pin])[0].path == "known"


@pytest.mark.parametrize("kind", ["missing", "directory", "hardlink"])
def test_input_audit_keeps_declared_path_type_and_link_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    from quantlab.hf32_source import audit_pinned_files

    path = tmp_path / "known"
    path.write_bytes(b"opaque")
    pin: dict[str, object] = {"path": "known", "nbytes": 6,
                              "sha256": hashlib.sha256(b"opaque").hexdigest(),
                              "git_blob_oid": "0" * 40}
    if kind == "hardlink":
        os.link(path, tmp_path / "unlisted-alias")
    else:
        path.unlink()
        if kind == "directory":
            path.mkdir()
            # A matching size leaves the type check as the only refusal before an open.
            pin["nbytes"] = path.lstat().st_size
    with _no_open(monkeypatch), pytest.raises(HF32Error) as caught:
        audit_pinned_files(tmp_path, [pin])
    _assert_refused(caught, check=Check.SOURCE_FILE, shard_id="known")
