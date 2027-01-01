"""``cloudrun.publish``: copy to the mounted prefix, re-hash from the mount, refusals."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import cast

import pytest

from cloudrun import arms, publish
from cloudrun.publish import PublishRefused


def run_out(root: Path) -> Path:
    out = root / "out"
    (out / "package" / "tensors").mkdir(parents=True)
    (out / "package" / "manifest.json").write_bytes(b'{"m": 1}\n')
    (out / "package" / "tensors" / "000.safetensors").write_bytes(os.urandom(4096))
    (out / "validation-summary.json").write_bytes(b'{"v": 1}\n')
    (out / "status.jsonl").write_bytes(b'{"s": 1}\n')
    (out / "encode-progress.jsonl").write_bytes(b'{"p": 1}\n')
    (out / "dense").mkdir()
    (out / "dense" / "000.safetensors").write_bytes(b"dense")
    (out / "hqq-scratch").mkdir()
    (out / "hqq-scratch" / "0000.safetensors").write_bytes(b"scratch")
    (out / "other.txt").write_bytes(b"not on the list")
    return out


def test_publish_copies_the_listed_outputs_and_rehashes_them(tmp_path: Path) -> None:
    out, mount = run_out(tmp_path), tmp_path / "mount"
    mount.mkdir()
    record = publish.publish(out, mount, run_id="r1")
    rows = cast(list[dict[str, object]], record["files"])
    paths = [row["path"] for row in rows]
    assert paths == [
        "status.jsonl",
        "package/manifest.json",
        "package/tensors/000.safetensors",
        "validation-summary.json",
        "encode-progress.jsonl",
    ]
    for row in rows:
        raw = (mount / str(row["path"])).read_bytes()
        assert (len(raw), hashlib.sha256(raw).hexdigest()) == (row["nbytes"], row["sha256"])
    assert not (mount / "dense").exists() and not (mount / "hqq-scratch").exists()
    assert not (mount / "other.txt").exists()
    assert record["rehashed_from_mount"] is True and record["run_id"] == "r1"
    for folder in (mount, out):
        assert json.loads((folder / arms.PUBLISH_RECORD).read_bytes()) == record


def test_a_rehash_difference_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out, mount = run_out(tmp_path), tmp_path / "mount"
    mount.mkdir()
    real_copy = publish._copy

    def corrupting_copy(source: Path, target: Path) -> tuple[int, str]:
        result = real_copy(source, target)
        if target.name == "000.safetensors":
            raw = bytearray(target.read_bytes())
            raw[0] ^= 1
            target.write_bytes(bytes(raw))
        return result

    monkeypatch.setattr(publish, "_copy", corrupting_copy)
    with pytest.raises(PublishRefused, match="re-hash from the mount differs: package/tensors/000"):
        publish.publish(out, mount, run_id="r1")
    assert not (mount / arms.PUBLISH_RECORD).exists()


def test_a_prefix_is_never_overwritten(tmp_path: Path) -> None:
    out, mount = run_out(tmp_path), tmp_path / "mount"
    mount.mkdir()
    (mount / "status.jsonl").write_bytes(b"earlier")
    with pytest.raises(FileExistsError):
        publish.publish(out, mount, run_id="r1")
    assert (mount / "status.jsonl").read_bytes() == b"earlier"


@pytest.mark.parametrize("where", ["same", "inside", "outside"])
def test_out_and_mount_must_not_contain_each_other(tmp_path: Path, where: str) -> None:
    out = run_out(tmp_path)
    mount = {"same": out, "inside": out / "package", "outside": tmp_path}[where]
    with pytest.raises(PublishRefused, match="must not contain each other"):
        publish.publish(out, mount, run_id="r1")


def test_a_missing_mount_is_refused(tmp_path: Path) -> None:
    with pytest.raises(PublishRefused, match="--publish-to is not a folder"):
        publish.publish(run_out(tmp_path), tmp_path / "absent", run_id="r1")


def test_dense_is_never_published(tmp_path: Path) -> None:
    out, mount = run_out(tmp_path), tmp_path / "mount"
    mount.mkdir()
    with pytest.raises(PublishRefused, match="never published"):
        publish.publish(out, mount, run_id="r1", names=(*arms.PUBLISHED, arms.DENSE_DIR))


def test_nothing_to_publish_is_refused(tmp_path: Path) -> None:
    out, mount = tmp_path / "out", tmp_path / "mount"
    out.mkdir()
    mount.mkdir()
    with pytest.raises(PublishRefused, match="nothing to publish"):
        publish.publish(out, mount, run_id="r1")


def test_failure_evidence_has_distinct_names_and_mount_hashes(tmp_path: Path) -> None:
    out, mount = run_out(tmp_path), tmp_path / "mount"
    mount.mkdir()
    (mount / "status.jsonl").write_bytes(b"partial normal publish")
    record = publish.publish_failure(out, mount, run_id="r1")
    assert record["rehashed_from_mount"] is True
    assert (mount / "status.jsonl").read_bytes() == b"partial normal publish"
    rows = cast(list[dict[str, object]], record["files"])
    assert {row["path"] for row in rows} == {"failed-status.jsonl", "failed-encode-progress.jsonl"}
    for row in rows:
        raw = (mount / str(row["path"])).read_bytes()
        assert (len(raw), hashlib.sha256(raw).hexdigest()) == (row["nbytes"], row["sha256"])
    with pytest.raises(FileExistsError):
        publish.publish_failure(out, mount, run_id="r1")


def test_failure_evidence_rehash_difference_is_refused(tmp_path: Path,
                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    out, mount = run_out(tmp_path), tmp_path / "mount"
    mount.mkdir()
    real_copy = publish._copy

    def corrupt(source: Path, target: Path) -> tuple[int, str]:
        result = real_copy(source, target)
        target.write_bytes(b"changed")
        return result

    monkeypatch.setattr(publish, "_copy", corrupt)
    with pytest.raises(PublishRefused, match="re-hash from the mount differs"):
        publish.publish_failure(out, mount, run_id="r1")
    assert not (mount / "failed-publish.json").exists()


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_failure_publisher_cannot_replace_the_stage_exception(tmp_path: Path,
                                                            monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args: object, **kwargs: object) -> None:
        raise OSError("publisher failed")

    monkeypatch.setattr(publish, "publish_failure", fail)
    original = RuntimeError("original failure")
    with pytest.raises(RuntimeError) as error:
        try:
            raise original
        finally:
            publish.failure_evidence(tmp_path, tmp_path / "mount", run_id="r1")
    assert error.value is original


def test_terminal_record_never_overwrites_existing(tmp_path: Path) -> None:
    out, mount = run_out(tmp_path), tmp_path / "mount"
    mount.mkdir()
    path = mount / publish.TERMINAL_FILE
    path.write_bytes(b"previous terminal")
    with pytest.raises(FileExistsError):
        publish.publish_terminal(out, mount)
    assert path.read_bytes() == b"previous terminal"


def test_stalled_failure_publisher_does_not_hold_the_finalizer(tmp_path: Path,
                                                             monkeypatch: pytest.MonkeyPatch) -> None:
    import threading

    unblock, returned = threading.Event(), threading.Event()

    def stalled(*args: object, **kwargs: object) -> dict[str, object]:
        unblock.wait()
        return {}

    monkeypatch.setattr(publish, "publish_failure", stalled)
    publisher = publish.FailurePublisher(tmp_path, tmp_path / "mount", run_id="r", timeout=0.01)
    publisher.start()

    def finish() -> None:
        publisher.finish(True)
        returned.set()

    finalizer = threading.Thread(target=finish)
    finalizer.start()
    try:
        assert returned.wait(2), "failure publisher must honor its join budget"
    finally:
        unblock.set()
        finalizer.join()
        publisher.worker.join()


def test_failure_receipt_binds_original_probe_bytes_and_retained_end(tmp_path: Path) -> None:
    from cloudrun import arms

    out, mount = tmp_path / "out", tmp_path / "mount"
    out.mkdir()
    mount.mkdir()
    raw = b'{ "configurations": [{"status":"complete"}] }\n'
    (out / arms.PROBE_FILE).write_bytes(raw)
    (out / arms.STATUS_FILE).write_bytes(b'{"ok":null}\n')
    records: list[dict[str, object]] = [{"ok": None}, {"ok": False, "error_type": "RuntimeError"}]
    receipt = publish.publish_failure(out, mount, run_id="r", records=records)
    rows = cast(list[dict[str, object]], receipt["files"])
    assert arms.FAILED_PROBE_FILE in {row["path"] for row in rows}, "failed probe is included in receipt"
    assert (mount / arms.FAILED_PROBE_FILE).read_bytes() == raw, "failed probe preserves original bytes"
    row = next(row for row in cast(list[dict[str, object]], receipt["files"])
               if row["path"] == arms.FAILED_PROBE_FILE)
    assert row["sha256"] == hashlib.sha256(raw).hexdigest(), "failed probe receipt binds mount hash"
    saved = (mount / arms.FAILURE_NAMES[arms.STATUS_FILE]).read_bytes().splitlines()
    assert json.loads(saved[-1]) == records[-1], "publisher includes end lost by local journal"


def test_probe_failure_copy_is_rehashed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out, mount = tmp_path / "out", tmp_path / "mount"
    out.mkdir()
    mount.mkdir()
    (out / arms.PROBE_FILE).write_bytes(b'{"configurations": []}\n')
    actual = publish._copy
    def corrupt(source: Path, target: Path) -> tuple[int, str]:
        result = actual(source, target)
        target.write_bytes(b"changed")
        return result
    monkeypatch.setattr(publish, "_copy", corrupt)
    caught: PublishRefused | None = None
    try:
        publish.publish_failure(out, mount, run_id="r")
    except PublishRefused as error:
        caught = error
    assert caught is not None, "failed probe copy must be rehashed"
    assert caught.refusal_id == "publish-refused"


def test_a_symbolic_link_is_refused(tmp_path: Path) -> None:
    out, mount = run_out(tmp_path), tmp_path / "mount"
    mount.mkdir()
    link = out / "package" / "link.bin"
    try:
        link.symlink_to(out / "other.txt")
    except OSError as error:
        pytest.skip(f"symlink creation unavailable: {error.errno}")
    with pytest.raises(PublishRefused, match="refusing a symbolic link: package/link.bin"):
        publish.publish(out, mount, run_id="r1")
