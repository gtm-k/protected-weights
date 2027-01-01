"""``plumbing --check basic`` against temp folders standing in for the job's mounts and code tree.

The read-only mounts are plain temp folders, which any process may write. A refusing mount is
stood in for by replacing the child's write action with one that fails the way a read-only mount
does (``OSError`` EROFS); the probe header, which reports the outcome, always stays the real one.
The real action, left in place, is the "negative write succeeds" case. The launcher's ``.keep``
files sit in the own prefix and the runs prefix, as they will in the job.
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
import shutil
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import pytest

from cloudrun import archive, cli, plumbing, runtime, status
from quantlab import ErrorCode, ErrorSection, PilotError, evaluate
from tests.cloudrun.support import PACKAGE_ROOT, run_python

RUN_ID = "20261023T000000Z-0123abcd"
CODE_REPO = "owner/code-repo"
HUB_COMMIT = "c" * 40
SOURCE_SHA = "a" * 40
MODEL_REVISION = "f" * 40
FLAVOR = "cpu-basic"
TOKEN_SENTINEL = "h" + "f_PlumbingSentinelTokenNeverPrinted0003"
KEEP = ".keep"
REFERENCE_FILES = {
    "model.py": b"# reference model stand-in\n",
    "task.py": b"# reference task stand-in\n",
    "huggingface.py": b"# reference huggingface stand-in\n",
    "arc_easy.yaml": b"task: arc_easy\n",
}
REAL_CREATE_ACTION = plumbing._CREATE_ACTION
REAL_INPUT_MOUNT_CHECK = plumbing.input_mount_check


def _raise_os_error(code: int, kind: str = "OSError") -> str:
    """A child action that fails as an open() refused with ``code`` would."""
    name = errno.errorcode[code]
    return f"import errno, os\nraise {kind}(errno.{name}, os.strerror(errno.{name}), sys.argv[1])\n"


READ_ONLY_ACTION = _raise_os_error(errno.EROFS)
# Refuses inside the model mount only; the runs mount takes the write.
MODEL_ONLY_READ_ONLY_ACTION = (
    "import errno, os\n"
    "from pathlib import Path\n"
    "if Path(sys.argv[1]).parent.name == 'model':\n"
    "    raise OSError(errno.EROFS, os.strerror(errno.EROFS), sys.argv[1])\n"
) + REAL_CREATE_ACTION


@dataclass(frozen=True)
class Job:
    out: Path
    own: Path
    code: Path
    record: Path
    workdir: Path
    model: Path
    runs_ro: Path
    archive_sha256: str
    record_fields: dict[str, object]


def _write_record(path: Path, fields: dict[str, object]) -> None:
    path.write_text(json.dumps(fields, indent=2, sort_keys=True) + "\n", encoding="utf-8")


@pytest.fixture
def job(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Job:
    workdir = tmp_path / "work"
    code = workdir / "code"
    (code / "cloudrun").mkdir(parents=True)
    shutil.copyfile(PACKAGE_ROOT / "requirements-job.lock", code / runtime.JOB_LOCK)
    reference = code / "artifacts" / "reference"
    reference.mkdir(parents=True)
    for name, data in REFERENCE_FILES.items():
        (reference / name).write_bytes(data)
    files = archive.tree_records(code)
    archive_sha256 = archive.file_list_sha256(files)
    manifest = {
        "format": archive.ARCHIVE_FORMAT,
        "source_sha": SOURCE_SHA,
        "archive_sha256": archive_sha256,
        "files": files,
    }
    (code / archive.ARCHIVE_JSON).write_text(json.dumps(manifest), encoding="utf-8")
    (code / ".gitattributes").write_text("*.bin filter=lfs\n", encoding="utf-8")
    fields: dict[str, object] = {
        "format": "cloudrun-bootstrap-v1",
        "source": "hub",
        "repo_id": CODE_REPO,
        "private": True,
        "hub_commit_sha": HUB_COMMIT,
        "source_sha": SOURCE_SHA,
        "archive_sha256": archive_sha256,
        "lock_sha256": runtime.JOB_LOCK_SHA256,
        "files": len(files),
        "unlisted": [".gitattributes"],
        "entry": "cloudrun",
        "python": runtime.IMAGE_PYTHON_VERSION,
        "bootstrap_prefix": "bootstrap-venv",
        "uv": ["uv"],
        "image": runtime.IMAGE,
        "image_digest": runtime.IMAGE_DIGEST,
    }
    record = workdir / "bootstrap.json"
    _write_record(record, fields)
    mounts = tmp_path / "mounts"
    model = mounts / "model"
    model.mkdir(parents=True)
    (model / "config.json").write_bytes(b"{}\n")
    (model / "nested").mkdir()
    (model / "nested" / "tokenizer.json").write_bytes(b"{}\n")
    runs_ro = mounts / "runs-ro"
    runs_ro.mkdir()
    (runs_ro / KEEP).write_bytes(b"")
    own = mounts / "own"
    own.mkdir()
    (own / KEEP).write_bytes(b"")
    hashes = {name: hashlib.sha256(data).hexdigest() for name, data in REFERENCE_FILES.items()}
    monkeypatch.setattr(evaluate, "REFERENCE_HASHES", hashes)
    monkeypatch.setattr(plumbing, "_CREATE_ACTION", READ_ONLY_ACTION)
    # These P1c fixtures stand in bootstrap/mount protocols. The actual input consumers are
    # exercised with pinned temp mounts in test_mount_verifiers_use_hub_layout_without_opening_test_data.
    monkeypatch.setattr(plumbing, "input_mount_check", lambda mounts, revision, **kwargs: {"ok": True})
    monkeypatch.setenv("HF_TOKEN", TOKEN_SENTINEL)
    return Job(
        out=own / "plumbing",
        own=own,
        code=code,
        record=record,
        workdir=workdir,
        model=model,
        runs_ro=runs_ro,
        archive_sha256=archive_sha256,
        record_fields=fields,
    )


def _mounts(job: Job) -> list[plumbing.Mount]:
    return [
        plumbing.Mount("model", job.model, MODEL_REVISION),
        plumbing.Mount("runs-ro", job.runs_ro, None),
    ]


def _run(job: Job, mounts: list[plumbing.Mount] | None = None, *, no_inputs: bool = False) -> dict[str, object]:
    return plumbing.run_basic(
        no_inputs=no_inputs,
        out=job.out,
        run_id=RUN_ID,
        flavor=FLAVOR,
        own_prefix=job.own,
        code=job.code,
        bootstrap_record=job.record,
        workdir=job.workdir,
        expected=plumbing.Expected(
            code_repo=CODE_REPO,
            hub_commit_sha=HUB_COMMIT,
            archive_sha256=job.archive_sha256,
            source_sha=SOURCE_SHA,
        ),
        model_revision=MODEL_REVISION,
        readonly_mounts=_mounts(job) if mounts is None else mounts,
    )


def _status_lines(stdout: str) -> list[dict[str, object]]:
    return [
        json.loads(line[len(status.STATUS_PREFIX) :])
        for line in stdout.splitlines()
        if line.startswith(status.STATUS_PREFIX)
    ]


def _saved(job: Job) -> dict[str, object]:
    result: dict[str, object] = json.loads((job.out / plumbing.RESULT_NAME).read_text("utf-8"))
    return result


def _checks(result: dict[str, object]) -> dict[str, dict[str, object]]:
    checks = result["checks"]
    assert isinstance(checks, dict)
    return checks


def test_passing_run(job: Job, capsys: pytest.CaptureFixture[str]) -> None:
    result = _run(job)
    captured = capsys.readouterr()
    assert result["ok"] is True and result["complete"] is True
    assert _saved(job) == json.loads(json.dumps(result))
    checks = _checks(result)
    assert list(checks) == [
        "bootstrap",
        "own_prefix",
        "negative_writes",
        "mounts",
        "inputs",
        "environment",
        "reference_hashes",
    ]
    assert all(check["ok"] is True for check in checks.values())
    assert checks["bootstrap"]["mismatched"] == []
    own = checks["own_prefix"]
    assert own["sha256_read"] == own["sha256_written"]
    assert own["nbytes_read"] == own["nbytes_written"] == plumbing.WRITE_PROBE_BYTES
    assert (job.own / f"cloudrun-write-probe-{RUN_ID}.bin").stat().st_size == 65_536
    attempts = checks["negative_writes"]["attempts"]
    assert isinstance(attempts, dict) and sorted(attempts) == ["model", "runs-ro"]
    for attempt in attempts.values():
        assert attempt["negative_write"] == plumbing.REFUSED
        assert attempt["exists_after"] is False and attempt["removed"] is None
        assert f"[Errno {errno.EROFS}]" in str(attempt["error"])
        assert attempt["report"] == {
            "errno": errno.EROFS,
            "oserror": True,
            "outcome": "error",
            "type": "OSError",
        }
    listings = checks["mounts"]["listings"]
    assert isinstance(listings, dict)
    assert listings["model"]["revision"] == MODEL_REVISION
    assert [entry["path"] for entry in listings["model"]["entries"]] == [
        "config.json",
        "nested/tokenizer.json",
    ]
    assert listings["runs-ro"]["files"] == 1 and listings["runs-ro"]["revision"] is None
    assert [entry["path"] for entry in listings[plumbing.OWN_PREFIX_NAME]["entries"]] == [
        KEEP,
        f"cloudrun-write-probe-{RUN_ID}.bin",
        "plumbing/plumbing.json",
        "plumbing/status.jsonl",
    ]
    assert checks["reference_hashes"]["reference_hashes"] == evaluate.REFERENCE_HASHES
    facts = checks["environment"]["facts"]
    assert isinstance(facts, dict) and {"python", "ram_bytes", "workdir_filesystem"} <= set(facts)
    summaries = [
        json.loads(line[len(plumbing.SUMMARY_PREFIX) :])
        for line in captured.out.splitlines()
        if line.startswith(plumbing.SUMMARY_PREFIX)
    ]
    assert summaries == [{"ok": True, "step": name} for name in checks]
    start, end = _status_lines(captured.out)
    assert end["ok"] is True and start["ok"] is None
    assert (end["stage"], end["run_id"], end["flavor"], end["device"]) == (
        "plumbing",
        RUN_ID,
        FLAVOR,
        "cpu",
    )
    assert (end["hub_commit_sha"], end["source_sha"], end["archive_sha256"]) == (
        HUB_COMMIT,
        SOURCE_SHA,
        job.archive_sha256,
    )
    assert end["model_revision"] == MODEL_REVISION and end["hf_job_id"] is None


def test_unmeasured_resources_stay_null(job: Job, capsys: pytest.CaptureFixture[str]) -> None:
    """Null means "not measured" (P1 repair calls); it is never written as zero."""
    _run(job)
    start, end = _status_lines(capsys.readouterr().out)
    assert isinstance(end["bytes_written"], int) and end["bytes_written"] > 0
    for name in ("process_peak_rss_bytes", "peak_cuda_bytes", "scratch_disk_bytes"):
        assert end[name] is None
        assert start[name] is None
    lines = (job.out / status.STATUS_FILE).read_text(encoding="utf-8").splitlines()
    assert [json.loads(line) for line in lines] == [start, end]


def test_no_environment_value_is_printed_or_saved(
    job: Job, capsys: pytest.CaptureFixture[str]
) -> None:
    _run(job)
    captured = capsys.readouterr()
    for text in (captured.out, captured.err, (job.out / plumbing.RESULT_NAME).read_text("utf-8")):
        assert TOKEN_SENTINEL not in text
    assert TOKEN_SENTINEL not in (job.out / status.STATUS_FILE).read_text(encoding="utf-8")


def test_failed_read_back_fails_the_check(
    job: Job, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def corrupted(path: Path) -> bytes:
        data = bytearray(path.read_bytes())
        data[0] ^= 0xFF
        return bytes(data)

    monkeypatch.setattr(plumbing, "_read_back", corrupted)
    with pytest.raises(plumbing.PlumbingFailed, match=r"^plumbing steps failed: own_prefix$"):
        _run(job)
    saved = _saved(job)
    own = _checks(saved)["own_prefix"]
    assert own["ok"] is False and own["sha256_read"] != own["sha256_written"]
    assert saved["complete"] is True and saved["ok"] is False
    end = _status_lines(capsys.readouterr().out)[-1]
    assert end["ok"] is False


def test_negative_write_that_succeeds_fails_the_check(
    job: Job, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(plumbing, "_CREATE_ACTION", REAL_CREATE_ACTION)
    with pytest.raises(plumbing.PlumbingFailed, match=r"^plumbing steps failed: negative_writes$"):
        _run(job)
    attempts = _checks(_saved(job))["negative_writes"]["attempts"]
    assert isinstance(attempts, dict)
    for name, mount in (("model", job.model), ("runs-ro", job.runs_ro)):
        attempt = attempts[name]
        assert attempt["negative_write"] == plumbing.UNEXPECTEDLY_ALLOWED
        assert attempt["ok"] is False and attempt["returncode"] == 0
        assert attempt["removed"] is True and attempt["exists_after"] is False
        assert not (mount / f"cloudrun-negative-write-{RUN_ID}").exists()
    assert _status_lines(capsys.readouterr().out)[-1]["ok"] is False


def test_one_mount_allowing_a_write_fails_the_check(
    job: Job, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(plumbing, "_CREATE_ACTION", MODEL_ONLY_READ_ONLY_ACTION)
    with pytest.raises(plumbing.PlumbingFailed, match="negative_writes"):
        _run(job)
    attempts = _checks(_saved(job))["negative_writes"]["attempts"]
    assert isinstance(attempts, dict)
    assert attempts["model"]["negative_write"] == plumbing.REFUSED
    assert attempts["model"]["ok"] is True
    assert attempts["runs-ro"]["negative_write"] == plumbing.UNEXPECTEDLY_ALLOWED
    assert attempts["runs-ro"]["ok"] is False


def test_no_read_only_mount_fails_the_negative_write_step(job: Job) -> None:
    with pytest.raises(plumbing.PlumbingFailed, match="negative_writes"):
        _run(job, mounts=[])


def test_changed_reference_file_raises_pilot_error(
    job: Job, capsys: pytest.CaptureFixture[str]
) -> None:
    path = job.code / "artifacts" / "reference" / "task.py"
    data = bytearray(path.read_bytes())
    data[0] ^= 0x01
    path.write_bytes(bytes(data))
    with pytest.raises(PilotError) as raised:
        _run(job)
    assert (raised.value.code, raised.value.section) == (ErrorCode.INTEGRITY, ErrorSection.AUDIT)
    saved = _saved(job)
    assert saved["complete"] is False and "reference_hashes" not in _checks(saved)
    assert _status_lines(capsys.readouterr().out)[-1]["ok"] is False


def test_wrong_pinned_reference_hash_raises_pilot_error(
    job: Job, monkeypatch: pytest.MonkeyPatch
) -> None:
    hashes = dict(evaluate.REFERENCE_HASHES)
    hashes["arc_easy.yaml"] = "0" * 64
    monkeypatch.setattr(evaluate, "REFERENCE_HASHES", hashes)
    with pytest.raises(PilotError) as raised:
        _run(job)
    assert raised.value.code == ErrorCode.INTEGRITY
    checks = _checks(_saved(job))
    assert checks["bootstrap"]["ok"] is True and "reference_hashes" not in checks


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("hub_commit_sha", "d" * 40),
        ("source_sha", "b" * 40),
        ("archive_sha256", "e" * 64),
        ("repo_id", "owner/other-repo"),
        ("private", None),
        ("source", "local"),
        ("lock_sha256", "1" * 64),
        ("image_digest", "sha256:" + "2" * 64),
        ("entry", "cloudrun.aggregate"),
        ("source_sha", 7),
    ],
)
def test_bootstrap_record_mismatch_fails(job: Job, field: str, value: object) -> None:
    _write_record(job.record, {**job.record_fields, field: value})
    with pytest.raises(plumbing.PlumbingFailed, match=r"^plumbing steps failed: bootstrap$"):
        _run(job)
    assert _checks(_saved(job))["bootstrap"]["mismatched"] == [field]


def test_unlisted_file_outside_the_allowed_one_fails(job: Job) -> None:
    _write_record(job.record, {**job.record_fields, "unlisted": [".gitattributes", "extra.py"]})
    (job.code / "extra.py").write_text("x = 1\n", encoding="utf-8")
    with pytest.raises(plumbing.PlumbingFailed, match="bootstrap"):
        _run(job)
    bootstrap = _checks(_saved(job))["bootstrap"]
    assert bootstrap["mismatched"] == ["unlisted"]
    assert bootstrap["code_tree"] == {
        "archive_hash": True,
        "archive_source_sha": True,
        "files_match_archive": False,
        "job_lock": True,
    }


def test_code_tree_changed_after_bootstrap_fails(job: Job) -> None:
    lock = job.code / runtime.JOB_LOCK
    lock.write_bytes(lock.read_bytes() + b"\n")
    with pytest.raises(plumbing.PlumbingFailed, match="bootstrap"):
        _run(job)
    tree = _checks(_saved(job))["bootstrap"]["code_tree"]
    assert tree == {
        "archive_hash": True,
        "archive_source_sha": True,
        "files_match_archive": False,
        "job_lock": False,
    }


def test_empty_repo_mount_fails_the_listing(job: Job) -> None:
    shutil.rmtree(job.model)
    job.model.mkdir()
    with pytest.raises(plumbing.PlumbingFailed, match=r"^plumbing steps failed: mounts$"):
        _run(job)
    listings = _checks(_saved(job))["mounts"]["listings"]
    assert isinstance(listings, dict)
    assert listings["model"]["ok"] is False and listings["runs-ro"]["ok"] is True


def test_listing_is_capped(job: Job, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(plumbing, "LISTING_CAP", 1)
    entry = plumbing.listing(plumbing.Mount("model", job.model, MODEL_REVISION))
    assert entry["files"] == 2 and entry["truncated"] is True
    assert entry["entries"] == [{"nbytes": 3, "path": "config.json", "symlink": False}]


@pytest.mark.parametrize("cgroup,no_inputs", [(False, False), (True, False), (False, True)])
def test_cli_runs_the_basic_check(job: Job, capsys: pytest.CaptureFixture[str],
                                 monkeypatch: pytest.MonkeyPatch,
                                 cgroup: bool, no_inputs: bool) -> None:
    argv = [
        "plumbing",
        "--check",
        "basic",
        "--run-id",
        RUN_ID,
        "--flavor",
        FLAVOR,
        "--out",
        str(job.out),
        "--own-prefix",
        str(job.own),
        "--code",
        str(job.code),
        "--bootstrap-record",
        str(job.record),
        "--workdir",
        str(job.workdir),
        "--code-repo",
        CODE_REPO,
        "--hub-commit-sha",
        HUB_COMMIT,
        "--archive-sha256",
        job.archive_sha256,
        "--source-sha",
        SOURCE_SHA,
        "--model-revision",
        MODEL_REVISION,
        "--readonly-mount",
        "other-model" if no_inputs else "model",
        str(job.model),
        MODEL_REVISION,
        "--readonly-mount",
        "runs-ro",
        str(job.runs_ro),
        plumbing.NO_REVISION,
    ]
    if cgroup:
        group = job.workdir / "cgroup"
        group.mkdir()
        (group / "memory.max").write_text("10000000")
        (group / "memory.current").write_text("9000000")
        (group / "memory.stat").write_text("file 8000000\nshmem 1000000\nfile_dirty 200000\nfile_writeback 300000\n")
        argv.extend(["--cgroup-root", str(group)])
    if no_inputs:
        monkeypatch.setattr(plumbing, "input_mount_check", REAL_INPUT_MOUNT_CHECK)
        argv.append("--no-inputs")
    caught = None
    returned = None
    try:
        returned = cli.main(argv)
    except Exception as error:
        caught = error
    assert caught is None, f"basic CLI must carry its explicit options: {caught!r}"
    assert returned == 0
    saved = _saved(job)
    assert saved["ok"] is True
    listings = _checks(saved)["mounts"]["listings"]
    assert isinstance(listings, dict) and listings["runs-ro"]["revision"] is None
    if cgroup:
        facts = _checks(saved)["environment"]["facts"]
        assert isinstance(facts, dict)
        assert (facts["effective_ram_bytes"], facts["source"], facts["compared_memory_bytes"]) == (
            10000000, "cgroup-v2", 2500000)
    assert _status_lines(capsys.readouterr().out)[-1]["ok"] is True


def test_cli_check_choices_match_the_module() -> None:
    from cloudrun import arms

    assert arms.PLUMBING_CHECKS == plumbing.CHECKS


# --- C4: only a permission or read-only refusal counts as refused --------------------------------


@pytest.mark.parametrize(
    ("action", "outcome"),
    [
        (_raise_os_error(errno.EROFS), plumbing.REFUSED),
        (_raise_os_error(errno.EACCES, "PermissionError"), plumbing.REFUSED),
        (_raise_os_error(errno.EPERM, "PermissionError"), plumbing.REFUSED),
        (_raise_os_error(errno.ENOSPC), plumbing.PROBE_ERROR),
        ("raise RuntimeError('unrelated failure')\n", plumbing.PROBE_ERROR),
        ("import os, signal\nos.kill(os.getpid(), signal.SIGTERM)\n", plumbing.PROBE_ERROR),
        ("import os\nos._exit(1)\n", plumbing.PROBE_ERROR),
        ("pass\n", plumbing.PROBE_ERROR),
        (
            "print('CLOUDRUN-PROBE {\"outcome\": \"error\", \"errno\": 30, \"oserror\": true}')\n",
            plumbing.PROBE_ERROR,
        ),
    ],
    ids=[
        "erofs",
        "eacces",
        "eperm",
        "enospc",
        "unrelated-error",
        "signal-exit",
        "silent-exit-1",
        "no-line",
        "claimed-erofs-exit-0",
    ],
)
def test_negative_write_classification(
    job: Job, monkeypatch: pytest.MonkeyPatch, action: str, outcome: str
) -> None:
    monkeypatch.setattr(plumbing, "_CREATE_ACTION", action)
    attempt = plumbing.negative_write(plumbing.Mount("runs-ro", job.runs_ro, None), RUN_ID)
    assert attempt["negative_write"] == outcome
    assert attempt["ok"] is (outcome == plumbing.REFUSED)
    assert attempt["exists_after"] is False


def test_unrelated_open_error_is_a_probe_error(job: Job, monkeypatch: pytest.MonkeyPatch) -> None:
    """A real open() failing for another reason (a file where the mount should be) is not proof."""
    monkeypatch.setattr(plumbing, "_CREATE_ACTION", REAL_CREATE_ACTION)
    not_a_directory = job.runs_ro.parent / "not-a-directory"
    not_a_directory.write_bytes(b"")
    attempt = plumbing.negative_write(plumbing.Mount("runs-ro", not_a_directory, None), RUN_ID)
    assert attempt["negative_write"] == plumbing.PROBE_ERROR and attempt["ok"] is False
    report = attempt["report"]
    assert isinstance(report, dict) and report["outcome"] == "error"
    assert report["errno"] not in (errno.EROFS, errno.EACCES, errno.EPERM)


def test_probe_error_fails_the_step(job: Job, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(plumbing, "_CREATE_ACTION", "raise RuntimeError('unrelated failure')\n")
    with pytest.raises(plumbing.PlumbingFailed, match=r"^plumbing steps failed: negative_writes$"):
        _run(job)
    attempts = _checks(_saved(job))["negative_writes"]["attempts"]
    assert isinstance(attempts, dict)
    assert {a["negative_write"] for a in attempts.values()} == {plumbing.PROBE_ERROR}


def test_created_file_is_removed_even_when_the_probe_fails_after_creating(
    job: Job, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        plumbing, "_CREATE_ACTION", "open(sys.argv[1], 'xb').close()\nraise SystemExit(3)\n"
    )
    attempt = plumbing.negative_write(plumbing.Mount("runs-ro", job.runs_ro, None), RUN_ID)
    assert attempt["negative_write"] == plumbing.PROBE_ERROR
    assert attempt["removed"] is True and attempt["exists_after"] is False


# --- C5: the stage status comes first ------------------------------------------------------------


def test_missing_bootstrap_record_still_writes_status_lines(
    job: Job, capsys: pytest.CaptureFixture[str]
) -> None:
    os.remove(job.record)
    with pytest.raises(FileNotFoundError):
        _run(job)
    start, end = _status_lines(capsys.readouterr().out)
    assert start["ok"] is None and end["ok"] is False
    assert (end["hub_commit_sha"], end["source_sha"], end["archive_sha256"]) == (
        HUB_COMMIT,
        SOURCE_SHA,
        job.archive_sha256,
    )
    assert (end["lock_sha256"], end["image_digest"]) == (
        runtime.JOB_LOCK_SHA256,
        runtime.IMAGE_DIGEST,
    )
    saved = _saved(job)
    assert saved["complete"] is False and _checks(saved) == {}


@pytest.mark.parametrize("text", ['{"format": "x"}\n', "[]\n", "not json\n"])
def test_malformed_bootstrap_record_fails_inside_the_stage(
    job: Job, capsys: pytest.CaptureFixture[str], text: str
) -> None:
    job.record.write_text(text, encoding="utf-8")
    with pytest.raises((KeyError, TypeError, ValueError)):
        _run(job)
    start, end = _status_lines(capsys.readouterr().out)
    assert start["ok"] is None and end["ok"] is False


def test_missing_bootstrap_record_exits_non_zero_with_status_lines(tmp_path: Path) -> None:
    own = tmp_path / "own"
    own.mkdir()
    result = run_python(
        "-m",
        "cloudrun",
        "plumbing",
        "--check",
        "basic",
        "--run-id",
        RUN_ID,
        "--flavor",
        FLAVOR,
        "--out",
        str(own / "plumbing"),
        "--own-prefix",
        str(own),
        "--code",
        str(tmp_path / "code"),
        "--bootstrap-record",
        str(tmp_path / "missing-bootstrap.json"),
        "--workdir",
        str(tmp_path),
        "--code-repo",
        CODE_REPO,
        "--hub-commit-sha",
        HUB_COMMIT,
        "--archive-sha256",
        "b" * 64,
        "--source-sha",
        SOURCE_SHA,
        "--model-revision",
        MODEL_REVISION,
    )
    assert result.returncode != 0
    assert "FileNotFoundError" in result.stderr
    start, end = _status_lines(result.stdout)
    assert start["ok"] is None and end["ok"] is False and end["stage"] == "plumbing"
    lines = (own / "plumbing" / status.STATUS_FILE).read_text(encoding="utf-8").splitlines()
    assert [json.loads(line) for line in lines] == [start, end]


# --- P6: --check gpu and --check large-object ---------------------------------------------------


def _gpu_run(job: Job) -> dict[str, object]:
    return plumbing.run_basic(
        out=job.out,
        run_id=RUN_ID,
        flavor=FLAVOR,
        own_prefix=job.own,
        code=job.code,
        bootstrap_record=job.record,
        workdir=job.workdir,
        expected=plumbing.Expected(
            code_repo=CODE_REPO,
            hub_commit_sha=HUB_COMMIT,
            archive_sha256=job.archive_sha256,
            source_sha=SOURCE_SHA,
        ),
        model_revision=MODEL_REVISION,
        readonly_mounts=_mounts(job),
        check="gpu",
    )


@pytest.mark.requires_real
def test_gpu_check_runs_cuda_then_every_basic_step(
    job: Job, capsys: pytest.CaptureFixture[str]
) -> None:
    """Device-bound: the gate run (CLOUDRUN_REQUIRE_A4500=1) fails without the RTX A4500."""
    from tests.cloudrun.test_stages import a4500

    a4500()
    result = _gpu_run(job)
    checks = _checks(result)
    assert list(checks)[0] == "gpu" and result["ok"] is True and result["check"] == "gpu"
    gpu = checks["gpu"]
    assert gpu["cuda_available"] is True and gpu["kernel_exact"] is True
    assert isinstance(gpu["total_memory_bytes"], int) and gpu["total_memory_bytes"] > 0
    lines = _status_lines(capsys.readouterr().out)
    assert lines[-1]["ok"] is True and lines[-1]["device"] == "cuda:0"


def test_gpu_check_without_cuda_fails(job: Job, monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(plumbing.PlumbingFailed, match="plumbing steps failed: gpu"):
        _gpu_run(job)
    assert _checks(_saved(job))["gpu"] == {"ok": False, "cuda_available": False}


def test_large_object_writes_reads_back_rehashes_and_deletes(tmp_path: Path) -> None:
    own = tmp_path / "own"
    own.mkdir()
    record = plumbing.large_object_check(own, RUN_ID, 300_000, file_bytes=100_000,
                                         chunk_bytes=65_536)
    assert record["ok"] is True and record["sha256_match"] is True and record["deleted"] is True
    assert (record["nbytes"], record["files"]) == (300_000, 3)
    assert isinstance(record["write_bytes_per_second"], float)
    assert isinstance(record["read_bytes_per_second"], float)
    assert list(own.iterdir()) == []


def test_large_object_read_back_difference_fails(tmp_path: Path,
                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    def corrupt_after_hash(fd: int, nbytes: int) -> bool:
        os.lseek(fd, 0, os.SEEK_SET)
        os.write(fd, b"X")
        return False

    own = tmp_path / "own"
    own.mkdir()
    monkeypatch.setattr(plumbing, "_drop_cache", corrupt_after_hash)
    record = plumbing.large_object_check(own, RUN_ID, 1_000, file_bytes=1_000)
    assert record["ok"] is False and record["sha256_match"] is False


def test_large_object_through_the_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    own = tmp_path / "own"
    own.mkdir()
    out = own / "plumbing"
    argv = ["plumbing", "--check", "large-object", "--run-id", RUN_ID, "--flavor", FLAVOR,
            "--out", str(out), "--own-prefix", str(own), "--size-gb", "0.0002"]
    assert cli.main(argv) == 0
    saved = json.loads((out / plumbing.RESULT_NAME).read_text("utf-8"))
    assert saved["check"] == "large-object" and saved["ok"] is True
    assert saved["checks"]["large_object"]["nbytes"] == 200_000
    lines = _status_lines(capsys.readouterr().out)
    assert [line["ok"] for line in lines] == [None, True]
    assert sorted(path.name for path in own.iterdir()) == ["plumbing"]


def test_a_failing_large_object_check_ends_with_ok_false(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def corrupt_after_hash(fd: int, nbytes: int) -> bool:
        os.lseek(fd, 0, os.SEEK_SET)
        os.write(fd, b"X")
        return False

    own = tmp_path / "own"
    own.mkdir()
    monkeypatch.setattr(plumbing, "_drop_cache", corrupt_after_hash)
    with pytest.raises(plumbing.PlumbingFailed, match="plumbing steps failed: large_object"):
        plumbing.run_large_object(out=own / "plumbing", run_id=RUN_ID, flavor=FLAVOR,
                                  own_prefix=own, size_gb=0.000001)
    lines = _status_lines(capsys.readouterr().out)
    assert [line["ok"] for line in lines] == [None, False]


@pytest.mark.parametrize("value", [0, -1.0, float("nan"), float("inf"), True, "1", 1e-12])
def test_large_object_size_must_be_positive(value: object) -> None:
    with pytest.raises(plumbing.PlumbingRefused, match="--size-gb must"):
        plumbing.size_bytes(value)


def test_large_object_needs_size_gb(tmp_path: Path) -> None:
    argv = ["plumbing", "--check", "large-object", "--run-id", RUN_ID, "--flavor", FLAVOR,
            "--out", str(tmp_path / "out"), "--own-prefix", str(tmp_path / "own")]
    with pytest.raises(plumbing.PlumbingRefused, match="--check large-object needs --size-gb"):
        cli.main(argv)


def test_basic_and_gpu_need_the_bootstrap_arguments(tmp_path: Path) -> None:
    argv = ["plumbing", "--check", "gpu", "--run-id", RUN_ID, "--flavor", FLAVOR,
            "--out", str(tmp_path / "out"), "--own-prefix", str(tmp_path / "own")]
    with pytest.raises(plumbing.PlumbingRefused, match="--check gpu needs --code, --bootstrap"):
        cli.main(argv)


def test_large_object_never_reuses_a_folder(tmp_path: Path) -> None:
    (tmp_path / f"cloudrun-large-object-{RUN_ID}").mkdir()
    with pytest.raises(FileExistsError):
        plumbing.large_object_check(tmp_path, RUN_ID, 10)


@pytest.mark.parametrize("check", ["basic", "large-object"])
def test_cli_early_refusal_has_an_end_status(tmp_path: Path, check: str) -> None:
    out = tmp_path / "out"
    args = cli.build_parser().parse_args(["plumbing", "--check", check, "--out", str(out),
        "--run-id", "r", "--flavor", "cpu-basic", "--own-prefix", str(tmp_path / "mount")])
    with pytest.raises(plumbing.PlumbingRefused, match="needs"):
        plumbing.run_command(args)
    records = [json.loads(line) for line in (out / "status.jsonl").read_text().splitlines()]
    assert [record["ok"] for record in records] == [None, False]
    assert records[-1]["error_type"] == "PlumbingRefused"


def test_basic_calls_the_mount_input_verifiers(job: Job, monkeypatch: pytest.MonkeyPatch) -> None:
    from cloudrun import inputs
    def refused(mounts: object, revision: str, **kwargs: Any) -> dict[str, object]:
        assert mounts == _mounts(job) and revision == MODEL_REVISION
        raise inputs.InputRefused("planted mount input mismatch")
    monkeypatch.setattr(plumbing, "input_mount_check", refused)
    with pytest.raises(inputs.InputRefused, match="planted mount input mismatch"):
        _run(job)
    assert json.loads((job.out / "status.jsonl").read_text().splitlines()[-1])["ok"] is False


def test_listing_refuses_linked_files(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.write_bytes(b"content")
    os.link(source, tmp_path / "linked")
    assert source.stat().st_nlink == 2
    assert plumbing.listing(plumbing.Mount("data", tmp_path, None))["ok"] is False


def test_plumbing_never_appends_status_on_the_mount(tmp_path: Path) -> None:
    mount = tmp_path / "mount"
    mount.mkdir()
    journal = mount / status.STATUS_FILE
    journal.write_bytes(b"previous evidence\n")
    args = cli.build_parser().parse_args(["plumbing", "--check", "basic", "--out", str(mount),
        "--own-prefix", str(mount), "--run-id", "r", "--flavor", "cpu-basic"])
    with pytest.raises(plumbing.PlumbingRefused, match="must not equal or contain"):
        plumbing.run_command(args)
    assert journal.read_bytes() == b"previous evidence\n"


@pytest.mark.parametrize("fstype,free,refuse,ok", [
    ("tmpfs", 0, False, True), ("tmpfs", 100, True, False),
    (None, 100, False, False), ("ext4", -1, False, True), ("ext4", 0, True, True),
])
def test_environment_check_uses_filesystem_facts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fstype: str | None,
    free: int, refuse: bool, ok: bool,
) -> None:
    facts = {"workdir_filesystem": {"fstype": fstype}, "workdir_free_bytes": free}
    monkeypatch.setattr(runtime, "environment_facts", lambda path, root: facts)
    result = plumbing.environment_check(tmp_path, refuse_tmpfs=refuse)
    assert result["facts"] == facts
    assert result["ok"] is ok


@pytest.mark.parametrize("fault", ["none", "validation", "test-size", "asset", "hardlink"])
def test_mount_verifiers_use_hub_layout_without_opening_test_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str,
) -> None:
    from cloudrun import inputs
    from quantlab.hf32_contract import HF32Error
    from tests.cloudrun.test_inputs import write_datasets, write_tiny_qwen3
    tiny = write_tiny_qwen3(tmp_path / "model")
    data = write_datasets(tmp_path / "data", layout="hub")
    pins = inputs.load_dataset_pins(data.pins_path, data.pins_sha256)
    mounts = [plumbing.Mount("model", tiny.model_dir, tiny.profile.revision),
              *(plumbing.Mount(name, path, None) for name, path in data.roots.items())]
    if fault in ("validation", "test-size"):
        path = data.files[("arc", "validation" if fault == "validation" else "test")]
        path.write_bytes(path.read_bytes() + b"x")
    elif fault == "asset":
        (tiny.model_dir / "tokenizer.json").write_bytes(b"changed")
    elif fault == "hardlink":
        path = data.files[("arc", "test")]
        os.link(path, path.with_suffix(".linked"))
    sealed = {data.files[(name, "test")] for name in inputs.DATASETS}
    import builtins
    sealed = {path.resolve() for path in sealed}
    observed: list[Path] = []
    def observe(path: object) -> None:
        if isinstance(path, str | bytes | os.PathLike):
            resolved = Path(os.fsdecode(path)).resolve()
            assert resolved not in sealed, "plumbing must never open a test split"
            observed.append(resolved)
    original, builtin_open, os_open = Path.open, builtins.open, os.open
    def opened(path: Path, *args: Any, **kwargs: Any) -> Any:
        observe(path)
        return original(path, *args, **kwargs)
    def opened_builtin(path: Any, *args: Any, **kwargs: Any) -> Any:
        observe(path)
        return builtin_open(path, *args, **kwargs)
    def opened_os(path: Any, *args: Any, **kwargs: Any) -> Any:
        observe(path)
        return os_open(path, *args, **kwargs)
    monkeypatch.setattr(Path, "open", opened)
    monkeypatch.setattr(builtins, "open", opened_builtin)
    monkeypatch.setattr(os, "open", opened_os)
    # Positive controls prove all three APIs record resolved validation reads.
    validation = data.files[("arc", "validation")]
    for api in (Path.open, builtins.open):
        with api(validation, "rb") as handle:
            handle.read(1)
    fd = os.open(validation, os.O_RDONLY)
    os.close(fd)
    assert observed.count(validation.resolve()) == 3
    for api in cast(tuple[Any, ...], (Path.open, builtins.open, os.open)):
        with pytest.raises(AssertionError, match="must never open a test split"):
            api(next(iter(sealed)), os.O_RDONLY if api is os.open else "rb")
    observed.clear()
    def check() -> dict[str, object]:
        return plumbing.input_mount_check(mounts, tiny.profile.revision, profile=tiny.profile,
            model_pins=tiny.pins_path, dataset_pins=pins)
    if fault == "none":
        result = check()
        datasets = result["datasets"]
        assert isinstance(datasets, dict)
        assert result["ok"] is True and set(datasets) == set(inputs.DATASETS)
        assert validation.resolve() in observed, "the real verifier must read validation"
    elif fault in ("validation", "test-size"):
        message = ("arc validation: bytes differ from the pin" if fault == "validation"
                   else "arc test: size differs from the pin")
        with pytest.raises(inputs.InputRefused) as caught:
            check()
        assert str(caught.value) == message
        assert caught.value.refusal_id == "input-dataset-hash"
    else:
        with pytest.raises(HF32Error) as caught_link:
            check()
        from quantlab.hf32_contract import Check, ErrorCode
        assert (caught_link.value.code, caught_link.value.check) == (ErrorCode.INTEGRITY, Check.SOURCE_FILE)
        assert caught_link.value.shard_id == ("tokenizer.json" if fault == "asset" else None)


@pytest.mark.parametrize("fault", ["exists", "parent"])
def test_cli_output_refused_before_any_write(tmp_path: Path, fault: str) -> None:
    out = tmp_path / "out"
    own = tmp_path / "own" if fault == "exists" else out / "own"
    if fault == "exists":
        out.mkdir()
        (out / "sentinel").write_bytes(b"earlier process")
    before = sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*"))
    args = cli.build_parser().parse_args(["plumbing", "--check", "basic", "--out", str(out),
        "--own-prefix", str(own), "--run-id", RUN_ID, "--flavor", FLAVOR])
    caught = None
    try:
        plumbing.run_command(args)
    except Exception as error:
        caught = error
    assert isinstance(caught, plumbing.PlumbingRefused), "output preflight must refuse before status"
    assert caught.refusal_id == ("plumbing-output-exists" if fault == "exists" else "plumbing-output-overlap")
    assert sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*")) == before


def test_real_launcher_plumbing_contract(job: Job, tmp_path: Path,
                                         monkeypatch: pytest.MonkeyPatch) -> None:
    from cloudrun import inputs
    from cloudrun.launcher import launch
    from tests.cloudrun.test_inputs import write_datasets, write_tiny_qwen3
    settings, specs = launch.load_jobs()
    spec = specs["plumbing"]
    tiny = write_tiny_qwen3(tmp_path / "real-model")
    data = write_datasets(tmp_path / "real-data", layout="hub")
    pins = inputs.load_dataset_pins(data.pins_path, data.pins_sha256)
    monkeypatch.setattr(inputs, "load_dataset_pins", lambda *_args, **_kwargs: pins)
    # Keep the actual spec's revision, path, mount name and argument vector. The tiny assets
    # stand in for the pinned production snapshot; the real verifier still audits their bytes.
    real_verify = inputs.verify_model_assets
    calls = []
    def verify(path: Path, profile: object, pins: Path | None = None) -> str:
        calls.append(path)
        return real_verify(path, tiny.profile, tiny.pins_path)
    monkeypatch.setattr(inputs, "verify_model_assets", verify)
    monkeypatch.setattr(plumbing, "input_mount_check", REAL_INPUT_MOUNT_CHECK)
    upload = launch.Upload(settings.code_repo, HUB_COMMIT, SOURCE_SHA, job.archive_sha256)
    args = cli.build_parser().parse_args(launch.job_args(spec, settings, upload, RUN_ID))
    assert args.out == args.own_prefix / "plumbing"
    assert args.readonly_mount[0][0] == "model"
    named = {mount.name: mount.mount_path for mount in spec.mounts}
    assert set(named) == {"model", "runs-ro", *inputs.DATASETS}
    roots = {spec.workdir: job.workdir, spec.own_mount_path: job.own,
             named["model"]: tiny.model_dir, named["runs-ro"]: job.runs_ro,
             **{named[name]: data.roots[name] for name in inputs.DATASETS}}
    from pathlib import PurePosixPath
    def remap(path: Path) -> Path:
        value = PurePosixPath(path.as_posix())
        for old, new in roots.items():
            if value.is_relative_to(old):
                return new / str(value.relative_to(old))
        raise AssertionError(path)
    for field in ("out", "own_prefix", "code", "bootstrap_record", "workdir"):
        setattr(args, field, remap(getattr(args, field)))
    args.readonly_mount = [(name, str(remap(Path(path))), revision)
                          for name, path, revision in args.readonly_mount]
    # The spec names the container's cgroup root, which this host may lack; this test is about inputs.
    assert spec.cgroup_root is not None and args.cgroup_root == Path(spec.cgroup_root)
    args.cgroup_root = None
    fields = {**job.record_fields, "repo_id": settings.code_repo}
    _write_record(job.record, fields)
    caught = None
    try:
        plumbing.run_command(args)
    except Exception as error:
        caught = error
    assert caught is None, f"real launcher layout must complete input verification: {caught!r}"
    checks = json.loads((job.out / plumbing.RESULT_NAME).read_bytes())["checks"]
    assert checks["inputs"]["ok"] is True and calls == [tiny.model_dir]
    assert set(checks["inputs"]["datasets"]) == set(inputs.DATASETS)


@pytest.mark.parametrize("no_inputs", [False, True])
def test_basic_needs_an_input_verifier_unless_explicitly_disabled(
    job: Job, monkeypatch: pytest.MonkeyPatch, no_inputs: bool,
) -> None:
    monkeypatch.setattr(plumbing, "input_mount_check", REAL_INPUT_MOUNT_CHECK)
    caught = None
    try:
        _run(job, mounts=[plumbing.Mount("runs-ro", job.runs_ro, None)], no_inputs=no_inputs)
    except plumbing.PlumbingFailed as error:
        caught = error
    result = _saved(job)
    assert result["ok"] is no_inputs, "basic must not pass a vacuous input check"
    assert (caught is None) is no_inputs
    end = json.loads((job.out / status.STATUS_FILE).read_text().splitlines()[-1])
    assert (end["error_type"], end["refusal_id"]) == ((None, None) if no_inputs else
                                                      ("PlumbingFailed", "plumbing-failed"))


def test_plumbing_environment_records_shared_cgroup_memory(tmp_path: Path) -> None:
    group = tmp_path / "cgroup"
    group.mkdir()
    (group / "memory.max").write_text("10000000")
    (group / "memory.current").write_text("9000000")
    (group / "memory.stat").write_text("file 8000000\nshmem 1000000\nfile_dirty 200000\nfile_writeback 300000\n")
    facts = plumbing.environment_check(tmp_path, cgroup_root=group)["facts"]
    assert isinstance(facts, dict)
    assert facts["effective_ram_bytes"] == 10000000
    assert facts["source"] == "cgroup-v2"
    assert facts["compared_memory_bytes"] == 2500000
    assert facts["raw_usage_bytes"] == 9000000
    assert facts["memory_stat"] == {"file": 8000000, "shmem": 1000000,
                                    "file_dirty": 200000, "file_writeback": 300000}


@pytest.mark.parametrize("kind", ["PlumbingRefused", "PlumbingFailed"])
def test_plumbing_cli_failure_has_fixed_identity(job: Job, monkeypatch: pytest.MonkeyPatch,
                                                kind: str) -> None:
    args = cli.build_parser().parse_args(["plumbing", "--check", "basic", "--out", str(job.out), "--own-prefix",
        str(job.own), "--run-id", RUN_ID, "--flavor", FLAVOR])
    def fail(args: object) -> int:
        raise getattr(plumbing, kind)("planted")
    monkeypatch.setattr(plumbing, "_dispatch", fail)
    caught = None
    try:
        cli.main(["plumbing", "--check", "basic", "--out", str(job.out), "--own-prefix", str(job.own),
                  "--run-id", RUN_ID, "--flavor", FLAVOR])
    except Exception as error:
        caught = error
    assert type(caught).__name__ == kind
    end = json.loads((args.out / status.STATUS_FILE).read_text().splitlines()[-1])
    assert (end["error_type"], end["refusal_id"]) == (kind,
        "plumbing-refused" if kind == "PlumbingRefused" else "plumbing-failed")


def test_listing_refuses_symbolic_link(tmp_path: Path) -> None:
    source, mount = tmp_path / "source", tmp_path / "mount"
    source.write_bytes(b"content")
    mount.mkdir()
    try:
        (mount / "link").symlink_to(source)
    except OSError as error:
        pytest.skip(f"symlink creation unavailable: {error.errno}")
    listing = plumbing.listing(plumbing.Mount("data", mount, None))
    assert listing["ok"] is False, "symlink must fail the listing"
    assert listing["entries"] == [{"path": "link", "nbytes": (mount / "link").lstat().st_size,
                                    "symlink": True}]


def test_listing_refuses_symbolic_link_metadata(tmp_path: Path,
                                               monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise link metadata even on hosts that cannot create symbolic links."""
    linked = tmp_path / "link"
    linked.write_bytes(b"content")
    mount = plumbing.Mount("data", tmp_path, None)
    assert plumbing.listing(mount)["ok"] is True
    original = Path.lstat
    info = original(linked)
    link_stat = os.stat_result((stat.S_IFLNK | 0o777, *tuple(info)[1:]))
    def lstat(path: Path) -> os.stat_result:
        return link_stat if path == linked else original(path)
    monkeypatch.setattr(Path, "lstat", lstat)
    listing = plumbing.listing(mount)
    assert listing["ok"] is False, "symbolic link metadata must fail the listing"
    assert listing["entries"] == [{"path": "link", "nbytes": len(b"content"), "symlink": True}]


@pytest.mark.parametrize("fault,refusal", [("revision", "plumbing-model-revision"),
                                          ("counts", "plumbing-input-counts")])
def test_plumbing_input_integrity_has_specific_identity(tmp_path: Path, fault: str,
                                                       refusal: str) -> None:
    mounts = [plumbing.Mount("model" if fault == "revision" else "arc", tmp_path, None)]
    with pytest.raises(plumbing.PlumbingRefused) as caught:
        plumbing.input_mount_check(mounts, "unknown-revision")
    assert caught.value.refusal_id == refusal


@pytest.mark.parametrize("entry", ["basic", "large-object"])
@pytest.mark.parametrize("shape", ["equal", "parent"])
def test_library_output_overlap_is_refused(job: Job, entry: str, shape: str) -> None:
    output = job.own if shape == "equal" else job.own.parent
    caught = None
    try:
        if entry == "basic":
            import dataclasses
            _run(dataclasses.replace(job, out=output))
        else:
            plumbing.run_large_object(out=output, run_id=RUN_ID, flavor=FLAVOR,
                                      own_prefix=job.own, size_gb=0.000001)
    except Exception as error:
        caught = error
    assert isinstance(caught, plumbing.PlumbingRefused), "library entry must keep overlap refusal"
    assert caught.refusal_id == "plumbing-output-overlap"
    assert not (output / status.STATUS_FILE).exists()
