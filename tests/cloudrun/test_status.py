"""Status lines and the end-status ``finally``."""

from __future__ import annotations

import ast
import json
import os
import threading
from pathlib import Path

import pytest

from cloudrun import status
from tests.cloudrun.support import PACKAGE_ROOT, run_python


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_failed_stage_retains_end_when_journal_write_fails(tmp_path: Path,
                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    records: list[dict[str, object]] = []
    real_emit = status.emit
    original = RuntimeError("original work error")
    def emit(out: Path, record: dict[str, object]) -> None:
        if record["utc_end"] is not None:
            raise OSError("journal full")
        real_emit(out, record)
    monkeypatch.setattr(status, "emit", emit)
    raised: BaseException | None = None
    try:
        with status.stage_status(tmp_path, status.StageIdentity("encode", "magnitude", "p", "dev", "r"),
                                 status.Provenance(*[None] * 8), records=records):
            raise original
    except BaseException as error:
        raised = error
    assert raised is original, "journal failure must preserve original work exception"
    assert records[-1]["error_type"] == "RuntimeError", "end record survives independently"
    assert records[-1]["ok"] is False


def test_pilot_error_maps_its_code_and_section() -> None:
    from quantlab import ErrorCode, ErrorSection, PilotError

    fields = status.error_fields(PilotError(ErrorCode.RESOURCE_CAP, ErrorSection.WORKER))
    assert fields["error_code"] == "RESOURCE_CAP", "PilotError code reaches status"
    assert fields["error_check"] == "worker", "PilotError section reaches status"

SENTINELS = {
    "HF_TOKEN": "h" + "f_SentinelTokenValueThatMustNeverPrint0001",
    "CLOUDRUN_REVISION": "1" * 40,
    "CLOUDRUN_ARCHIVE_SHA256": "2" * 64,
    "CLOUDRUN_SOURCE_SHA": "3" * 40,
    "CLOUDRUN_LOCK_SHA256": "4" * 64,
    "CLOUDRUN_SENTINEL_PATH": "/sentinel/path/that/must/never/print",
}


@pytest.mark.parametrize("failure", ["count", "pool", "refused", "decode", "watchdog", "ok"])
def test_end_record_names_the_error_without_its_message(tmp_path: Path, failure: str) -> None:
    program = '''
import sys
from pathlib import Path
from concurrent.futures.process import BrokenProcessPool
from cloudrun import stages, status, watchdog
from quantlab.hf32_contract import HF32Error, ErrorCode, Check
errors = {
    "count": HF32Error(ErrorCode.COUNT, check=Check.WORKER, tensor_name="weight"),
    "pool": BrokenProcessPool("private message"),
    "refused": stages.StageRefused("private message", refusal_id="fixture-refusal"),
    "decode": stages.DecodeFailed("private message", refusal_id="decode-anchor"),
    "watchdog": watchdog.WatchdogAbort("elapsed 10 s passed limit"),
}
with status.stage_status(Path(sys.argv[1]), status.StageIdentity("encode", "magnitude", "p",
                         "dev", "r"), status.Provenance(*[None] * 8)):
    if sys.argv[2] != "ok":
        raise errors[sys.argv[2]]
'''
    result = run_python("-c", program, str(tmp_path), failure)
    rows = _status_lines(result.stdout)
    assert len(rows) == 2, result.stderr
    end = rows[-1]
    fields = ("error_type", "error_code", "error_check", "error_tensor", "refusal_id")
    assert all(rows[0][key] is None for key in fields)
    expected = {
        "count": ("HF32Error", "COUNT", "worker", "weight", None),
        "pool": ("BrokenProcessPool", None, None, None, None),
        "refused": ("StageRefused", None, None, None, "fixture-refusal"),
        "decode": ("DecodeFailed", None, None, None, "decode-anchor"),
        "watchdog": ("WatchdogAbort", None, None, None, "watchdog-elapsed"),
        "ok": (None, None, None, None, None),
    }
    assert tuple(end[key] for key in fields) == expected[failure]
    assert end["ok"] is (failure == "ok")
    assert "private message" not in json.dumps(rows)
    assert (result.returncode == 0) is (failure == "ok")

# The stage body raises after writing one file, unless argv[2] is "ok".
_STAGE = """
import sys
from pathlib import Path
from cloudrun.status import Provenance, StageIdentity, stage_status

out = Path(sys.argv[1])
identity = StageIdentity(stage="encode", arm="magnitude", profile="qwen3-0.6b", mode="dev",
                         run_id="20261023T000000Z-0123abcd")
provenance = Provenance(source_sha="a" * 40, archive_sha256="b" * 64, hub_commit_sha="c" * 40,
                        lock_sha256="d" * 64, image_digest="sha256:" + "e" * 64,
                        model_revision="f" * 40, device="cpu", flavor="cpu-basic")
with stage_status(out, identity, provenance):
    (out / "payload.bin").write_bytes(b"x" * 1234)
    if sys.argv[2] != "ok":
        raise RuntimeError("planted stage failure")
"""


def _status_lines(stdout: str) -> list[dict[str, object]]:
    return [
        json.loads(line[len(status.STATUS_PREFIX) :])
        for line in stdout.splitlines()
        if line.startswith(status.STATUS_PREFIX)
    ]


def _run_stage(tmp_path: Path, mode: str) -> tuple[int, str, str, Path]:
    out = tmp_path / "out"
    env = {**os.environ, **SENTINELS}
    result = run_python("-c", _STAGE, str(out), mode, env=env)
    return result.returncode, result.stdout, result.stderr, out


def test_successful_stage_prints_start_and_end_lines(tmp_path: Path) -> None:
    code, stdout, stderr, out = _run_stage(tmp_path, "ok")
    assert code == 0, stderr
    start, end = _status_lines(stdout)
    assert list(start) == list(status.FIELDS) == list(end)
    assert (start["ok"], start["utc_end"], start["bytes_written"]) == (None, None, None)
    assert end["ok"] is True
    assert end["bytes_written"] == 1234
    assert end["utc_start"] == start["utc_start"]
    assert isinstance(end["utc_end"], str)
    assert end["stage"] == "encode" and end["source_sha"] == "a" * 40
    assert end["hf_job_id"] is None
    lines = (out / status.STATUS_FILE).read_text(encoding="utf-8").splitlines()
    assert [json.loads(line) for line in lines] == [start, end]


def test_exception_still_writes_end_line_and_traceback(tmp_path: Path) -> None:
    code, stdout, stderr, out = _run_stage(tmp_path, "fail")
    assert code != 0
    assert "Traceback (most recent call last)" in stderr
    assert "RuntimeError: planted stage failure" in stderr
    start, end = _status_lines(stdout)
    assert start["ok"] is None
    assert end["ok"] is False
    assert end["bytes_written"] == 1234
    persisted = [
        json.loads(line)
        for line in (out / status.STATUS_FILE).read_text(encoding="utf-8").splitlines()
    ]
    assert persisted == [start, end]


def test_success_has_null_error_fields_inside_an_outer_finally(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="outer"):
        try:
            raise RuntimeError("outer")
        finally:
            with status.stage_status(tmp_path, status.StageIdentity("encode", None, None,
                                     None, None), status.Provenance(*[None] * 8)):
                pass
    end = json.loads((tmp_path / status.STATUS_FILE).read_text().splitlines()[-1])
    assert end["ok"] is True
    assert all(end[name] is None for name in status.ERROR_FIELDS)


def test_terminal_writer_failure_is_recorded_and_propagates_unchanged(tmp_path: Path) -> None:
    original = OSError("terminal failure")

    def writer(record: dict[str, object]) -> None:
        raise original

    with pytest.raises(OSError) as error:
        with status.stage_status(tmp_path, status.StageIdentity("publish", None, None, None, None),
                                 status.Provenance(*[None] * 8)):
            status.set_end_writer(writer)
    assert error.value is original
    end = json.loads((tmp_path / status.STATUS_FILE).read_text().splitlines()[-1])
    assert end["ok"] is False and end["error_type"] == "OSError"


def test_terminal_writer_does_not_replace_a_body_failure(tmp_path: Path) -> None:
    original = RuntimeError("body failure")

    def writer(record: dict[str, object]) -> None:
        raise OSError("secondary failure")

    with pytest.raises(RuntimeError) as error:
        with status.stage_status(tmp_path, status.StageIdentity("publish", None, None, None, None),
                                 status.Provenance(*[None] * 8)):
            status.set_end_writer(writer)
            raise original
    assert error.value is original


def test_terminal_writer_requires_an_active_stage() -> None:
    with pytest.raises(RuntimeError, match="terminal writer needs an active stage"):
        status.set_end_writer(lambda _: None)


@pytest.mark.parametrize("mode", ["ok", "fail"])
def test_no_environment_value_appears_in_any_status_line(tmp_path: Path, mode: str) -> None:
    _, stdout, stderr, out = _run_stage(tmp_path, mode)
    status_text = "\n".join(
        [line for line in stdout.splitlines() if line.startswith(status.STATUS_PREFIX)]
        + (out / status.STATUS_FILE).read_text(encoding="utf-8").splitlines()
    )
    environment = {**os.environ, **SENTINELS}
    leaked = sorted(
        name for name, value in environment.items() if len(value) >= 8 and value in status_text
    )
    assert leaked == []
    for value in SENTINELS.values():
        assert value not in stdout
        assert value not in stderr


# Measurement fails at the end of a stage. argv[2]: the body succeeds ("ok") or raises ("fail").
# argv[3]: a caller meter raises ("meter"), the default measurement raises ("walk"), a caller
# meter raises SystemExit ("exit"), or the measurement thread cannot start ("start").
_STAGE_BROKEN_MEASUREMENT = """
import sys
import threading
from pathlib import Path
from cloudrun import status
from cloudrun.status import Provenance, StageIdentity, stage_status

def broken_measurement(*_):
    raise OSError("planted measurement failure")

def exiting_meter():
    raise SystemExit(3)

def broken_start(self):
    raise RuntimeError("planted thread start failure")

out = Path(sys.argv[1])
identity = StageIdentity(stage="encode", arm="magnitude", profile="qwen3-0.6b", mode="dev",
                         run_id="20261023T000000Z-0123abcd")
provenance = Provenance(None, None, None, None, None, None, None, None)
meter = broken_measurement
if sys.argv[3] == "walk":
    status.bytes_under = broken_measurement
    meter = None
if sys.argv[3] == "exit":
    meter = exiting_meter
if sys.argv[3] == "start":
    threading.Thread.start = broken_start
    meter = None
with stage_status(out, identity, provenance, meter=meter):
    (out / "payload.bin").write_bytes(b"x" * 10)
    if sys.argv[2] != "ok":
        raise RuntimeError("planted stage failure")
"""
NULL_RESOURCES = {name: None for name in status.RESOURCE_FIELDS}


def _run_broken_measurement(
    tmp_path: Path, body: str, source: str
) -> tuple[int, str, str, list[dict[str, object]]]:
    out = tmp_path / "out"
    result = run_python("-c", _STAGE_BROKEN_MEASUREMENT, str(out), body, source)
    persisted = [
        json.loads(line)
        for line in (out / status.STATUS_FILE).read_text(encoding="utf-8").splitlines()
    ]
    assert _status_lines(result.stdout) == persisted
    return result.returncode, result.stdout, result.stderr, persisted


@pytest.mark.parametrize("source", ["meter", "walk"])
def test_measurement_failure_with_successful_body_keeps_ok_true_and_null_resources(
    tmp_path: Path, source: str
) -> None:
    code, _, stderr, lines = _run_broken_measurement(tmp_path, "ok", source)
    assert code == 0, stderr
    start, end = lines
    assert start["ok"] is None
    assert end["ok"] is True
    assert {name: end[name] for name in status.RESOURCE_FIELDS} == NULL_RESOURCES
    assert "Exception in thread cloudrun-status-measure" in stderr
    assert "OSError: planted measurement failure" in stderr
    assert status.MEASUREMENT_NO_RESULT in stderr.splitlines()


@pytest.mark.parametrize("source", ["meter", "walk"])
def test_measurement_failure_with_failing_body_propagates_the_stage_error(
    tmp_path: Path, source: str
) -> None:
    code, _, stderr, lines = _run_broken_measurement(tmp_path, "fail", source)
    assert code != 0
    _, end = lines
    assert end["ok"] is False
    assert {name: end[name] for name in status.RESOURCE_FIELDS} == NULL_RESOURCES
    assert "OSError: planted measurement failure" in stderr
    assert "Traceback (most recent call last)" in stderr
    assert stderr.strip().splitlines()[-1] == "RuntimeError: planted stage failure"
    assert "During handling of the above exception" not in stderr


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_in_process_measurement_failure_does_not_replace_or_chain_the_stage_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    identity = status.StageIdentity("decode", "hqq4", "qwen3-0.6b", "dev", "r")
    provenance = status.Provenance(None, None, None, None, None, None, None, None)

    def broken() -> status.Resources:
        raise OSError("planted measurement failure")

    with pytest.raises(RuntimeError, match="planted stage failure") as raised:
        with status.stage_status(tmp_path, identity, provenance, meter=broken):
            raise RuntimeError("planted stage failure")
    assert raised.value.__context__ is None
    _, end = _status_lines(capsys.readouterr().out)
    assert end["ok"] is False
    assert {name: end[name] for name in status.RESOURCE_FIELDS} == NULL_RESOURCES


@pytest.mark.parametrize("body", ["ok", "fail"])
def test_thread_start_failure_is_the_stage_error_and_the_end_line_is_written(
    tmp_path: Path, body: str
) -> None:
    code, _, stderr, lines = _run_broken_measurement(tmp_path, body, "start")
    assert code != 0
    start, end = lines
    assert start["ok"] is None
    assert end["ok"] is False
    assert {name: end[name] for name in status.RESOURCE_FIELDS} == NULL_RESOURCES
    assert stderr.strip().splitlines()[-1] == "RuntimeError: planted thread start failure"
    assert "During handling of the above exception" not in stderr
    assert "planted stage failure" not in stderr
    assert status.MEASUREMENT_NO_RESULT in stderr.splitlines()
    assert not (tmp_path / "out" / "payload.bin").exists()  # the body never ran


def test_in_process_thread_start_failure_propagates_unchained(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken_start(self: threading.Thread) -> None:
        raise RuntimeError("planted thread start failure")

    monkeypatch.setattr(threading.Thread, "start", broken_start)
    identity = status.StageIdentity("score", "original", "qwen3-0.6b", "dev", "r")
    provenance = status.Provenance(None, None, None, None, None, None, None, None)
    ran: list[bool] = []
    with pytest.raises(RuntimeError, match="planted thread start failure") as raised:
        with status.stage_status(tmp_path, identity, provenance):
            ran.append(True)
    assert ran == []
    assert raised.value.__context__ is None
    captured = capsys.readouterr()
    _, end = _status_lines(captured.out)
    assert end["ok"] is False
    assert {name: end[name] for name in status.RESOURCE_FIELDS} == NULL_RESOURCES
    assert status.MEASUREMENT_NO_RESULT in captured.err.splitlines()


@pytest.mark.parametrize("body", ["ok", "fail"])
def test_system_exit_meter_keeps_the_stage_outcome_with_a_fixed_diagnostic(
    tmp_path: Path, body: str
) -> None:
    code, _, stderr, lines = _run_broken_measurement(tmp_path, body, "exit")
    _, end = lines
    assert {name: end[name] for name in status.RESOURCE_FIELDS} == NULL_RESOURCES
    assert "SystemExit" not in stderr
    if body == "ok":
        assert code == 0
        assert end["ok"] is True
        assert stderr.strip().splitlines() == [status.MEASUREMENT_NO_RESULT]
    else:
        assert code != 0
        assert end["ok"] is False
        assert status.MEASUREMENT_NO_RESULT in stderr.splitlines()
        assert stderr.strip().splitlines()[-1] == "RuntimeError: planted stage failure"
        assert "During handling of the above exception" not in stderr


def test_status_module_never_reads_the_environment() -> None:
    tree = ast.parse((PACKAGE_ROOT / "status.py").read_text(encoding="utf-8"))
    names = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    names |= {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    assert not names & {"environ", "getenv", "environb", "putenv"}


def test_in_process_stage_status_and_custom_meter(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    identity = status.StageIdentity(
        stage="score", arm="original", profile="qwen3-0.6b", mode="final", run_id="r", hf_job_id="j"
    )
    provenance = status.Provenance(None, None, None, None, None, None, None, None)
    meter_values = status.Resources(
        bytes_written=1, process_peak_rss_bytes=2, peak_cuda_bytes=3, scratch_disk_bytes=4
    )
    with status.stage_status(tmp_path / "o", identity, provenance, meter=lambda: meter_values):
        pass
    start, end = _status_lines(capsys.readouterr().out)
    assert end["ok"] is True and end["hf_job_id"] == "j"
    assert (
        end["bytes_written"],
        end["process_peak_rss_bytes"],
        end["peak_cuda_bytes"],
        end["scratch_disk_bytes"],
    ) == (1, 2, 3, 4)
    assert start["process_peak_rss_bytes"] is None


def test_in_process_exception_propagates_unchanged(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    identity = status.StageIdentity("decode", "hqq4", "qwen3-0.6b", "dev", "r")
    provenance = status.Provenance(None, None, None, None, None, None, None, None)
    with pytest.raises(KeyError, match="planted"):
        with status.stage_status(tmp_path, identity, provenance):
            raise KeyError("planted")
    _, end = _status_lines(capsys.readouterr().out)
    assert end["ok"] is False


def test_provenance_from_bootstrap_record() -> None:
    record: dict[str, object] = {
        "source_sha": "a" * 40,
        "archive_sha256": "b" * 64,
        "hub_commit_sha": None,
        "lock_sha256": "d" * 64,
        "image_digest": "sha256:" + "e" * 64,
    }
    provenance = status.provenance_from_record(
        record, model_revision="m", device="cuda:0", flavor="rtx-pro-6000"
    )
    assert provenance == status.Provenance(
        "a" * 40, "b" * 64, None, "d" * 64, "sha256:" + "e" * 64, "m", "cuda:0", "rtx-pro-6000"
    )
    with pytest.raises(TypeError, match="bootstrap record field source_sha"):
        status.provenance_from_record(
            {**record, "source_sha": 7}, model_revision=None, device=None, flavor=None
        )
