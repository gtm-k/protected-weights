"""``cloudrun.watchdog``: progress, heartbeat, the RSS and projection aborts (PLAN.md P6, F22).

The required fixtures: a fake RSS provider triggers the abort; child RSS is counted; completed = 0
does not divide; the projection abort fires. The stage-level bound of a hung process worker
(F22) is in ``test_stages.py``; the thread-executor fallback (the watchdog ends the process
itself) runs here in a child interpreter.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

from cloudrun import status, watchdog
from cloudrun.watchdog import Watchdog, WatchdogAbort
from tests.cloudrun.support import run_python


@pytest.mark.parametrize("version", ["v1", "v2"])
@pytest.mark.parametrize("kind,file,shmem,dirty,writeback,compared", [
    ("clean", 900, 0, 0, 0, 50),
    ("shmem", 900, 850, 0, 0, 900),
    ("dirty", 900, 0, 850, 0, 900),
    ("writeback", 900, 0, 0, 850, 900),
    ("anon", 50, 0, 0, 0, 900),
])
def test_clean_cache_memory_rule(tmp_path: Path, version: str, kind: str, file: int,
                                 shmem: int, dirty: int, writeback: int, compared: int) -> None:
    limit, usage = (("memory.max", "memory.current") if version == "v2" else
                    ("memory.limit_in_bytes", "memory.usage_in_bytes"))
    names = (("file", "shmem", "file_dirty", "file_writeback") if version == "v2" else
             ("total_cache", "total_shmem", "total_dirty", "total_writeback"))
    (tmp_path / limit).write_text("1000")
    (tmp_path / usage).write_text("950")
    (tmp_path / "memory.stat").write_text("".join(
        f"{name} {value}\n" for name, value in zip(names, (file, shmem, dirty, writeback), strict=True)))
    dog = Watchdog(tmp_path, total_units=1, abort_after_projected_seconds=None,
                   cgroup_root=tmp_path, rss=lambda: 1, disk=lambda: 0)
    reason = dog.sample()
    assert (reason is not None) == (compared > 850), "clean-cache abort decision"
    sample = watchdog.memory_sample(tmp_path / usage, 1)
    assert sample.compared_memory_bytes == compared, "compared memory excludes only clean cache"
    assert sample.raw_usage_bytes == 950, "raw cgroup usage remains observable"
    assert sample.dirty_writeback_bytes == dirty + writeback, "dirty/writeback stay counted"
    if reason is not None:
        dog._ended.set()
        dog.abort(reason)
        abort = lines(tmp_path / watchdog.PROGRESS_FILE)[-1]
        assert abort.get("raw_usage_bytes") == 950, "abort raw usage"
        assert abort.get("compared_memory_bytes") == compared, "abort compared memory"
        assert abort.get("dirty_writeback_bytes") == dirty + writeback, "abort dirty/writeback"


@pytest.mark.parametrize("kind", ["missing", "wrong", "stat-missing", "unlimited"])
def test_supplied_cgroup_is_never_host_fallback(tmp_path: Path, kind: str) -> None:
    root = tmp_path / "controller"
    if kind != "missing":
        root.mkdir()
    if kind in ("stat-missing", "unlimited"):
        (root / "memory.max").write_text("max" if kind == "unlimited" else "1000")
    if kind == "unlimited":
        (root / "memory.stat").write_text("file 0\nshmem 0\nfile_dirty 0\nfile_writeback 0\n")
        (root / "memory.current").write_text("1")
        assert watchdog.memory_budget(root)[2] == "cgroup-unlimited", "unlimited source is explicit"
    else:
        caught: watchdog.MemoryRefused | None = None
        try:
            watchdog.memory_budget(root)
        except watchdog.MemoryRefused as error:
            caught = error
        assert caught is not None, "supplied controller must be usable"
        assert caught.refusal_id == "cgroup-controller", "supplied controller refusal id"


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_tree_rss_helper_errors_reach_abort(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import threading

    signal = threading.Event()
    dog = Watchdog(tmp_path, total_units=1, abort_after_projected_seconds=None,
                   disk=lambda: 0, sample_seconds=0.001)
    def fail(*args: object) -> None:
        raise OSError("tree helper failed")
    def abort(reason: str) -> None:
        assert reason == "sampler OSError"
        signal.set()
    monkeypatch.setattr(watchdog, "_tree_rss_into", fail)
    monkeypatch.setattr(dog, "abort", abort)
    dog.start()
    try:
        assert signal.wait(5), "tree helper failure must reach sampler abort"
    finally:
        dog.stop()


@pytest.mark.parametrize("kind", ["v2", "v1", "both", "v1-smaller", "unlimited"])
def test_cgroup_limit_uses_its_own_usage(tmp_path: Path, kind: str,
                                      monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    import psutil  # type: ignore[import-untyped]  # Pinned runtime has no psutil stubs.

    monkeypatch.setattr(psutil, "virtual_memory", lambda: SimpleNamespace(total=10000))
    root = tmp_path / "cgroup"
    root.mkdir()
    (root / "memory.stat").write_text("file 0\nshmem 0\nfile_dirty 0\nfile_writeback 0\ntotal_cache 0\ntotal_shmem 0\ntotal_dirty 0\ntotal_writeback 0\n")
    if kind in ("v2", "both", "v1-smaller", "unlimited"):
        (root / "memory.max").write_text("max" if kind == "unlimited" else "1000")
        (root / "memory.current").write_text("851")
    if kind in ("v1", "both", "v1-smaller", "unlimited"):
        (root / "memory.limit_in_bytes").write_text(
            str(2**63 - 4096) if kind == "unlimited" else "500" if kind == "v1-smaller" else "2000")
        (root / "memory.usage_in_bytes").write_text("426" if kind == "v1-smaller" else "1701")
    expected = (1000 if kind in ("v2", "both") else 2000 if kind == "v1" else
                500 if kind == "v1-smaller" else 10000)
    assert watchdog.total_ram(root) == expected
    dog = Watchdog(tmp_path, total_units=1, abort_after_projected_seconds=None,
                   cgroup_root=root, rss=lambda: 1, disk=lambda: 0)
    reason = dog.sample()
    if kind in ("unlimited", "empty", "absent"):
        assert reason is None and dog.memory_source == "cgroup-unlimited"
    else:
        assert reason is not None and reason.startswith("cgroup ")
        assert dog.peak_rss == 1
        exits = Exits()
        dog.kill, dog.exit_process, dog.grace_seconds = exits.kill, exits.exit, 0
        dog.abort(reason)
        record = lines(tmp_path / watchdog.PROGRESS_FILE)[-1]
        assert record["host_ram_bytes"] == 10000
        assert record["effective_ram_bytes"] == expected
        assert record["source"] == ("cgroup-v1" if kind in ("v1", "v1-smaller") else "cgroup-v2")


def test_abort_kills_and_exits_even_if_record_write_fails(tmp_path: Path,
                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    exits = Exits()
    dog = make(tmp_path, exits=exits)

    def fail(*args: object) -> None:
        assert exits.kills == 1, "children must be killed before recording"
        raise OSError("full disk")

    monkeypatch.setattr(dog, "_write", fail)
    with pytest.raises(OSError, match="full disk"):
        dog.abort("rss 999 bytes")
    assert exits.codes == [watchdog.ABORT_EXIT_CODE]


def test_zero_cgroup_limit_is_finite(tmp_path: Path) -> None:
    (tmp_path / "memory.max").write_text("0")
    (tmp_path / "memory.current").write_text("1")
    (tmp_path / "memory.stat").write_text("file 0\nshmem 0\nfile_dirty 0\nfile_writeback 0\n")
    assert watchdog.total_ram(tmp_path) == 0
    dog = Watchdog(tmp_path, total_units=1, abort_after_projected_seconds=None,
                   cgroup_root=tmp_path, rss=lambda: 0, disk=lambda: 0)
    assert str(dog.sample()).startswith("cgroup 1 bytes passed 85% of RAM (0 bytes)")


def test_cgroup_effective_limit_does_not_exceed_host(tmp_path: Path,
                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    import psutil

    monkeypatch.setattr(psutil, "virtual_memory", lambda: SimpleNamespace(total=1000))
    (tmp_path / "memory.max").write_text("2000")
    (tmp_path / "memory.current").write_text("900")
    (tmp_path / "memory.stat").write_text("file 0\nshmem 0\nfile_dirty 0\nfile_writeback 0\n")
    assert watchdog.total_ram(tmp_path) == 1000
    dog = Watchdog(tmp_path, total_units=1, abort_after_projected_seconds=None,
                   cgroup_root=tmp_path, rss=lambda: 0, disk=lambda: 0)
    assert str(dog.sample()).startswith("cgroup 900 bytes passed 85% of RAM (1000 bytes)")


@pytest.mark.parametrize("reason,identifier", [
    ("rss 1000 bytes", "watchdog-rss"), ("cgroup 1000 bytes", "watchdog-cgroup"),
    ("elapsed 10 s", "watchdog-elapsed"), ("projected finish 10 s", "watchdog-projection"),
    ("sampler OSError", "watchdog-sampler"),
])
def test_watchdog_reason_identifiers_are_fixed(reason: str, identifier: str) -> None:
    assert WatchdogAbort(reason).refusal_id == identifier


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_sampler_failure_enters_abort_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import threading

    dog = make(tmp_path)
    aborted = threading.Event()

    def fail() -> str | None:
        raise OSError("sample failure")

    def abort(reason: str) -> None:
        assert reason == "sampler OSError"
        aborted.set()

    monkeypatch.setattr(dog, "sample", fail)
    monkeypatch.setattr(dog, "abort", abort)
    dog.sample_seconds = 0.001
    dog.start()
    assert aborted.wait(5), "sampler failure must abort"
    dog.stop()


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class Exits:
    def __init__(self) -> None:
        self.codes: list[int] = []
        self.kills = 0

    def exit(self, code: int) -> None:
        self.codes.append(code)

    def kill(self) -> int:
        self.kills += 1
        return 0


def make(tmp_path: Path, *, total: int = 100, limit: float | None = None, ram: int = 1000,
         rss: int = 0, clock: Clock | None = None, exits: Exits | None = None) -> Watchdog:
    tmp_path.mkdir(parents=True, exist_ok=True)
    exits = exits or Exits()
    return Watchdog(
        tmp_path,
        total_units=total,
        abort_after_projected_seconds=limit,
        ram_bytes=ram,
        rss=lambda: rss,
        disk=lambda: 0,
        clock=clock or Clock(),
        grace_seconds=0.01,
        kill=exits.kill,
        exit_process=exits.exit,
    )


def lines(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_a_fake_rss_provider_triggers_the_abort(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    exits = Exits()
    dog = make(tmp_path, rss=851, exits=exits)
    reason = dog.sample()
    assert reason is not None and reason.startswith("rss 851 bytes passed 85% of RAM (1000 bytes)")
    with status.stage_status(tmp_path, status.StageIdentity("encode", "magnitude", "p", "dev", "r"),
                             status.Provenance(*[None] * 8)):
        dog.abort(reason)
    out = capsys.readouterr().out
    assert watchdog.ABORT_PREFIX in out and exits.kills == 1 and exits.codes == [3]
    records = lines(tmp_path / watchdog.PROGRESS_FILE)
    assert records[-1]["kind"] == "abort" and records[-1]["reason"] == reason
    # The watchdog ended the open stage itself; the context's own end line follows it.
    ends = [line for line in lines(tmp_path / status.STATUS_FILE) if line["utc_end"] is not None]
    assert ends[0]["ok"] is False and ends[0]["stage"] == "encode"


def test_rss_at_exactly_85_percent_does_not_abort(tmp_path: Path) -> None:
    assert make(tmp_path, rss=850).sample() is None
    assert make(tmp_path / "b", rss=851).sample() is not None


def test_the_sampler_thread_aborts_on_rss(tmp_path: Path) -> None:
    exits = Exits()
    dog = make(tmp_path, rss=999, exits=exits)
    dog.sample_seconds = 0.01
    dog.start()
    deadline = time.monotonic() + 10
    while not exits.codes and time.monotonic() < deadline:
        time.sleep(0.01)
    dog.stop()
    assert exits.codes == [watchdog.ABORT_EXIT_CODE] and dog.aborted is not None


def test_child_rss_is_counted(tmp_path: Path) -> None:
    holding = 300 * 1024 * 1024
    child = subprocess.Popen(
        [sys.executable, "-c",
         f"import sys, time\nb = bytearray({holding})\nb[::4096] = b'x' * len(b[::4096])\n"
         "print('ready', flush=True)\ntime.sleep(60)\n"],
        stdout=subprocess.PIPE, text=True,
    )
    assert child.stdout is not None and child.stdout.readline().strip() == "ready"
    tree = watchdog.process_tree_rss()
    own_child = watchdog.process_tree_rss(child.pid)
    child.kill()
    child.wait()
    after = watchdog.process_tree_rss()
    assert tree is not None and own_child is not None and after is not None
    assert own_child > 250 * 1024 * 1024
    assert tree - after > 250 * 1024 * 1024


def test_child_rss_of_a_spawned_process_is_counted() -> None:
    """multiprocessing's spawn children (the pool workers) are found too."""
    import multiprocessing

    process = multiprocessing.get_context("spawn").Process(target=time.sleep, args=(30,))
    process.start()
    time.sleep(2)
    measured = watchdog.process_tree_rss(process.pid)
    with_child = watchdog.process_tree_rss()
    process.kill()
    process.join()
    assert measured is not None and measured > 1024 * 1024
    assert with_child is not None and with_child > measured


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_an_ended_process_is_not_measured() -> None:
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait()
    assert watchdog.process_tree_rss(child.pid) is None


def test_an_unmeasured_sample_is_skipped_not_zero(tmp_path: Path) -> None:
    dog = Watchdog(tmp_path, total_units=10, abort_after_projected_seconds=None, ram_bytes=1000,
                   rss=lambda: None, disk=lambda: 0)
    assert dog.sample() is None and dog.peak_rss is None


def test_completed_zero_does_not_divide(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    clock = Clock()
    dog = make(tmp_path, limit=400, clock=clock)
    clock.now = 100.0
    assert dog.projection() is None
    assert dog.reason(0) is None
    record = dog.heartbeat()
    assert record["projected_finish_seconds"] == watchdog.UNKNOWN
    assert '"projected_finish_seconds": "unknown"' in capsys.readouterr().out


def test_the_projection_abort_fires_after_ten_percent(tmp_path: Path) -> None:
    clock = Clock()
    dog = make(tmp_path, total=100, limit=400, clock=clock)
    clock.now = 50.0
    dog.completed = 9  # projected 555.6 s, but only 9 % of the work: no abort
    assert dog.reason(0) is None
    dog.completed = 10  # projected 500 s > 400 s at 10 %
    reason = dog.reason(0)
    assert reason is not None and reason.startswith("projected finish 500.0 s passed")
    dog.completed = 20  # projected 250 s: within the limit
    assert dog.reason(0) is None


def test_elapsed_past_the_limit_aborts_at_any_fraction(tmp_path: Path) -> None:
    """A worker that hangs before 10 %: elapsed is a lower bound of every projection."""
    clock = Clock()
    dog = make(tmp_path, total=100, limit=400, clock=clock)
    clock.now = 400.0
    assert dog.reason(0) is None
    clock.now = 400.5
    reason = dog.reason(0)
    assert reason is not None and reason.startswith("elapsed 400.5 s passed")


def test_progress_lines_go_to_stdout_and_the_progress_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    dog = make(tmp_path, total=10)
    dog.set_phase("encode")
    dog.progress("a.weight", 1, 2, 4)
    dog.progress("b.weight", 2, 2, 0)
    dog.credit(1)
    out = [line for line in capsys.readouterr().out.splitlines()
           if line.startswith(watchdog.PROGRESS_PREFIX)]
    assert len(out) == 2
    first = json.loads(out[0][len(watchdog.PROGRESS_PREFIX):])
    assert (first["phase"], first["tensor"], first["completed_units"], first["total_units"]) == (
        "encode", "a.weight", 4, 10)
    assert [r["tensor"] for r in lines(tmp_path / watchdog.PROGRESS_FILE)] == ["a.weight", "b.weight"]
    assert dog.completed == 5


def test_heartbeat_fields(tmp_path: Path) -> None:
    clock = Clock()
    dog = make(tmp_path, total=100, clock=clock)
    dog.completed = 25
    clock.now = 30.0
    record = dog.heartbeat()
    assert {key: record[key] for key in ("phase", "completed_units", "total_units",
                                         "elapsed_seconds", "projected_finish_seconds")} == {
        "phase": "start", "completed_units": 25, "total_units": 100, "elapsed_seconds": 30.0,
        "projected_finish_seconds": 120.0}


def test_after_an_abort_the_next_progress_raises(tmp_path: Path) -> None:
    dog = make(tmp_path)
    dog._ended.set()  # the stage ends on its own: no grace exit
    dog.abort("elapsed test reason")
    with pytest.raises(WatchdogAbort, match="elapsed test reason"):
        dog.progress("a.weight", 1, 1, 1)
    with pytest.raises(WatchdogAbort, match="elapsed test reason"):
        dog.credit(1)


def test_total_units_must_be_positive(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="total_units must be a positive int"):
        make(tmp_path, total=0)


HUNG_THREAD = r"""
import sys, time
from pathlib import Path
from cloudrun import status, watchdog
out = Path(sys.argv[1])
out.mkdir(parents=True)
dog = watchdog.Watchdog(out, total_units=10, abort_after_projected_seconds=1,
                        sample_seconds=0.1, grace_seconds=0.5, ram_bytes=10**15)
identity = status.StageIdentity("encode", "magnitude", "test", "dev", "run")
with dog:
    with status.stage_status(out, identity, status.Provenance(*[None] * 8)):
        time.sleep(600)  # a task that never finishes on the thread executor
"""


def test_a_hung_thread_task_is_ended_by_the_watchdog(tmp_path: Path) -> None:
    out = tmp_path / "out"
    begin = time.monotonic()
    result = run_python("-c", HUNG_THREAD, str(out), timeout=120)
    assert time.monotonic() - begin < 60
    assert result.returncode == watchdog.ABORT_EXIT_CODE, result.stdout + result.stderr
    assert watchdog.ABORT_PREFIX in result.stdout
    start, end = lines(out / status.STATUS_FILE)
    assert start["ok"] is None and end["ok"] is False and end["stage"] == "encode"
    assert end["utc_start"] == start["utc_start"] and end["utc_end"] is not None
    abort = lines(out / watchdog.PROGRESS_FILE)[-1]
    assert abort["kind"] == "abort" and str(abort["reason"]).startswith("elapsed")
