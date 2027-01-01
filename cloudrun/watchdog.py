"""Watchdog for the encode and validate stages (PLAN.md P6; RU-A finding F22).

- Every ``SAMPLE_SECONDS`` (5 s) it samples the resident memory of this process plus all its
  descendants (``process_tree_rss``) and the scratch use (bytes used on the work directory's
  filesystem above the level at start; race-free while workers create and delete temp files).
- For each finished tensor a ``CLOUDRUN-PROGRESS`` line goes to stdout, flushed, and to
  ``<out>/encode-progress.jsonl``.
- Every ``HEARTBEAT_SECONDS`` (60 s) a ``CLOUDRUN-HEARTBEAT`` line carries the phase, completed and
  total work units, elapsed seconds and the projected finish ``elapsed * total / completed``,
  printed as ``"unknown"`` while completed = 0.
- Work units: each target element counts once in encode and once in validate, and each codec
  call's closing pass (the fold and anchor) counts one unit when the call returns. So an
  ``encode validate`` chain has ``2 * target elements + 2`` units.
- Abort when cgroup usage minus clean file cache (or host process-tree RSS) passes
  ``RSS_FRACTION`` (85 %) of the effective limit, or when the projected finish
  passes ``abort_after_projected_seconds`` after at least ``PROJECTION_MIN_FRACTION`` (10 %) of the
  work. Elapsed time is a lower bound of every projection, so elapsed time past that limit also
  aborts, at any fraction: this is what bounds a worker that hangs before 10 % (``_run`` waits
  with no timeout).

Abort, in order: kill every ``multiprocessing`` child (the process executor's workers), then
write one ``CLOUDRUN-WATCHDOG`` record (stdout and the progress file). The stage's ``_run``
raises ``BrokenProcessPool`` and the stage's own ``finally`` writes its end status line with
``ok: false``; with the thread executor the next progress callback raises :class:`WatchdogAbort`.
If the stage has not ended ``GRACE_SECONDS`` later (a hung thread task), the watchdog writes the
end status line itself, copying the open start line, publishes failure evidence within a grace
budget, and ends the process with ``os._exit(ABORT_EXIT_CODE)`` even if a write fails. A supplied
cgroup root selects its effective memory limit and usage; without one, host RAM is used.
Nothing is caught anywhere: there is no ``except`` in this module.
"""

from __future__ import annotations

import json
import multiprocessing
import os
import shutil
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

from cloudrun import arms, status
from cloudrun.publish import FailurePublisher

PROGRESS_PREFIX = "CLOUDRUN-PROGRESS "
HEARTBEAT_PREFIX = "CLOUDRUN-HEARTBEAT "
ABORT_PREFIX = "CLOUDRUN-WATCHDOG "
PROGRESS_FILE = arms.PROGRESS_FILE
SAMPLE_SECONDS = 5.0
HEARTBEAT_SECONDS = 60.0
GRACE_SECONDS = 30.0
RSS_FRACTION = 0.85
PROJECTION_MIN_FRACTION = 0.10
ABORT_EXIT_CODE = 3
UNKNOWN = "unknown"


class WatchdogAbort(RuntimeError):
    """The watchdog stopped the stage; its ``CLOUDRUN-WATCHDOG`` record says why."""

    def __init__(self, reason: str) -> None:
        self.refusal_id = abort_identifier(reason)
        super().__init__(reason)


def abort_identifier(reason: str) -> str:
    """Fixed identifiers for the watchdog's reason classes."""
    return {"rss": "watchdog-rss", "cgroup": "watchdog-cgroup", "elapsed": "watchdog-elapsed",
            "projected": "watchdog-projection", "sampler": "watchdog-sampler"}[
                reason.split(" ", 1)[0]]


def _tree_rss_into(root: int, result: list[int]) -> None:
    """Helper-thread body: the RSS sum of ``root`` and its descendants, appended to ``result``.

    Descendants come from ``psutil.Process.children(recursive=True)`` (a parent-map snapshot;
    ``psutil.pids()``, which ``process_iter`` uses, missed spawned children on the Windows test
    host). A process that ends during the measurement raises ``NoSuchProcess`` here. The caller
    treats only that race as an absent sample; every other helper error propagates.
    """
    import psutil  # type: ignore[import-untyped]  # No stubs in the pinned job runtime.

    process = psutil.Process(root)
    total = 0
    for member in (process, *process.children(recursive=True)):
        memory = member.as_dict(["memory_info"], ad_value=None)["memory_info"]
        total += 0 if memory is None else int(memory.rss)
    result.append(total)


def process_tree_rss(root_pid: int | None = None) -> int | None:
    """Resident bytes of ``root_pid`` (default: this process) plus all its descendants, or
    ``None`` (not measured) when a process ended during the measurement. A future retains helper
    errors so the caller can distinguish an ended process from an unusable sampler, without a
    handler in this module."""
    import psutil

    result: list[int] = []
    with ThreadPoolExecutor(max_workers=1) as helper:
        future = helper.submit(_tree_rss_into, os.getpid() if root_pid is None else root_pid, result)
        error = future.exception()
    if error is not None and not isinstance(error, psutil.NoSuchProcess):
        raise error
    return result[0] if result else None


class MemoryRefused(RuntimeError):
    """A supplied controller cannot provide the required memory evidence."""

    refusal_id = "cgroup-controller"


@dataclass(frozen=True)
class MemorySample:
    raw_usage_bytes: int | None
    compared_memory_bytes: int | None
    dirty_writeback_bytes: int | None
    memory_stat: dict[str, int] | None


def memory_sample(usage_path: Path | None, rss: int | None) -> MemorySample:
    """The one memory rule for the watchdog, probe and environment facts."""
    if usage_path is None:
        return MemorySample(rss, rss, None, None)
    stat_path = usage_path.parent / "memory.stat"
    if not stat_path.is_file():
        raise MemoryRefused("cgroup memory.stat is required")
    parts = dict(line.split() for line in stat_path.read_text(encoding="ascii").splitlines())
    # Kernel cgroup v2 memory.stat: file includes tmpfs/shared memory; shmem counts those
    # swap-backed file pages; file_dirty and file_writeback are dirty and writeback bytes.
    # https://docs.kernel.org/admin-guide/cgroup-v2.html#memory-interface-files
    # v1 cache includes shmem; total_* includes descendants (cache, shmem, dirty, writeback).
    # https://docs.kernel.org/admin-guide/cgroup-v1/memory.html#stat-file
    # Both active and inactive file pages are in file/cache. Only clean, non-shmem pages
    # can be dropped at once; conservatively keep dirty + writeback counted even if overlapping.
    names = (("file", "shmem", "file_dirty", "file_writeback")
             if usage_path.name == "memory.current" else
             ("total_cache", "total_shmem", "total_dirty", "total_writeback"))
    if any(name not in parts for name in names):
        raise MemoryRefused("cgroup memory.stat lacks required fields")
    fields = {name: int(parts[name]) for name in names}
    if any(value < 0 for value in fields.values()):
        raise MemoryRefused("cgroup memory.stat has a negative field")
    file, shmem, dirty, writeback = (fields[name] for name in names)
    raw = int(usage_path.read_text(encoding="ascii"))
    clean = max(0, file - shmem - dirty - writeback)
    return MemorySample(raw, max(0, raw - clean), dirty + writeback, fields)


def memory_budget(cgroup_root: Path | None = None) -> tuple[int, int, str, Path | None]:
    """Host bytes, effective bytes, source, and the matching cgroup usage file.

    Linux v1 unlimited sentinels are at least 2**60; v2 spells unlimited ``max``.
    Only an omitted root uses host RAM. Malformed/unreadable files propagate.
    """
    import psutil

    host = int(psutil.virtual_memory().total)
    candidates: list[tuple[int, str, Path]] = []
    unlimited: list[Path] = []
    if cgroup_root is not None:
        for limit_name, usage_name, source in (
            ("memory.max", "memory.current", "cgroup-v2"),
            ("memory.limit_in_bytes", "memory.usage_in_bytes", "cgroup-v1"),
        ):
            path = cgroup_root / limit_name
            if path.exists():
                raw = path.read_text(encoding="ascii").strip()
                usage = cgroup_root / usage_name
                if not (cgroup_root / "memory.stat").is_file():
                    raise MemoryRefused("cgroup memory.stat is required")
                if raw == "max":
                    unlimited.append(usage)
                else:
                    limit = int(raw)
                    if limit < 0:
                        raise MemoryRefused("cgroup memory limit is negative")
                    if 0 <= limit < 2**60:
                        candidates.append((limit, source, usage))
                    else:
                        unlimited.append(usage)
    if candidates:
        limit, source, usage = min(candidates, key=lambda row: row[0])
        return host, min(host, limit), source, usage
    if unlimited:
        return host, host, "cgroup-unlimited", unlimited[0]
    if cgroup_root is not None:
        raise MemoryRefused("supplied cgroup root has no memory controller limit file")
    return host, host, "host", None


def total_ram(cgroup_root: Path | None = None) -> int:
    """Effective memory figure; retained entry point for callers such as the probe."""
    return memory_budget(cgroup_root)[1]


def used_disk(path: Path) -> int:
    return int(shutil.disk_usage(path).used)


def kill_children() -> int:
    """Kill every live ``multiprocessing`` child; return how many were signalled."""
    children = multiprocessing.active_children()
    for child in children:
        child.kill()
    return len(children)


class Watchdog:
    """Progress, heartbeat and abort for one stage chain. ``start()`` runs the sampler thread."""

    def __init__(
        self,
        out: Path,
        *,
        total_units: int,
        abort_after_projected_seconds: float | None,
        ram_bytes: int | None = None,
        cgroup_root: Path | None = None,
        publish_to: Path | None = None,
        run_id: str | None = None,
        failure_publisher: FailurePublisher | None = None,
        rss: Callable[[], int | None] = process_tree_rss,
        disk: Callable[[], int] | None = None,
        clock: Callable[[], float] = time.monotonic,
        sample_seconds: float = SAMPLE_SECONDS,
        heartbeat_seconds: float = HEARTBEAT_SECONDS,
        grace_seconds: float = GRACE_SECONDS,
        kill: Callable[[], int] = kill_children,
        exit_process: Callable[[int], object] = os._exit,
    ) -> None:
        if type(total_units) is not int or total_units <= 0:
            raise ValueError("total_units must be a positive int")
        self.out = out
        self.total = total_units
        self.limit = abort_after_projected_seconds
        self.host_ram, effective, self.memory_source, self.usage_path = memory_budget(cgroup_root)
        self.ram = effective if ram_bytes is None else ram_bytes
        self.publish_to, self.run_id = publish_to, run_id
        self.failure_publisher = failure_publisher
        self.memory = MemorySample(None, None, None, None)
        self.rss = rss
        self.disk: Callable[[], int] = (lambda: used_disk(out)) if disk is None else disk
        self.clock = clock
        self.sample_seconds = sample_seconds
        self.heartbeat_seconds = heartbeat_seconds
        self.grace_seconds = grace_seconds
        self.kill = kill
        self.exit_process = exit_process
        self.phase = "start"
        self.completed = 0
        self.begin = clock()
        self.disk_at_start = self.disk()
        self.peak_rss: int | None = None
        self.peak_scratch: int | None = None
        self.aborted: str | None = None
        self._stop = threading.Event()
        self._ended = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ progress

    def set_phase(self, phase: str) -> None:
        self.phase = phase

    def progress(self, tensor: str, done: int, total: int, units: int) -> None:
        """One finished tensor: count its units and write its ``CLOUDRUN-PROGRESS`` line."""
        if self.aborted is not None:
            raise WatchdogAbort(self.aborted)
        with self._lock:
            self.completed += units
            record = {
                "kind": "progress",
                "phase": self.phase,
                "tensor": tensor,
                "done": done,
                "total": total,
                "completed_units": self.completed,
                "total_units": self.total,
                "elapsed_seconds": round(self.clock() - self.begin, 3),
                "utc": status.utc_now(),
            }
        self._write(PROGRESS_PREFIX, record)

    def credit(self, units: int) -> None:
        """Units of a closing pass (fold and anchor), counted when the codec call returns."""
        if self.aborted is not None:
            raise WatchdogAbort(self.aborted)
        with self._lock:
            self.completed += units

    def projection(self, now: float | None = None) -> float | None:
        """``elapsed * total / completed``; ``None`` while nothing is completed."""
        if self.completed == 0:
            return None
        elapsed = (self.clock() if now is None else now) - self.begin
        return elapsed * self.total / self.completed

    def heartbeat(self) -> dict[str, object]:
        now = self.clock()
        projected = self.projection(now)
        record: dict[str, object] = {
            "kind": "heartbeat",
            "phase": self.phase,
            "completed_units": self.completed,
            "total_units": self.total,
            "elapsed_seconds": round(now - self.begin, 3),
            "projected_finish_seconds": UNKNOWN if projected is None else round(projected, 3),
            "peak_rss_bytes": self.peak_rss,
            "scratch_bytes": self.peak_scratch,
            "utc": status.utc_now(),
        }
        self._write(HEARTBEAT_PREFIX, record)
        return record

    # ------------------------------------------------------------------ limits

    def sample(self) -> str | None:
        """Measure once, keep the peaks, and return the abort reason or ``None``. An RSS sample
        that could not be measured (``None``) is skipped, never read as zero."""
        rss = self.rss()
        scratch = self.disk() - self.disk_at_start
        if rss is not None:
            self.peak_rss = rss if self.peak_rss is None else max(self.peak_rss, rss)
        self.peak_scratch = scratch if self.peak_scratch is None else max(self.peak_scratch, scratch)
        self.memory = memory_sample(self.usage_path, rss)
        return self.reason(self.memory.compared_memory_bytes)

    def reason(self, rss: int | None, now: float | None = None) -> str | None:
        when = self.clock() if now is None else now
        if rss is not None and rss > RSS_FRACTION * self.ram:
            label = "rss" if self.usage_path is None else "cgroup"
            return f"{label} {rss} bytes passed {RSS_FRACTION:.0%} of RAM ({self.ram} bytes)"
        if self.limit is None:
            return None
        elapsed = when - self.begin
        if elapsed > self.limit:
            return f"elapsed {elapsed:.1f} s passed abort_after_projected_seconds {self.limit}"
        projected = self.projection(when)
        if (
            projected is not None
            and self.completed >= PROJECTION_MIN_FRACTION * self.total
            and projected > self.limit
        ):
            return (
                f"projected finish {projected:.1f} s passed abort_after_projected_seconds "
                f"{self.limit} after {self.completed} of {self.total} units"
            )
        return None

    # ------------------------------------------------------------------ thread

    def start(self) -> Watchdog:
        self._thread = threading.Thread(target=self._loop, name="cloudrun-watchdog", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        """The stage chain ended (either way): stop sampling; a pending grace exit is cancelled."""
        self._ended.set()
        self._stop.set()
        if (self._thread is not None and self._thread.ident is not None
                and self._thread is not threading.current_thread()):
            self._thread.join()

    def check(self) -> None:
        """A chain that outlives an abort must still fail before its successful end line."""
        if self.aborted is not None:
            raise WatchdogAbort(self.aborted)

    def __enter__(self) -> Watchdog:
        return self.start()

    def __exit__(self, *exc: object) -> None:
        """Stop on every exit, an exception included; the exception is never suppressed."""
        self.stop()

    def _loop(self) -> None:
        completed = False
        try:
            self._sample_loop()
            completed = True
        finally:
            error = sys.exception()
            if not completed and self.aborted is None:
                self.abort("sampler " + type(error).__name__)

    def _sample_loop(self) -> None:
        last_heartbeat = self.clock()
        while not self._stop.wait(self.sample_seconds):
            reason = self.sample()
            if reason is not None:
                self.abort(reason)
                return
            if self.clock() - last_heartbeat >= self.heartbeat_seconds:
                self.heartbeat()
                last_heartbeat = self.clock()

    def abort(self, reason: str) -> None:
        """Kill first, record, and always end the process if the stage does not end itself."""
        self.aborted = reason
        try:
            killed = self.kill()
            record = {
                "kind": "abort", "phase": self.phase, "reason": reason,
                "completed_units": self.completed, "total_units": self.total,
                "elapsed_seconds": round(self.clock() - self.begin, 3),
                "peak_rss_bytes": self.peak_rss, "scratch_bytes": self.peak_scratch,
                "utc": status.utc_now(), "killed_children": killed,
                "host_ram_bytes": self.host_ram, "effective_ram_bytes": self.ram,
                "source": self.memory_source, "refusal_id": abort_identifier(reason),
                **asdict(self.memory),
            }
            self._write(ABORT_PREFIX, record)
        finally:
            if not self._ended.wait(self.grace_seconds):
                try:
                    self._end_open_stage()
                finally:
                    try:
                        if self.failure_publisher is not None:
                            self.failure_publisher.finish(True, timeout=self.grace_seconds)
                    finally:
                        self.exit_process(ABORT_EXIT_CODE)

    def _end_open_stage(self) -> None:
        """Write the end line of the stage whose start line is the last line of status.jsonl."""
        path = self.out / status.STATUS_FILE
        lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
        start = json.loads(lines[-1]) if lines else None
        if not isinstance(start, dict) or start.get("utc_end") is not None:
            print(ABORT_PREFIX + json.dumps({"kind": "no-open-stage"}), flush=True)
            return
        start.update(
            utc_end=status.utc_now(),
            ok=False,
            process_peak_rss_bytes=self.peak_rss,
            scratch_disk_bytes=self.peak_scratch,
        )
        start.update(status.error_fields(WatchdogAbort(self.aborted or "sampler unknown")))
        if self.failure_publisher is not None:
            self.failure_publisher.records.append({name: start[name] for name in status.FIELDS})
        status.emit(self.out, {name: start[name] for name in status.FIELDS})
        print(f"{ABORT_PREFIX}exit {ABORT_EXIT_CODE}", file=sys.stderr, flush=True)

    def _write(self, prefix: str, record: dict[str, object]) -> None:
        line = json.dumps(record, sort_keys=True, ensure_ascii=True)
        print(prefix + line, flush=True)
        with (self.out / PROGRESS_FILE).open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(line + "\n")
