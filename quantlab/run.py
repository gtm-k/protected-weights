"""Local pilot orchestration with immutable evidence and exposure authority.

The filesystem helpers are intentionally usable without loading datasets or models.
Only the supervisor may cross the confirmation exposure boundary.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import inspect
import json
import math
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import traceback
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from threading import Event, Lock, Thread, get_ident
from types import SimpleNamespace
from typing import BinaryIO, NoReturn, cast

import psutil  # type: ignore[import-untyped]  # Pinned runtime ships without type stubs.
import torch
from safetensors.torch import load_file

from quantlab import ErrorCode, ErrorSection, PilotError, safe_error_summary, state_digest
from quantlab.codec import _encode_fixture, encode_checkpoint
from quantlab.decoder import (
    TRUSTED_INVENTORY_SHA256,
    DecodeError,
    FixtureAuthority,
    decode_checkpoint,
    parse_inventory,
)
from quantlab.evaluate import (
    REFERENCE_HASHES,
    Tokenizer,
    _arc_records,
    _validated_nll,
    audit_arc_tokenization,
    audit_wikitext_tokens,
    canonical_json,
    compare_scores,
    contained_path,
    file_sha256,
    score_arc,
    score_wikitext,
)
from quantlab.load import deterministic_settings, load_model, native_reference_smoke
from quantlab.report import (
    ARMS,
    ASSETS,
    CAVEAT_IDS,
    HASH_KEYS,
    build_sizes,
    decide_outcome,
    write_report,
)
from quantlab.scoring_io import _ARC_MATCH as _ARC_MATCH
from quantlab.scoring_io import _WIKI_MATCH as _WIKI_MATCH
from quantlab.scoring_io import Record as Record
from quantlab.scoring_io import _dataset_rows as _dataset_rows
from quantlab.scoring_io import _fail as _fail
from quantlab.scoring_io import _local_tokenizer as _local_tokenizer
from quantlab.scoring_io import _record as _record
from quantlab.scoring_io import match_scored_inputs as match_scored_inputs
from quantlab.validation import _validate_fixture, diagnostics_match, validate_checkpoint

REAL_PROJECT_ROOT = Path("C:/Users/gowth/Documents/quantization")
REAL_SEALED_DIR = REAL_PROJECT_ROOT / ".review/four-version-pilot/sealed-inputs"
REAL_INPUT_HASHES = {
    "arc_test": "4160597d618ae851c7eb04e281574f3f654776216ac6b6641588d64527b47177",
    "wikitext_test": "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91",
}
REAL_TEST_FINGERPRINT = "adfafbb689f5b613f1439286d25595ece64e51cbb9b67cf3a7b3a0e076f67b04"
_FIRST_KEYS = {
    "schema_version",
    "test_fingerprint",
    "run_id",
    "attempt_id",
    "freeze_sha256",
    "test_input_hashes",
    "exposed_at_utc",
}
_ACCESS_KEYS = {
    "schema_version",
    "kind",
    "test_fingerprint",
    "test_input_hashes",
    "phase",
    "discovered_at_utc",
    "evidence_sha256",
}
_SEAL_KEYS = {
    "schema_version",
    "run_id",
    "attempt_id",
    "test_fingerprint",
    "freeze_sha256",
    "exposure_sha256",
    "confirmation_inputs_sha256",
}
_FREEZE_KEYS = {
    "schema_version",
    "run_id",
    "code_commit",
    "tracked_clean",
    "code_file_hashes",
    "protocol_hash",
    "environment_lock_hash",
    "observed_runtime",
    "settings",
    "input_file_hashes",
    "package_file_hashes",
    "validation_evidence_hashes",
    "decoded_state_sha256_by_arm",
    "arms",
    "quality_limits",
}


def _atomic(path: Path, value: object, root: Path) -> None:
    contained_path(root, path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temporary.open("wb") as stream:
        stream.write(canonical_json(value))
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def code_snapshot(project_root: Path) -> Record:
    """Pin every contract source to a clean Git commit, comparing actual bytes."""
    def git(*args: str) -> bytes:
        try:
            return subprocess.check_output(["git", "-C", str(project_root), *args], stderr=subprocess.PIPE, timeout=15)
        except (OSError, subprocess.SubprocessError) as error:
            raise PilotError(ErrorCode.CONFIG, ErrorSection.SETUP) from error
    commit = git("rev-parse", "HEAD").decode("ascii").strip()
    if re.fullmatch("[0-9a-f]{40}", commit) is None or git("status", "--porcelain", "--untracked-files=no"):
        _fail(ErrorCode.CONFIG, ErrorSection.SETUP)
    names = git("ls-tree", "-r", "--name-only", commit).decode("utf-8").splitlines()
    selected = [name for name in names if name in {"pyproject.toml", "requirements.txt"} or re.fullmatch(r"(quantlab|tests|scripts)/.+\.py", name)]
    if not {"pyproject.toml", "requirements.txt"}.issubset(selected) or not any(name.startswith("quantlab/") for name in selected):
        _fail(ErrorCode.CONFIG, ErrorSection.SETUP)
    hashes: Record = {}
    for name in selected:
        raw = _relative(project_root, name).read_bytes()
        if raw != git("show", f"{commit}:{name}"):
            _fail(ErrorCode.CONFIG, ErrorSection.SETUP)
        hashes[name] = _sha(raw)
    return {"code_commit": commit, "tracked_clean": True, "code_file_hashes": hashes}


def _normalize_package(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def gpu_metadata_environment(inherited: Mapping[str, str]) -> dict[str, str]:
    """Minimal GPU-utility child inputs; never broaden the model-worker environment."""
    allowed = {"PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "COMSPEC"}
    environment: dict[str, str] = {}
    for key in inherited:
        if key.upper() in allowed:
            canonical = {"SYSTEMROOT": "SystemRoot"}.get(key.upper(), key.upper())
            environment[canonical] = inherited[key]
    if os.name == "nt":
        import ctypes
        from pathlib import PureWindowsPath
        from uuid import UUID

        # FOLDERID_ProgramFiles is a public fixed folder, obtained without env values.
        folder_id = (ctypes.c_ubyte * 16).from_buffer_copy(
            UUID("905e63b6-c1bf-494e-b29c-65b732d3d21a").bytes_le
        )
        lookup = ctypes.WinDLL("shell32").SHGetKnownFolderPath
        lookup.argtypes = [ctypes.c_void_p, ctypes.c_ulong, ctypes.c_void_p,
                          ctypes.POINTER(ctypes.c_wchar_p)]
        lookup.restype = ctypes.c_long
        free = ctypes.WinDLL("ole32").CoTaskMemFree
        free.argtypes = [ctypes.c_void_p]
        free.restype = None
        pointer = ctypes.c_wchar_p()
        try:
            status = lookup(ctypes.byref(folder_id), 0, None, ctypes.byref(pointer))
            folder = pointer.value
            if status != 0 or not folder or not PureWindowsPath(folder).is_absolute():
                raise OSError("Windows public Program Files lookup failed")
            environment["PROGRAMFILES"] = folder
        finally:
            free(pointer)
    return environment


def observed_runtime() -> Record:
    packages: Record = {}
    for distribution in metadata.distributions():
        name = _normalize_package(distribution.metadata["Name"])
        if name in packages and packages[name] != distribution.version:
            _fail(ErrorCode.CONFIG, ErrorSection.SETUP)
        packages[name] = distribution.version
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        _fail(ErrorCode.CONFIG, ErrorSection.SETUP)
    device = torch.cuda.get_device_properties(0)
    try:
        driver = subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], timeout=10, stderr=subprocess.PIPE, env=gpu_metadata_environment(os.environ)).decode("utf-8").splitlines()[0].strip()
    except (OSError, subprocess.SubprocessError, IndexError) as error:
        raise PilotError(ErrorCode.CONFIG, ErrorSection.SETUP) from error
    cudnn = torch.backends.cudnn.version()  # type: ignore[no-untyped-call]  # Pinned torch accessor is untyped.
    return {"python": ".".join(str(v) for v in sys.version_info[:3]), "packages": packages, "torch": torch.__version__, "cuda": torch.version.cuda, "cudnn": str(cudnn), "gpu_name": device.name, "gpu_total_memory_bytes": device.total_memory, "driver_version": driver, "os_family": os.name}


def verify_runtime(lock_path: Path, expected: Record, actual: Record) -> None:
    locked: Record = {}
    for line in lock_path.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        pair = line.split("==")
        if len(pair) != 2 or not pair[0] or not pair[1]:
            _fail(ErrorCode.CONFIG, ErrorSection.SETUP)
        name = _normalize_package(pair[0])
        if name in locked:
            _fail(ErrorCode.CONFIG, ErrorSection.SETUP)
        locked[name] = pair[1]
    if not locked or _record(actual.get("packages")) != locked or actual != expected:
        _fail(ErrorCode.FREEZE_MISMATCH, ErrorSection.SETUP)


def block_worker_network() -> None:
    """Fail outbound socket creation inside every worker, beyond offline library flags."""
    def denied(*args: object, **kwargs: object) -> NoReturn:
        raise OSError("Network disabled")
    socket.socket = denied  # type: ignore[misc, assignment]  # Worker-local offline factory guard.
    socket.create_connection = denied


class ProgressWriter:
    """Atomic operator progress; supervisor polling also flushes during long work."""
    def __init__(self, directory: Path, run_id: str, stage: str, arm: str, log_path: str) -> None:
        validate_id(run_id)
        if stage not in {"development", "confirmation"} or arm not in ARMS:
            _fail(ErrorCode.CONFIG, ErrorSection.WORKER)
        self.directory = directory
        self.started = time.monotonic()
        self.mutex = Lock()
        self.row: Record = {"run_id": run_id, "stage": stage, "arm": arm, "state": "running", "completed": 0, "total": 0, "elapsed_s": 0.0, "peak_rss_bytes": 0, "peak_gpu_allocated_bytes": 0, "peak_gpu_reserved_bytes": 0, "error_code": None, "log_path": log_path}

    def __call__(self, completed: int, total: int, section: str) -> None:
        if type(completed) is not int or type(total) is not int or not 0 <= completed <= total or section not in {"arc", "wikitext", "codec", "validation", "decode", "load", "audit", "worker"}:
            _fail(ErrorCode.COUNT, ErrorSection.WORKER)
        self.update(completed=completed, total=total)

    def update(self, **values: object) -> None:
        with self.mutex:
            self.row.update(values)
            self.row["elapsed_s"] = time.monotonic() - self.started
            _publish_worker_progress(self.directory / "progress.json", self.row, self.directory, code=ErrorCode.INTEGRITY)


WORKER_FLUSH_BOUND_S = 30.0


def _publish_worker_progress(path: Path, row: Record, root: Path, *, code: ErrorCode = ErrorCode.WORKER_EXIT) -> None:
    # Windows readers may deny rename briefly. Both replaceable progress samples
    # gets a bounded sharing retry; authoritative evidence remains strict.
    for attempt in range(20):
        try:
            _atomic(path, row, root)
            return
        except (PermissionError, FileNotFoundError) as error:
            if attempt == 19:
                raise PilotError(code, ErrorSection.WORKER) from error
            time.sleep(0.05)


class _WindowsWorkerJob:
    """Kernel ownership survives launcher exit; no memory limits are set here."""
    def __init__(self) -> None:
        import ctypes

        class BasicLimits(ctypes.Structure):
            _fields_ = [("process_time", ctypes.c_int64), ("job_time", ctypes.c_int64),
                        ("flags", ctypes.c_ulong), ("minimum", ctypes.c_size_t),
                        ("maximum", ctypes.c_size_t), ("active", ctypes.c_ulong),
                        ("affinity", ctypes.c_size_t), ("priority", ctypes.c_ulong),
                        ("scheduling", ctypes.c_ulong)]

        class ExtendedLimits(ctypes.Structure):
            _fields_ = [("basic", BasicLimits), ("io", ctypes.c_uint64 * 6),
                        ("process_memory", ctypes.c_size_t), ("job_memory", ctypes.c_size_t),
                        ("peak_process_memory", ctypes.c_size_t), ("peak_job_memory", ctypes.c_size_t)]

        self.api = ctypes.WinDLL("kernel32", use_last_error=True)
        signatures = {
            "CreateJobObjectW": ([ctypes.c_void_p, ctypes.c_wchar_p], ctypes.c_void_p),
            "SetInformationJobObject": ([ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong], ctypes.c_int),
            "AssignProcessToJobObject": ([ctypes.c_void_p, ctypes.c_void_p], ctypes.c_int),
            "QueryInformationJobObject": ([ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong, ctypes.c_void_p], ctypes.c_int),
            "TerminateJobObject": ([ctypes.c_void_p, ctypes.c_uint], ctypes.c_int),
            "CloseHandle": ([ctypes.c_void_p], ctypes.c_int),
            "OpenThread": ([ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong], ctypes.c_void_p),
            "ResumeThread": ([ctypes.c_void_p], ctypes.c_ulong),
            "OpenProcess": ([ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong], ctypes.c_void_p),
            "IsProcessInJob": ([ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p], ctypes.c_int),
        }
        for name, (arguments, result) in signatures.items():
            function = getattr(self.api, name)
            function.argtypes, function.restype = arguments, result
        self.handle = cast(int, self.api.CreateJobObjectW(None, None))
        if not self.handle:
            raise ctypes.WinError(ctypes.get_last_error())
        limits = ExtendedLimits()
        limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE only.
        if not self.api.SetInformationJobObject(self.handle, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
            error = ctypes.WinError(ctypes.get_last_error())
            self.close()
            raise error

    def attach_and_resume(self, child: subprocess.Popen[bytes]) -> None:
        import ctypes

        # Popen owns this Windows process handle, so PID reuse cannot retarget it.
        if not self.api.AssignProcessToJobObject(self.handle, int(child._handle)):  # type: ignore[attr-defined]  # Windows-only Popen handle.
            raise ctypes.WinError(ctypes.get_last_error())
        # Popen closes CreateProcess's primary-thread handle. The suspended
        # process has not run user code, so reopen its exact primary thread.
        threads = psutil.Process(child.pid).threads()
        if len(threads) != 1:
            raise OSError("Suspended worker primary thread could not be identified")
        thread = self.api.OpenThread(0x0002, False, threads[0].id)
        if not thread:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            if self.api.ResumeThread(thread) != 1:
                raise OSError("Suspended worker primary thread could not be resumed")
        finally:
            self.api.CloseHandle(thread)

    def pids(self) -> list[int]:
        import ctypes

        capacity = 16
        for _ in range(4):
            buffer = ctypes.create_string_buffer(8 + capacity * ctypes.sizeof(ctypes.c_size_t))
            if self.api.QueryInformationJobObject(self.handle, 3, buffer, len(buffer), None):
                count = ctypes.c_ulong.from_buffer(buffer, 4).value
                return list((ctypes.c_size_t * count).from_buffer(buffer, 8))
            error = ctypes.get_last_error()
            if error != 234:  # ERROR_MORE_DATA; membership grew during the query.
                raise ctypes.WinError(error)
            capacity = max(capacity * 2, ctypes.c_ulong.from_buffer(buffer).value)
        raise OSError("Worker family membership could not be observed")

    def contains(self, pid: int) -> bool:
        import ctypes

        handle = self.api.OpenProcess(0x1000, False, pid)  # QUERY_LIMITED_INFORMATION.
        if not handle:
            error = ctypes.get_last_error()
            if error in {87, 1168}:  # The reported member exited before OpenProcess.
                return False
            raise ctypes.WinError(error)
        try:
            belongs = ctypes.c_int()
            if not self.api.IsProcessInJob(handle, self.handle, ctypes.byref(belongs)):
                raise ctypes.WinError(ctypes.get_last_error())
            return bool(belongs.value)
        finally:
            self.api.CloseHandle(handle)

    def terminate(self) -> None:
        import ctypes

        if not self.api.TerminateJobObject(self.handle, 1):
            raise ctypes.WinError(ctypes.get_last_error())

    def close(self) -> None:
        import ctypes

        if self.handle:
            handle, self.handle = self.handle, 0
            if not self.api.CloseHandle(handle):
                raise ctypes.WinError(ctypes.get_last_error())


class _OwnedWorkerFamily:
    """One ownership boundary for live RSS and bounded terminal cleanup."""
    def __init__(self) -> None:
        self.job = _WindowsWorkerJob() if os.name == "nt" else None
        self.child: subprocess.Popen[bytes] | None = None
        self.members: dict[int, psutil.Process] = {}

    def launch(self, argv: Sequence[str], cwd: Path, environment: Mapping[str, str], stream: BinaryIO) -> subprocess.Popen[bytes]:
        self.child = subprocess.Popen(list(argv), cwd=cwd, env=environment,
                                      stdout=stream, stderr=subprocess.STDOUT,
                                      creationflags=0x0004 if self.job is not None else 0)
        process = psutil.Process(self.child.pid)
        process.create_time()  # Pin identity before any worker code runs.
        self.members[process.pid] = process
        if self.job is not None:
            self.job.attach_and_resume(self.child)
        return self.child

    def _live(self) -> list[psutil.Process]:
        if self.job is not None:
            for pid in self.job.pids():
                # Job membership is handle-based; reject a recycled PID before
                # observing it. psutil's cached creation identity also guards
                # a reuse between discovery and memory_info/kill.
                if self.job.contains(pid):
                    previous = self.members.get(pid)
                    if previous is None or not previous.is_running():
                        try:
                            process = psutil.Process(pid)
                            process.create_time()
                            if self.job.contains(pid) and process.is_running():
                                self.members[pid] = process
                        except psutil.NoSuchProcess:
                            pass
        else:
            for process in list(self.members.values()):
                try:
                    if process.is_running():
                        for descendant in process.children(recursive=True):
                            descendant.create_time()
                            self.members.setdefault(descendant.pid, descendant)
                except psutil.NoSuchProcess:
                    pass
        alive: list[psutil.Process] = []
        for process in self.members.values():
            try:
                if process.is_running() and process.status() != psutil.STATUS_ZOMBIE:
                    alive.append(process)
            except psutil.NoSuchProcess:
                pass
        return alive

    def sample_rss(self) -> int:
        current, individual_peak = 0, 0
        for process in self._live():
            try:
                memory = process.memory_info()
                if process.is_running():
                    current += memory.rss
                    individual_peak = max(individual_peak, int(getattr(memory, "peak_wset", 0)))
            except psutil.NoSuchProcess:
                if process.is_running():
                    raise  # An alive but unobservable member is not zero RSS.
        # Historical individual peaks can occur at different times. Their
        # maximum is evidence of a brief spike; their sum is not a family peak.
        return max(current, individual_peak)

    def payload_alive(self) -> bool:
        return any(self.child is None or process.pid != self.child.pid for process in self._live())

    def stop(self) -> None:
        until = time.monotonic() + 10
        failure: Exception | None = None

        def remember(error: Exception) -> None:
            nonlocal failure
            if failure is None:
                failure = error
            else:
                failure.add_note("Additional cleanup failure:\n" + "".join(traceback.format_exception(error)))

        try:
            if self.job is not None:
                # Also reap a suspended child when assignment/resume failed.
                # Popen.kill targets its retained handle, never a recycled PID.
                try:
                    if self.child is not None and self.child.poll() is None:
                        self.child.kill()
                except Exception as error:
                    remember(error)
                try:
                    self.job.terminate()
                except Exception as error:
                    remember(error)
                try:
                    while self.job.pids():
                        if time.monotonic() >= until:
                            raise OSError("Worker family did not stop within 10 seconds")
                        time.sleep(0.01)
                except Exception as error:
                    remember(error)
            else:
                while True:
                    if self.child is not None:
                        self.child.poll()  # Reap a POSIX root before checking live members.
                    alive = self._live()
                    if not alive:
                        break
                    for process in reversed(alive):
                        try:
                            process.kill()  # psutil checks its pinned creation identity.
                        except psutil.NoSuchProcess:
                            pass
                    if time.monotonic() >= until:
                        raise OSError("Worker family did not stop within 10 seconds")
                    time.sleep(0.01)
            if self.child is not None:
                try:
                    self.child.wait(timeout=max(0.001, until - time.monotonic()))
                except Exception as error:
                    remember(error)
        finally:
            if self.job is not None:
                try:
                    self.job.close()  # Kernel kill-on-close also covers an exceptional stop.
                except Exception as error:
                    remember(error)
        if failure is not None:
            raise failure


def monitor_worker(
    argv: Sequence[str], cwd: Path, progress: ProgressWriter, *,
    inherited: Mapping[str, str] | None = None,
    before_launch: Callable[[], None] | None = None,
    timeout_s: float = 43200,
    rss_cap_bytes: int = 40 * 2**30,
) -> Record:
    """One terminal worker attempt; caps detect and invalidate, with no restart."""
    if not 0 < timeout_s <= 43200 or not 0 < rss_cap_bytes <= 40 * 2**30:
        _fail(ErrorCode.CONFIG, ErrorSection.WORKER)
    if before_launch is not None:
        before_launch()
    environment = worker_environment(os.environ if inherited is None else inherited, progress.directory)
    log = _relative(progress.directory, cast(str, progress.row["log_path"]))
    started = time.monotonic()
    peak_rss = 0
    # Cold imports and provenance checks precede the first heartbeat. Startup
    # has the existing attempt timeout/resource bounds; freshness starts only
    # once a complete progress sample has actually been observed.
    last_sample: float | None = None
    last_stamp: int | None = None
    code: ErrorCode | None = None
    progress.update()
    with log.open("xb") as stream:
        family: _OwnedWorkerFamily | None = None
        child: subprocess.Popen[bytes] | None = None
        cleanup_failure: Exception | None = None
        worker_failure: PilotError | None = None
        try:
            family = _OwnedWorkerFamily()
            child = family.launch(argv, cwd, environment, stream)
            while True:
                observation_failure: Exception | None = None
                try:
                    peak_rss = max(peak_rss, family.sample_rss())
                except (OSError, psutil.Error) as error:
                    observation_failure = error
                # Worker callback evidence is read, never replaced by a guessed completed count.
                worker_progress = progress.directory / "worker-progress.json"
                worker_row: Record | None = None
                try:
                    stamp = worker_progress.stat().st_mtime_ns
                    worker_row = _read_json(worker_progress)
                    if stamp != last_stamp:
                        last_sample, last_stamp = time.monotonic(), stamp
                except FileNotFoundError:
                    pass
                except PermissionError:
                    pass
                except PilotError as error:
                    if not isinstance(error.__cause__, PermissionError | FileNotFoundError):
                        raise
                if worker_row is not None:
                    for field in ("completed", "total", "peak_gpu_allocated_bytes", "peak_gpu_reserved_bytes"):
                        value = worker_row.get(field)
                        if type(value) is not int or value < 0:
                            _fail(ErrorCode.INTEGRITY, ErrorSection.WORKER)
                        progress.row[field] = value
                    if cast(int, progress.row["completed"]) > cast(int, progress.row["total"]):
                        _fail(ErrorCode.INTEGRITY, ErrorSection.WORKER)
                error_path = progress.directory / "worker-error.json"
                if error_path.exists():
                    worker_failure = _read_worker_error(error_path)
                    code = worker_failure.code
                if observation_failure is not None:
                    # Retain callback counts and known error identity before
                    # invalidating an unobservable live process family.
                    code = code or ErrorCode.WORKER_EXIT
                    stream.write("".join(traceback.format_exception(observation_failure)).encode("utf-8"))
                if code is None and last_sample is not None and time.monotonic() - last_sample >= WORKER_FLUSH_BOUND_S:
                    code = ErrorCode.WORKER_EXIT
                allocated = cast(int, progress.row["peak_gpu_allocated_bytes"])
                reserved = cast(int, progress.row["peak_gpu_reserved_bytes"])
                if code is None and (peak_rss > rss_cap_bytes or max(allocated, reserved) > 12 * 2**30):
                    code = ErrorCode.RESOURCE_CAP
                elif code is None and time.monotonic() - started >= timeout_s:
                    code = ErrorCode.TIMEOUT
                progress.update(peak_rss_bytes=peak_rss)
                if code is not None:
                    break
                exit_code = child.poll()
                if exit_code is not None:
                    if exit_code != 0 or family.payload_alive():
                        code = ErrorCode.WORKER_EXIT
                    break
                time.sleep(0.05)
        except PilotError as error:
            # A monitor/parser failure is not a successfully parsed worker record.
            worker_failure = None
            code = error.code
            stream.write(traceback.format_exc().encode("utf-8"))
        except (OSError, psutil.Error):
            code = ErrorCode.WORKER_EXIT
            stream.write(traceback.format_exc().encode("utf-8"))
        finally:
            try:
                if family is not None:
                    family.stop()
            except Exception as error:
                cleanup_failure = error
                code = code or ErrorCode.WORKER_EXIT
                stream.write(traceback.format_exc().encode("utf-8"))
            stream.flush()
            os.fsync(stream.fileno())
    # A worker may exit between the loop's error-file read and poll(). Read its
    # completed exclusive error once more before persisting terminal progress.
    if code == ErrorCode.WORKER_EXIT and (progress.directory / "worker-error.json").is_file():
        try:
            worker_failure = _read_worker_error(progress.directory / "worker-error.json")
            code = worker_failure.code
        except PilotError as error:
            worker_failure = None
            code = error.code
            with log.open("ab") as stream:
                stream.write(traceback.format_exc().encode("utf-8"))
                stream.flush()
                os.fsync(stream.fileno())
    progress.update(state="complete" if code is None else "invalid", error_code=None if code is None else code.value, peak_rss_bytes=peak_rss)
    if cleanup_failure is not None:
        failure = worker_failure if worker_failure is not None and worker_failure.code == code else PilotError(code or ErrorCode.WORKER_EXIT, ErrorSection.WORKER)
        raise failure from cleanup_failure
    if child is None:
        _fail(ErrorCode.WORKER_EXIT, ErrorSection.WORKER)
    return {"pid": child.pid, "exit_code": child.returncode, "error_code": None if code is None else code.value}


def bridge_decode_error(error: DecodeError) -> PilotError:
    """Preserve standalone fixed fields; raw decoder reason remains in local traceback."""
    return PilotError(ErrorCode.INTEGRITY, ErrorSection.DECODE, indices=error.indices)


def offline_decoder_argv(package_dir: Path, output_path: Path, expected_anchor: object, *, _fixture_authority: FixtureAuthority | None = None) -> list[str]:
    """Execute only the packaged standalone decoder under isolated Python in a clean cwd."""
    anchor = _hash(expected_anchor)
    package_dir = package_dir.resolve()
    output_path = contained_path(package_dir.parent.parent, output_path)
    reviewed = file_sha256(Path(__file__).with_name("decoder.py"))
    if file_sha256(package_dir / "decoder.py") != reviewed or output_path.exists():
        _fail(ErrorCode.INTEGRITY, ErrorSection.DECODE)
    decode = "module.decode_checkpoint(package)"
    if _fixture_authority is not None:
        if package_dir == (REAL_PROJECT_ROOT / "packages").resolve() or _fixture_authority.sha256 == TRUSTED_INVENTORY_SHA256 or (package_dir / "source-inventory.json").read_bytes() != _fixture_authority.raw:
            _fail(ErrorCode.CONFIG, ErrorSection.DECODE)
        decode = f"module._decode_fixture(package, module.FixtureAuthority(bytes.fromhex({_fixture_authority.raw.hex()!r}), {_fixture_authority.sha256!r}))"
    script = f'''import hashlib, importlib.util, json, os, socket, struct, sys, threading, time, traceback
from pathlib import Path
from types import SimpleNamespace
import numpy, torch, safetensors.torch
package = Path({str(package_dir)!r})
output = Path({str(output_path)!r})
if "quantlab" in sys.modules or any(Path(p).resolve() == Path({str(Path(__file__).parent.parent)!r}).resolve() for p in sys.path if p):
    raise RuntimeError("Repository present")
def denied(*args, **kwargs):
    raise OSError("Network disabled")
socket.socket = denied
socket.create_connection = denied
decoder = package / "decoder.py"
if hashlib.sha256(decoder.read_bytes()).hexdigest() != {reviewed!r}:
    raise RuntimeError("Decoder changed")
spec = importlib.util.spec_from_file_location("portable_decoder", decoder)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
progress_path = output.with_name("worker-progress.json")
progress_lock = threading.Lock()
progress_stop = threading.Event()
progress_row = {{"completed": 0, "total": 0, "peak_gpu_allocated_bytes": 0, "peak_gpu_reserved_bytes": 0}}
def publish_progress(completed=None, total=None):
    with progress_lock:
        if completed is not None:
            progress_row.update(completed=completed, total=total)
        temporary = progress_path.with_name(progress_path.name + str(os.getpid()) + ".tmp")
        for attempt in range(20):
            try:
                with temporary.open("wb") as stream:
                    stream.write((json.dumps(progress_row,sort_keys=True,separators=(",",":"))+chr(10)).encode("utf-8")); stream.flush(); os.fsync(stream.fileno())
                os.replace(temporary, progress_path)
                return
            except (PermissionError, FileNotFoundError):
                if attempt == 19: raise
                time.sleep(0.05)
def heartbeat():
    try:
        while not progress_stop.wait(1.0): publish_progress()
    except BaseException:
        traceback.print_exc()
        try:
            with output.with_name("decode-error.json").open("xb") as stream:
                stream.write((json.dumps({{"code":"WORKER_EXIT","section":"worker","indices":[]}},sort_keys=True,separators=(",",":"))+chr(10)).encode("utf-8")); stream.flush(); os.fsync(stream.fileno())
        finally: os._exit(1)
publish_progress()
progress_thread = threading.Thread(target=heartbeat,daemon=True)
progress_thread.start()
try:
    state = {decode}
    digest = hashlib.sha256()
    completed = 0
    for name in sorted(state, key=lambda value: value.encode("utf-8")):
        tensor = state[name]
        if tensor.dtype != torch.bfloat16:
            raise RuntimeError("State dtype")
        raw_name = name.encode("utf-8")
        words = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
        raw = words.data.cast("B")
        digest.update(struct.pack("<I", len(raw_name)) + raw_name + struct.pack("<I", 4) + b"BF16")
        digest.update(struct.pack("<I", tensor.ndim))
        for dimension in tensor.shape:
            digest.update(struct.pack("<Q", dimension))
        digest.update(struct.pack("<Q", raw.nbytes))
        digest.update(raw)
        raw.release()
        del raw, words
        completed += 1
        publish_progress(completed, len(state))
    actual = digest.hexdigest()
    if actual != {anchor!r}:
        raise RuntimeError("Decoded anchor mismatch")
    value = {{"decoded_state_sha256": actual, "decoder_sha256": {reviewed!r}, "repository_unavailable": "quantlab" not in sys.modules}}
    raw = (json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False)+chr(10)).encode("utf-8")
    with output.open("xb") as stream:
        stream.write(raw); stream.flush(); os.fsync(stream.fileno())
    progress_stop.set(); progress_thread.join(timeout=2)
except module.DecodeError as error:
    value = {{"code": "INTEGRITY", "section": "decode", "indices": list(error.indices)}}
    with output.with_name("decode-error.json").open("xb") as stream:
        stream.write((json.dumps(value,sort_keys=True,separators=(",",":"))+chr(10)).encode("utf-8")); stream.flush(); os.fsync(stream.fileno())
    raise
'''
    return [sys.executable, "-I", "-B", "-X", "utf8", "-c", script]


def verified_source_state(source_dir: Path, inventory_path: Path, *, _fixture_authority: FixtureAuthority | None = None, progress: Callable[[int, int, str], None] | None = None) -> dict[str, torch.Tensor]:
    raw = inventory_path.read_bytes()
    trusted_sha = TRUSTED_INVENTORY_SHA256
    if _fixture_authority is not None:
        if source_dir.resolve() == (REAL_PROJECT_ROOT / "artifacts/original").resolve() or raw != _fixture_authority.raw or _fixture_authority.sha256 == TRUSTED_INVENTORY_SHA256:
            _fail(ErrorCode.CONFIG, ErrorSection.STATE)
        trusted_sha = _fixture_authority.sha256
    try:
        inventory = parse_inventory(raw, trusted_sha)
        source = source_dir / "model.safetensors"
        if source.stat().st_size != inventory.source_bytes or file_sha256(source) != inventory.source_sha256:
            _fail(ErrorCode.INTEGRITY, ErrorSection.STATE)
        state = load_file(str(source), device="cpu")
        if set(state) != {tensor.name for tensor in inventory.tensors}:
            _fail(ErrorCode.INTEGRITY, ErrorSection.STATE)
        for index, tensor in enumerate(inventory.tensors):
            actual = state[tensor.name]
            if actual.dtype != torch.bfloat16 or tuple(actual.shape) != tensor.shape or actual.numel() != tensor.numel or not torch.isfinite(actual).all():
                _fail(ErrorCode.INTEGRITY, ErrorSection.STATE)
            physical = actual.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
            if _sha(physical) != tensor.sha256:
                _fail(ErrorCode.INTEGRITY, ErrorSection.STATE)
            if progress is not None:
                progress(index + 1, len(inventory.tensors), "validation")
        # Physical duplicate weights are counted and checked; no deduplication credit.
        if _fixture_authority is None:
            left, right = state["model.embed_tokens.weight"], state["lm_head.weight"]
            if not torch.equal(left.view(torch.int16), right.view(torch.int16)):
                _fail(ErrorCode.INTEGRITY, ErrorSection.STATE)
        state_digest(state)
        return state
    except DecodeError as error:
        raise bridge_decode_error(error) from error
    except (OSError, ValueError, KeyError) as error:
        raise PilotError(ErrorCode.INTEGRITY, ErrorSection.STATE) from error


def verify_cross_arm_packages(package_dirs: dict[str, Path], encodes: dict[str, Record], validations: dict[str, Record]) -> Record:
    names = ARMS[1:]
    missing = [name for name in names if name not in package_dirs or name not in encodes or name not in validations or validations[name].get("valid") is not True]
    if missing:
        return {"mask_or_checked": None, "groups_checked": None, "sse_checked": None, "passed": None, "missing_arms": missing, "reason": "NOT_RUN"}
    manifests: dict[str, Record] = {}
    matrices: dict[str, list[Record]] = {}
    for name in names:
        declaration, checked = encodes[name], validations[name]
        if not diagnostics_match(declaration.get("diagnostics"), checked.get("verified_diagnostics")):
            _fail(ErrorCode.INTEGRITY, ErrorSection.VALIDATION)
        files = declaration.get("package_files")
        if not isinstance(files, list):
            _fail(ErrorCode.INTEGRITY, ErrorSection.VALIDATION)
        for entry in files:
            item = _record(entry)
            path = _relative(package_dirs[name], cast(str, item["path"]))
            if path.stat().st_size != item["nbytes"] or file_sha256(path) != item["sha256"]:
                _fail(ErrorCode.INTEGRITY, ErrorSection.VALIDATION)
        manifests[name] = _read_json(package_dirs[name] / "manifest.json")
        matrices[name] = cast(list[Record], _record(checked["verified_diagnostics"])["matrices"])
    records = {name: cast(list[Record], manifests[name]["tensors"]) for name in names}
    if any([row["name"] for row in records[name]] != [row["name"] for row in records["prime"]] for name in names):
        _fail(ErrorCode.INTEGRITY, ErrorSection.VALIDATION)
    for index, first in enumerate(records["prime"]):
        masks: dict[str, bytes] = {}
        for name in names:
            row = records[name][index]
            if any(row[key] != first[key] for key in ("name", "shape", "numel", "groups")):
                _fail(ErrorCode.INTEGRITY, ErrorSection.VALIDATION)
            span = _record(row["mask"])
            with (package_dirs[name] / "payload.bin").open("rb") as stream:
                stream.seek(cast(int, span["offset"]))
                masks[name] = stream.read(cast(int, span["nbytes"]))
            if len(masks[name]) != (cast(int, row["numel"]) + 7) // 8:
                _fail(ErrorCode.INTEGRITY, ErrorSection.VALIDATION)
        if any(union != (prime | fibonacci) for prime, fibonacci, union in zip(masks["prime"], masks["fibonacci"], masks["union"], strict=True)):
            _fail(ErrorCode.INTEGRITY, ErrorSection.VALIDATION)
    totals: dict[str, float] = {}
    for name in names:
        rows = matrices[name]
        if [row["name"] for row in rows] != [row["name"] for row in matrices["prime"]]:
            _fail(ErrorCode.INTEGRITY, ErrorSection.VALIDATION)
        total = 0.0
        for row in rows:
            sse = row.get("sse")
            if type(sse) not in (int, float) or not math.isfinite(cast(float, sse)) or cast(float, sse) < 0:
                _fail(ErrorCode.INTEGRITY, ErrorSection.VALIDATION)
            total += cast(float, sse)
        if not math.isfinite(total):
            _fail(ErrorCode.INTEGRITY, ErrorSection.VALIDATION)
        totals[name] = total
    pairs = [(totals["union"], min(totals["prime"], totals["fibonacci"]))]
    for index, row in enumerate(matrices["union"]):
        pairs.append((cast(float, row["sse"]), min(cast(float, matrices["prime"][index]["sse"]), cast(float, matrices["fibonacci"][index]["sse"]))))
    if any(actual > bound and not math.isclose(actual, bound, rel_tol=1e-10, abs_tol=1e-12) for actual, bound in pairs):
        _fail(ErrorCode.INTEGRITY, ErrorSection.VALIDATION)
    return {"mask_or_checked": True, "groups_checked": True, "sse_checked": True, "passed": True, "missing_arms": [], "reason": None}


def _blank_size(target: int, source: int) -> Record:
    return {"schema_version": 1, "verification_state": "unavailable", "reason": "NOT_RUN", "verified_files": [], "complete_bytes": None, "checkpoint_bytes": None, "reduction_bytes": None, "reduction_pct": None, "payload_bytes": None, "target_record_json_bytes": None, "target_numel": target, "source_numel": source, "effective_target_bits": None, "package_bits": None}


def _report_arm(name: str, supplied: Record | None, sizes: Record, exposed_rerun: bool) -> Record:
    result: Record = {"name": name, "state": "not_run", "error_code": None, "error_summary": None, "log_path": None, "sizes": sizes, "diagnostics": None, "wikitext": None, "arc": None, "comparison": None, "outcome": "not run", "reasons": [], "exposed_rerun": exposed_rerun, "partial_evidence": []}
    if supplied is not None:
        result.update(supplied)
    return result


def finalize_stage(stage_name: str, stage: Record, evidence_root: Path, *, exposed_rerun: bool = False) -> Record:
    supplied = cast(list[Record], stage["arms"])
    if [arm.get("name") for arm in supplied] != list(ARMS):
        _fail(ErrorCode.INTEGRITY, ErrorSection.REPORT)
    arms = [_report_arm(cast(str, row["name"]), row, _record(row["sizes"]), exposed_rerun) for row in supplied]
    original = arms[0]
    available = original["state"] == "complete" and original["error_code"] is None and original["wikitext"] is not None and original["arc"] is not None
    for arm in arms:
        error = arm.get("error_code")
        if error is not None and arm.get("error_summary") is None:
            arm["error_summary"] = safe_error_summary(PilotError(ErrorCode(cast(str, error)), ErrorSection.WORKER))
        if arm["name"] != "original" and arm["state"] == "complete":
            if available:
                try:
                    arm["comparison"] = compare_scores(original, arm, _record(arm["sizes"]), evidence_root)
                except PilotError as failure:
                    arm.update(state="invalid", error_code=failure.code.value, error_summary=safe_error_summary(failure), comparison=None)
            else:
                arm.update(error_code="BASELINE_UNAVAILABLE", error_summary=safe_error_summary(PilotError(ErrorCode.BASELINE_UNAVAILABLE, ErrorSection.COMPARISON)), comparison=None)
        else:
            arm["comparison"] = None
        decision = decide_outcome(stage_name, cast(str, arm["name"]), cast(str, arm["state"]), cast(str | None, arm["error_code"]), exposed_rerun, available, _record(arm["sizes"]), None if arm["comparison"] is None else _record(arm["comparison"]))
        arm.update(decision)
        arm["exposed_rerun"] = exposed_rerun
    return {"arms": arms, "cross_arm_checks": stage.get("cross_arm_checks"), "baseline_available": available, "reason": stage.get("reason") if available else stage.get("reason") or "BASELINE_UNAVAILABLE"}


_CAVEAT_TEXT = {
    "storage_only": "Dense BF16 decoding measures storage savings; no runtime savings are established.",
    "custom_arc_definition": "Our ARC acc_norm follows the pinned choice-text definition with FP32 scoring; this is not a certified leaderboard result.",
    "pipeline_not_causal": "Selectors and weight-only scale search compare full pipelines; these results do not isolate mask effects.",
    "pilot_not_novelty": "One local model pilot does not establish novelty or broad accuracy preservation.",
    "intervals_not_joint_coverage": "The PPL and ARC intervals do not give a formal joint quality guarantee.",
    "ppl_bootstrap_sensitivity_interval": "PPL intervals show paired-block bootstrap sensitivity with 4096-target blocks, 10000 resamples and seed 2129; they are not formal population coverage.",
    "arc_cp_union_bound_independence": "ARC bounds use independent sampled question-pair assumptions and a three-comparison family union bound of at least 95%; exact benchmark scores need no sampling claim.",
    "custom_ppl_definition": "Token PPL uses the joined split, 512-target segments and 2048-input context; absolute values are not comparable to published results.",
    "development_descriptive": 'Development uses 100 ARC items and two WikiText blocks; it cannot receive a useful-pilot label. Reproduce in the pinned environment with a fresh run ID: "<PYTHON_EXE>" -m quantlab.run --project-root "<PROJECT_ROOT>" --protocol-dir "<FROZEN_PROTOCOL_DIR>" --sealed-inputs-dir "<SEALED_INPUTS_DIR>" --run-id FRESH_UNIQUE_RUN_ID. Replace all placeholders; never reuse a prior run ID.',
}


def assemble_report(run_id: str, development: Record, confirmation: Record | None, expected: Record, *, report_error: ErrorCode = ErrorCode.NOT_RUN, evidence_root: Path, provenance: Record | None = None, exposed_rerun: bool = False, package_root: Path | None = None) -> Record:
    validate_id(run_id)
    development = copy.deepcopy(development)
    if provenance is not None and "package_file_hashes" in provenance:
        _refresh_size_integrity(development, _record(provenance["package_file_hashes"]), evidence_root if package_root is None else package_root)
    development = finalize_stage("development", development, evidence_root)
    if confirmation is None:
        arms = [_report_arm(name, None, _record(cast(list[Record], development["arms"])[index]["sizes"]), False) for index, name in enumerate(ARMS)]
        confirmation = {"arms": arms, "baseline_available": False, "reason": "NOT_RUN", "cross_arm_checks": None}
        if expected.get("exposure_sha256") is not None and report_error != ErrorCode.NOT_RUN:
            for arm in arms:
                arm.update(state="invalid", error_code=report_error.value, error_summary=safe_error_summary(PilotError(report_error, ErrorSection.AUDIT)))
            confirmation["reason"] = report_error.value
            confirmation = finalize_stage("confirmation", confirmation, evidence_root, exposed_rerun=exposed_rerun)
    else:
        confirmation = finalize_stage("confirmation", confirmation, evidence_root, exposed_rerun=exposed_rerun)
    reasons: Record = {}
    for key in HASH_KEYS:
        if expected.get(key) is None:
            reasons[key] = "NOT_RUN" if key == "freeze_sha256" or expected.get("freeze_sha256") is None else report_error.value
    information = {} if provenance is None else dict(provenance)
    information["hash_reasons"] = reasons
    caveats = [{"id": name, "text": _CAVEAT_TEXT[name]} for name in sorted(CAVEAT_IDS)]
    if exposed_rerun:
        caveats.append({"id": "exposed_rerun", "text": "These test bytes were exposed before this attempt; results are descriptive reruns."})
    return {"schema_version": 1, "run_id": run_id, **{key: expected.get(key) for key in HASH_KEYS}, "failed_audit": expected.get("failed_audit"), "provenance": information, "caveats": caveats, "development": development, "confirmation": confirmation}


def _size_files_valid(size: Record, hashes: Record, root: Path) -> bool:
    files = cast(list[Record], size.get("verified_files", []))
    if not hashes or len(files) != len(hashes):
        return False
    indexed = {Path(path).name: path for path in hashes}
    if len(indexed) != len(hashes) or {entry.get("path") for entry in files} != set(indexed):
        return False
    try:
        for entry in files:
            name = indexed[cast(str, entry["path"])]
            path = _relative(root, name)
            if not path.is_file() or type(entry.get("nbytes")) is not int or path.stat().st_size != entry["nbytes"] or file_sha256(path) != hashes[name] or entry["sha256"] != hashes[name]:
                return False
        directories = {_relative(root, path).parent for path in hashes}
        return len(directories) == 1 and {path.name for path in next(iter(directories)).iterdir()} == set(indexed)
    except (OSError, KeyError, PilotError):
        return False


def _refresh_size_integrity(stage: Record, packages: Record, root: Path) -> None:
    missing: list[str] = []
    rows = cast(list[Record], stage["arms"])
    for arm in rows:
        size = _record(arm["sizes"])
        if size.get("verification_state") == "verified" and not _size_files_valid(size, _record(packages.get(cast(str, arm["name"]), {})), root):
            blank = _blank_size(cast(int, size["target_numel"]), cast(int, size["source_numel"]))
            blank.update(verification_state="invalid", reason="INTEGRITY")
            arm.update(sizes=blank, state="invalid", error_code="INTEGRITY", comparison=None, error_summary=safe_error_summary(PilotError(ErrorCode.INTEGRITY, ErrorSection.REPORT)))
            if arm["name"] != "original":
                missing.append(cast(str, arm["name"]))
    if missing:
        stage["cross_arm_checks"] = {"mask_or_checked": None, "groups_checked": None, "sse_checked": None, "passed": None, "missing_arms": missing, "reason": "INTEGRITY"}
    if _record(rows[0]["sizes"])["verification_state"] != "verified":
        for arm in rows[1:]:
            size = _record(arm["sizes"])
            if size["verification_state"] == "verified":
                size.update(reduction_bytes=None, reduction_pct=None, reason="BASELINE_UNAVAILABLE")


def _verify_report_scores(report: Record, run_dir: Path, project_root: Path) -> None:
    provenance = _record(report["provenance"])
    # Retain original expected hashes even when evidence is lost. A report is the
    # integrity-stop surface; independently verified scores/packages can survive.
    for relative, digest in _record(provenance.get("validation_evidence_hashes", {})).items():
        try:
            valid = file_sha256(_relative(run_dir, relative)) == _hash(digest)
        except (OSError, PilotError):
            valid = False
        if valid:
            continue
        parts = Path(relative).parts
        stage_name = parts[0] if parts and parts[0] in {"development", "confirmation"} else "development"
        affected_stages = [stage_name]
        if stage_name == "development" and report.get("exposure_sha256") is not None:
            # Confirmation inherits the development validator/load trust. Its
            # independent score/size evidence survives, but its decision does not.
            affected_stages.append("confirmation")
        for affected_stage in affected_stages:
            stage = _record(report[affected_stage])
            for arm in cast(list[Record], stage["arms"]):
                if len(parts) > 1 and parts[1] in ARMS and arm["name"] != parts[1]:
                    continue
                failure = PilotError(ErrorCode.INTEGRITY, ErrorSection.LOAD if parts[-1] == "load.json" else ErrorSection.VALIDATION)
                arm.update(state="invalid", error_code=failure.code.value, error_summary=safe_error_summary(failure), comparison=None)
                if "validation.json" in parts:
                    arm["diagnostics"] = None
            stage["reason"] = "INTEGRITY"
        if report.get("freeze_sha256") is not None and report.get("exposure_sha256") is None:
            reasons = _record(provenance["hash_reasons"])
            for key in reasons:
                if key != "freeze_sha256":
                    reasons[key] = "INTEGRITY"
    packages = _record(provenance.get("package_file_hashes", {}))
    for stage_name in ("development", "confirmation"):
        for arm in cast(list[Record], _record(report[stage_name])["arms"]):
            size = _record(arm["sizes"])
            if size.get("verification_state") == "verified" and not _size_files_valid(size, _record(packages.get(cast(str, arm["name"]), {})), project_root):
                _fail(ErrorCode.INTEGRITY, ErrorSection.REPORT)
            if arm.get("wikitext") is not None:
                _validated_nll(_record(arm["wikitext"]), run_dir)
            if arm.get("arc") is not None:
                _arc_records(_record(arm["arc"]), run_dir)
            for partial in cast(list[Record], arm["partial_evidence"]):
                if file_sha256(_relative(run_dir, cast(str, partial["file"]))) != partial["sha256"]:
                    _fail(ErrorCode.INTEGRITY, ErrorSection.REPORT)
        report[stage_name] = finalize_stage(stage_name, _record(report[stage_name]), run_dir, exposed_rerun=any(bool(arm.get("exposed_rerun")) for arm in cast(list[Record], _record(report[stage_name])["arms"])))


def save_verified_report(report: Record, run_dir: Path, authority: ExposureAuthority, *, recorded_interruption: ErrorCode | None = None) -> str:
    verify_confirmation_evidence(run_dir, authority, report, _recorded_interruption=recorded_interruption)
    _verify_report_scores(report, run_dir, authority.project_root)
    if (run_dir / "report.json").exists() or (run_dir / "report.html").exists():
        _fail(ErrorCode.CONFIG, ErrorSection.REPORT)
    write_report(report, run_dir / "report.json", run_dir / "report.html")
    return file_sha256(run_dir / "report.json")


def rerender_verified_report(run_dir: Path, authority: ExposureAuthority, expected_report_sha256: str, *, recorded_interruption: ErrorCode | None = None) -> None:
    if file_sha256(run_dir / "report.json") != _hash(expected_report_sha256):
        _fail(ErrorCode.FREEZE_MISMATCH, ErrorSection.REPORT)
    saved = _read_json(run_dir / "report.json")
    verify_confirmation_evidence(run_dir, authority, saved, _recorded_interruption=recorded_interruption)
    _verify_report_scores(saved, run_dir, authority.project_root)
    write_report(saved, run_dir / "report.json", run_dir / "report.html")


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _hash(value: object) -> str:
    if not isinstance(value, str) or re.fullmatch("[0-9a-f]{64}", value) is None:
        _fail()
    return value


def validate_id(value: str, *, stored: bool = False) -> str:
    """Refuse unsafe IDs and Windows reserved aliases before any marker exists."""
    folded = value.casefold()
    reserved = {"first", "con", "prn", "aux", "nul"} | {
        f"{prefix}{number}" for prefix in ("com", "lpt") for number in range(1, 10)
    }
    if re.fullmatch("[A-Za-z0-9_-]{1,64}", value) is None or folded in reserved:
        _fail(ErrorCode.INTEGRITY if stored else ErrorCode.CONFIG)
    return value


def _utc(value: object) -> None:
    if not isinstance(value, str):
        _fail()
    try:
        stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise PilotError(ErrorCode.INTEGRITY, ErrorSection.EXPOSURE) from error
    if stamp.tzinfo is None or stamp.utcoffset() != UTC.utcoffset(stamp):
        _fail()


def _read_json(path: Path) -> Record:
    try:
        raw = path.read_bytes()
        if not raw.endswith(b"\n"):
            _fail()

        def reject_constant(_: str) -> object:
            _fail()

        value = json.loads(raw.decode("utf-8"), parse_constant=reject_constant, object_pairs_hook=_unique_pairs)
    except (OSError, UnicodeError, ValueError) as error:
        raise PilotError(ErrorCode.INTEGRITY, ErrorSection.EXPOSURE) from error
    return _record(value)


def _unique_pairs(pairs: list[tuple[str, object]]) -> Record:
    result: Record = {}
    for key, value in pairs:
        if key in result:
            _fail(ErrorCode.INTEGRITY, ErrorSection.WORKER)
        result[key] = value
    return result


def _validate_arc_partial(row: Record) -> None:
    keys = {"item_id", "gold_choice", "choice_labels", "raw_scores", "norm_scores", "predicted", "predicted_norm", "correct", "correct_norm", "tied_indices", "tied_norm_indices"}
    if set(row) != keys or not isinstance(row["item_id"], str):
        _fail(ErrorCode.INTEGRITY, ErrorSection.ARC)
    labels, gold = row["choice_labels"], row["gold_choice"]
    if not isinstance(labels, list) or not labels or any(not isinstance(label, str) for label in labels) or len(set(labels)) != len(labels):
        _fail(ErrorCode.INTEGRITY, ErrorSection.ARC)
    if type(gold) is not int or not 0 <= gold < len(labels):
        _fail(ErrorCode.COUNT, ErrorSection.ARC)
    for score, predicted, correct, ties in [("raw_scores", "predicted", "correct", "tied_indices"), ("norm_scores", "predicted_norm", "correct_norm", "tied_norm_indices")]:
        values = row[score]
        if not isinstance(values, list) or len(values) != len(labels):
            _fail(ErrorCode.COUNT, ErrorSection.ARC)
        if any(type(value) not in (int, float) or not math.isfinite(value) for value in values):
            _fail(ErrorCode.NONFINITE, ErrorSection.ARC)
        best = max(range(len(values)), key=values.__getitem__)
        declared_ties = row[ties]
        if type(row[predicted]) is not int or row[predicted] != best or type(row[correct]) is not bool or row[correct] != (best == gold) or not isinstance(declared_ties, list) or any(type(index) is not int for index in declared_ties) or declared_ties != [index for index, value in enumerate(values) if value == values[best]]:
            _fail(ErrorCode.INTEGRITY, ErrorSection.ARC)


def _relative(root: Path, name: str) -> Path:
    if (
        not name
        or "\\" in name
        or name.startswith("/")
        or ":" in name
        or any(part in ("", ".", "..") for part in name.split("/"))
    ):
        _fail()
    return contained_path(root, root / name)


def _exclusive(path: Path, raw: bytes, root: Path) -> None:
    contained_path(root, path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("xb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
    except FileExistsError as error:
        raise PilotError(ErrorCode.CONFIG, ErrorSection.EXPOSURE) from error


class ExposureAuthority:
    """Project-global, lock-owned exposure records; hashing alone is not exposure."""

    def __init__(
        self,
        project_root: Path,
        sealed_dir: Path,
        input_hashes: Mapping[str, str],
        *,
        _synthetic_root: Path | None = None,
    ) -> None:
        self.project_root = project_root.resolve()
        self.sealed_dir = sealed_dir.resolve()
        if set(input_hashes) != {"arc_test", "wikitext_test"}:
            _fail(ErrorCode.CONFIG)
        self.input_hashes = dict(input_hashes)
        for digest in self.input_hashes.values():
            _hash(digest)
        self.fingerprint = _sha(canonical_json(self.input_hashes))
        if _synthetic_root is None:
            if (
                self.project_root != REAL_PROJECT_ROOT.resolve()
                or self.sealed_dir != REAL_SEALED_DIR.resolve()
                or self.input_hashes != REAL_INPUT_HASHES
                or self.fingerprint != REAL_TEST_FINGERPRINT
            ):
                _fail(ErrorCode.CONFIG)
        elif (
            _synthetic_root.resolve() != self.project_root
            or self.project_root == REAL_PROJECT_ROOT.resolve()
            or self.sealed_dir == REAL_SEALED_DIR.resolve()
            or self.fingerprint == REAL_TEST_FINGERPRINT
            or any(self.input_hashes[key] == value for key, value in REAL_INPUT_HASHES.items())
        ):
            _fail(ErrorCode.CONFIG)
        self.records_dir = self.project_root / "artifacts/exposure" / self.fingerprint
        self.lock_path = self.project_root / "artifacts/exposure/locks" / f"{self.fingerprint}.lock"
        self._held = False

    def verify_inputs(self) -> None:
        """Hash opaque bytes without decoding them or creating an exposure marker."""
        for key, filename in [("arc_test", "arc.bin"), ("wikitext_test", "wikitext.bin")]:
            try:
                path = contained_path(self.project_root, self.sealed_dir / filename)
                if file_sha256(path) != self.input_hashes[key]:
                    _fail(ErrorCode.CONFIG)
            except OSError as error:
                raise PilotError(ErrorCode.CONFIG, ErrorSection.EXPOSURE) from error

    @contextmanager
    def lock(self, run_id: str) -> Iterator[None]:
        validate_id(run_id)
        if self._held:
            _fail(ErrorCode.CONFIG)
        raw = canonical_json(
            {"run_id": run_id, "pid": os.getpid(), "created_utc": datetime.now(UTC).isoformat()}
        )
        _exclusive(self.lock_path, raw, self.project_root)
        self._held = True
        try:
            yield
        finally:
            self._held = False
            if self.lock_path.read_bytes() != raw:
                _fail()
            self.lock_path.unlink()

    def _require_lock(self) -> None:
        if not self._held or not self.lock_path.is_file():
            _fail(ErrorCode.CONFIG)

    def _validate_common(self, row: Record) -> None:
        if (
            type(row.get("schema_version")) is not int
            or row["schema_version"] != 1
            or row.get("test_fingerprint") != self.fingerprint
        ):
            _fail()
        if "test_input_hashes" in row and row["test_input_hashes"] != self.input_hashes:
            _fail()
        for field in ("run_id", "attempt_id"):
            if field in row:
                if not isinstance(row[field], str):
                    _fail()
                validate_id(cast(str, row[field]), stored=True)
        for field in (
            "freeze_sha256",
            "exposure_sha256",
            "confirmation_inputs_sha256",
            "evidence_sha256",
        ):
            if field in row:
                _hash(row[field])

    def _records(self) -> dict[str, Record]:
        self._require_lock()
        contained_path(self.project_root, self.records_dir)
        if not self.records_dir.exists():
            return {}
        records: dict[str, Record] = {}
        attempts: dict[str, Record] = {}
        ids: dict[str, set[str]] = {"run_id": set(), "attempt_id": set(), "scan_id": set()}
        for path in sorted(self.records_dir.iterdir()):
            contained_path(self.project_root, path)
            if not path.is_file():
                _fail()
            row = _read_json(path)
            name = path.name
            self._validate_common(row)
            if name == "first.json":
                if set(row) != _FIRST_KEYS:
                    _fail()
                _utc(row["exposed_at_utc"])
            elif name.endswith(".access.json"):
                scan_id = name.removesuffix(".access.json")
                validate_id(scan_id, stored=True)
                if (
                    set(row) != _ACCESS_KEYS
                    or row["kind"] != "access_observed"
                    or not isinstance(row["phase"], str)
                    or re.fullmatch("[A-Za-z0-9_-]{1,64}", row["phase"]) is None
                    or scan_id.casefold() in ids["scan_id"]
                ):
                    _fail()
                _utc(row["discovered_at_utc"])
                ids["scan_id"].add(scan_id.casefold())
            elif name.endswith(".audit.json"):
                attempt_id = name.removesuffix(".audit.json")
                validate_id(attempt_id, stored=True)
                if set(row) != _SEAL_KEYS or row["attempt_id"] != attempt_id:
                    _fail()
            elif name.endswith(".json"):
                attempt_id = name.removesuffix(".json")
                validate_id(attempt_id, stored=True)
                if (
                    set(row) != _FIRST_KEYS | {"exposed_rerun"}
                    or row["attempt_id"] != attempt_id
                    or type(row["exposed_rerun"]) is not bool
                ):
                    _fail()
                _utc(row["exposed_at_utc"])
                for field in ("run_id", "attempt_id"):
                    value = cast(str, row[field]).casefold()
                    if value in ids[field]:
                        _fail()
                    ids[field].add(value)
                attempts[attempt_id] = row
            else:
                _fail()
            records[name] = row
        first = records.get("first.json")
        if first is not None:
            owner = attempts.get(cast(str, first["attempt_id"]))
            if owner is not None and any(owner[key] != first[key] for key in _FIRST_KEYS):
                _fail()
        for name, row in records.items():
            if name.endswith(".audit.json"):
                owner = attempts.get(cast(str, row["attempt_id"]))
                if owner is None or any(
                    row[key] != owner[key]
                    for key in ("run_id", "attempt_id", "test_fingerprint", "freeze_sha256")
                ):
                    _fail()
                actual = file_sha256(self.records_dir / f"{row['attempt_id']}.json")
                if row["exposure_sha256"] != actual:
                    _fail()
        return records

    def scan(self) -> bool:
        return bool(self._records())

    def expose(self, run_id: str, attempt_id: str, freeze_sha256: str, run_dir: Path) -> Record:
        self._require_lock()
        validate_id(run_id)
        validate_id(attempt_id)
        _hash(freeze_sha256)
        contained_path(self.project_root, run_dir)
        if (run_dir / "exposure.json").exists():
            _fail(ErrorCode.CONFIG)
        self.verify_inputs()
        records = self._records()
        for row in records.values():
            if any(
                isinstance(row.get(field), str)
                and cast(str, row[field]).casefold() == value.casefold()
                for field, value in [("run_id", run_id), ("attempt_id", attempt_id)]
            ):
                _fail(ErrorCode.CONFIG)
        exposed_rerun = bool(records)
        first: Record = {
            "schema_version": 1,
            "test_fingerprint": self.fingerprint,
            "run_id": run_id,
            "attempt_id": attempt_id,
            "freeze_sha256": freeze_sha256,
            "test_input_hashes": self.input_hashes,
            "exposed_at_utc": datetime.now(UTC).isoformat(),
        }
        if "first.json" not in records:
            try:
                _exclusive(
                    self.records_dir / "first.json", canonical_json(first), self.project_root
                )
            except PilotError as error:
                if error.code != ErrorCode.CONFIG:
                    raise
                # Exclusive creation remains authoritative even when an independent creator races.
                self._records()
                exposed_rerun = True
        attempt = first | {"exposed_rerun": exposed_rerun}
        raw = canonical_json(attempt)
        _exclusive(self.records_dir / f"{attempt_id}.json", raw, self.project_root)
        _exclusive(run_dir / "exposure.json", raw, self.project_root)
        return attempt


def _verify_hashes(root: Path, hashes: Record, *, code: ErrorCode = ErrorCode.INTEGRITY) -> None:
    for name, expected in hashes.items():
        try:
            path = _relative(root, name)
            if file_sha256(path) != _hash(expected):
                _fail(code, ErrorSection.FREEZE)
        except OSError as error:
            raise PilotError(code, ErrorSection.FREEZE) from error


def verify_development_gate(development: Record, freeze: Record, evidence_root: Path, *, package_root: Path | None = None) -> None:
    """Recheck complete scores, independent packages, evidence, and physical-state anchors.

    No point-quality limit participates in this integrity gate.
    """
    package_root = evidence_root if package_root is None else package_root
    rows = development.get("arms")
    if not isinstance(rows, list) or [cast(Record, row).get("name") for row in rows] != list(ARMS):
        _fail(ErrorCode.INTEGRITY, ErrorSection.FREEZE)
    arms = [_record(row) for row in rows]
    for arm in arms:
        if arm.get("state") != "complete" or arm.get("error_code") is not None:
            error = arm.get("error_code")
            code = (
                ErrorCode(error)
                if isinstance(error, str) and error in ErrorCode._value2member_map_
                else ErrorCode.INTEGRITY
            )
            _fail(code, ErrorSection.FREEZE)
    packages = _record(freeze.get("package_file_hashes"))
    anchors = _record(freeze.get("decoded_state_sha256_by_arm"))
    evidence = _record(freeze.get("validation_evidence_hashes"))
    if set(packages) != set(ARMS) or set(anchors) != set(ARMS):
        _fail(ErrorCode.INTEGRITY, ErrorSection.FREEZE)
    _verify_hashes(evidence_root, evidence)
    for arm in arms:
        name = cast(str, arm["name"])
        expected = _record(packages[name])
        _verify_hashes(package_root, expected)
        required = ASSETS | (
            {"model.safetensors"}
            if name == "original"
            else {
                "payload.bin",
                "untouched.safetensors",
                "manifest.json",
                "source-inventory.json",
                "decoder.py",
            }
        )
        if {Path(path).name for path in expected} != required or len(expected) != len(required):
            _fail(ErrorCode.INTEGRITY, ErrorSection.FREEZE)
        directories = {_relative(package_root, path).parent for path in expected}
        if len(directories) != 1 or {p.name for p in next(iter(directories)).iterdir()} != required:
            _fail(ErrorCode.INTEGRITY, ErrorSection.FREEZE)
        size = _record(arm.get("sizes"))
        files = size.get("verified_files")
        if (
            size.get("verification_state") != "verified"
            or size.get("reason") is not None
            or not isinstance(files, list)
        ):
            _fail(ErrorCode.INTEGRITY, ErrorSection.FREEZE)
        expected_by_name = {Path(path).name: path for path in expected}
        if (
            len(files) != len(required)
            or {cast(Record, item).get("path") for item in files} != required
        ):
            _fail(ErrorCode.INTEGRITY, ErrorSection.FREEZE)
        for item in files:
            row = _record(item)
            if set(row) != {"path", "sha256", "nbytes"}:
                _fail(ErrorCode.INTEGRITY, ErrorSection.FREEZE)
            path = _relative(package_root, expected_by_name[cast(str, row["path"])])
            if (
                row["sha256"] != expected[expected_by_name[cast(str, row["path"])]]
                or type(row["nbytes"]) is not int
                or path.stat().st_size != row["nbytes"]
            ):
                _fail(ErrorCode.INTEGRITY, ErrorSection.FREEZE)
        anchor = _hash(anchors[name])
        for filename in ("validation.json", "load.json"):
            relative = f"development/{name}/{filename}"
            if relative not in evidence:
                _fail(ErrorCode.INTEGRITY, ErrorSection.FREEZE)
        validation = _read_json(_relative(evidence_root, f"development/{name}/validation.json"))
        load = _read_json(_relative(evidence_root, f"development/{name}/load.json"))
        if (
            validation.get("valid") is not True
            or validation.get("decoded_state_sha256") != anchor
            or load.get("strict_state_bits") is not True
            or load.get("all_params_bf16") is not True
            or load.get("attention") != "eager"
            or load.get("state_sha256_before") != anchor
            or load.get("state_sha256_after") != anchor
        ):
            _fail(ErrorCode.INTEGRITY, ErrorSection.FREEZE)
        if name != "original":
            diagnostic = _record(arm.get("diagnostics"))
            if (
                validation.get("selector") != name
                or diagnostic.get("validator_evidence_sha256")
                != evidence[f"development/{name}/validation.json"]
                or not diagnostics_match(
                    diagnostic.get("encoder"), validation.get("verified_diagnostics")
                )
                or not diagnostics_match(
                    diagnostic.get("verified"), validation.get("verified_diagnostics")
                )
            ):
                _fail(ErrorCode.INTEGRITY, ErrorSection.FREEZE)
        wiki, arc = _record(arm.get("wikitext")), _record(arm.get("arc"))
        if (
            wiki.get("target_count") != 8192
            or wiki.get("max_targets") != 8192
            or arc.get("n") != 100
        ):
            _fail(ErrorCode.COUNT, ErrorSection.FREEZE)
        _validated_nll(wiki, evidence_root)
        _arc_records(arc, evidence_root)
    smoke_path = "development/original/smoke.json"
    if smoke_path not in evidence:
        _fail(ErrorCode.INTEGRITY, ErrorSection.FREEZE)
    smoke = _read_json(_relative(evidence_root, smoke_path))
    if smoke.get("passed") is not True or smoke.get("repeat_bit_identical") is not True:
        _fail(ErrorCode.INTEGRITY, ErrorSection.FREEZE)
    cross = _record(development.get("cross_arm_checks"))
    if (
        any(
            cross.get(field) is not True
            for field in ("mask_or_checked", "groups_checked", "sse_checked", "passed")
        )
        or cross.get("missing_arms") != []
        or cross.get("reason") is not None
    ):
        _fail(ErrorCode.INTEGRITY, ErrorSection.FREEZE)


def freeze_development(
    development: Record,
    freeze: Record,
    run_dir: Path,
    authority: ExposureAuthority,
    *, package_root: Path | None = None,
) -> str:
    authority._require_lock()
    authority.verify_inputs()
    authority.scan()
    verify_development_gate(development, freeze, run_dir, package_root=package_root)
    if (
        set(freeze) != _FREEZE_KEYS
        or freeze.get("arms") != list(ARMS)
        or freeze.get("schema_version") != 1
        or freeze.get("tracked_clean") is not True
    ):
        _fail(ErrorCode.CONFIG, ErrorSection.FREEZE)
    raw = canonical_json(freeze)
    _exclusive(run_dir / "freeze.json", raw, authority.project_root)
    return _sha(raw)


def expose_after_development(
    development: Record,
    freeze: Record,
    run_dir: Path,
    authority: ExposureAuthority,
    attempt_id: str,
    freeze_sha256: str,
    *, package_root: Path | None = None,
) -> Record:
    authority._require_lock()
    path = contained_path(authority.project_root, run_dir / "freeze.json")
    if file_sha256(path) != freeze_sha256 or path.read_bytes() != canonical_json(freeze):
        _fail(ErrorCode.FREEZE_MISMATCH, ErrorSection.FREEZE)
    verify_development_gate(development, freeze, run_dir, package_root=package_root)
    return authority.expose(cast(str, freeze["run_id"]), attempt_id, freeze_sha256, run_dir)


def worker_environment(inherited: Mapping[str, str], work_dir: Path) -> dict[str, str]:
    """Start empty; inspect inherited values only for the six OS allowlisted names."""
    allowed = {"PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "COMSPEC"}
    env: dict[str, str] = {}
    for key in inherited:
        if key.upper() in allowed:
            canonical = {"SYSTEMROOT": "SystemRoot"}.get(key.upper(), key.upper())
            env[canonical] = inherited[key]
    netrc = contained_path(work_dir, work_dir / "empty.netrc")
    if netrc.exists():
        if netrc.read_bytes() != b"":
            _fail(ErrorCode.CONFIG, ErrorSection.WORKER)
    else:
        _exclusive(netrc, b"", work_dir)
    env.update(
        {
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "1",
            "PYTHONUTF8": "1",
            "PYTHONIOENCODING": "utf-8",
            "PYTHONHASHSEED": "2129",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1",
            "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "DO_NOT_TRACK": "1",
            "HF_HOME": str(work_dir / "cache/huggingface"),
            "TORCH_HOME": str(work_dir / "cache/torch"),
            "NETRC": str(netrc),
            "PIP_CONFIG_FILE": os.devnull,
            "PIP_NO_INPUT": "1",
            "PIP_DISABLE_PIP_VERSION_CHECK": "1",
            "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        }
    )
    return env


def partial_evidence(
    path: Path,
    section: str,
    item_ids: list[str],
    expected: int,
    evidence_root: Path,
) -> Record:
    """Count only LF-terminated ordered records; retain the entire torn tail hash."""
    contained_path(evidence_root, path)
    raw = path.read_bytes()
    lines = raw.split(b"\n")[:-1]
    completed = 0
    if section not in {"arc", "wikitext"} or type(expected) is not int or expected < 0:
        _fail(ErrorCode.CONFIG, ErrorSection.WORKER)
    for line in lines:
        try:
            row = _record(json.loads(line.decode("utf-8"), object_pairs_hook=_unique_pairs))
        except (UnicodeError, ValueError) as error:
            raise PilotError(ErrorCode.INTEGRITY, ErrorSection.WORKER) from error
        if section == "arc":
            _validate_arc_partial(row)
            if completed >= len(item_ids) or row.get("item_id") != item_ids[completed]:
                _fail(ErrorCode.COUNT, ErrorSection.ARC)
            completed += 1
        else:
            a, b, values = row.get("a"), row.get("b"), row.get("nll")
            if (
                set(row) != {"a", "b", "nll"}
                or type(a) is not int
                or type(b) is not int
                or a != completed + 1
                or b <= a
                or not isinstance(values, list)
                or len(values) != b - a
            ):
                _fail(ErrorCode.COUNT, ErrorSection.WIKITEXT)
            if any(
                type(value) not in (int, float) or not math.isfinite(cast(float, value))
                for value in values
            ):
                _fail(ErrorCode.NONFINITE, ErrorSection.WIKITEXT)
            completed = b - 1
        if completed > expected:
            _fail(ErrorCode.COUNT, ErrorSection.WORKER)
    return {
        "section": section,
        "file": path.relative_to(evidence_root).as_posix(),
        "sha256": _sha(raw),
        "completed": completed,
        "expected": expected,
    }


def _confirmation_audits(wikitext: Record, arc: Record) -> None:
    wiki_keys = {"schema_version", *_WIKI_MATCH}
    arc_keys = {
        "schema_version",
        *_ARC_MATCH,
        "prefix_mismatch_count",
        "empty_context_count",
        "empty_continuation_count",
        "overlength_count",
        "reference_hashes",
    }
    if set(wikitext) != wiki_keys or set(arc) != arc_keys:
        _fail(ErrorCode.PROTOCOL_INVALID, ErrorSection.AUDIT)
    if (
        type(wikitext["schema_version"]) is not int
        or wikitext["schema_version"] != 1
        or type(arc["schema_version"]) is not int
        or arc["schema_version"] != 1
        or type(wikitext["token_count"]) is not int
        or wikitext["token_count"] < 2
        or type(wikitext["target_count"]) is not int
        or wikitext["target_count"] != wikitext["token_count"] - 1
        or type(wikitext["row_count"]) is not int
        or wikitext["row_count"] < 1
        or wikitext["max_targets"] is not None
        or type(arc["n"]) is not int
        or arc["n"] != 2376
    ):
        _fail(ErrorCode.PROTOCOL_INVALID, ErrorSection.AUDIT)
    for field in ("row_order_sha256", "joined_text_sha256", "token_sha256"):
        _hash(wikitext[field])
    for field in ("item_order_sha256", "tokenization_sha256"):
        _hash(arc[field])
    choices = arc["choice_counts"]
    if (
        not isinstance(choices, list)
        or len(choices) != 2376
        or any(type(value) is not int or value < 1 for value in choices)
        or type(arc["choices_total"]) is not int
        or arc["choices_total"] != sum(choices)
        or type(arc["merge_events"]) is not int
        or arc["merge_events"] < 0
        or any(
            type(arc[field]) is not int or arc[field] != 0
            for field in (
                "prefix_mismatch_count",
                "empty_context_count",
                "empty_continuation_count",
                "overlength_count",
            )
        )
    ):
        _fail(ErrorCode.PROTOCOL_INVALID, ErrorSection.ARC)
    references = _record(arc["reference_hashes"])
    if references != REFERENCE_HASHES:
        _fail(ErrorCode.PROTOCOL_INVALID, ErrorSection.AUDIT)
    for value in references.values():
        _hash(value)


def _exposure_backrefs(run_dir: Path, authority: ExposureAuthority) -> tuple[Record, Record]:
    authority._require_lock()
    records = authority._records()
    exposure = _read_json(run_dir / "exposure.json")
    attempt_id = cast(str, exposure.get("attempt_id"))
    if (
        not isinstance(attempt_id, str)
        or records.get(f"{attempt_id}.json") != exposure
        or (authority.records_dir / f"{attempt_id}.json").read_bytes()
        != (run_dir / "exposure.json").read_bytes()
    ):
        _fail(ErrorCode.FREEZE_MISMATCH, ErrorSection.AUDIT)
    freeze = _read_json(run_dir / "freeze.json")
    if (
        file_sha256(run_dir / "freeze.json") != exposure["freeze_sha256"]
        or freeze.get("run_id") != exposure["run_id"]
    ):
        _fail(ErrorCode.FREEZE_MISMATCH, ErrorSection.AUDIT)
    return exposure, freeze


def seal_confirmation_audit(
    run_dir: Path,
    authority: ExposureAuthority,
    wikitext: Record,
    arc: Record,
) -> tuple[str, str]:
    """Seal a completed label-free audit before any confirmation model score."""
    exposure, _ = _exposure_backrefs(run_dir, authority)
    if (run_dir / "failed-audit.json").exists():
        _fail(ErrorCode.FREEZE_MISMATCH, ErrorSection.AUDIT)
    _confirmation_audits(wikitext, arc)
    inputs: Record = {
        "schema_version": 1,
        "run_id": exposure["run_id"],
        "freeze_sha256": exposure["freeze_sha256"],
        "test_input_hashes": authority.input_hashes,
        "wikitext": wikitext,
        "arc": arc,
    }
    raw = canonical_json(inputs)
    _exclusive(run_dir / "confirmation-inputs.json", raw, authority.project_root)
    audit_sha = _sha(raw)
    seal: Record = {
        "schema_version": 1,
        "run_id": exposure["run_id"],
        "attempt_id": exposure["attempt_id"],
        "test_fingerprint": authority.fingerprint,
        "freeze_sha256": exposure["freeze_sha256"],
        "exposure_sha256": file_sha256(run_dir / "exposure.json"),
        "confirmation_inputs_sha256": audit_sha,
    }
    seal_raw = canonical_json(seal)
    _exclusive(
        authority.records_dir / f"{exposure['attempt_id']}.audit.json",
        seal_raw,
        authority.project_root,
    )
    return audit_sha, _sha(seal_raw)


def _safe_failure(value: object) -> str:
    codes = "|".join(code.value for code in ErrorCode if code != ErrorCode.NOT_RUN)
    sections = "|".join(section.value for section in ErrorSection)
    classes = "PilotError|ValueError|TypeError|RuntimeError|OSError|FileNotFoundError|TimeoutError|MemoryError|Error"
    if (
        not isinstance(value, str)
        or len(value) > 160
        or re.fullmatch(f"({codes}) ({classes}) ({sections})( indices=[0-9]+(,[0-9]+)*)?", value)
        is None
    ):
        _fail(ErrorCode.FREEZE_MISMATCH, ErrorSection.AUDIT)
    if " indices=" in value and any(
        int(index) > 0xFFFFFFFFFFFFFFFF for index in value.split(" indices=")[1].split(",")
    ):
        _fail(ErrorCode.FREEZE_MISMATCH, ErrorSection.AUDIT)
    return value


def save_failed_audit(
    run_dir: Path,
    authority: ExposureAuthority,
    wikitext: Record | None,
    arc: Record | None,
    failures: list[PilotError],
) -> Record:
    """Retain invariant-failure evidence with uniform reviewed safe-summary strings."""
    from quantlab import safe_error_summary

    exposure, _ = _exposure_backrefs(run_dir, authority)
    if not failures or any(error.code != ErrorCode.PROTOCOL_INVALID for error in failures):
        _fail(ErrorCode.CONFIG, ErrorSection.AUDIT)
    if (authority.records_dir / f"{exposure['attempt_id']}.audit.json").exists():
        _fail(ErrorCode.FREEZE_MISMATCH, ErrorSection.AUDIT)
    summaries = [_safe_failure(safe_error_summary(error)) for error in failures]
    for name, audit in [("wikitext", wikitext), ("arc", arc)]:
        if audit is None and not any(summary.split(" ")[2] == name for summary in summaries):
            _fail(ErrorCode.CONFIG, ErrorSection.AUDIT)
    failed: Record = {
        "schema_version": 1,
        "run_id": exposure["run_id"],
        "attempt_id": exposure["attempt_id"],
        "test_fingerprint": authority.fingerprint,
        "freeze_sha256": exposure["freeze_sha256"],
        "exposure_sha256": file_sha256(run_dir / "exposure.json"),
        "error_code": "PROTOCOL_INVALID",
        "wikitext": wikitext,
        "arc": arc,
        "failures": summaries,
    }
    raw = canonical_json(failed)
    _exclusive(run_dir / "failed-audit.json", raw, authority.project_root)
    return {"file": "failed-audit.json", "sha256": _sha(raw), "error_code": "PROTOCOL_INVALID"}


def verify_confirmation_evidence(
    run_dir: Path,
    authority: ExposureAuthority,
    expected: Record,
    *,
    _recorded_interruption: ErrorCode | None = None,
) -> None:
    """Verify retained hashes and the applicable branch; never adopt current artifact hashes.

    The supervisor supplies _recorded_interruption only from a recorded worker/operator
    failure. It is not a CLI restart or resume option.
    """
    authority._require_lock()
    try:
        freeze_hash = expected.get("freeze_sha256")
        freeze_path = run_dir / "freeze.json"
        if freeze_hash is None:
            if freeze_path.exists():
                _fail(ErrorCode.FREEZE_MISMATCH, ErrorSection.AUDIT)
        elif file_sha256(contained_path(authority.project_root, freeze_path)) != _hash(freeze_hash):
            _fail(ErrorCode.FREEZE_MISMATCH, ErrorSection.AUDIT)
        exposure_hash = expected.get("exposure_sha256")
        audit_hash = expected.get("confirmation_inputs_sha256")
        seal_hash = expected.get("confirmation_audit_seal_sha256")
        failed_expected = expected.get("failed_audit")
        if exposure_hash is None:
            if (
                audit_hash is not None
                or seal_hash is not None
                or failed_expected is not None
                or any(
                    (run_dir / filename).exists()
                    for filename in (
                        "exposure.json",
                        "confirmation-inputs.json",
                        "failed-audit.json",
                    )
                )
            ):
                _fail(ErrorCode.FREEZE_MISMATCH, ErrorSection.AUDIT)
            records = authority._records()
            if freeze_hash is not None:
                run_id = _read_json(freeze_path)["run_id"]
                if any(row.get("run_id") == run_id for row in records.values()):
                    _fail(ErrorCode.FREEZE_MISMATCH, ErrorSection.AUDIT)
            return
        if freeze_hash is None or file_sha256(run_dir / "exposure.json") != _hash(exposure_hash):
            _fail(ErrorCode.FREEZE_MISMATCH, ErrorSection.AUDIT)
        exposure, _ = _exposure_backrefs(run_dir, authority)
        seal_path = authority.records_dir / f"{exposure['attempt_id']}.audit.json"
        failed_path = run_dir / "failed-audit.json"
        audit_path = run_dir / "confirmation-inputs.json"
        if failed_expected is not None:
            item = _record(failed_expected)
            if (
                set(item) != {"file", "sha256", "error_code"}
                or item["file"] != "failed-audit.json"
                or item["error_code"] != "PROTOCOL_INVALID"
                or audit_hash is not None
                or seal_hash is not None
                or seal_path.exists()
                or file_sha256(failed_path) != _hash(item["sha256"])
            ):
                _fail(ErrorCode.FREEZE_MISMATCH, ErrorSection.AUDIT)
            failed = _read_json(failed_path)
            keys = {
                "schema_version",
                "run_id",
                "attempt_id",
                "test_fingerprint",
                "freeze_sha256",
                "exposure_sha256",
                "error_code",
                "wikitext",
                "arc",
                "failures",
            }
            if (
                set(failed) != keys
                or failed["schema_version"] != 1
                or failed["error_code"] != "PROTOCOL_INVALID"
                or failed["exposure_sha256"] != exposure_hash
                or any(
                    failed[key] != exposure[key]
                    for key in ("run_id", "attempt_id", "test_fingerprint", "freeze_sha256")
                )
            ):
                _fail(ErrorCode.FREEZE_MISMATCH, ErrorSection.AUDIT)
            failures = failed["failures"]
            if not isinstance(failures, list) or not failures:
                _fail(ErrorCode.FREEZE_MISMATCH, ErrorSection.AUDIT)
            summaries = [_safe_failure(value) for value in failures]
            for name in ("wikitext", "arc"):
                if failed[name] is None:
                    if not any(summary.split(" ")[2] == name for summary in summaries):
                        _fail(ErrorCode.FREEZE_MISMATCH, ErrorSection.AUDIT)
                else:
                    _record(failed[name])
            return
        if failed_path.exists():
            _fail(ErrorCode.FREEZE_MISMATCH, ErrorSection.AUDIT)
        if seal_hash is None:
            if seal_path.exists() or _recorded_interruption not in {
                ErrorCode.TIMEOUT,
                ErrorCode.WORKER_EXIT,
                ErrorCode.RESOURCE_CAP,
                ErrorCode.FREEZE_MISMATCH,
                ErrorCode.INTEGRITY,
                ErrorCode.CONFIG,
                ErrorCode.COUNT,
            }:
                _fail(ErrorCode.FREEZE_MISMATCH, ErrorSection.AUDIT)
            if audit_hash is not None:
                if file_sha256(audit_path) != _hash(audit_hash):
                    _fail(ErrorCode.FREEZE_MISMATCH, ErrorSection.AUDIT)
                audit = _read_json(audit_path)
                if (
                    audit.get("run_id") != exposure["run_id"]
                    or audit.get("freeze_sha256") != freeze_hash
                ):
                    _fail(ErrorCode.FREEZE_MISMATCH, ErrorSection.AUDIT)
            return
        if (
            audit_hash is None
            or file_sha256(seal_path) != _hash(seal_hash)
            or file_sha256(audit_path) != _hash(audit_hash)
        ):
            _fail(ErrorCode.FREEZE_MISMATCH, ErrorSection.AUDIT)
        seal = _read_json(seal_path)
        if (
            seal["confirmation_inputs_sha256"] != audit_hash
            or seal["exposure_sha256"] != exposure_hash
            or seal["freeze_sha256"] != freeze_hash
        ):
            _fail(ErrorCode.FREEZE_MISMATCH, ErrorSection.AUDIT)
        audit = _read_json(audit_path)
        if (
            set(audit)
            != {"schema_version", "run_id", "freeze_sha256", "test_input_hashes", "wikitext", "arc"}
            or type(audit["schema_version"]) is not int
            or audit["schema_version"] != 1
            or audit["run_id"] != exposure["run_id"]
            or audit["freeze_sha256"] != freeze_hash
            or audit["test_input_hashes"] != authority.input_hashes
        ):
            _fail(ErrorCode.FREEZE_MISMATCH, ErrorSection.AUDIT)
        _confirmation_audits(_record(audit["wikitext"]), _record(audit["arc"]))
    except (OSError, KeyError, TypeError, ValueError, PilotError) as error:
        raise PilotError(ErrorCode.FREEZE_MISMATCH, ErrorSection.AUDIT) from error

# Approved scientific settings are explicit; no score can select another setting.
PROTOCOL_HASHES = {
    "PLAN.md": "a85ba6c4734f19b7556d424a0da29a887dceb208fc34a3acbd7d363123d813cc",
    "PREMORTEM.md": "a86a03bfdc2d32809ba614796783c2f093e284d30b9b8aa446ff467a25ebb837",
    "VISION.md": "aaccdcc1c5e82856d802607ed87f40e851b5aaf2582457c51302c03282546d74",
}


def pilot_settings() -> Record:
    prime = [v for v in range(2, 128) if all(v % f for f in range(2, math.isqrt(v) + 1))]
    fibonacci = [1, 2, 3, 5, 8, 13, 21, 34, 55, 89]
    return {
        "group_size": 128, "tag_max": 127, "p_grid": [2, 3, 5, 7],
        "selector_sets": {"prime": prime, "fibonacci": fibonacci, "union": sorted(set(prime + fibonacci))},
        "cast_path": "f64-f32-bf16-rne", "f64_sse_order": "sequential_eligible",
        "seed": 2129, "dtype": "bfloat16", "attention": "eager", "batch": 1,
        "max_input": 2048, "wikitext_segment": 512, "dev_targets": 8192,
        "dev_arc": 100, "smoke_arc": 10, "arc_prompt": "Question: {question}\nAnswer:",
        "arc_delimiter": " ", "normalizer": "raw_python_len", "softmax_dtype": "float32",
        "sum_dtype": "float64", "bootstrap_block": 4096, "bootstrap_replicates": 10000,
        "bootstrap_rng": "PCG64", "bootstrap_seed": 2129, "quantile": "linear",
        "arc_cp_alpha": 0.05 / 6, "ppl_limit": 1.05, "arc_margin_pp": -2,
        "size_margin_bytes": 0, "rss_cap_bytes": 40 * 2**30,
        "gpu_cap_bytes": 12 * 2**30, "worker_timeout_s": 43200,
        "offline_env": {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1"},
        "cublas_workspace_config": ":4096:8", "deterministic_algorithms": True,
        "warn_only": False, "cudnn_benchmark": False, "cudnn_deterministic": True,
        "cuda_matmul_allow_tf32": False, "cudnn_allow_tf32": False,
    }


def protocol_snapshot(protocol_dir: Path) -> Record:
    records: list[Record] = []
    for name, expected in sorted(PROTOCOL_HASHES.items()):
        path = _relative(protocol_dir, name)
        if file_sha256(path) != expected:
            _fail(ErrorCode.FREEZE_MISMATCH, ErrorSection.FREEZE)
        records.append({"path": name, "sha256": expected})
    return {"prd_commit": "3e1c1c5", "protocol_hash": _sha(canonical_json(records))}


def preflight_resources() -> Record:
    ram = psutil.virtual_memory()
    if ram.available < 16 * 2**30:
        _fail(ErrorCode.RESOURCE_CAP, ErrorSection.WORKER)
    free, total = torch.cuda.mem_get_info()
    if free < 8 * 2**30:
        _fail(ErrorCode.RESOURCE_CAP, ErrorSection.WORKER)
    fraction = 12 * 2**30 / total
    if not 0 < fraction <= 1:
        _fail(ErrorCode.CONFIG, ErrorSection.WORKER)
    torch.cuda.set_per_process_memory_fraction(fraction, 0)
    torch.cuda.reset_peak_memory_stats(0)
    result: Record = {"ram_total_bytes": ram.total, "ram_available_bytes": ram.available,
                      "gpu_total_bytes": total, "gpu_free_bytes": free, "allocator_fraction": fraction}
    try:
        result["nvidia_smi_used_bytes"] = int(subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            timeout=10, stderr=subprocess.PIPE, env=gpu_metadata_environment(os.environ),
        ).decode("utf-8").splitlines()[0]) * 2**20
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        result["nvidia_smi_used_bytes"] = None
    return result


def _publish_worker_error(path: Path, failure: PilotError, root: Path) -> None:
    """Publish one complete immutable IPC error; concurrent writers keep the first."""
    contained_path(root, path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.{get_ident()}.tmp")
    try:
        with temporary.open("xb") as stream:
            stream.write(canonical_json({"code": failure.code.value, "section": failure.section.value, "indices": list(failure.indices)}))
            stream.flush()
            os.fsync(stream.fileno())
        # A hard link publishes complete, closed bytes with exclusive creation.
        # os.replace would overwrite another writer's already observed error.
        try:
            os.link(temporary, path)
        except FileExistsError:
            pass
    finally:
        temporary.unlink(missing_ok=True)


class WorkerProgress:
    """Keep actual callback counts and independently poll CUDA allocator peaks."""
    def __init__(self, directory: Path, *, gpu: bool = True) -> None:
        self.directory = directory
        self.gpu = gpu
        self.row: Record = {"completed": 0, "total": 0, "peak_gpu_allocated_bytes": 0, "peak_gpu_reserved_bytes": 0}
        self.mutex = Lock()
        self.stop = Event()
        self.failure: BaseException | None = None
        self.thread = Thread(target=self._poll, daemon=True)

    def __enter__(self) -> WorkerProgress:
        self.flush()
        self.thread.start()
        return self

    def _poll(self) -> None:
        try:
            while not self.stop.wait(0.05):
                self.flush()
        except BaseException as error:
            self.failure = error
            self.stop.set()
            traceback.print_exc()
            failure = error if isinstance(error, PilotError) else PilotError(ErrorCode.WORKER_EXIT, ErrorSection.WORKER)
            try:
                _publish_worker_error(self.directory / "worker-error.json", failure, self.directory)
            except OSError:
                # The supervisor also detects a stalled heartbeat within 30 s.
                traceback.print_exc()

    def flush(self) -> None:
        with self.mutex:
            if self.gpu:
                self.row["peak_gpu_allocated_bytes"] = max(cast(int, self.row["peak_gpu_allocated_bytes"]), torch.cuda.max_memory_allocated(0))
                self.row["peak_gpu_reserved_bytes"] = max(cast(int, self.row["peak_gpu_reserved_bytes"]), torch.cuda.max_memory_reserved(0))
            _publish_worker_progress(self.directory / "worker-progress.json", self.row, self.directory)
        if max(cast(int, self.row["peak_gpu_allocated_bytes"]), cast(int, self.row["peak_gpu_reserved_bytes"])) > 12 * 2**30:
            _fail(ErrorCode.RESOURCE_CAP, ErrorSection.WORKER)

    def __call__(self, completed: int, total: int, section: str) -> None:
        if self.failure is not None:
            raise self.failure
        if type(completed) is not int or type(total) is not int or not 0 <= completed <= total:
            _fail(ErrorCode.COUNT, ErrorSection.WORKER)
        with self.mutex:
            self.row.update(completed=completed, total=total)
        self.flush()

    def __exit__(self, *args: object) -> None:
        self.stop.set()
        self.thread.join(timeout=10)
        if self.failure is not None:
            raise self.failure
        self.flush()


def _save_evidence(path: Path, record: Record, root: Path) -> str:
    raw = canonical_json(record)
    _exclusive(path, raw, root)
    return _sha(raw)


def reference_arc_audit(tokenizer: Tokenizer, items: list[Record], audited: Record) -> None:
    """Independently check every scored choice against the pinned harness slices."""
    import ast
    source = REAL_PROJECT_ROOT / "artifacts/reference/model.py"
    if file_sha256(source) != REFERENCE_HASHES["model.py"]:
        _fail(ErrorCode.PROTOCOL_INVALID, ErrorSection.ARC)
    module = ast.parse(source.read_text(encoding="utf-8"))
    cls = next(n for n in module.body if isinstance(n, ast.ClassDef) and n.name == "TemplateLM")
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_encode_pair")
    namespace: Record = {}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"), namespace)
    reference = cast(Callable[[object, str, str], tuple[list[int], list[int]]], namespace["_encode_pair"])
    carrier = SimpleNamespace(backend="causal", tok_encode=lambda text: tokenizer.encode(text, add_special_tokens=False))
    records: list[Record] = []
    for item in items:
        texts = cast(list[str], _record(item["choices"])["text"])
        contexts: list[list[int]] = []
        continuations: list[list[int]] = []
        for text in texts:
            context, continuation = reference(carrier, f"Question: {item['question']}\nAnswer:", " " + text)
            contexts.append(context)
            continuations.append(continuation)
        records.append({"item_id": item["id"], "context_ids": contexts,
                        "continuation_ids": continuations, "character_lengths": [len(text) for text in texts]})
    if _sha(canonical_json(records)) != audited["tokenization_sha256"]:
        _fail(ErrorCode.PROTOCOL_INVALID, ErrorSection.ARC)


def _audit_pair(tokenizer: Tokenizer, rows: list[str], items: list[Record], max_targets: int | None,
                directory: Path, root: Path, progress: Callable[[int, int, str], None]) -> Record:
    audits: Record = {"wikitext": None, "arc": None, "failures": []}
    errors: list[PilotError] = []
    for section in ("wikitext", "arc"):
        try:
            checked = (audit_wikitext_tokens(tokenizer, rows, max_targets) if section == "wikitext"
                       else audit_arc_tokenization(tokenizer, items))
            audits[section] = checked
            if section == "arc":
                reference_arc_audit(tokenizer, items, checked)
        except PilotError as error:
            retained = getattr(error, "audit", None)
            if retained is not None:
                audits[section] = retained
            # The section token names which missing audit is represented, without raw text.
            errors.append(PilotError(ErrorCode.PROTOCOL_INVALID, ErrorSection(section), indices=error.indices))
        if audits[section] is not None:
            _save_evidence(directory / f"{section}-audit.json", _record(audits[section]), root)
        progress(1 if section == "wikitext" else 2, 2, "audit")
    audits["failures"] = [safe_error_summary(error) for error in errors]
    _save_evidence(directory / "audits.json", audits, root)
    if errors:
        failure = PilotError(ErrorCode.PROTOCOL_INVALID, ErrorSection.AUDIT)
        setattr(failure, "audits", audits)  # noqa: B010 - Preserve local failure evidence without changing error API.
        raise failure
    return audits


def score_live_arm(model: torch.nn.Module, tokenizer: Tokenizer, rows: list[str], items: list[Record],
                   audits: Record, directory: Path, root: Path, anchor: str, *,
                   max_targets: int | None, progress: Callable[[int, int, str], None] | None = None,
                   smoke: bool = False) -> Record:
    before = state_digest(model.state_dict())
    if before != anchor:
        _fail(ErrorCode.INTEGRITY, ErrorSection.STATE)
    wiki = score_wikitext(model, tokenizer, rows, max_targets, directory / "wikitext", root,
                         progress=progress, alignment_check=smoke)
    # Retain completed score bytes before a later matcher/section can fail.
    _save_evidence(directory / "wikitext-score.json", wiki, root)
    match_scored_inputs(wiki, None, audits)
    if state_digest(model.state_dict()) != anchor:
        _fail(ErrorCode.INTEGRITY, ErrorSection.STATE)
    arc = score_arc(model, tokenizer, items, directory / "arc", root,
                    progress=progress, smoke_items=10 if smoke else 0)
    _save_evidence(directory / "arc-score.json", arc, root)
    match_scored_inputs(None, arc, audits)
    if state_digest(model.state_dict()) != anchor:
        _fail(ErrorCode.INTEGRITY, ErrorSection.STATE)
    if smoke:
        _check_arc_smoke(arc, items, root)
    return {"wikitext": wiki, "arc": arc}


def _check_arc_smoke(score: Record, items: list[Record], root: Path) -> None:
    """Extract only the pinned normalizer and argmax assignments, not a module."""
    import ast

    import numpy as np
    source = _relative(REAL_PROJECT_ROOT, "artifacts/reference/task.py")
    if file_sha256(source) != REFERENCE_HASHES["task.py"]:
        _fail(ErrorCode.PROTOCOL_INVALID, ErrorSection.SMOKE)
    tree = ast.parse(source.read_text(encoding="utf-8"))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "ConfigurableTask")
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "process_results")
    selected: list[ast.stmt] = [node for node in ast.walk(method) if isinstance(node, ast.Assign) and any(
        isinstance(target, ast.Name) and target.id in {"completion_len", "pred", "pred_norm"} for target in node.targets)]
    code = compile(ast.Module(body=selected, type_ignores=[]), str(source), "exec")
    path = _relative(root, cast(str, score["smoke_evidence_file"]))
    if file_sha256(path) != score["smoke_evidence_sha256"]:
        _fail(ErrorCode.INTEGRITY, ErrorSection.SMOKE)
    evidence = _read_json(path)
    if evidence["reference_hashes"] != REFERENCE_HASHES:
        _fail(ErrorCode.PROTOCOL_INVALID, ErrorSection.SMOKE)
    recorded = _arc_records(score, root)
    smoke_rows = cast(list[Record], evidence["items"])
    if len(smoke_rows) != 10:
        _fail(ErrorCode.COUNT, ErrorSection.SMOKE)
    for index, (item, row) in enumerate(zip(items[:10], smoke_rows, strict=True)):
        if row["item_id"] != item["id"]:
            _fail(ErrorCode.COUNT, ErrorSection.SMOKE)
        choices = cast(list[str], _record(item["choices"])["text"])
        raw: list[float] = []
        for choice in cast(list[Record], row["choices"]):
            values = cast(list[float], choice["token_logprobs"])
            if len(values) != len(cast(list[int], choice["continuation_token_ids"])) or not values:
                _fail(ErrorCode.COUNT, ErrorSection.SMOKE)
            total = 0.0
            for value in values:
                if not math.isfinite(value):
                    _fail(ErrorCode.NONFINITE, ErrorSection.SMOKE)
                total += value
            raw.append(total)
        namespace: Record = {"np": np, "choices": choices, "lls": np.array(raw)}
        exec(code, namespace)
        norm = [value / len(choice) for value, choice in zip(raw, choices, strict=True)]
        saved = recorded[index]
        if (saved["raw_scores"] != raw or saved["norm_scores"] != norm
                or saved["predicted"] != int(cast(int, namespace["pred"]))
                or saved["predicted_norm"] != int(cast(int, namespace["pred_norm"]))):
            _fail(ErrorCode.INTEGRITY, ErrorSection.SMOKE)


def perform_task(task: Record, *, _fixture_authority: FixtureAuthority | None = None) -> Record:
    """Actual worker operations; synthetic authorities are only an in-process seam."""
    root = Path(cast(str, task["run_dir"]))
    directory = Path(cast(str, task["work_dir"]))
    source = Path(cast(str, task["source_dir"]))
    inventory = Path(cast(str, task["inventory_path"]))
    package = Path(cast(str, task["package_dir"]))
    arm, stage, kind = cast(str, task["arm"]), cast(str, task["stage"]), task["kind"]
    if arm not in ARMS or stage not in {"development", "confirmation"}:
        _fail(ErrorCode.CONFIG, ErrorSection.WORKER)
    if _fixture_authority is not None and (root.resolve() == REAL_PROJECT_ROOT.resolve()
            or source.resolve() == (REAL_PROJECT_ROOT / "artifacts/original").resolve()):
        _fail(ErrorCode.CONFIG, ErrorSection.WORKER)
    contained_path(root, directory)
    with WorkerProgress(directory, gpu=_fixture_authority is None) as progress:
        if kind == "encode":
            if _fixture_authority is None:
                return encode_checkpoint(source, package, arm, inventory, progress=progress)
            return _encode_fixture(source, package, arm, _fixture_authority, progress=progress)
        if kind == "validate":
            if _fixture_authority is None:
                return validate_checkpoint(source, package, progress=progress)
            return _validate_fixture(source, package, _fixture_authority, progress=progress)
        if kind == "source":
            state = verified_source_state(source, inventory, _fixture_authority=_fixture_authority, progress=progress)
            return {"schema_version": 1, "valid": True, "decoded_state_sha256": state_digest(state)}
        if stage == "confirmation":
            _verify_materialized_inputs(root, _record(_read_json(root / "exposure.json")["test_input_hashes"]))
        rows, items = _dataset_rows(Path(cast(str, task["wiki_path"])), Path(cast(str, task["arc_path"])))
        tokenizer = _local_tokenizer(source)
        evidence_dir = contained_path(root, Path(cast(str, task["evidence_dir"])))
        if kind == "audit":
            if stage == "confirmation":
                return _audit_pair(tokenizer, rows, items, None, evidence_dir, root, progress)
            full = _audit_pair(tokenizer, rows, items, 8192, evidence_dir / "full", root, progress)
            development = _audit_pair(tokenizer, rows, items[:100], 8192, evidence_dir / "development", root, progress)
            smoke = _audit_pair(tokenizer, rows, items[:10], 8192, evidence_dir / "smoke", root, progress)
            return {"full": full, "development": development, "smoke": smoke}
        if kind not in {"smoke", "score"}:
            _fail(ErrorCode.CONFIG, ErrorSection.WORKER)
        anchor = _hash(task["anchor"])
        state = (verified_source_state(source, inventory, progress=progress) if arm == "original"
                 else decode_checkpoint(package))
        if state_digest(state) != anchor:
            _fail(ErrorCode.INTEGRITY, ErrorSection.STATE)
        model, load = load_model(state, source, "cuda:0")
        del state
        progress(1, 1, "load")
        _save_evidence(evidence_dir / "load.json", load, root)
        if kind == "smoke":
            ids = tokenizer.encode("\n\n".join(rows), add_special_tokens=False)[:512]
            native = native_reference_smoke(model, source, torch.tensor([ids], dtype=torch.long))
            _save_evidence(evidence_dir / "native.json", native, root)
        audits = _record(task["audits"])
        result = score_live_arm(model, tokenizer, rows, items[:10] if kind == "smoke" else (items[:100] if stage == "development" else items),
                                audits, evidence_dir, root, anchor,
                                max_targets=8192 if stage == "development" else None, progress=progress, smoke=kind == "smoke")
        load["state_sha256_after"] = state_digest(model.state_dict())
        if load["state_sha256_after"] != anchor:
            _fail(ErrorCode.INTEGRITY, ErrorSection.STATE)
        if kind == "smoke":
            native.update(wikitext_alignment=result["wikitext"], arc_alignment=result["arc"])
            return native
        return result


def _verify_materialized_inputs(run_dir: Path, hashes: Mapping[str, object]) -> None:
    # Bind the copied bytes, including labels excluded from token audits, to the
    # existing test_input_hashes authority before launching and before parsing.
    for name in ("arc", "wikitext"):
        try:
            path = _relative(run_dir, f"confirmation-data/{name}/test.parquet")
            if file_sha256(path) != _hash(hashes[f"{name}_test"]):
                _fail(ErrorCode.FREEZE_MISMATCH, ErrorSection.EXPOSURE)
        except (OSError, KeyError, PilotError) as error:
            raise PilotError(ErrorCode.FREEZE_MISMATCH, ErrorSection.EXPOSURE) from error


def verify_current_provenance(task: Record) -> None:
    project = Path(cast(str, task["project_root"]))
    expected = _record(task["provenance"])
    current = code_snapshot(project)
    if any(current[field] != expected[field] for field in ("code_commit", "tracked_clean", "code_file_hashes")):
        _fail(ErrorCode.FREEZE_MISMATCH, ErrorSection.FREEZE)
    protocol = protocol_snapshot(Path(cast(str, task["protocol_dir"])))
    if protocol["protocol_hash"] != expected["protocol_hash"] or expected["settings"] != pilot_settings():
        _fail(ErrorCode.FREEZE_MISMATCH, ErrorSection.FREEZE)
    lock = project / "artifacts/environment/requirements.lock.txt"
    if file_sha256(lock) != expected["environment_lock_hash"]:
        _fail(ErrorCode.FREEZE_MISMATCH, ErrorSection.FREEZE)
    verify_runtime(lock, _record(expected["observed_runtime"]), observed_runtime())
    _verify_hashes(project, _record(expected["input_file_hashes"]), code=ErrorCode.FREEZE_MISMATCH)
    for files in _record(expected["package_file_hashes"]).values():
        _verify_hashes(project, _record(files), code=ErrorCode.FREEZE_MISMATCH)
    _verify_hashes(Path(cast(str, task["run_dir"])), _record(expected["validation_evidence_hashes"]), code=ErrorCode.FREEZE_MISMATCH)
    if task["stage"] == "confirmation":
        authority = ExposureAuthority(project, Path(cast(str, task["sealed_dir"])), REAL_INPUT_HASHES)
        # Supervisor owns the exclusive lock. The child verifies its unchanged bytes instead
        # of creating a second competing lock or claiming ownership.
        if file_sha256(authority.lock_path) != task["authority_lock_sha256"]:
            _fail(ErrorCode.FREEZE_MISMATCH, ErrorSection.EXPOSURE)
        authority._held = True
        _verify_materialized_inputs(Path(cast(str, task["run_dir"])), authority.input_hashes)
        confirmation = _record(task["expected_confirmation"])
        if task.get("kind") == "audit":
            run_dir = Path(cast(str, task["run_dir"]))
            _exposure_backrefs(run_dir, authority)
            if (file_sha256(run_dir / "freeze.json") != confirmation["freeze_sha256"]
                    or file_sha256(run_dir / "exposure.json") != confirmation["exposure_sha256"]
                    or (authority.records_dir / f"{_read_json(run_dir / 'exposure.json')['attempt_id']}.audit.json").exists()
                    or (run_dir / "failed-audit.json").exists()):
                _fail(ErrorCode.FREEZE_MISMATCH, ErrorSection.AUDIT)
        else:
            verify_confirmation_evidence(Path(cast(str, task["run_dir"])), authority, confirmation)


def worker_entry(task_path: str) -> None:
    """Private process entry, never a user CLI mode or a scorer resume."""
    block_worker_network()
    task = _read_json(Path(task_path))
    directory = Path(cast(str, task["work_dir"]))
    root = Path(cast(str, task["run_dir"]))
    try:
        deterministic_settings()
        verify_current_provenance(task)
        resources = preflight_resources()
        _save_evidence(directory / "resources.json", resources, root)
        result = perform_task(task)
        _save_evidence(directory / "result.json", result, root)
    except BaseException as error:
        if isinstance(error, DecodeError):
            failure = bridge_decode_error(error)
        elif isinstance(error, PilotError):
            failure = error
        elif isinstance(error, MemoryError | torch.cuda.OutOfMemoryError):
            failure = PilotError(ErrorCode.RESOURCE_CAP, ErrorSection.WORKER)
        elif isinstance(error, RuntimeError):
            failure = PilotError(ErrorCode.CONFIG, ErrorSection.WORKER)
        else:
            failure = PilotError(ErrorCode.WORKER_EXIT, ErrorSection.WORKER)
        _publish_worker_error(directory / "worker-error.json", failure, root)
        traceback.print_exc()
        raise SystemExit(1) from error


def _read_worker_error(path: Path) -> PilotError:
    row = _read_json(path)
    if set(row) != {"code", "section", "indices"} or not isinstance(row["indices"], list) or any(
            type(index) is not int or not 0 <= index <= 0xFFFFFFFFFFFFFFFF for index in row["indices"]):
        _fail(ErrorCode.INTEGRITY, ErrorSection.WORKER)
    try:
        return PilotError(ErrorCode(cast(str, row["code"])), ErrorSection(cast(str, row["section"])), indices=cast(list[int], row["indices"]))
    except (TypeError, ValueError) as error:
        raise PilotError(ErrorCode.INTEGRITY, ErrorSection.WORKER) from error


def route_failure(stage: Record, arm_name: str, error: PilotError, *, shared: bool = False) -> bool:
    rows = cast(list[Record], stage["arms"])
    arm = next(row for row in rows if row["name"] == arm_name)
    arm.update(state="invalid", error_code=error.code.value, error_summary=safe_error_summary(error), comparison=None)
    halt = shared or error.code in {ErrorCode.FREEZE_MISMATCH, ErrorCode.PROTOCOL_INVALID} or (
        arm_name == "original" and error.code not in {ErrorCode.TIMEOUT, ErrorCode.RESOURCE_CAP, ErrorCode.WORKER_EXIT})
    if halt:
        stage["reason"] = error.code.value
        if shared or error.code in {ErrorCode.FREEZE_MISMATCH, ErrorCode.PROTOCOL_INVALID}:
            for row in rows:
                row.update(state="invalid", error_code=error.code.value, error_summary=safe_error_summary(error), comparison=None)
    elif arm_name == "original":
        stage["reason"] = "BASELINE_UNAVAILABLE"
    return halt


class PilotController:
    """Single supervisor; workers are terminal attempts and never resume scores."""
    def __init__(self, project: Path, protocol: Path, sealed: Path, run_id: str) -> None:
        self.project, self.protocol, self.sealed = project.resolve(), protocol.resolve(), sealed.resolve()
        self.run_id = validate_id(run_id)
        self.authority = ExposureAuthority(project, sealed, REAL_INPUT_HASHES)
        self.run_dir = contained_path(project, project / "artifacts/runs" / run_id)
        parent = self.run_dir.parent
        if parent.exists() and any(path.name.casefold() == run_id.casefold() for path in parent.iterdir()):
            _fail(ErrorCode.CONFIG, ErrorSection.SETUP)
        self.expected: Record = {key: None for key in HASH_KEYS}
        self.expected["failed_audit"] = None
        self.provenance: Record = {}
        self.encodes: dict[str, Record] = {}
        self.validations: dict[str, Record] = {}
        self.sizes: dict[str, Record] = {}
        self.packages = {arm: self.run_dir / "packages" / arm for arm in ARMS[1:]}
        self.source = project / "artifacts/original"
        self.inventory = project / "artifacts/environment/source-inventory.json"
        self.budgets: dict[tuple[str, str], float] = {}
        self.interruption: ErrorCode | None = None
        self.report_error = ErrorCode.NOT_RUN
        self.exposed_rerun = False

    def _evidence(self, relative: str, record: Record) -> None:
        digest = _save_evidence(self.run_dir / relative, record, self.run_dir)
        _record(self.provenance["validation_evidence_hashes"])[relative] = digest

    def _task(self, kind: str, stage: str, arm: str, **extra: object) -> Record:
        directory = self.run_dir / stage / arm / "workers" / kind
        directory.mkdir(parents=True, exist_ok=False)
        task: Record = {"kind": kind, "stage": stage, "arm": arm, "run_dir": str(self.run_dir),
            "work_dir": str(directory), "project_root": str(self.project), "protocol_dir": str(self.protocol),
            "sealed_dir": str(self.sealed), "source_dir": str(self.source), "inventory_path": str(self.inventory),
            "package_dir": str(self.source if arm == "original" else self.packages[arm]),
            "provenance": copy.deepcopy(self.provenance), **extra}
        if stage == "confirmation":
            task.update(authority_lock_sha256=file_sha256(self.authority.lock_path), expected_confirmation=dict(self.expected))
        task_path = directory / "task.json"
        _save_evidence(task_path, task, self.run_dir)
        progress = ProgressWriter(directory, self.run_id, stage, arm, "worker.log")
        elapsed = self.budgets.get((stage, arm), 0.0)
        remaining = 43200 - elapsed
        if remaining <= 0:
            _fail(ErrorCode.TIMEOUT, ErrorSection.WORKER)
        started = time.monotonic()
        argv = [sys.executable, "-B", "-X", "utf8", "-c", "from quantlab.run import worker_entry; import sys; worker_entry(sys.argv[1])", str(task_path)]
        try:
            status = monitor_worker(argv, self.project, progress, before_launch=lambda: verify_current_provenance(task), timeout_s=remaining)
        finally:
            self.budgets[(stage, arm)] = elapsed + time.monotonic() - started
        code = status["error_code"]
        if code is not None:
            error_path = directory / "worker-error.json"
            failure = PilotError(ErrorCode(cast(str, code)), ErrorSection.WORKER)
            if error_path.exists():
                try:
                    recorded = _read_worker_error(error_path)
                except PilotError as error:
                    # Corrupt local JSON cannot replace the actual worker status.
                    raise failure from error
                if code == "WORKER_EXIT" or recorded.code.value == code:
                    failure = recorded
            raise failure
        try:
            return _read_json(directory / "result.json")
        except PilotError as error:
            progress.update(state="invalid", error_code=error.code.value)
            raise PilotError(error.code, ErrorSection.WORKER) from error

    def _inputs(self, stage: str) -> Record:
        prefix = self.project / "artifacts/data" if stage == "development" else self.run_dir / "confirmation-data"
        split = "validation" if stage == "development" else "test"
        return {"wiki_path": str(prefix / "wikitext" / f"{split}.parquet"), "arc_path": str(prefix / "arc" / f"{split}.parquet")}

    def _initialize(self) -> Record:
        self.authority.verify_inputs()
        self.authority.scan()
        self.run_dir.mkdir(parents=True, exist_ok=False)
        (self.run_dir / "packages").mkdir()
        deterministic_settings()
        code = code_snapshot(self.project)
        protocol = protocol_snapshot(self.protocol)
        runtime = observed_runtime()
        lock = self.project / "artifacts/environment/requirements.lock.txt"
        verify_runtime(lock, runtime, runtime)
        from scripts.prepare_inputs import public_inputs
        hashes: Record = {}
        for item in public_inputs():
            path = _relative(self.project, item.path)
            digest = file_sha256(path)
            if item.sha256 is not None and digest != item.sha256:
                _fail(ErrorCode.INTEGRITY, ErrorSection.SETUP)
            hashes[item.path] = digest
        for name, expected in REFERENCE_HASHES.items():
            relative = f"artifacts/reference/{name}"
            if file_sha256(_relative(self.project, relative)) != expected:
                _fail(ErrorCode.PROTOCOL_INVALID, ErrorSection.SETUP)
            hashes[relative] = expected
        if file_sha256(self.inventory) != TRUSTED_INVENTORY_SHA256:
            _fail(ErrorCode.INTEGRITY, ErrorSection.SETUP)
        hashes["artifacts/environment/source-inventory.json"] = TRUSTED_INVENTORY_SHA256
        source_inventory = _read_json(self.inventory)
        self.provenance = {**code, **protocol, "settings": pilot_settings(), "settings_sha256": _sha(canonical_json(pilot_settings())),
            "environment_lock_hash": file_sha256(lock), "observed_runtime": runtime, "input_file_hashes": hashes,
            "package_file_hashes": {}, "validation_evidence_hashes": {}, "decoded_state_sha256_by_arm": {},
            "model_id": source_inventory["model_id"], "revision": source_inventory["revision"]}
        for name in sorted(PROTOCOL_HASHES):
            _exclusive(self.run_dir / "protocol" / name, _relative(self.protocol, name).read_bytes(), self.run_dir)
        return source_inventory

    def _stage(self, source_inventory: Record) -> Record:
        entries = cast(list[Record], source_inventory["tensors"])
        source = sum(cast(int, entry["numel"]) for entry in entries)
        target = sum(cast(int, entry["numel"]) for entry in entries if entry["target"])
        return {"arms": [_report_arm(arm, None, _blank_size(target, source), False) for arm in ARMS],
                "cross_arm_checks": None, "baseline_available": False, "reason": None}

    def _log_error(self, caught: BaseException, failure: PilotError, relative: str = "operator.log") -> None:
        # Full errors belong only to local operator/task logs. CLI output uses
        # the same reviewed tokens as the saved JSON/HTML failure surface.
        print(safe_error_summary(failure), file=sys.stderr, flush=True)
        path = _relative(self.run_dir, relative)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8", errors="replace", newline="\n") as stream:
            traceback.print_exception(type(caught), caught, caught.__traceback__, file=stream)
            stream.flush()
            os.fsync(stream.fileno())

    def _retain_scores(self, stage: Record, arm: Record, stage_name: str) -> None:
        directory = self.run_dir / stage_name / cast(str, arm["name"])
        failure: PilotError | None = None
        for section in ("wikitext", "arc"):
            path = directory / f"{section}-score.json"
            if path.exists():
                try:
                    value = _read_json(path)
                    if section == "wikitext":
                        _validated_nll(value, self.run_dir)
                    else:
                        _arc_records(value, self.run_dir)
                    arm[section] = value
                except (PilotError, OSError, KeyError, TypeError, ValueError) as caught:
                    arm[section] = None
                    failure = PilotError(ErrorCode.INTEGRITY, ErrorSection(section))
                    self._log_error(caught, failure, f"{stage_name}/{arm['name']}/workers/score/worker.log")
        partials: list[Record] = []
        audits = self.run_dir / ("confirmation-inputs.json" if stage_name == "confirmation" else "development/audit/development/audits.json")
        try:
            if audits.exists():
                expected = _read_json(audits)
                wiki, arc = _record(expected["wikitext"]), _record(expected["arc"])
                for section, path, count in [("wikitext", directory / "wikitext/partial-nll.jsonl", cast(int, wiki["target_count"])),
                                             ("arc", directory / "arc/items.jsonl", cast(int, arc["n"]))]:
                    if path.exists() and arm.get(section) is None:
                        ids: list[str] = []
                        if section == "arc":
                            if stage_name == "confirmation":
                                _verify_materialized_inputs(self.run_dir, self.authority.input_hashes)
                            _, items = _dataset_rows(Path(cast(str, self._inputs(stage_name)["wiki_path"])), Path(cast(str, self._inputs(stage_name)["arc_path"])))
                            ids = [cast(str, item["id"]) for item in (items[:100] if stage_name == "development" else items)]
                            if _sha(canonical_json(ids)) != arc["item_order_sha256"]:
                                _fail(ErrorCode.FREEZE_MISMATCH, ErrorSection.ARC)
                        partials.append(partial_evidence(path, section, ids, count, self.run_dir))
        except (PilotError, OSError, KeyError, TypeError, ValueError) as error:
            failure = error if isinstance(error, PilotError) else PilotError(ErrorCode.INTEGRITY, ErrorSection.AUDIT)
            self._log_error(error, failure, f"{stage_name}/{arm['name']}/workers/score/worker.log")
        arm["partial_evidence"] = partials
        if failure is not None:
            raise failure

    def _score_stage(self, stage_name: str, stage: Record, audits: Record) -> None:
        for arm in cast(list[Record], stage["arms"]):
            name = cast(str, arm["name"])
            if arm["state"] == "invalid":
                continue
            arm["state"] = "running"
            arm["log_path"] = f"{stage_name}/{name}/workers/score/worker.log"
            section = ErrorSection.WORKER
            try:
                if stage_name == "confirmation":
                    verify_confirmation_evidence(self.run_dir, self.authority, self.expected)
                result = self._task("score", stage_name, name, **self._inputs(stage_name),
                    evidence_dir=str(self.run_dir / stage_name / name), audits=audits,
                    anchor=_record(self.provenance["decoded_state_sha256_by_arm"])[name])
                arm.update(result, state="complete")
                section = ErrorSection.LOAD
                load_relative = f"{stage_name}/{name}/load.json"
                _record(self.provenance["validation_evidence_hashes"])[load_relative] = file_sha256(self.run_dir / load_relative)
                section = ErrorSection.AUDIT
                match_scored_inputs(_record(arm["wikitext"]), _record(arm["arc"]), audits)
            except (PilotError, OSError, KeyError, TypeError, ValueError) as worker_failure:
                failure = worker_failure if isinstance(worker_failure, PilotError) else PilotError(ErrorCode.INTEGRITY, section)
                self._log_error(worker_failure, failure, cast(str, arm["log_path"]))
                try:
                    self._retain_scores(stage, arm, stage_name)
                except (PilotError, OSError, KeyError, TypeError, ValueError) as evidence_failure:
                    failure = evidence_failure if isinstance(evidence_failure, PilotError) else PilotError(ErrorCode.INTEGRITY, ErrorSection.AUDIT)
                    self._log_error(evidence_failure, failure, cast(str, arm["log_path"]))
                shared = failure.section in {ErrorSection.SETUP, ErrorSection.FREEZE, ErrorSection.EXPOSURE, ErrorSection.AUDIT}
                if route_failure(stage, name, failure, shared=shared):
                    break

    def _bind_development_audits(self) -> None:
        hashes = _record(self.provenance["validation_evidence_hashes"])
        for path in (self.run_dir / "development/audit").rglob("*.json"):
            relative = path.relative_to(self.run_dir).as_posix()
            if relative not in hashes:
                hashes[relative] = file_sha256(path)
        _atomic(self.run_dir / "development-provenance.json", self.provenance, self.run_dir)

    def _prepare(self, stage: Record, inventory: Record) -> Record | None:
        arms = cast(list[Record], stage["arms"])
        audits: Record | None = None
        audit_started = False
        try:
            validation = self._task("source", "development", "original")
            self.validations["original"] = validation
            self._evidence("development/original/validation.json", validation)
            _record(self.provenance["decoded_state_sha256_by_arm"])["original"] = validation["decoded_state_sha256"]
            audit_started = True
            audits = self._task("audit", "development", "original", **self._inputs("development"), evidence_dir=str(self.run_dir / "development/audit"))
            for path in (self.run_dir / "development/audit").rglob("*.json"):
                _record(self.provenance["validation_evidence_hashes"])[path.relative_to(self.run_dir).as_posix()] = file_sha256(path)
            smoke = self._task("smoke", "development", "original", **self._inputs("development"), evidence_dir=str(self.run_dir / "development/original/smoke"),
                               anchor=validation["decoded_state_sha256"], audits=audits["smoke"])
            self._evidence("development/original/smoke.json", smoke)
            for path in (self.run_dir / "development/original/smoke").rglob("*.json"):
                _record(self.provenance["validation_evidence_hashes"])[path.relative_to(self.run_dir).as_posix()] = file_sha256(path)
        except PilotError as error:
            self._bind_development_audits()
            if route_failure(stage, "original", error, shared=(audit_started and audits is None) or error.code == ErrorCode.PROTOCOL_INVALID or error.section in {ErrorSection.SETUP, ErrorSection.FREEZE, ErrorSection.AUDIT}):
                return None
            # Reuse only the object returned by a successful audit task.
            if audits is None:
                # Source resource death invalidates the baseline, but independent custom
                # absolute measurements may still run after a fresh validation audit.
                try:
                    audits = self._task("audit", "development", "original", **self._inputs("development"), evidence_dir=str(self.run_dir / "development/audit"))
                except PilotError as audit_error:
                    self._bind_development_audits()
                    route_failure(stage, "original", audit_error, shared=True)
                    return None
        self._bind_development_audits()
        for arm in arms[1:]:
            name = cast(str, arm["name"])
            try:
                encode = self._task("encode", "development", name)
                self.encodes[name] = encode
                self._evidence(f"development/{name}/encoder.json", encode)
                _record(self.provenance["package_file_hashes"])[name] = {
                    (self.packages[name] / cast(str, entry["path"])).relative_to(self.project).as_posix(): entry["sha256"]
                    for entry in cast(list[Record], encode["package_files"])}
                checked = self._task("validate", "development", name)
                self.validations[name] = checked
                self._evidence(f"development/{name}/validation.json", checked)
                _record(self.provenance["decoded_state_sha256_by_arm"])[name] = checked["decoded_state_sha256"]
                arm["diagnostics"] = {"encoder": encode["diagnostics"], "verified": checked["verified_diagnostics"],
                    "validator_evidence_sha256": _record(self.provenance["validation_evidence_hashes"])[f"development/{name}/validation.json"]}
                self._offline_decode(name, checked["decoded_state_sha256"])
            except PilotError as error:
                if route_failure(stage, name, error, shared=error.section in {ErrorSection.SETUP, ErrorSection.FREEZE}):
                    return None
        try:
            stage["cross_arm_checks"] = verify_cross_arm_packages(self.packages, self.encodes, self.validations)
        except PilotError as error:
            for arm in arms[1:]:
                route_failure(stage, cast(str, arm["name"]), error)
            stage["cross_arm_checks"] = {"mask_or_checked": False, "groups_checked": False, "sse_checked": False,
                "passed": False, "missing_arms": [], "reason": "INTEGRITY"}
        original_files = [{"path": name, "nbytes": (self.source / name).stat().st_size,
                           "sha256": _record(self.provenance["input_file_hashes"])[f"artifacts/original/{name}"]}
                          for name in sorted(ASSETS | {"model.safetensors"})]
        _record(self.provenance["package_file_hashes"])["original"] = {
            f"artifacts/original/{entry['path']}": entry["sha256"] for entry in original_files}
        self.sizes = build_sizes(self.source, self.packages, original_files, self.encodes, inventory)
        self._evidence("development/sizes.json", cast(Record, self.sizes))
        for arm in arms:
            arm["sizes"] = self.sizes[cast(str, arm["name"])]
            if _record(arm["sizes"])["verification_state"] == "invalid":
                if route_failure(stage, cast(str, arm["name"]), PilotError(ErrorCode.INTEGRITY, ErrorSection.VALIDATION)):
                    return None
        _atomic(self.run_dir / "development-provenance.json", self.provenance, self.run_dir)
        return _record(audits["development"])

    def _offline_decode(self, arm: str, anchor: object) -> None:
        directory = self.run_dir / "development" / arm / "workers/offline-decode"
        directory.mkdir(parents=True)
        output = directory / "decode.json"
        argv = offline_decoder_argv(self.packages[arm], output, anchor)
        bootstrap = offline_worker_bootstrap(directory, self.provenance["observed_runtime"])
        argv[-1] = bootstrap + argv[-1]
        progress = ProgressWriter(directory, self.run_id, "development", arm, "worker.log")
        check_task: Record = {"project_root": str(self.project), "protocol_dir": str(self.protocol), "run_dir": str(self.run_dir),
                              "provenance": self.provenance, "stage": "development"}
        started = time.monotonic()
        elapsed = self.budgets.get(("development", arm), 0.0)
        try:
            status = monitor_worker(argv, directory, progress, before_launch=lambda: verify_current_provenance(check_task), timeout_s=43200-elapsed)
        except PilotError as failure:
            # Cleanup raises before the normal decoder error recovery below.
            error_path = directory / "decode-error.json"
            if error_path.exists():
                try:
                    recorded = _read_worker_error(error_path)
                except PilotError as error:
                    # Keep the monitor identity and cleanup cause; retain raw parser diagnostics locally.
                    self._log_error(error, failure, f"development/{arm}/workers/offline-decode/worker.log")
                else:
                    if failure.code == ErrorCode.WORKER_EXIT or recorded.code == failure.code:
                        raise recorded from failure.__cause__
            raise
        self.budgets[("development", arm)] = elapsed + time.monotonic() - started
        if status["error_code"] is not None:
            error_path = directory / "decode-error.json"
            decode_failure = PilotError(ErrorCode(cast(str, status["error_code"])), ErrorSection.DECODE)
            if error_path.exists():
                try:
                    recorded = _read_worker_error(error_path)
                except PilotError as error:
                    raise decode_failure from error
                if decode_failure.code == ErrorCode.WORKER_EXIT or recorded.code == decode_failure.code:
                    decode_failure = recorded
            raise decode_failure
        try:
            checked = _read_json(output)
        except PilotError as error:
            progress.update(state="invalid", error_code=error.code.value)
            raise PilotError(error.code, ErrorSection.DECODE) from error
        if checked.get("decoded_state_sha256") != anchor or checked.get("repository_unavailable") is not True:
            _fail(ErrorCode.INTEGRITY, ErrorSection.DECODE)
        self._evidence(f"development/{arm}/offline-decode.json", checked)

    def execute(self) -> Path:
        with self.authority.lock(self.run_id):
            inventory = self._initialize()
            development = self._stage(inventory)
            confirmation: Record | None = None
            try:
                audits = self._prepare(development, inventory)
                if audits is not None:
                    self._score_stage("development", development, audits)
                # Stage outcomes/comparison errors participate in the integrity gate.
                development = finalize_stage("development", development, self.run_dir)
                freeze = {key: self.provenance[key] for key in _FREEZE_KEYS if key in self.provenance}
                freeze.update(schema_version=1, run_id=self.run_id, arms=list(ARMS),
                    quality_limits={"ppl_limit": 1.05, "arc_margin_pp": -2, "size_margin_bytes": 0})
                guard: Record = {"project_root": str(self.project), "protocol_dir": str(self.protocol), "run_dir": str(self.run_dir),
                                 "provenance": self.provenance, "stage": "development"}
                verify_current_provenance(guard)
                self.expected["freeze_sha256"] = freeze_development(development, freeze, self.run_dir, self.authority, package_root=self.project)
                # Full current provenance plus the all-four gate are rechecked before records.
                verify_current_provenance(guard)
                exposure = expose_after_development(development, freeze, self.run_dir, self.authority, self.run_id, cast(str, self.expected["freeze_sha256"]), package_root=self.project)
                self.expected["exposure_sha256"] = file_sha256(self.run_dir / "exposure.json")
                self.exposed_rerun = cast(bool, exposure["exposed_rerun"])
                # Records are durable before the first materialization/parse.
                for name in ("arc", "wikitext"):
                    destination = self.run_dir / "confirmation-data" / name / "test.parquet"
                    destination.parent.mkdir(parents=True)
                    contained_path(self.project, destination)
                    with (self.sealed / f"{name}.bin").open("rb") as source, destination.open("xb") as output:
                        shutil.copyfileobj(source, output)
                        output.flush()
                        os.fsync(output.fileno())
                    if file_sha256(destination) != self.authority.input_hashes[f"{name}_test"]:
                        _fail(ErrorCode.FREEZE_MISMATCH, ErrorSection.EXPOSURE)
                confirmation = self._stage(inventory)
                for index, arm in enumerate(cast(list[Record], confirmation["arms"])):
                    prior = cast(list[Record], development["arms"])[index]
                    arm.update(sizes=prior["sizes"], diagnostics=prior["diagnostics"])
                confirmation["cross_arm_checks"] = development["cross_arm_checks"]
                audit = self._confirmation_audit()
                if audit is not None:
                    self._score_stage("confirmation", confirmation, audit)
                else:
                    for arm in cast(list[Record], confirmation["arms"]):
                        route_failure(confirmation, cast(str, arm["name"]), PilotError(self.report_error, ErrorSection.AUDIT), shared=True)
            except (PilotError, OSError, KeyError, TypeError, ValueError) as caught:
                error = caught if isinstance(caught, PilotError) else PilotError(ErrorCode.INTEGRITY, ErrorSection.EXPOSURE if self.expected["exposure_sha256"] is not None else ErrorSection.SETUP)
                self._log_error(caught, error)
                self.report_error = error.code
                if self.expected["exposure_sha256"] is not None:
                    if self.expected["confirmation_audit_seal_sha256"] is None and self.expected["failed_audit"] is None:
                        self.interruption = error.code
                    if confirmation is None:
                        confirmation = self._stage(inventory)
                        for index, arm in enumerate(cast(list[Record], confirmation["arms"])):
                            arm.update(sizes=cast(list[Record], development["arms"])[index]["sizes"], diagnostics=cast(list[Record], development["arms"])[index]["diagnostics"])
                    route_failure(confirmation, "original", error, shared=True)
                # Before exposure, confirmation remains not_run and existing development survives.
            self.provenance.pop("tracked_clean", None)
            if (self.run_dir / "development-provenance.json").exists():
                self.provenance["development_provenance_sha256"] = file_sha256(self.run_dir / "development-provenance.json")
                self.provenance["development_code_differs"] = False
            report = assemble_report(self.run_id, development, confirmation, self.expected,
                report_error=self.report_error, evidence_root=self.run_dir, package_root=self.project,
                provenance=self.provenance, exposed_rerun=self.exposed_rerun)
            report_sha = save_verified_report(report, self.run_dir, self.authority, recorded_interruption=self.interruption)
            rerender_verified_report(self.run_dir, self.authority, report_sha, recorded_interruption=self.interruption)
            return self.run_dir / "report.html"

    def _confirmation_audit(self) -> Record | None:
        try:
            audit = self._task("audit", "confirmation", "original", **self._inputs("confirmation"),
                               evidence_dir=str(self.run_dir / "confirmation/audit"))
            self.expected["confirmation_inputs_sha256"], self.expected["confirmation_audit_seal_sha256"] = seal_confirmation_audit(
                self.run_dir, self.authority, _record(audit["wikitext"]), _record(audit["arc"]))
            return audit
        except PilotError as error:
            self.report_error = error.code
            if error.code == ErrorCode.PROTOCOL_INVALID:
                path = self.run_dir / "confirmation/audit/audits.json"
                audit = _read_json(path) if path.exists() else {"wikitext": None, "arc": None, "failures": []}
                failures = [PilotError(ErrorCode.PROTOCOL_INVALID, ErrorSection(section)) for section in ("arc", "wikitext")
                            if audit.get(section) is None or any(text.split(" ")[2] == section for text in cast(list[str], audit["failures"]))]
                if not failures:
                    failures = [PilotError(ErrorCode.PROTOCOL_INVALID, ErrorSection.AUDIT)]
                self.expected["failed_audit"] = save_failed_audit(self.run_dir, self.authority,
                    None if audit.get("wikitext") is None else _record(audit["wikitext"]),
                    None if audit.get("arc") is None else _record(audit["arc"]), failures)
            elif error.code in {ErrorCode.TIMEOUT, ErrorCode.RESOURCE_CAP, ErrorCode.WORKER_EXIT}:
                self.interruption = error.code
            else:
                raise
            return None


def offline_worker_bootstrap(directory: Path, expected: object) -> str:
    """Independent runtime and resource controls without importing repository code."""
    return f'''import importlib.metadata as md, re, torch, subprocess, os, sys, json, psutil, random
from collections.abc import Mapping
from pathlib import Path
import numpy as np
{inspect.getsource(gpu_metadata_environment)}
directory = Path({str(directory)!r})
failure_code, failure_section = "WORKER_EXIT", "worker"
try:
    packages = {{}}
    for d in md.distributions():
        name = re.sub(r"[-_.]+", "-", d.metadata["Name"]).lower()
        if name in packages and packages[name] != d.version: raise RuntimeError("Duplicate distribution")
        packages[name] = d.version
    p = torch.cuda.get_device_properties(0)
    actual = {{"python": ".".join(str(v) for v in sys.version_info[:3]), "packages": packages, "torch": torch.__version__, "cuda": torch.version.cuda, "cudnn": str(torch.backends.cudnn.version()), "gpu_name": p.name, "gpu_total_memory_bytes": p.total_memory, "driver_version": subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],timeout=10,stderr=subprocess.PIPE,env=gpu_metadata_environment(os.environ)).decode("utf-8").splitlines()[0].strip(), "os_family": os.name}}
    if actual != {expected!r}:
        failure_code, failure_section = "FREEZE_MISMATCH", "setup"
        raise RuntimeError("Runtime drift")
    ram = psutil.virtual_memory()
    free, total = torch.cuda.mem_get_info()
    if ram.available < 16 * 2**30 or free < 8 * 2**30:
        failure_code = "RESOURCE_CAP"
        raise RuntimeError("Resource preflight")
    fraction = 12 * 2**30 / total
    if not 0 < fraction <= 1:
        failure_code = "CONFIG"
        raise RuntimeError("Allocator fraction")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    random.seed(2129); np.random.seed(2129); torch.manual_seed(2129)
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(fraction, 0)
    torch.cuda.reset_peak_memory_stats(0)
    resources = {{"ram_total_bytes": ram.total, "ram_available_bytes": ram.available, "gpu_total_bytes": total, "gpu_free_bytes": free, "allocator_fraction": fraction}}
    try:
        resources["nvidia_smi_used_bytes"] = int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],timeout=10,stderr=subprocess.PIPE,env=gpu_metadata_environment(os.environ)).decode("utf-8").splitlines()[0]) * 2**20
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        resources["nvidia_smi_used_bytes"] = None
    with (directory / "resources.json").open("xb") as stream:
        stream.write((json.dumps(resources,sort_keys=True,separators=(",",":"),allow_nan=False)+chr(10)).encode("utf-8")); stream.flush(); os.fsync(stream.fileno())
except BaseException:
    with (directory / "decode-error.json").open("xb") as stream:
        stream.write((json.dumps({{"code":failure_code,"section":failure_section,"indices":[]}},sort_keys=True,separators=(",",":"))+chr(10)).encode("utf-8")); stream.flush(); os.fsync(stream.fileno())
    raise
'''


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the approved four-version local pilot.", allow_abbrev=False)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--protocol-dir", type=Path, required=True)
    parser.add_argument("--sealed-inputs-dir", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args(argv)
    try:
        controller = PilotController(args.project_root, args.protocol_dir, args.sealed_inputs_dir, args.run_id)
        result = controller.execute()
        print(result.relative_to(controller.project).as_posix(), flush=True)
        return 0
    except PilotError as error:
        print(safe_error_summary(error), file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
