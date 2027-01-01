"""Minimal launcher (PLAN.md P1c). P8a extends it with overrides, relaunch, input runs and specs.

Run it in the launcher environment (huggingface_hub >= 1.8), logged in with the launcher token::

    python -B -m cloudrun.launcher.launch <spec> --revision <Hub commit SHA> --ledger-dir <dir>
        --token-file <path> [--timeout SECONDS] [--dry-run]

Order of work (one submission lifecycle):

1. :func:`preflight`: load the spec from ``jobs.toml``; look up the revision's source SHA and
   archive hash in ``uploads.jsonl`` (an unknown revision is refused); refuse while any earlier
   launch blocks (below); apply the spend bound.
2. :func:`plan_job`: allocate the ``RUN_ID``; build the job command and variables with
   :mod:`cloudrun.bootstrap`, the mounts and the resolved spec. ``--dry-run`` stops here: it
   prints the resolved spec, makes no hub call and never opens the token file.
3. Read the token file (the secret-safe hooks are already installed by :func:`main`).
4. :func:`claim`: create ``jobs/<RUN_ID>.json`` exclusively, in state ``submitting``, with this
   launcher's process id, host and OS start time; then list the ledger again and re-apply the
   spend bound, and on any refusal rewrite ours as ``not_submitted`` and refuse.
5. :func:`ensure_prefixes`: every bucket mount prefix must hold a file, or the job cannot mount it;
   an empty prefix gets ``<prefix>/.keep`` (``list_bucket_tree``, then ``batch_bucket_files``).
6. :func:`confirm_claim`: re-read the record; it must still be ``submitting`` with this process's
   identity, or nothing is submitted.
7. :func:`submit`: ``run_job(attempts=1)`` with ``HF_TOKEN`` as the only secret.
8. :func:`record_submitted`: print the job id and URL, then replace the record atomically with
   state ``submitted``, the job id, the URL and the prefix outcome.

A record in state ``submitting`` or ``submitted`` (or without a state) that has no spend line
blocks every later launch. Any failure after step 4 leaves the ``submitting`` record in place; the
owner checks ``hf jobs ps`` and settles it with :func:`reconcile_submission`, which refuses while
the recording launcher process still runs, on another host, or with a job id another record holds.
``not_submitted`` never blocks and never takes spend.

Failure output: :func:`main` installs ``sys.excepthook``, ``threading.excepthook``,
``sys.unraisablehook`` and ``warnings.showwarning`` before the token file is read. They print the
full traceback, chained exceptions included (or the warning), with every registered secret value,
every substring of it of at least :data:`FRAGMENT_MIN` characters, and every token pattern of
:mod:`cloudrun.scrub` replaced. Nothing is caught: the exception keeps its type and message, and
the process exits non-zero as Python does. A thread exception makes :func:`main` return 1, and an
``atexit`` handler exits 1 for one that happens after :func:`main` returned.

The process identity uses the Windows API through ``ctypes`` (the launcher runs on the owner's
Windows laptop, and its environment has no psutil); elsewhere a launch stops before its record.

Run ledger (``--ledger-dir``; PLAN.md decision log, "Run ledger folder"). Append-only JSON Lines,
one object per line:

- ``uploads.jsonl`` (written by ``upload.py``): ``utc``, ``repo_id``, ``hub_commit_sha``,
  ``source_sha``, ``archive_sha256``, ``parent_commit``, ``files``.
- ``credit.jsonl`` (owner confirmations, written with :func:`record_credit`): ``utc``,
  ``credit_cents``, ``spend_watermark_cents`` (spend so far when the owner confirmed).
- ``spend.jsonl`` (finished jobs, written with :func:`record_spend`, which accepts only a
  ``submitted`` record): ``utc``, ``run_id``, ``hf_job_id``, ``flavor``,
  ``rate_microusd_per_minute``, ``duration_seconds``, ``queue_latency_seconds`` (null when not
  read), ``charge_cents`` (duration x rate, rounded up).
- ``jobs/<RUN_ID>.json``: the resolved spec of one launch with its ``state``. It never holds a
  secret value. It is created once and only ever replaced whole (temporary file, then
  ``os.replace``).

Spend bound (PLAN.md decision log, "Spend bound"), in integer cents, every charge rounded up::

    maximum charge = (timeout + queue latency) x rate
    maximum charge <= min(5500 - spend so far, credit - (spend so far - spend watermark))

The queue latency is the largest ``queue_latency_seconds`` in ``spend.jsonl``, or 600 seconds while
none is recorded. The credit and its watermark come from the last line of ``credit.jsonl``; with no
line, every launch is refused.
"""

from __future__ import annotations

import argparse
import atexit
import ctypes
import hashlib
import importlib
import json
import os
import re
import secrets
import socket
import sys
import textwrap
import threading
import tomllib
import traceback
import warnings
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from types import TracebackType
from typing import Any

from cloudrun import arms, bootstrap, load_checker, runtime, scrub

JOBS_FILE = Path(__file__).resolve().with_name("jobs.toml")
# The launcher's own checkout; job_environment reads the bootstrap lock from it (hash-checked).
REPO_ROOT = Path(__file__).resolve().parents[2]

CEILING_CENTS = 5500
DEFAULT_QUEUE_LATENCY_SECONDS = 600
MICROUSD_PER_CENT = 10_000
SECONDS_PER_MINUTE = 60
SECRET_NAME = bootstrap.ENV_NAMES["token"]
LOCK_VARIABLE = bootstrap.ENV_NAMES["bootstrap_lock"]
CODE_DIR = "code"  # The bootstrap fetches the code repo into <workdir>/code and runs from there.
PLUMBING_OUT = "plumbing"
OWN_MOUNT_NAME = "own-prefix"
NO_REVISION = "-"
RESOLVED_FORMAT = "cloudrun-resolved-spec-v1"
OUTPUT_RECEIPT_PREFIX = "CLOUDRUN-OUTPUT-BINDING "
OUTPUT_RECEIPT_FORMAT = "cloudrun-output-binding-v1"
UPLOADS = "uploads.jsonl"
CREDIT = "credit.jsonl"
SPEND = "spend.jsonl"
JOBS_DIR = "jobs"
KINDS = (*arms.STAGES, "plumbing", "probe", "aggregate")
PROBE_CAP_CENTS = 300
# DESIGN.md section 4, expressed in the platform's rounded micro-USD/minute unit.
PRICES = {"cpu-basic": 167, "cpu-performance": 31_667, "rtx-pro-6000": 45_833,
          "h200": 83_333, "l4x1": 13_333}
REPO_MOUNT_TYPES = ("model", "dataset")
MOUNT_TYPES = (*REPO_MOUNT_TYPES, "bucket")
HUB_MIN_VERSION = (1, 8)
# The token patterns of cloudrun.scrub: the upload scan and the failure-output redaction use them.
TOKEN_PATTERNS = ("hf-token", "authorization-header", "bearer", "token-assignment")
REDACTED = "[REDACTED]"
# Every substring of a secret this long or longer is redacted (review 2, R1).
FRAGMENT_MIN = 6
# Windows API values for the launcher's process identity (the launcher runs on the owner's
# Windows laptop; PLAN.md decision log, "Two environments").
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
STILL_ACTIVE = 259
# OpenProcess fails with this error for a process id that names no process (checked with real
# calls: scratchpad/P1c/repair3/openprocess-errors.txt). It is the only failure that proves absence.
ERROR_INVALID_PARAMETER = 87
SUBMITTING = "submitting"
SUBMITTED = "submitted"
NOT_SUBMITTED = "not_submitted"
KEEP_NAME = ".keep"
PREFIX_ACTION = "check; create the .keep file if the prefix holds no file"

_HEX40 = re.compile(r"[0-9a-f]{40}")
_HEX64 = re.compile(r"[0-9a-f]{64}")
_RUN_ID = re.compile(r"[0-9]{8}T[0-9]{6}Z-[0-9a-f]{8}")


class LaunchRefused(Exception):
    """A launch check failed. The message never holds a secret value."""


class Redactor:
    """Prints uncaught-exception output with secret values, their fragments and token patterns
    replaced.

    Each registered value is replaced whole and by every substring of at least
    :data:`FRAGMENT_MIN` characters, longest first, so a truncated or split token never prints.
    Its hooks only format and print; the exception itself is never caught or changed.
    """

    def __init__(self) -> None:
        self._values: list[str] = []
        self._fragments: re.Pattern[str] | None = None
        self.thread_failures = 0
        self.main_succeeded = False

    def add(self, value: str) -> None:
        if value and value not in self._values:
            self._values.append(value)
            fragments = {
                secret[start:end]
                for secret in self._values
                for start in range(len(secret))
                for end in range(start + FRAGMENT_MIN, len(secret) + 1)
            } | set(self._values)
            ordered = sorted(fragments, key=lambda fragment: (-len(fragment), fragment))
            self._fragments = re.compile("|".join(re.escape(fragment) for fragment in ordered))

    def redact(self, text: str) -> str:
        if self._fragments is not None:
            text = self._fragments.sub(REDACTED, text)
        for name, pattern in scrub.PATTERNS:
            if name in TOKEN_PATTERNS:
                text = pattern.sub(REDACTED, text)
        return text

    def _print(self, text: str) -> None:
        sys.stderr.write(self.redact(text))
        sys.stderr.flush()

    def excepthook(
        self,
        kind: type[BaseException],
        value: BaseException,
        trace: TracebackType | None,
    ) -> None:
        self._print("".join(traceback.format_exception(kind, value, trace)))

    def thread_excepthook(self, args: threading.ExceptHookArgs) -> None:
        if args.exc_type is SystemExit:
            return
        self.thread_failures += 1
        name = args.thread.name if args.thread is not None else threading.get_ident()
        trace = traceback.format_exception(args.exc_type, args.exc_value, args.exc_traceback)
        self._print(f"Exception in thread {name}:\n" + "".join(trace))

    def unraisablehook(self, args: Any) -> None:
        # The object is named by its type only: its own repr could raise inside the hook.
        trace = traceback.format_exception(args.exc_type, args.exc_value, args.exc_traceback)
        message = args.err_msg or "Exception ignored in"
        self._print(f"{message}: <{type(args.object).__qualname__}>\n" + "".join(trace))

    def showwarning(
        self,
        message: Warning | str,
        category: type[Warning],
        filename: str,
        lineno: int,
        file: Any = None,
        line: str | None = None,
    ) -> None:
        self._print(warnings.formatwarning(message, category, filename, lineno, line))

    def install(self) -> None:
        sys.excepthook = self.excepthook
        threading.excepthook = self.thread_excepthook
        sys.unraisablehook = self.unraisablehook
        warnings.showwarning = self.showwarning


# Every secret read through read_token is registered here before it is used.
REDACTOR = Redactor()


def _exit_on_late_thread_failure(baseline: int) -> None:
    """``atexit`` handler from :func:`main`. Python runs it after it has waited for the
    non-daemon threads, so a thread that failed after ``main`` returned still makes the process
    exit non-zero. It acts only when ``main`` returned success: a status Python already chose
    (``SystemExit(n)``, an uncaught exception, ``KeyboardInterrupt``) is kept. Nothing else is left
    to run, so ``os._exit`` ends the process after a flush.
    """
    if REDACTOR.main_succeeded and REDACTOR.thread_failures > baseline:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)


# --- launcher process identity (Windows API through ctypes; the launcher venv has no psutil) ---


def _kernel32() -> Any:
    """kernel32 with typed signatures. Off Windows this raises, before any record is written."""
    library = ctypes.CDLL("kernel32", use_last_error=True)
    times = ctypes.POINTER(ctypes.c_uint64)
    library.GetCurrentProcess.argtypes = []
    library.GetCurrentProcess.restype = ctypes.c_void_p
    library.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
    library.OpenProcess.restype = ctypes.c_void_p
    library.GetProcessTimes.argtypes = [ctypes.c_void_p, times, times, times, times]
    library.GetProcessTimes.restype = ctypes.c_int
    library.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
    library.GetExitCodeProcess.restype = ctypes.c_int
    library.CloseHandle.argtypes = [ctypes.c_void_p]
    library.CloseHandle.restype = ctypes.c_int
    return library


def _last_error() -> int:
    """The Windows error of the last ctypes call in this thread (``use_last_error``)."""
    # typeshed declares ctypes.get_last_error for win32 only; mypy also runs in WSL.
    error: int = getattr(ctypes, "get_last_error")()  # noqa: B009
    return error


def _creation_time(library: Any, handle: int) -> tuple[int | None, int]:
    """(creation time as Windows FILETIME in 100 ns units, 0), or (None, the Windows error)."""
    created, exited, kernel, user = (ctypes.c_uint64() for _ in range(4))
    read = library.GetProcessTimes(
        handle, ctypes.byref(created), ctypes.byref(exited), ctypes.byref(kernel), ctypes.byref(user)
    )
    return (created.value, 0) if read else (None, _last_error())


def _unknown(call: str, error: int) -> LaunchRefused:
    return LaunchRefused(
        f"cannot tell whether the launcher process still runs: {call} failed with Windows error "
        f"{error}; the claim stays"
    )


def host_name() -> str:
    return socket.gethostname()


def current_identity() -> dict[str, object]:
    """This launcher process: id, host and OS start time, written into its ``submitting`` record."""
    library = _kernel32()
    start, error = _creation_time(library, library.GetCurrentProcess())
    if start is None:
        raise LaunchRefused(f"cannot read this launcher process's start time (Windows error {error})")
    return {"pid": os.getpid(), "host": host_name(), "start": start}


def process_running(pid: int, start: int) -> bool:
    """Whether the process with this id and OS start time still runs on this host.

    "Not running" needs positive evidence: OpenProcess fails with ERROR_INVALID_PARAMETER (no such
    process), or the process has exited, or its creation time differs (a reused id). Every other
    outcome raises :class:`LaunchRefused` naming the Windows error, so reconcile never releases a
    claim on a failed observation.
    """
    library = _kernel32()
    handle = library.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid)
    if not handle:
        error = _last_error()
        if error == ERROR_INVALID_PARAMETER:
            return False
        raise _unknown("OpenProcess", error)
    created, times_error = _creation_time(library, handle)
    code = ctypes.c_uint32()
    code_read = library.GetExitCodeProcess(handle, ctypes.byref(code))
    code_error = 0 if code_read else _last_error()
    library.CloseHandle(handle)
    if created is None:
        raise _unknown("GetProcessTimes", times_error)
    if not code_read:
        raise _unknown("GetExitCodeProcess", code_error)
    return created == start and code.value == STILL_ACTIVE


@dataclass(frozen=True)
class HubSettings:
    code_repo: str
    runs_bucket: str
    runs_prefix: str


@dataclass(frozen=True)
class MountSpec:
    """One read-only mount of a spec. ``revision`` is for repos, ``path`` for bucket prefixes."""

    name: str
    type: str
    source: str
    mount_path: str
    revision: str | None
    path: str | None


@dataclass(frozen=True)
class JobSpec:
    name: str
    kind: str
    entry: str
    args: tuple[str, ...]
    flavor: str
    rate_microusd_per_minute: int
    timeout_seconds: int
    workdir: str
    own_mount_path: str
    mounts: tuple[MountSpec, ...]
    arm: str | None = None
    profile: str | None = None
    mode: str | None = None
    final: bool = False
    abort_after_projected_seconds: int = 0
    decode_timeout_seconds: int = 0
    cgroup_root: str | None = None
    executor: str | None = None
    workers: int = 1
    requires_input: bool = False


@dataclass(frozen=True)
class VolumeSpec:
    """A resolved mount, as recorded in the resolved spec and passed to ``Volume``."""

    name: str
    type: str
    source: str
    mount_path: str
    revision: str | None
    read_only: bool
    path: str | None


@dataclass(frozen=True)
class Upload:
    repo_id: str
    hub_commit_sha: str
    source_sha: str
    archive_sha256: str
    files: tuple[str, ...] = ()


@dataclass(frozen=True)
class Credit:
    utc: str
    credit_cents: int
    spend_watermark_cents: int


@dataclass(frozen=True)
class Spend:
    run_id: str
    charge_cents: int
    queue_latency_seconds: int | None


@dataclass(frozen=True)
class SpendBound:
    timeout_seconds: int
    queue_latency_seconds: int
    queue_latency_recorded: bool
    rate_microusd_per_minute: int
    max_charge_cents: int
    spend_so_far_cents: int
    credit_cents: int
    spend_watermark_cents: int
    credit_utc: str
    bound_cents: int


# --- arithmetic (integer cents, never rounded down) -------------------------------------------


def _ceil_div(numerator: int, denominator: int) -> int:
    return -(-numerator // denominator)


def charge_cents(seconds: int, rate_microusd_per_minute: int) -> int:
    """``seconds`` at ``rate_microusd_per_minute``, in cents, rounded up to the next cent."""
    return _ceil_div(seconds * rate_microusd_per_minute, SECONDS_PER_MINUTE * MICROUSD_PER_CENT)


def remaining_cents(spend_so_far_cents: int, credit: Credit) -> int:
    """min($55 - spend so far, credit at the last confirmation - spend since it), in cents."""
    ceiling_room = CEILING_CENTS - spend_so_far_cents
    credit_room = credit.credit_cents - (spend_so_far_cents - credit.spend_watermark_cents)
    return min(ceiling_room, credit_room)


def spend_bound(
    spends: Sequence[Spend],
    credit: Credit,
    *,
    timeout_seconds: int,
    rate_microusd_per_minute: int,
) -> SpendBound:
    """The next job's maximum charge and the bound it must not exceed."""
    spent = sum(spend.charge_cents for spend in spends)
    if credit.spend_watermark_cents > spent:
        raise LaunchRefused("credit.jsonl spend watermark is above the spend recorded in spend.jsonl")
    latencies = [s.queue_latency_seconds for s in spends if s.queue_latency_seconds is not None]
    latency = max(latencies) if latencies else DEFAULT_QUEUE_LATENCY_SECONDS
    return SpendBound(
        timeout_seconds=timeout_seconds,
        queue_latency_seconds=latency,
        queue_latency_recorded=bool(latencies),
        rate_microusd_per_minute=rate_microusd_per_minute,
        max_charge_cents=charge_cents(timeout_seconds + latency, rate_microusd_per_minute),
        spend_so_far_cents=spent,
        credit_cents=credit.credit_cents,
        spend_watermark_cents=credit.spend_watermark_cents,
        credit_utc=credit.utc,
        bound_cents=remaining_cents(spent, credit),
    )


def check_spend(bound: SpendBound) -> None:
    if bound.max_charge_cents > bound.bound_cents:
        raise LaunchRefused(
            f"spend bound: maximum charge {bound.max_charge_cents} cents exceeds the remaining "
            f"{bound.bound_cents} cents"
        )


# --- ledger ------------------------------------------------------------------------------------


def utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def read_jsonl(path: Path) -> list[dict[str, object]]:
    """The objects of an append-only JSON Lines file; a missing file holds none."""
    if not path.is_file():
        return []
    records: list[dict[str, object]] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise LaunchRefused(f"{path.name} line {number} is not a JSON object")
        records.append(value)
    return records


def append_jsonl(path: Path, record: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n")


def _field_text(record: dict[str, object], name: str, where: str) -> str:
    value = record.get(name)
    if not isinstance(value, str) or not value:
        raise LaunchRefused(f"{where}: {name} is not a non-empty string")
    return value


def _field_hex(record: dict[str, object], name: str, pattern: re.Pattern[str], where: str) -> str:
    value = _field_text(record, name, where)
    if pattern.fullmatch(value) is None:
        raise LaunchRefused(f"{where}: {name} is not lowercase hex of the expected length")
    return value


def _count(value: object, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise LaunchRefused(f"{name} is not a non-negative integer")
    return value


def _field_count(record: dict[str, object], name: str, where: str) -> int:
    return _count(record.get(name), f"{where}: {name}")


def read_uploads(ledger_dir: Path) -> list[Upload]:
    uploads: list[Upload] = []
    for record in read_jsonl(ledger_dir / UPLOADS):
        files = record.get("files")
        if files is not None and (not isinstance(files, list) or not all(isinstance(p, str) for p in files)):
            raise LaunchRefused("upload files must be a list of paths")
        uploads.append(
            Upload(
                repo_id=_field_text(record, "repo_id", UPLOADS),
                hub_commit_sha=_field_hex(record, "hub_commit_sha", _HEX40, UPLOADS),
                source_sha=_field_hex(record, "source_sha", _HEX40, UPLOADS),
                archive_sha256=_field_hex(record, "archive_sha256", _HEX64, UPLOADS),
                files=tuple(files or ()),
            )
        )
    return uploads


def find_upload(ledger_dir: Path, revision: str, repo_id: str) -> Upload:
    """The upload record of ``revision``; an unknown or conflicting revision is refused."""
    if _HEX40.fullmatch(revision) is None:
        raise LaunchRefused("--revision is not a 40-character lowercase hex Hub commit SHA")
    matches = {upload for upload in read_uploads(ledger_dir) if upload.hub_commit_sha == revision}
    if not matches:
        raise LaunchRefused("--revision is not a Hub commit recorded in uploads.jsonl")
    if len(matches) != 1:
        raise LaunchRefused("uploads.jsonl holds conflicting records for --revision")
    (upload,) = matches
    if upload.repo_id != repo_id:
        raise LaunchRefused("the upload of --revision went to another repo than jobs.toml names")
    checker = load_checker(REPO_ROOT / "quantlab" / "protected.py")
    if not {*checker.checked_files(), "quantlab/protected.py"} <= set(upload.files):
        raise LaunchRefused("upload allow-list omits protected files")
    return upload


def read_spends(ledger_dir: Path) -> list[Spend]:
    spends: list[Spend] = []
    for record in read_jsonl(ledger_dir / SPEND):
        run_id = _field_text(record, "run_id", SPEND)
        rate = _field_count(record, "rate_microusd_per_minute", SPEND)
        duration = _field_count(record, "duration_seconds", SPEND)
        charge = _field_count(record, "charge_cents", SPEND)
        if charge != charge_cents(duration, rate):
            raise LaunchRefused(
                f"{SPEND}: charge_cents of {run_id} is not duration x rate rounded up to a cent"
            )
        latency = (
            None
            if record.get("queue_latency_seconds") is None
            else _field_count(record, "queue_latency_seconds", SPEND)
        )
        spends.append(Spend(run_id=run_id, charge_cents=charge, queue_latency_seconds=latency))
    run_ids = [spend.run_id for spend in spends]
    if len(set(run_ids)) != len(run_ids):
        raise LaunchRefused(f"{SPEND} records one run more than once")
    return spends


def latest_credit(ledger_dir: Path) -> Credit:
    records = read_jsonl(ledger_dir / CREDIT)
    if not records:
        raise LaunchRefused("no owner credit confirmation in credit.jsonl")
    last = records[-1]
    return Credit(
        utc=_field_text(last, "utc", CREDIT),
        credit_cents=_field_count(last, "credit_cents", CREDIT),
        spend_watermark_cents=_field_count(last, "spend_watermark_cents", CREDIT),
    )


def job_record_path(ledger_dir: Path, run_id: str) -> Path:
    return ledger_dir / JOBS_DIR / f"{run_id}.json"


def read_job_record(path: Path) -> dict[str, object]:
    record = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(record, dict):
        raise LaunchRefused(f"{JOBS_DIR}/{path.name} is not a JSON object")
    return record


def blocking_launches(
    ledger_dir: Path, spends: Sequence[Spend], *, ignore: str | None = None
) -> list[str]:
    """Launches without a spend line whose record is not ``not_submitted`` (one job at a time).

    A record in ``submitting`` or ``submitted`` state, without a state, or that cannot be read as
    JSON (the last raises) blocks.
    """
    jobs = ledger_dir / JOBS_DIR
    recorded = {spend.run_id for spend in spends}
    blocking: list[str] = []
    for path in sorted(jobs.glob("*.json")) if jobs.is_dir() else []:
        run_id = path.stem
        if run_id == ignore or run_id in recorded:
            continue
        if read_job_record(path).get("state") != NOT_SUBMITTED:
            blocking.append(run_id)
    return blocking


def refuse_unrecorded_launches(
    ledger_dir: Path, spends: Sequence[Spend], *, ignore: str | None = None
) -> None:
    """One billed job at a time: every earlier launch must have its spend recorded first."""
    pending = blocking_launches(ledger_dir, spends, ignore=ignore)
    if pending:
        raise LaunchRefused("launches have no spend record yet: " + ", ".join(pending))


def record_credit(ledger_dir: Path, credit_cents: int, *, utc: str | None = None) -> dict[str, object]:
    """Append an owner credit confirmation; the watermark is the spend recorded so far."""
    credit = _count(credit_cents, "credit_cents")
    spent = sum(spend.charge_cents for spend in read_spends(ledger_dir))
    record: dict[str, object] = {
        "utc": utc if utc is not None else utc_now(),
        "credit_cents": credit,
        "spend_watermark_cents": spent,
    }
    append_jsonl(ledger_dir / CREDIT, record)
    return record


def record_spend(
    ledger_dir: Path,
    run_id: str,
    *,
    duration_seconds: int,
    queue_latency_seconds: int | None,
    outcome: str,
    utc: str | None = None,
) -> dict[str, object]:
    """Append a finished job's spend: its billed duration at the rate its resolved spec used.

    Only a ``submitted`` record takes spend; a ``submitting`` one is reconciled first.
    """
    if outcome not in ("completed", "failed", "timeout", "cancelled", "probe-result"):
        raise LaunchRefused("unknown job outcome")
    spec_path = job_record_path(ledger_dir, run_id)
    if _RUN_ID.fullmatch(run_id) is None or not spec_path.is_file():
        raise LaunchRefused("no resolved spec in the ledger for this RUN_ID")
    if run_id in {spend.run_id for spend in read_spends(ledger_dir)}:
        raise LaunchRefused("spend for this RUN_ID is already recorded")
    spec = read_job_record(spec_path)
    if spec.get("state") != SUBMITTED:
        raise LaunchRefused("only a submitted launch takes spend; reconcile this record first")
    where = f"{JOBS_DIR}/{run_id}.json"
    rate = _field_count(spec, "rate_microusd_per_minute", where)
    duration = _count(duration_seconds, "duration_seconds")
    latency = (
        None
        if queue_latency_seconds is None
        else _count(queue_latency_seconds, "queue_latency_seconds")
    )
    record: dict[str, object] = {
        "utc": utc if utc is not None else utc_now(),
        "run_id": run_id,
        "hf_job_id": _field_text(spec, "hf_job_id", where),
        "flavor": _field_text(spec, "flavor", where),
        "rate_microusd_per_minute": rate,
        "duration_seconds": duration,
        "queue_latency_seconds": latency,
        "charge_cents": charge_cents(duration, rate),
    }
    append_jsonl(ledger_dir / SPEND, record)
    append_jsonl(ledger_dir / "outcomes.jsonl", {"utc": record["utc"], "run_id": run_id,
                 "hf_job_id": record["hf_job_id"], "outcome": outcome})
    return record


def _record_text(record: dict[str, object]) -> str:
    return json.dumps(record, indent=2, sort_keys=True) + "\n"


def _create_record(path: Path, record: dict[str, object]) -> None:
    """Create a job record exclusively (``open("x")``), written and synced in one step."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(_record_text(record))
        handle.flush()
        os.fsync(handle.fileno())


def _replace_record(path: Path, record: dict[str, object]) -> None:
    """Replace a job record whole: write a synced temporary file, then ``os.replace``."""
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(_record_text(record))
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def reconcile_submission(
    ledger_dir: Path,
    run_id: str,
    *,
    hf_job_id: str | None = None,
    job_url: str | None = None,
) -> dict[str, object]:
    """Settle a ``submitting`` record after the owner checked ``hf jobs ps``.

    With the job id and URL, the job exists: the record becomes ``submitted`` (it then blocks until
    its spend is recorded). With neither, no job was created (for example the failure came before
    ``run_job``, in the prefix check): it becomes ``not_submitted``.

    The claim belongs to the launcher process named in the record. Reconcile runs only on that
    host, and only once that process has ended, so it never releases a claim that is still being
    submitted. A job id already held by another record is refused.
    """
    path = job_record_path(ledger_dir, run_id)
    if _RUN_ID.fullmatch(run_id) is None or not path.is_file():
        raise LaunchRefused("no job record in the ledger for this RUN_ID")
    record = read_job_record(path)
    if record.get("state") != SUBMITTING:
        raise LaunchRefused("only a submitting record can be reconciled")
    owner = record.get("launcher")
    if not isinstance(owner, dict):
        raise LaunchRefused("the submitting record names no launcher process; settle it by hand")
    if owner.get("host") != host_name():
        raise LaunchRefused("reconcile on the launcher's host; this record is from another host")
    pid, start = owner.get("pid"), owner.get("start")
    if not isinstance(pid, int) or not isinstance(start, int) or process_running(pid, start):
        raise LaunchRefused("the launcher process of this record is still running")
    if hf_job_id is None and job_url is None:
        state = NOT_SUBMITTED
    elif isinstance(hf_job_id, str) and hf_job_id and isinstance(job_url, str) and job_url:
        state = SUBMITTED
        holders = [
            other.stem
            for other in sorted((ledger_dir / JOBS_DIR).glob("*.json"))
            if other.stem != run_id and read_job_record(other).get("hf_job_id") == hf_job_id
        ]
        if holders:
            raise LaunchRefused("this job id is already held by " + ", ".join(holders))
    else:
        raise LaunchRefused("reconcile with both the job id and the URL, or neither")
    settled: dict[str, object] = {
        **record,
        "state": state,
        "hf_job_id": hf_job_id,
        "job_url": job_url,
        "utc_state": utc_now(),
        "reconciled": True,
    }
    _replace_record(path, settled)
    return settled


# --- job specs ---------------------------------------------------------------------------------


def _table(value: object, where: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise LaunchRefused(f"jobs.toml: {where} is not a table")
    return value


def _container_path(value: str, where: str) -> str:
    path = PurePosixPath(value)
    if not path.is_absolute() or str(path) != value or ".." in path.parts:
        raise LaunchRefused(f"jobs.toml: {where} is not a normalized absolute container path")
    return value


def _overlap(first: PurePosixPath, second: PurePosixPath) -> bool:
    return first == second or first in second.parents or second in first.parents


def _prefix_overlap(first: str, second: str) -> bool:
    a, b = first.strip("/"), second.strip("/")
    return a == b or a.startswith(b + "/") or b.startswith(a + "/")


def _mount(table: dict[str, Any], settings: HubSettings, where: str) -> MountSpec:
    kind = _field_text(table, "type", where)
    if kind not in MOUNT_TYPES:
        raise LaunchRefused(f"jobs.toml: {where} type must be one of {', '.join(MOUNT_TYPES)}")
    if table.get("read_only") is not True:
        raise LaunchRefused(f"jobs.toml: {where} must be read_only = true")
    revision = table.get("revision")
    path = table.get("path")
    if kind in REPO_MOUNT_TYPES:
        if not isinstance(revision, str) or _HEX40.fullmatch(revision) is None:
            raise LaunchRefused(f"jobs.toml: {where} needs a 40-hex revision")
    else:
        if revision is not None:
            raise LaunchRefused(f"jobs.toml: {where} is a bucket and takes no revision")
        if _field_text(table, "source", where) != settings.runs_bucket:
            raise LaunchRefused(f"jobs.toml: {where} mounts a bucket other than the runs bucket")
        if not isinstance(path, str) or not path.strip("/"):
            raise LaunchRefused(f"jobs.toml: {where} needs the bucket prefix it mounts")
    if path is not None and not isinstance(path, str):
        raise LaunchRefused(f"jobs.toml: {where} path is not a string")
    return MountSpec(
        name=_field_text(table, "name", where),
        type=kind,
        source=_field_text(table, "source", where),
        mount_path=_container_path(_field_text(table, "mount_path", where), where),
        revision=revision,
        path=path,
    )


def _job_spec(name: str, table: dict[str, Any], settings: HubSettings) -> JobSpec:
    where = f"specs.{name}"
    kind = _field_text(table, "kind", where)
    if kind not in KINDS:
        raise LaunchRefused(f"jobs.toml: {where} kind must be one of {', '.join(KINDS)}")
    entry = _field_text(table, "entry", where)
    if entry not in bootstrap.ENTRIES:
        raise LaunchRefused(f"jobs.toml: {where} entry must be one of {', '.join(bootstrap.ENTRIES)}")
    args = table.get("args")
    if not isinstance(args, list) or not all(isinstance(arg, str) for arg in args):
        raise LaunchRefused(f"jobs.toml: {where} args is not a list of strings")
    rate = _field_count(table, "rate_microusd_per_minute", where)
    timeout = _field_count(table, "timeout_seconds", where)
    if rate == 0 or timeout == 0:
        raise LaunchRefused(f"jobs.toml: {where} rate and timeout must be positive")
    mounts = tuple(
        _mount(_table(item, f"{where}.mounts"), settings, f"{where}.mounts[{index}]")
        for index, item in enumerate(table.get("mounts", []))
    )
    spec = JobSpec(
        name=name,
        kind=kind,
        entry=entry,
        args=tuple(args),
        flavor=_field_text(table, "flavor", where),
        rate_microusd_per_minute=rate,
        timeout_seconds=timeout,
        workdir=_container_path(_field_text(table, "workdir", where), f"{where}.workdir"),
        own_mount_path=_container_path(
            _field_text(table, "own_mount_path", where), f"{where}.own_mount_path"
        ),
        mounts=mounts,
        arm=table.get("arm"), profile=table.get("profile"), mode=table.get("mode"),
        final=table.get("final", False),
        abort_after_projected_seconds=table.get("abort_after_projected_seconds", 0),
        decode_timeout_seconds=table.get("decode_timeout_seconds", 0),
        cgroup_root=table.get("cgroup_root"), executor=table.get("executor"),
        workers=table.get("workers", 1), requires_input=table.get("requires_input", False),
    )
    if spec.profile is not None and spec.profile not in arms.PROFILES:
        raise LaunchRefused("jobs.toml: profile is not in PROFILES")
    if spec.mode == "dev" and (name != "l3-dev" or spec.arm != "original" or spec.profile != "qwen3-32b"):
        raise LaunchRefused("jobs.toml: dev is allowed only for the named l3-dev spec")
    if spec.final is not (spec.mode == "final"):
        raise LaunchRefused("jobs.toml: final flag and mode disagree")
    if kind in arms.STAGES:
        if spec.profile not in arms.PROFILES or spec.arm not in arms.ARMS or spec.mode not in arms.MODES:
            raise LaunchRefused("jobs.toml: stage needs a registered arm, profile and mode")
        if not arms.chain_is_ordered(spec.args) or spec.args[0] != kind:
            raise LaunchRefused("jobs.toml: invalid stage chain")
        if any(flag in args for flag in ("--final", "--allow-test", "--dev", "--mode")):
            raise LaunchRefused("jobs.toml: mode flags are generated from final")
        check_stage_bounds(spec, spec.timeout_seconds)
    elif kind == "probe" and (spec.profile not in arms.PROFILES or spec.arm != "magnitude"):
        raise LaunchRefused("jobs.toml: probe needs a registered profile and magnitude")
    if kind != "aggregate" and not spec.cgroup_root:
        raise LaunchRefused("jobs.toml: production spec requires cgroup root")
    if spec.cgroup_root is not None:
        _container_path(spec.cgroup_root, f"{where}.cgroup_root")
    names = [mount.name for mount in mounts]
    if len(set(names)) != len(names) or OWN_MOUNT_NAME in names:
        raise LaunchRefused(f"jobs.toml: {where} mount names must be unique and not {OWN_MOUNT_NAME}")
    paths = [
        PurePosixPath(path)
        for path in (spec.workdir, spec.own_mount_path, *(mount.mount_path for mount in mounts))
    ]
    if any(_overlap(a, b) for i, a in enumerate(paths) for b in paths[i + 1 :]):
        raise LaunchRefused(f"jobs.toml: {where} workdir and mount paths must not overlap")
    if kind == "plumbing" and [m.type for m in mounts].count("model") != 1:
        raise LaunchRefused(f"jobs.toml: {where} needs exactly one model mount")
    if any(m.type == "model" and m.name != "model" for m in mounts):
        raise LaunchRefused("jobs.toml: model mount must be named model")
    if spec.flavor not in PRICES or spec.rate_microusd_per_minute != PRICES[spec.flavor]:
        raise LaunchRefused("jobs.toml: price differs from DESIGN.md section 4")
    return spec


def check_stage_bounds(spec: JobSpec, timeout: int) -> None:
    if (type(spec.abort_after_projected_seconds) is not int
            or type(spec.decode_timeout_seconds) is not int
            or min(spec.abort_after_projected_seconds, spec.decode_timeout_seconds) <= 0
            or max(spec.abort_after_projected_seconds, spec.decode_timeout_seconds) >= timeout):
        raise LaunchRefused("job timeout must exceed positive abort and decode bounds")
    if (type(spec.workers) is not int or not 1 <= spec.workers <= arms.MAX_WORKERS
            or spec.executor not in (None, *arms.EXECUTORS)
            or (spec.workers > 1 and spec.executor == "thread")):
        raise LaunchRefused("workers need 1..32 and the process executor when workers > 1")


def load_jobs(path: Path = JOBS_FILE) -> tuple[HubSettings, dict[str, JobSpec]]:
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    hub = _table(data.get("hub"), "hub")
    settings = HubSettings(
        code_repo=_field_text(hub, "code_repo", "hub"),
        runs_bucket=_field_text(hub, "runs_bucket", "hub"),
        runs_prefix=_field_text(hub, "runs_prefix", "hub").strip("/"),
    )
    specs = _table(data.get("specs"), "specs")
    return settings, {name: _job_spec(name, _table(t, name), settings) for name, t in specs.items()}


# --- resolution and submission -----------------------------------------------------------------


def new_run_id(now: datetime | None = None) -> str:
    """UTC time plus 8 random hex characters."""
    moment = (now if now is not None else datetime.now(UTC)).astimezone(UTC)
    return moment.strftime("%Y%m%dT%H%M%SZ") + "-" + secrets.token_hex(4)


def own_prefix(settings: HubSettings, run_id: str) -> str:
    return f"{settings.runs_prefix}/{run_id}"


def volumes(spec: JobSpec, settings: HubSettings, run_id: str,
            input_runs: Sequence[str] = ()) -> list[VolumeSpec]:
    """The spec's read-only mounts plus exactly one read-write mount: the job's own prefix."""
    own = own_prefix(settings, run_id)
    resolved: list[VolumeSpec] = []
    for mount in spec.mounts:
        if mount.type == "bucket" and mount.path is not None and _prefix_overlap(mount.path, own):
            raise LaunchRefused(f"mount {mount.name} overlaps the job's own prefix")
        resolved.append(
            VolumeSpec(
                name=mount.name,
                type=mount.type,
                source=mount.source,
                mount_path=mount.mount_path,
                revision=mount.revision,
                read_only=True,
                path=mount.path,
            )
        )
    resolved.append(
        VolumeSpec(
            name=OWN_MOUNT_NAME,
            type="bucket",
            source=settings.runs_bucket,
            mount_path=spec.own_mount_path,
            revision=None,
            read_only=False,
            path=own,
        )
    )
    for index, input_run in enumerate(input_runs):
        if _RUN_ID.fullmatch(input_run) is None or input_run == run_id:
            raise LaunchRefused("invalid input run id")
        resolved.append(VolumeSpec(name=f"input-run-{index}", type="bucket",
            source=settings.runs_bucket, mount_path=str(PurePosixPath(spec.workdir).parent / f"input-run-{index}"),
            revision=None, read_only=True, path=own_prefix(settings, input_run)))
    return resolved


def job_args(spec: JobSpec, settings: HubSettings, upload: Upload, run_id: str,
             input_runs: Sequence[str] = ()) -> list[str]:
    """Arguments after the entry: the spec's own, then every path and identity the job needs."""
    workdir = PurePosixPath(spec.workdir)
    own = PurePosixPath(spec.own_mount_path)
    if spec.kind == "aggregate":
        args = [*spec.args, "--out", str(own / "aggregate.json"), "--run-id", run_id]
        for index, _ in enumerate(input_runs):
            args.extend(["--input-run", str(workdir.parent / f"input-run-{index}")])
        return args
    if spec.kind != "plumbing":
        args = [*spec.args, "--arm", str(spec.arm), "--profile", str(spec.profile),
                "--run-id", run_id, "--flavor", spec.flavor, "--out", str(workdir / "output"),
                "--publish-to", str(own), "--bootstrap-record", str(workdir / bootstrap.RECORD_NAME),
                "--cgroup-root", str(spec.cgroup_root)]
        named = [f"{m.name}={m.mount_path}" for m in spec.mounts if m.name in arms.INPUT_NAMES]
        if spec.kind in arms.STAGES:
            named.append(f"reference={workdir / CODE_DIR / 'artifacts' / 'reference'}")
            args.extend(["--final", "--allow-test", str(spec.profile)] if spec.final else ["--dev"])
            args.extend(["--abort-after-projected-seconds", str(spec.abort_after_projected_seconds),
                         "--decode-timeout-seconds", str(spec.decode_timeout_seconds)])
            if "score" in spec.args:
                args.extend(["--data-layout", "hub", "--device", "cuda:0"])
            if spec.arm == "magnitude":
                args.extend(["--workers", str(spec.workers)])
                if spec.executor is not None:
                    args.extend(["--executor", spec.executor])
        for index, _ in enumerate(input_runs):
            named.append(f"input-run={workdir.parent / f'input-run-{index}'}")
        if named:
            args.extend(["--inputs", *named])
        return args
    (model,) = [mount for mount in spec.mounts if mount.type == "model"]
    if model.revision is None:
        raise LaunchRefused("the model mount has no revision")
    args = [
        *spec.args,
        "--run-id",
        run_id,
        "--flavor",
        spec.flavor,
        "--out",
        str(own / PLUMBING_OUT),
        "--own-prefix",
        str(own),
        "--code",
        str(workdir / CODE_DIR),
        "--bootstrap-record",
        str(workdir / bootstrap.RECORD_NAME),
        "--workdir",
        str(workdir),
        "--code-repo",
        settings.code_repo,
        "--hub-commit-sha",
        upload.hub_commit_sha,
        "--archive-sha256",
        upload.archive_sha256,
        "--source-sha",
        upload.source_sha,
        "--model-revision",
        model.revision,
    ]
    for mount in spec.mounts:
        revision = mount.revision if mount.revision is not None else NO_REVISION
        args.extend(["--readonly-mount", mount.name, mount.mount_path, revision])
    args.extend(["--cgroup-root", str(spec.cgroup_root)])
    return args


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def resolve(
    spec: JobSpec,
    settings: HubSettings,
    upload: Upload,
    run_id: str,
    bound: SpendBound,
    *,
    timeout_overridden: bool,
    args: Sequence[str],
    command: Sequence[str],
    env: dict[str, str],
    mounts: Sequence[VolumeSpec],
) -> dict[str, object]:
    """The resolved spec: identities, spend inputs, mounts and command digests; no secret."""
    lock_value = env[LOCK_VARIABLE]
    return {
        "format": RESOLVED_FORMAT,
        "run_id": run_id,
        "spec": spec.name,
        "kind": spec.kind,
        "state": None,
        "hf_job_id": None,
        "job_url": None,
        "utc_resolved": utc_now(),
        "code_repo": settings.code_repo,
        "runs_bucket": settings.runs_bucket,
        "hub_commit_sha": upload.hub_commit_sha,
        "source_sha": upload.source_sha,
        "archive_sha256": upload.archive_sha256,
        "lock_sha256": runtime.JOB_LOCK_SHA256,
        "bootstrap_lock_sha256": runtime.BOOTSTRAP_LOCK_SHA256,
        "image": runtime.IMAGE,
        "image_digest": runtime.IMAGE_DIGEST,
        "flavor": spec.flavor,
        "rate_microusd_per_minute": spec.rate_microusd_per_minute,
        "timeout_seconds": bound.timeout_seconds,
        "timeout_overridden": timeout_overridden,
        "attempts": 1,
        "spend_bound": asdict(bound),
        "workdir": spec.workdir,
        "entry": spec.entry,
        "args": list(args),
        "command_sha256": _sha256_text(json.dumps(list(command))),
        "command_chars": sum(len(part) for part in command),
        "command_longest_argument_chars": max(len(part) for part in command),
        "env": {name: value for name, value in sorted(env.items()) if name != LOCK_VARIABLE},
        "env_bootstrap_lock_chars": len(lock_value),
        "env_bootstrap_lock_value_sha256": _sha256_text(lock_value),
        "secret_names": [SECRET_NAME],
        "volumes": [asdict(mount) for mount in mounts],
        "prefixes": planned_prefixes(mounts),
    }


def read_token(path: Path) -> str:
    """The job token from ``path``, registered with :data:`REDACTOR` before it is returned.

    Neither the value nor a part of it is ever printed.
    """
    value = path.read_text(encoding="utf-8").strip()
    if not value or any(character.isspace() for character in value):
        raise LaunchRefused("token file must hold exactly one token")
    REDACTOR.add(value)
    return value


def _bucket_prefixes(mounts: Sequence[VolumeSpec]) -> list[tuple[str, str]]:
    return [
        (mount.source, mount.path.strip("/"))
        for mount in mounts
        if mount.type == "bucket" and mount.path is not None
    ]


def planned_prefixes(mounts: Sequence[VolumeSpec]) -> list[dict[str, object]]:
    """What :func:`ensure_prefixes` will check; ``had_file`` and ``created`` stay unknown."""
    return [
        {
            "bucket": bucket,
            "prefix": prefix,
            "keep": f"{prefix}/{KEEP_NAME}",
            "had_file": None,
            "created": None,
            "action": PREFIX_ACTION,
        }
        for bucket, prefix in _bucket_prefixes(mounts)
    ]


def prefix_has_file(hub: Any, bucket: str, prefix: str) -> bool:
    """Whether the bucket holds a file under ``<prefix>/`` (the listing filters by string prefix)."""
    for item in hub.list_bucket_tree(bucket, prefix=prefix, recursive=True):
        if item.type == "file" and str(item.path).startswith(prefix + "/"):
            return True
    return False


def ensure_prefixes(hub: Any, mounts: Sequence[VolumeSpec]) -> list[dict[str, object]]:
    """Give every empty bucket mount prefix a ``.keep`` file: a job cannot mount an empty prefix.

    Hub calls, with the launcher's own credential: ``list_bucket_tree(bucket, prefix=<prefix>,
    recursive=True)``, and for an empty prefix ``batch_bucket_files(bucket, add=[(b"",
    "<prefix>/.keep")])``.
    """
    results = planned_prefixes(mounts)
    for entry in results:
        bucket, prefix, keep = str(entry["bucket"]), str(entry["prefix"]), str(entry["keep"])
        had_file = prefix_has_file(hub, bucket, prefix)
        if not had_file:
            hub.batch_bucket_files(bucket, add=[(b"", keep)])
        entry["had_file"] = had_file
        entry["created"] = not had_file
    return results


def submit(
    hub: Any,
    *,
    command: list[str],
    env: dict[str, str],
    token: str,
    flavor: str,
    timeout_seconds: int,
    mounts: Sequence[VolumeSpec],
    ssh: bool = False,
) -> Any:
    """Call ``run_job`` with one attempt and ``HF_TOKEN`` as the only secret."""
    if SECRET_NAME in env:
        raise LaunchRefused(f"{SECRET_NAME} must be a secret, never a job variable")
    if token in json.dumps(command) or any(token in value for value in env.values()):
        raise LaunchRefused("the token value appears in the job command or variables")
    hub_volumes = [
        hub.Volume(
            type=mount.type,
            source=mount.source,
            mount_path=mount.mount_path,
            revision=mount.revision,
            read_only=mount.read_only,
            path=mount.path,
        )
        for mount in mounts
    ]
    return hub.run_job(
        image=runtime.IMAGE,
        command=command,
        env=env,
        secrets={SECRET_NAME: token},
        flavor=flavor,
        timeout=timeout_seconds,
        attempts=1,
        volumes=hub_volumes,
        ssh=ssh,
    )


def check_secret_names(names: Sequence[str]) -> None:
    if list(names) != [SECRET_NAME]:
        raise LaunchRefused("exactly one secret, HF_TOKEN, is allowed")


def check_hardware_price(hub: Any, spec: JobSpec) -> None:
    hardware = [item for item in hub.list_jobs_hardware() if item.name == spec.flavor]
    if (len(hardware) != 1 or hardware[0].unit_label != "minute"
            or hardware[0].unit_cost_micro_usd != PRICES.get(spec.flavor)
            or spec.rate_microusd_per_minute != PRICES.get(spec.flavor)):
        raise LaunchRefused("hardware price differs from DESIGN.md section 4")


def probe_remaining_cents(ledger_dir: Path) -> int:
    spent = sum(spend.charge_cents for spend in read_spends(ledger_dir)
                if read_job_record(job_record_path(ledger_dir, spend.run_id)).get("kind") == "probe")
    return PROBE_CAP_CENTS - spent


def check_probe_cap(ledger_dir: Path, maximum: int) -> None:
    if maximum > probe_remaining_cents(ledger_dir):
        raise LaunchRefused("maximum charge exceeds the remaining $3 probe cap")


def check_device_move(ledger_dir: Path, spec: JobSpec) -> None:
    if spec.flavor == "h200" and not any(
        row.get("flavor") == "h200" and row.get("approved") is True
        and (spec.profile != "qwen3-32b" or (
            row.get("parity_passed") is True and row.get("budget_rechecked") is True))
        for row in read_jsonl(ledger_dir / "device-moves.jsonl")
    ):
        raise LaunchRefused("h200 needs a recorded device move, parity check and budget recheck")


def ordinary_launch_refusal(ledger_dir: Path, spec_name: str, *, ignore: str | None = None) -> str | None:
    """Every earlier billed attempt of this spec needs a known outcome, and a failed one a good relaunch.

    A failure stops blocking only when its own relaunch ended well. A stage that failed twice keeps
    refusing: its relaunch did not end well, and ``check_relaunch`` allows no second one.
    """
    outcomes = {r.get("run_id"): r.get("outcome") for r in read_jsonl(ledger_dir / "outcomes.jsonl")}
    attempts = []
    for path in sorted((ledger_dir / JOBS_DIR).glob("*.json")):
        record = read_job_record(path)
        if (record.get("spec") != spec_name or record.get("state") == NOT_SUBMITTED
                or path.stem == ignore):
            continue
        outcome = outcomes.get(record.get("run_id"), record.get("outcome"))
        if outcome not in ("completed", "failed", "timeout", "cancelled", "probe-result"):
            return f"run {path.stem} has no known outcome; record its outcome before another launch"
        attempts.append((record.get("run_id"), record.get("relaunch_of"), outcome))
    resolved = {parent for _, parent, outcome in attempts
                if parent is not None and outcome in ("completed", "probe-result")}
    if any(outcome in ("failed", "timeout", "cancelled") and run_id not in resolved
           for run_id, _, outcome in attempts):
        return "failed stages require --relaunch-of and --ssh"
    return None


def check_relaunch(ledger_dir: Path, spec: JobSpec, relaunch_of: str | None, ssh: bool) -> None:
    if ssh and relaunch_of is None:
        raise LaunchRefused("--ssh requires --relaunch-of")
    if relaunch_of is None:
        reason = ordinary_launch_refusal(ledger_dir, spec.name)
        if reason is not None:
            raise LaunchRefused(reason)
        return
    if not ssh or _RUN_ID.fullmatch(relaunch_of) is None:
        raise LaunchRefused("a relaunch needs a valid --relaunch-of and --ssh")
    previous = read_job_record(job_record_path(ledger_dir, relaunch_of))
    previous_outcomes = [r for r in read_jsonl(ledger_dir / "outcomes.jsonl") if r.get("run_id") == relaunch_of]
    if spec.kind == "probe" and any(row.get("outcome") == "probe-result" for row in previous_outcomes):
        raise LaunchRefused("a probe result without agreement is not a relaunch case")
    failed = previous.get("outcome") in ("failed", "timeout", "cancelled") or (
        previous_outcomes and previous_outcomes[-1].get("outcome") in ("failed", "timeout", "cancelled"))
    if previous.get("spec") != spec.name or not failed or previous.get("relaunch_of") is not None:
        raise LaunchRefused("relaunch must name the first failed run of this spec")
    for path in sorted((ledger_dir / JOBS_DIR).glob("*.json")):
        record = read_job_record(path)
        if record.get("relaunch_of") == relaunch_of and record.get("state") != NOT_SUBMITTED:
            raise LaunchRefused("a stage may relaunch only once")


def input_verification_code(bindings: Sequence[tuple[str, dict[str, Any]]]) -> str:
    """Standard-library checks before stage 0; expectations come only from the local ledger."""
    checks = []
    for mount, binding in bindings:
        checks += [
            [str(PurePosixPath(mount) / arms.VALIDATION_SUMMARY), binding["summary_sha256"], 1_000_000],
            [str(PurePosixPath(mount) / arms.PACKAGE_DIR / "manifest.json"), binding["manifest_sha256"],
             binding["manifest_nbytes"]],
        ]
    return (
        "import hashlib, json, os\nfrom pathlib import Path\n"
        "os.environ.pop('HF_ENDPOINT', None)\n"
        f"for name, expected, limit in json.loads({json.dumps(checks)!r}):\n"
        "    path = Path(name)\n"
        "    if path.is_symlink() or any(p.is_symlink() for p in path.parents):\n"
        "        raise ValueError('input binding symlink')\n"
        "    with path.open('rb') as stream:\n"
        "        raw = stream.read(limit + 1)\n"
        "    if len(raw) > limit or hashlib.sha256(raw).hexdigest() != expected:\n"
        "        raise ValueError('input binding differs from launcher record')\n"
    )


def output_receipt_code(own: str, run_id: str, upload: Upload) -> str:
    """Emit only digest evidence to authenticated job logs after a successful publish.

    The bucket writer cannot rewrite this log through its bucket credential. Pull obtains the
    receipt by the job id in the trusted launcher record, never by a bucket-supplied job id.
    """
    config = {"own": own, "run_id": run_id, "format": OUTPUT_RECEIPT_FORMAT,
              "source_sha": upload.source_sha, "archive_sha256": upload.archive_sha256,
              "hub_commit_sha": upload.hub_commit_sha}
    return (
        "import hashlib, json\nfrom pathlib import Path\n"
        f"receipt_config = json.loads({json.dumps(config)!r})\n"
        "receipt_root = Path(receipt_config.pop('own'))\n"
        f"receipt_end = receipt_root / {arms.TERMINAL_FILE!r}\n"
        f"receipt_summary = receipt_root / {arms.VALIDATION_SUMMARY!r}\n"
        "if (receipt_end.is_file() and receipt_summary.is_file()\n"
        f"        and not (receipt_root / {arms.FAILURE_RECORD!r}).exists()):\n"
        "    with receipt_end.open('rb') as stream:\n"
        "        end_raw = stream.read(1000001)\n"
        "    if len(end_raw) > 1000000:\n"
        "        raise ValueError('output binding terminal size')\n"
        "    if json.loads(end_raw).get('ok') is True:\n"
        "        with receipt_summary.open('rb') as stream:\n"
        "            summary_raw = stream.read(1000001)\n"
        "        if len(summary_raw) > 1000000:\n"
        "            raise ValueError('output binding summary size')\n"
        "        summary_record = json.loads(summary_raw)\n"
        f"        with (receipt_root / {arms.PACKAGE_DIR!r} / 'manifest.json').open('rb') as stream:\n"
        "            manifest_raw = stream.read(8 * 1024 * 1024 + 1)\n"
        "        manifest_hash = hashlib.sha256(manifest_raw).hexdigest()\n"
        "        if (len(manifest_raw) > 8 * 1024 * 1024\n"
        "                or manifest_hash != summary_record['manifest_sha256']\n"
        "                or len(manifest_raw) != summary_record['manifest_nbytes']):\n"
        "            raise ValueError('output binding manifest differs')\n"
        "        receipt_config.update(summary_sha256=hashlib.sha256(summary_raw).hexdigest(),\n"
        "            manifest_sha256=manifest_hash, manifest_nbytes=len(manifest_raw),\n"
        "            validated_anchor=summary_record['validated_anchor'])\n"
        f"        print({OUTPUT_RECEIPT_PREFIX!r} + json.dumps(receipt_config, sort_keys=True), flush=True)\n"
    )


@dataclass(frozen=True)
class Preflight:
    """Everything checked before a ``RUN_ID`` exists."""

    settings: HubSettings
    spec: JobSpec
    upload: Upload
    timeout_seconds: int
    timeout_overridden: bool
    bound: SpendBound
    input_runs: tuple[str, ...] = ()
    input_bindings: tuple[dict[str, Any], ...] = ()
    overrides: dict[str, object] = field(default_factory=dict)
    relaunch_of: str | None = None
    ssh: bool = False


@dataclass(frozen=True)
class Plan:
    """One resolved launch: what is submitted and the record that describes it (no secret)."""

    run_id: str
    command: list[str]
    env: dict[str, str]
    mounts: list[VolumeSpec]
    flavor: str
    timeout_seconds: int
    rate_microusd_per_minute: int
    record: dict[str, object]


def preflight(
    spec_name: str,
    *,
    revision: str,
    ledger_dir: Path,
    timeout_seconds: int | None,
    jobs_file: Path = JOBS_FILE,
    input_runs: Sequence[str] = (),
    abort_after: int | None = None,
    executor: str | None = None,
    workers: int | None = None,
    relaunch_of: str | None = None,
    ssh: bool = False,
) -> Preflight:
    """The spec, the upload record, no blocking launch, and the spend bound."""
    settings, specs = load_jobs(jobs_file)
    if spec_name not in specs:
        raise LaunchRefused("unknown spec; jobs.toml holds: " + ", ".join(sorted(specs)))
    spec = specs[spec_name]
    overrides: dict[str, object] = {}
    moves = read_jsonl(ledger_dir / "device-moves.jsonl")
    if (spec.profile == "qwen3-32b" and spec.flavor == "rtx-pro-6000" and moves
            and moves[-1].get("flavor") == "h200" and moves[-1].get("active") is True):
        spec = replace(spec, flavor="h200", rate_microusd_per_minute=PRICES["h200"])
        overrides["device_move"] = "h200"
    if timeout_seconds is not None:
        overrides["timeout_seconds"] = timeout_seconds
        if type(timeout_seconds) is int and timeout_seconds > 1:
            if spec.kind in arms.STAGES:
                spec = replace(spec, decode_timeout_seconds=timeout_seconds // 2)
            elif spec.kind == "probe":
                # One configuration per paid probe job; keep one third for bootstrap and stop.
                args = list(spec.args)
                index = args.index("--configuration") + 1
                parts = args[index].split(":")
                parts[-1] = str(max(1, timeout_seconds * 2 // 3))
                args[index] = ":".join(parts)
                spec = replace(spec, args=tuple(args))
    if abort_after is not None:
        overrides["abort_after"] = abort_after
        spec = replace(spec, abort_after_projected_seconds=abort_after)
    if executor is not None:
        overrides["executor"] = executor
        spec = replace(spec, executor=executor)
    if workers is not None:
        overrides["workers"] = workers
        spec = replace(spec, workers=workers)
    if spec.kind not in arms.STAGES and any(v is not None for v in (abort_after, executor, workers)):
        raise LaunchRefused("abort, executor and workers overrides are for stage specs only")
    if spec.arm != "magnitude" and (executor is not None or workers is not None):
        raise LaunchRefused("executor and workers overrides require magnitude")
    upload = find_upload(ledger_dir, revision, settings.code_repo)
    timeout = spec.timeout_seconds if timeout_seconds is None else timeout_seconds
    if isinstance(timeout, bool) or timeout <= 0:
        raise LaunchRefused("--timeout must be a positive number of seconds")
    if spec.kind in arms.STAGES:
        check_stage_bounds(spec, timeout)
    if spec.kind == "probe":
        seconds = sum(float(spec.args[i + 1].rsplit(":", 1)[1])
                      for i, arg in enumerate(spec.args) if arg == "--configuration")
        if timeout <= seconds:
            raise LaunchRefused("probe job timeout must exceed its configuration bounds")
    check_device_move(ledger_dir, spec)
    if len(set(input_runs)) != len(input_runs) or (spec.kind != "aggregate" and len(input_runs) > 1):
        raise LaunchRefused("input runs must be distinct; only aggregate takes repeated input runs")
    if spec.requires_input and not input_runs:
        raise LaunchRefused("this spec requires --input-run")
    if input_runs and not spec.requires_input and spec.kind != "aggregate":
        raise LaunchRefused("this spec does not accept --input-run")
    bindings: list[dict[str, Any]] = []
    from cloudrun.launcher.pull import binding_path
    for input_run in input_runs:
        if _RUN_ID.fullmatch(input_run) is None:
            raise LaunchRefused("invalid input run id")
        producer = read_job_record(job_record_path(ledger_dir, input_run))
        if producer.get("runs_bucket") != settings.runs_bucket or producer.get("state") != SUBMITTED:
            raise LaunchRefused("input run has no submitted producer in the dedicated bucket")
        if spec.kind != "aggregate":
            binding = read_job_record(binding_path(ledger_dir, input_run))
            if any(binding.get(key) != expected for key, expected in (
                ("run_id", input_run), ("arm", spec.arm), ("profile", spec.profile),
                ("mode", spec.mode), ("archive_sha256", upload.archive_sha256),
                ("hf_job_id", producer.get("hf_job_id")))):
                raise LaunchRefused("input binding differs from the requested stage or producer")
            for key in ("summary_sha256", "manifest_sha256", "validated_anchor"):
                _field_hex(binding, key, _HEX64, "input binding")
            _field_count(binding, "manifest_nbytes", "input binding")
            receipt = binding.get("job_receipt")
            if not isinstance(receipt, dict) or any(receipt.get(key) != binding.get(key) for key in (
                "run_id", "summary_sha256", "manifest_sha256", "manifest_nbytes", "validated_anchor"
            )) or receipt.get("format") != OUTPUT_RECEIPT_FORMAT:
                raise LaunchRefused("input binding has no matching authenticated job receipt")
            bindings.append(binding)
    spends = read_spends(ledger_dir)
    refuse_unrecorded_launches(ledger_dir, spends)
    check_relaunch(ledger_dir, spec, relaunch_of, ssh)
    bound = spend_bound(
        spends,
        latest_credit(ledger_dir),
        timeout_seconds=timeout,
        rate_microusd_per_minute=spec.rate_microusd_per_minute,
    )
    check_spend(bound)
    if spec.kind == "probe":
        check_probe_cap(ledger_dir, bound.max_charge_cents)
    return Preflight(settings, spec, upload, timeout, timeout_seconds is not None, bound,
                     tuple(input_runs), tuple(bindings), overrides, relaunch_of, ssh)


def plan_job(
    checked: Preflight, *, repo_root: Path = REPO_ROOT, now: datetime | None = None
) -> Plan:
    """Allocate the ``RUN_ID`` and resolve the command, variables, mounts and record."""
    settings, spec, upload = checked.settings, checked.spec, checked.upload
    run_id = new_run_id(now)
    args = job_args(spec, settings, upload, run_id, checked.input_runs)
    command = bootstrap.job_command(
        settings.code_repo, workdir=spec.workdir, entry=spec.entry, args=args
    )
    bindings = [(str(PurePosixPath(spec.workdir).parent / f"input-run-{index}"), binding)
                for index, binding in enumerate(checked.input_bindings)]
    # The outer image interpreter checks read-only inputs and removes endpoint redirection before
    # any bootstrap import. The bootstrap program itself remains unchanged.
    command[3] = (input_verification_code(bindings) + f"try:\n    exec({command[3]!r})\nfinally:\n"
                  + textwrap.indent(output_receipt_code(spec.own_mount_path, run_id, upload), "    "))
    env = bootstrap.job_environment(
        repo_root,
        revision=upload.hub_commit_sha,
        archive_sha256=upload.archive_sha256,
        source_sha=upload.source_sha,
    )
    mounts = volumes(spec, settings, run_id, checked.input_runs)
    record = resolve(
        spec,
        settings,
        upload,
        run_id,
        checked.bound,
        timeout_overridden=checked.timeout_overridden,
        args=args,
        command=command,
        env=env,
        mounts=mounts,
    )
    record.update(arm=spec.arm, profile=spec.profile, mode=spec.mode, final=spec.final,
        abort_after_projected_seconds=spec.abort_after_projected_seconds,
        decode_timeout_seconds=spec.decode_timeout_seconds, executor=spec.executor,
        workers=spec.workers, input_runs=list(checked.input_runs),
        input_bindings=list(checked.input_bindings), overrides=checked.overrides,
        relaunch_of=checked.relaunch_of, ssh=checked.ssh,
        hf_job_id_policy="launcher mapping; not known before submission", hf_endpoint_policy="removed before bootstrap")
    check_secret_names([SECRET_NAME])
    return Plan(
        run_id=run_id,
        command=command,
        env=env,
        mounts=mounts,
        flavor=spec.flavor,
        timeout_seconds=checked.timeout_seconds,
        rate_microusd_per_minute=spec.rate_microusd_per_minute,
        record=record,
    )


def claim(ledger_dir: Path, plan: Plan) -> tuple[Path, dict[str, object]]:
    """Create the ``submitting`` record, then check the ledger again; refuse on any doubt.

    Two launches that both passed :func:`preflight` cannot both get here unrefused: each creates
    its record before it lists the others, so the later lister sees the earlier record. The spend
    bound is applied again after the record exists, so a credit or spend line appended since the
    preflight counts. A refused claim rewrites its record as ``not_submitted``. A ledger that
    became unreadable since the preflight raises instead and leaves the ``submitting`` record,
    which blocks (fail closed).
    """
    path = job_record_path(ledger_dir, plan.run_id)
    record: dict[str, object] = {
        **plan.record,
        "state": SUBMITTING,
        "utc_state": utc_now(),
        "launcher": current_identity(),
    }
    _create_record(path, record)
    spends = read_spends(ledger_dir)
    others = blocking_launches(ledger_dir, spends, ignore=plan.run_id)
    bound = spend_bound(
        spends,
        latest_credit(ledger_dir),
        timeout_seconds=plan.timeout_seconds,
        rate_microusd_per_minute=plan.rate_microusd_per_minute,
    )
    reason = None
    if others:
        reason = "another launch has no spend record yet: " + ", ".join(others)
    elif bound.max_charge_cents > bound.bound_cents:
        reason = (
            f"spend bound at claim: maximum charge {bound.max_charge_cents} cents exceeds the "
            f"remaining {bound.bound_cents} cents"
        )
    elif plan.record.get("kind") == "probe" and bound.max_charge_cents > probe_remaining_cents(ledger_dir):
        reason = "maximum charge exceeds the remaining $3 probe cap at claim"
    elif plan.record.get("relaunch_of") is not None and any(
        read_job_record(other).get("relaunch_of") == plan.record["relaunch_of"]
        and read_job_record(other).get("state") != NOT_SUBMITTED
        for other in (ledger_dir / JOBS_DIR).glob("*.json") if other.stem != plan.run_id
    ):
        reason = "a stage may relaunch only once (claim check)"
    elif plan.record.get("relaunch_of") is None:
        reason = ordinary_launch_refusal(ledger_dir, str(plan.record["spec"]), ignore=plan.run_id)
    if reason is not None:
        settled = {**record, "state": NOT_SUBMITTED, "utc_state": utc_now()}
        _replace_record(path, {**settled, "not_submitted_reason": reason})
        raise LaunchRefused(reason)
    return path, record


def confirm_claim(path: Path, record: dict[str, object]) -> None:
    """Immediately before ``run_job``: the record on disk must still be this launcher's claim.

    A claim released by :func:`reconcile_submission` (``not_submitted``) never submits. Nothing is
    written between this check and ``run_job``.
    """
    current = read_job_record(path)
    if current.get("state") != SUBMITTING or current.get("launcher") != record["launcher"]:
        raise LaunchRefused(
            "the job record is no longer this launcher's submitting claim; nothing was submitted"
        )


def record_submitted(path: Path, record: dict[str, object], job: Any) -> dict[str, object]:
    """Print the job id and URL, then replace the record with state ``submitted``.

    A job without an id or URL leaves the ``submitting`` record, which blocks until reconciled.
    """
    job_id, job_url = getattr(job, "id", None), getattr(job, "url", None)
    if not isinstance(job_id, str) or not job_id or not isinstance(job_url, str) or not job_url:
        raise LaunchRefused("run_job returned no job id or URL; reconcile the submitting record")
    print(job_id, flush=True)
    print(job_url, flush=True)
    submitted: dict[str, object] = {
        **record,
        "state": SUBMITTED,
        "hf_job_id": job_id,
        "job_url": job_url,
        "utc_state": utc_now(),
        "utc_submitted": utc_now(),
    }
    _replace_record(path, submitted)
    return submitted


def launch(
    spec_name: str,
    *,
    revision: str,
    ledger_dir: Path,
    token_file: Path | None,
    timeout_seconds: int | None = None,
    dry_run: bool = False,
    hub: Any = None,
    jobs_file: Path = JOBS_FILE,
    repo_root: Path = REPO_ROOT,
    now: datetime | None = None,
    input_runs: Sequence[str] = (),
    abort_after: int | None = None,
    executor: str | None = None,
    workers: int | None = None,
    relaunch_of: str | None = None,
    ssh: bool = False,
) -> dict[str, object]:
    """Preflight and plan; then print the plan (dry run) or claim, prepare, submit and record."""
    checked = preflight(
        spec_name,
        revision=revision,
        ledger_dir=ledger_dir,
        timeout_seconds=timeout_seconds,
        jobs_file=jobs_file,
        input_runs=input_runs, abort_after=abort_after, executor=executor, workers=workers,
        relaunch_of=relaunch_of, ssh=ssh,
    )
    plan = plan_job(checked, repo_root=repo_root, now=now)
    if dry_run:
        print(json.dumps(plan.record, indent=2, sort_keys=True), flush=True)
        return plan.record
    if hub is None:
        raise LaunchRefused("a real launch needs the huggingface_hub client (>= 1.8)")
    if token_file is None:
        raise LaunchRefused("--token-file is required unless --dry-run")
    token = read_token(token_file)
    check_hardware_price(hub, checked.spec)
    path, record = claim(ledger_dir, plan)
    # The prefix outcome enters the record with the submitted state: a write here could undo a
    # release made meanwhile, so the claim is only re-read before run_job.
    record = {**record, "prefixes": ensure_prefixes(hub, plan.mounts)}
    confirm_claim(path, record)
    job = submit(
        hub,
        command=plan.command,
        env=plan.env,
        token=token,
        flavor=plan.flavor,
        timeout_seconds=plan.timeout_seconds,
        mounts=plan.mounts,
        ssh=ssh,
    )
    return record_submitted(path, record, job)


def launcher_hub() -> Any:
    """The installed huggingface_hub, refused below the launcher version (``run_job`` volumes)."""
    if "HF_ENDPOINT" in os.environ:
        raise LaunchRefused("remove HF_ENDPOINT before using the production launcher")
    module = importlib.import_module("huggingface_hub")
    version = tuple(int(part) for part in str(module.__version__).split(".")[:2])
    if version < HUB_MIN_VERSION:
        raise LaunchRefused("huggingface_hub is below 1.8; use the launcher environment")
    return module


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m cloudrun.launcher.launch",
        description="Submit one jobs.toml spec under the spend bound (launcher only).",
    )
    parser.add_argument("spec", help="spec name in jobs.toml")
    parser.add_argument("--revision", required=True, help="Hub commit SHA from uploads.jsonl")
    parser.add_argument("--ledger-dir", type=Path, required=True, metavar="DIR")
    parser.add_argument("--token-file", type=Path, metavar="FILE", help="job token; not read by --dry-run")
    parser.add_argument("--timeout", type=int, metavar="SECONDS", help="override the spec timeout")
    parser.add_argument("--input-run", action="append", default=[], metavar="RUN_ID")
    parser.add_argument("--abort-after", type=int, metavar="SECONDS")
    parser.add_argument("--executor", choices=arms.EXECUTORS)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--relaunch-of", metavar="RUN_ID")
    parser.add_argument("--ssh", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="print the resolved spec; submit nothing")
    return parser


def main(argv: Sequence[str] | None = None, *, hub: Any = None, install_hooks: bool = True) -> int:
    """Install the secret-safe hooks first, then launch; 1 if any thread raised meanwhile.

    The ``atexit`` handler also turns a thread failure after ``main`` returned into exit 1.
    ``install_hooks=False`` exists for in-process tests, which must not replace the test runner's
    hooks; the hooks themselves are tested in a child process.
    """
    thread_failures = REDACTOR.thread_failures
    if install_hooks:
        REDACTOR.install()
        atexit.register(_exit_on_late_thread_failure, thread_failures)
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.dry_run and args.token_file is None:
        parser.error("--token-file is required unless --dry-run")
    client = hub if hub is not None or args.dry_run else launcher_hub()
    launch(
        args.spec,
        revision=args.revision,
        ledger_dir=args.ledger_dir,
        token_file=args.token_file,
        timeout_seconds=args.timeout,
        dry_run=args.dry_run,
        hub=client,
        input_runs=args.input_run, abort_after=args.abort_after, executor=args.executor,
        workers=args.workers, relaunch_of=args.relaunch_of, ssh=args.ssh,
    )
    if REDACTOR.thread_failures > thread_failures:
        return 1
    REDACTOR.main_succeeded = True
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
