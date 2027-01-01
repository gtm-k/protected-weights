"""Stage status lines (PLAN.md shared rules, "Status line").

Each stage prints one JSON line at start and one at end, prefixed ``CLOUDRUN-STATUS ``, and
appends both to ``<out>/status.jsonl``. Identity and provenance enter by argument; this module
never reads the environment. Error fields retain scalar identities, with no message. The end
line is written in a ``finally`` without handlers: an exception still produces ``ok: false``, and
the exception then propagates with its traceback. If resource measurement fails, the end line
is still written, with null resource fields, and ``ok`` still reports the stage's own work.
"""

from __future__ import annotations

import json
import os
import sys
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from cloudrun import arms

STATUS_PREFIX = "CLOUDRUN-STATUS "
MEASUREMENT_NO_RESULT = "CLOUDRUN-MEASUREMENT no result"
STATUS_FILE = arms.STATUS_FILE

IDENTITY_FIELDS = ("stage", "arm", "profile", "mode", "run_id", "hf_job_id")
TIMING_FIELDS = ("utc_start", "utc_end", "ok")
RESOURCE_FIELDS = (
    "bytes_written",
    "process_peak_rss_bytes",
    "peak_cuda_bytes",
    "scratch_disk_bytes",
)
PROVENANCE_FIELDS = (
    "source_sha",
    "archive_sha256",
    "hub_commit_sha",
    "lock_sha256",
    "image_digest",
    "model_revision",
    "device",
    "flavor",
)
ERROR_FIELDS = ("error_type", "error_code", "error_check", "error_tensor", "refusal_id")
FIELDS = IDENTITY_FIELDS + TIMING_FIELDS + RESOURCE_FIELDS + PROVENANCE_FIELDS + ERROR_FIELDS


@dataclass(frozen=True)
class StageIdentity:
    stage: str
    arm: str | None
    profile: str | None
    mode: str | None
    run_id: str | None
    hf_job_id: str | None = None


@dataclass(frozen=True)
class Provenance:
    source_sha: str | None
    archive_sha256: str | None
    hub_commit_sha: str | None
    lock_sha256: str | None
    image_digest: str | None
    model_revision: str | None
    device: str | None
    flavor: str | None


@dataclass(frozen=True)
class Resources:
    """Resource figures for the end line. ``None`` means not measured by this stage.

    ``process_peak_rss_bytes`` counts the process plus its children.
    """

    bytes_written: int | None = None
    process_peak_rss_bytes: int | None = None
    peak_cuda_bytes: int | None = None
    scratch_disk_bytes: int | None = None


Meter = Callable[[], Resources]


@dataclass
class _Scope:
    out: Path
    identity: StageIdentity
    provenance: Provenance
    end_writer: Callable[[dict[str, object]], None] | None = None
    records: list[dict[str, object]] = field(default_factory=list)
    refusal: Callable[[], str | None] | None = None


_ACTIVE: ContextVar[_Scope | None] = ContextVar("cloudrun_status", default=None)


def update_provenance(provenance: Provenance) -> None:
    """Attach verified bootstrap identities after preparation, before the first stage runs."""
    scope = _ACTIVE.get()
    if scope is not None:
        scope.provenance = provenance


def set_end_writer(writer: Callable[[dict[str, object]], None]) -> None:
    """Publish a terminal record inside finalization, before the local end line is committed."""
    scope = _ACTIVE.get()
    if scope is None:
        raise RuntimeError("terminal writer needs an active stage")
    scope.end_writer = writer


def set_refusal_provider(provider: Callable[[], str | None]) -> None:
    scope = _ACTIVE.get()
    if scope is None:
        raise RuntimeError("refusal provider needs an active stage")
    scope.refusal = provider


def _save_end(scope: _Scope, record: dict[str, object]) -> None:
    active_error = sys.exception()
    scope.records.append(record.copy())
    try:
        emit(scope.out, record)
    finally:
        # The original work/terminal exception owns this outcome even when the journal fails.
        # Raising the same object preserves its type, identity and original traceback frames.
        if active_error is not None:
            raise active_error


def _emit_end(scope: _Scope, record: dict[str, object]) -> None:
    if record["ok"] is not True or scope.end_writer is None:
        _save_end(scope, record)
        return
    written = False
    try:
        scope.end_writer(record)
        written = True
    finally:
        if not written:
            record.update(ok=False, utc_end=utc_now(), **error_fields(sys.exception()))
        _save_end(scope, record)


def error_fields(error: BaseException | None) -> dict[str, object]:
    """Safe scalar identity only. Never serialize an exception message or representation."""
    fields: dict[str, object] = dict.fromkeys(ERROR_FIELDS)
    if error is not None:
        fields["error_type"] = type(error).__name__
        fields["refusal_id"] = getattr(error, "refusal_id", None)
        if type(error).__name__ == "HF32Error":
            fields.update(error_code=getattr(getattr(error, "code", None), "value", None),
                          error_check=getattr(getattr(error, "check", None), "value", None),
                          error_tensor=getattr(error, "tensor_name", None))
        elif type(error).__name__ == "PilotError":
            code = getattr(error, "code", None)
            section = getattr(error, "section", None)
            fields.update(error_code=getattr(code, "value", code),
                          error_check=getattr(section, "value", section))
    return fields


def utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def status_record(
    identity: StageIdentity,
    provenance: Provenance,
    *,
    utc_start: str,
    utc_end: str | None,
    ok: bool | None,
    resources: Resources,
    error: BaseException | None = None,
) -> dict[str, object]:
    values: dict[str, object] = {
        **asdict(identity),
        "utc_start": utc_start,
        "utc_end": utc_end,
        "ok": ok,
        **asdict(resources),
        **asdict(provenance),
        **error_fields(error),
    }
    return {name: values[name] for name in FIELDS}


def emit(out_dir: Path, record: dict[str, object]) -> None:
    """Print one status line and append it to ``<out_dir>/status.jsonl``."""
    line = json.dumps(record, separators=(",", ":"), ensure_ascii=True)
    print(STATUS_PREFIX + line, flush=True)
    with (out_dir / STATUS_FILE).open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(line + "\n")


def bytes_under(out_dir: Path) -> int:
    """Total size of the regular files under ``out_dir``, ``status.jsonl`` excluded."""
    total = 0
    for directory, _, filenames in os.walk(out_dir):
        for name in filenames:
            path = Path(directory) / name
            if path == out_dir / STATUS_FILE or path.is_symlink():
                continue
            total += path.stat().st_size
    return total


def _measure_when_released(
    release: threading.Event, measure: Meter, result: list[Resources]
) -> None:
    """Helper-thread body: wait until the stage ends, then measure once."""
    release.wait()
    result.append(measure())


@contextmanager
def stage_status(
    out_dir: Path,
    identity: StageIdentity,
    provenance: Provenance,
    meter: Meter | None = None,
    *, records: list[dict[str, object]] | None = None,
) -> Iterator[None]:
    """Write the start line, run the body, and write the end line in a ``finally``.

    The measurement helper thread starts before the body and waits; the ``finally`` only releases
    and joins it, so it allocates no thread. If the helper cannot start, that error is the stage's
    own error: the body never runs and the end line has ``ok: false``. A raising measurement never
    replaces the stage's outcome or exception: Python's thread excepthook prints its traceback
    unchanged (a ``SystemExit`` there is silent) and cloudrun catches nothing. Whenever the helper
    produces no result, the resource fields are null and one fixed line,
    ``CLOUDRUN-MEASUREMENT no result``, goes to stderr.
    """
    active = _ACTIVE.get()
    if active is not None and active.out == out_dir and active.identity.stage == identity.stage:
        # CLI preparation already opened this first stage. Its original context owns the pair.
        active.provenance = provenance
        yield
        return
    scope = _Scope(out_dir, identity, provenance)
    if records is not None:
        scope.records = records
    out_dir.mkdir(parents=True, exist_ok=True)
    measure: Meter = (
        meter if meter is not None else lambda: Resources(bytes_written=bytes_under(out_dir))
    )
    release = threading.Event()
    result: list[Resources] = []
    worker = threading.Thread(
        target=_measure_when_released,
        args=(release, measure, result),
        name="cloudrun-status-measure",
        daemon=True,
    )
    utc_start = utc_now()
    start = status_record(
            identity,
            provenance,
            utc_start=utc_start,
            utc_end=None,
            ok=None,
            resources=Resources(),
        )
    scope.records.append(start)
    emit(out_dir, start)
    ok = False
    token = _ACTIVE.set(scope)
    try:
        worker.start()
        yield
        ok = True
    finally:
        error = None if ok else sys.exception()
        _ACTIVE.reset(token)
        release.set()
        if worker.is_alive():
            worker.join()
        if not result:
            print(MEASUREMENT_NO_RESULT, file=sys.stderr, flush=True)
        end = status_record(
                identity,
                scope.provenance,
                utc_start=utc_start,
                utc_end=utc_now(),
                ok=ok,
                resources=result[0] if result else Resources(),
                error=error,
            )
        refusal = scope.refusal() if scope.refusal is not None else None
        if refusal is not None:
            end.update(ok=False, refusal_id=refusal)
        _emit_end(scope, end)


def provenance_from_record(
    record: dict[str, object],
    *,
    model_revision: str | None,
    device: str | None,
    flavor: str | None,
) -> Provenance:
    """Build provenance from a bootstrap record (``bootstrap.json``) the bootstrap verified."""

    def text(name: str) -> str | None:
        value = record[name]
        if value is not None and not isinstance(value, str):
            raise TypeError(f"bootstrap record field {name} is not a string or null")
        return value

    return Provenance(
        source_sha=text("source_sha"),
        archive_sha256=text("archive_sha256"),
        hub_commit_sha=text("hub_commit_sha"),
        lock_sha256=text("lock_sha256"),
        image_digest=text("image_digest"),
        model_revision=model_revision,
        device=device,
        flavor=flavor,
    )
