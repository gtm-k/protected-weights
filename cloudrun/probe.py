"""``python -m cloudrun probe``: timed per-tensor Magnitude encode and validate (PLAN.md P6).

The probe times ``hf32_codec._encode_tensor`` and ``_validate_tensor`` through ``hf32_codec._run``
on a probe-local ``SourceManifest`` slice of named tensors. It never calls ``encode_magnitude``,
``validate_magnitude`` or ``_fold`` and never writes a package: its payloads go to
``<out>/probe-work/`` (no ``manifest.json``), which is deleted after each configuration. P7's
local probe and P8b's 32B probe both use it.

Configurations (``--configuration EXECUTOR:WORKERS:SECONDS``) run one at a time, in the order
given, each in its own spawned process with its own time limit. Each one runs, as separate ``_run``
calls: encode of the shared tensors, validate of the shared tensors, encode of its extra tensors,
validate of its extra tensors. A configuration stopped by its limit kills its pool and is
recorded as ``truncated`` with what it measured.

Timing: a module-level wrapper (``timed``) records each task's start and end inside the worker,
around the task body only. With the process executor, the worker's descriptor work in
``_in_child`` (and any per-worker source audit) happens before the task body, so per-tensor
seconds exclude pool warm-up; warm-up is recorded separately per ``_run`` (pool start to the first
task start, overall and per worker process).

Recorded per configuration: per-layer worker seconds per million weights for encode and validate,
wall seconds per million weights (first task start to last task end of each ``_run``), peak RSS
of the configuration's process tree, scratch use (filesystem bytes used above the start), and every
tensor's output SHA-256 (payload file and decoded words). ``compare_executors`` compares the
shared tensors' hashes of every configuration that finished all of them, truncated or not, and
refuses any difference or fewer than ``SHARED_COUNT`` shared tensors; a configuration truncated
before finishing them is excluded from the comparison and from cost selection, and a truncated
one is never a cost candidate. The result goes to ``<out>/probe.json``.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import multiprocessing
import os
import re
import shutil
import sys
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any, cast

from cloudrun import arms, inputs, runtime, status, watchdog
from cloudrun.publish import (
    FailurePublisher,
    check_output_separation,
    publish_terminal,
)
from cloudrun.publish import (
    publish as publish_outputs,
)
from quantlab import hf32_contract as C
from quantlab.hf32_contract import Arm, Profile, profile_named
from quantlab.hf32_source import SourceManifest, SourceTensor, load_input_pins

FORMAT = "cloudrun-probe-v1"
SHARED_COUNT = 4
WORK_DIR = "probe-work"
POLL_SECONDS = 1.0
TRUNCATED_EXIT_CODE = 4
COMPLETE, TRUNCATED, FAILED = "complete", "truncated", "failed"
ABORTED_RSS = "aborted-rss"
_LAYER = re.compile(r"^model\.layers\.(\d+)\.")
MILLION = 1_000_000


class ProbeRefused(Exception):
    """The probe's request or the configurations' shared-tensor hashes break a probe rule."""

    refusal_id = "probe-refused"


class ProbeFailed(Exception):
    """A configuration ended with an error (not a truncation); ``probe.json`` holds the record."""

    refusal_id = "probe-failed"

    def __init__(self, message: str, *, refusal_id: str | None = None) -> None:
        if refusal_id is not None:
            self.refusal_id = refusal_id
        super().__init__(message)


@dataclass(frozen=True)
class Configuration:
    executor: str
    workers: int
    timeout_seconds: float

    @property
    def label(self) -> str:
        return f"{self.executor}:{self.workers}"


def atomic_record(path: Path, record: Mapping[str, object]) -> None:
    """Commit complete JSON on job-local disk. Readers ignore every .tmp file."""
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("xb") as handle:
        handle.write(C.canonical_json(dict(record)))
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


@contextmanager
def evidence_status(out: Path, identity: status.StageIdentity, provenance: status.Provenance,
                    publish_to: Path | None) -> Iterator[None]:
    if publish_to is not None:
        check_output_separation(out, publish_to)
    publisher: FailurePublisher | None = None
    records: list[dict[str, object]] = []
    complete = False
    try:
        with status.stage_status(out, identity, provenance, records=records):
            if publish_to is not None:
                publisher = FailurePublisher(out, publish_to, run_id=identity.run_id, records=records)
                publisher.start()
            yield
            if publish_to is not None:
                publish_outputs(out, publish_to, run_id=identity.run_id,
                                names=(arms.STATUS_FILE, arms.PROBE_FILE))
                status.set_end_writer(lambda end: publish_terminal(out, publish_to, record=end))
        complete = True
    finally:
        if publisher is not None:
            publisher.finish(not complete and sys.exception() is not None)


def parse_configuration(text: str) -> Configuration:
    executor, _, rest = text.partition(":")
    workers, _, seconds = rest.partition(":")
    if executor not in arms.EXECUTORS or not workers.isdigit() or not seconds:
        raise ProbeRefused(f"--configuration takes EXECUTOR:WORKERS:SECONDS, not {text!r}")
    count, limit = int(workers), float(seconds)
    if not 1 <= count <= arms.MAX_WORKERS or not 0 < limit < float("inf"):
        raise ProbeRefused(f"--configuration out of range: {text!r}")
    return Configuration(executor, count, limit)


def probe_slice(source: SourceManifest, names: Sequence[str]) -> SourceManifest:
    """A probe-local slice: the named tensors (in name order) with the source's snapshot,
    revision, file records and state anchor. Names must be distinct and in the source."""
    if len(set(names)) != len(names):
        raise ProbeRefused("a tensor is named twice")
    known = {tensor.name for tensor in source.tensors}
    unknown = sorted(set(names) - known)
    if unknown:
        raise ProbeRefused("tensors not in the source: " + ", ".join(unknown))
    wanted = set(names)
    tensors = tuple(tensor for tensor in source.tensors if tensor.name in wanted)
    return SourceManifest(source.snapshot, source.revision, source.files, tensors,
                          source.state_anchor)


def stratified_targets(profile: Profile, exclude: Sequence[str] = ()) -> list[str]:
    """Target tensors by depth: layers 0, L/4, L/2, 3L/4, L-1, then their neighbours outward."""
    layers = profile.num_hidden_layers
    anchors = sorted({0, layers // 4, layers // 2, 3 * layers // 4, layers - 1})
    order: list[int] = []
    for distance in range(layers):
        for anchor in anchors:
            for layer in (anchor - distance, anchor + distance):
                if 0 <= layer < layers and layer not in order:
                    order.append(layer)
    targets = [name for name, spec in profile.tensor_specs().items() if spec.role is not None]
    skip = set(exclude)
    return [
        name
        for layer in order
        for name in targets
        if name.startswith(f"model.layers.{layer}.") and name not in skip
    ]


# --------------------------------------------------------------------------- worker side


def timed(task: Callable[..., None], timings: Path, phase: str, payloads: Path, scratch: Path,
          index: int, tensor: SourceTensor, *extra: object) -> None:
    """Run one task and write its timing record; module-level, so spawned workers import it."""
    start_wall, start = time.time(), time.perf_counter()
    task(index, tensor, *extra)
    seconds = time.perf_counter() - start
    record: dict[str, object] = {
        "phase": phase,
        "name": tensor.name,
        "index": index,
        "pid": os.getpid(),
        "start_wall": start_wall,
        "end_wall": time.time(),
        "seconds": seconds,
        "numel": C.TensorSpec(tensor.shape, tensor.role).numel,
        "role": tensor.role,
    }
    if phase.startswith("encode"):
        payload = payloads / f"tensors/{index:03d}.safetensors"
        record["payload_sha256"] = hashlib.sha256(payload.read_bytes()).hexdigest()
        entry = json.loads((scratch / f"{index:03d}.json").read_bytes())
        record["decoded_sha256"] = entry["decoded_sha256"]
    atomic_record(timings / f"{phase}-{index:03d}.json", record)


def _expire(work: Path) -> None:
    """The configuration's time limit: mark it, kill its pool, end its process."""
    (work / "truncated").write_text("", encoding="utf-8")
    watchdog.kill_children()
    os._exit(TRUNCATED_EXIT_CODE)


def configuration_child(
    configuration: Configuration,
    profile: Profile,
    pins: object,
    shared: SourceManifest,
    extra: SourceManifest | None,
    work: Path,
    untouched: SourceManifest | None = None,
    errors: Connection | None = None,
    start_signal: Any = None,
) -> None:
    """Body of one configuration's process: four timed ``_run`` calls under its time limit."""
    if start_signal is not None:
        start_signal.wait()
    limit = threading.Timer(configuration.timeout_seconds, _expire, args=(work,))
    limit.daemon = True
    limit.start()
    try:
        configuration_body(configuration, profile, pins, shared, extra, work, untouched)
    finally:
        limit.cancel()
        error = sys.exception()
        if errors is not None:
            errors.send(error)
            errors.close()
        # Transmission is independent of job-local disk failure. Preserve the work error too.
        try:
            atomic_record(work / "child-result.json", status.error_fields(error))
        finally:
            if error is not None:
                raise error


def configuration_body(configuration: Configuration, profile: Profile, pins: object,
                       shared: SourceManifest, extra: SourceManifest | None, work: Path,
                       untouched: SourceManifest | None) -> None:
    from quantlab import hf32_codec

    order = 0
    for part, source in (("shared", shared), ("extra", extra), ("copy", untouched)):
        if source is None or not source.tensors:
            continue
        payloads, timings = work / part / "payloads", work / part / "timings"
        (payloads / "tensors").mkdir(parents=True)
        timings.mkdir()
        for phase in ("encode", "validate"):
            scratch = work / part / f"{phase}-scratch"
            scratch.mkdir()
            body = hf32_codec._encode_tensor if phase == "encode" else hf32_codec._validate_tensor
            task = functools.partial(
                timed,
                functools.partial(body, package=payloads, scratch=scratch),
                timings,
                f"{phase}-{part}",
                payloads,
                scratch,
            )
            entries = None
            if phase == "validate":
                files = {f"tensors/{i:03d}.safetensors" for i in range(len(source.tensors))}
                encoded = work / part / "encode-scratch"
                entries = [
                    C.parse_tensor_entry(
                        json.loads((encoded / f"{i:03d}.json").read_bytes()),
                        arm=Arm.MAGNITUDE,
                        files=files,
                    )
                    for i in range(len(source.tensors))
                ]
            started = time.time()
            atomic_record(work / f"run-{order:02d}-{phase}-{part}.json",
                          {"phase": f"{phase}-{part}", "start_wall": started})
            order += 1
            hf32_codec._run(
                source,
                configuration.workers,
                task,
                None,
                executor=configuration.executor,
                profile=profile,
                pins=pins,
                entries=entries,
            )
    (work / "complete").write_text("", encoding="utf-8")


# --------------------------------------------------------------------------- parent side


def process_members(root: int) -> list[Any]:
    """A parent-map snapshot tolerates processes that have already ended."""
    import psutil  # type: ignore[import-untyped]  # The pinned job runtime has no psutil stubs.

    processes = list(psutil.process_iter(["pid", "ppid"], ad_value=None))
    wanted = {root}
    previous = 0
    while len(wanted) != previous:
        previous = len(wanted)
        wanted.update(p.pid for p in processes if p.info.get("ppid") in wanted)
    return [p for p in processes if p.pid in wanted]


def sample_rss(root: int, pool: ThreadPoolExecutor, deadline: float) -> int | None:
    """Use the watchdog's tree sampler; an ended process is a missing sample, without a race warning."""
    import psutil

    result: list[int] = []
    future = pool.submit(watchdog._tree_rss_into, root, result)
    error = future.exception(timeout=max(0.0, deadline - time.perf_counter()))
    if error is not None and not isinstance(error, psutil.NoSuchProcess):
        raise error
    return result[0] if result else None


def members_where(check: Callable[[Any], bool], members: Sequence[Any]) -> list[Any]:
    """The members for which ``check`` holds. A future retains each helper error, so a member
    that ended (``NoSuchProcess``) fails the check without a handler in this module; every
    other error propagates."""
    import psutil

    with ThreadPoolExecutor(max_workers=1) as helper:
        checks = [(member, helper.submit(check, member)) for member in members]
    found = []
    for member, future in checks:
        error = future.exception()
        if error is not None and not isinstance(error, psutil.NoSuchProcess):
            raise error
        if error is None and future.result():
            found.append(member)
    return found


def stop_process_tree(root: int, *, timeout: float, known: Sequence[Any] = ()) -> None:
    """Signal the whole configuration tree, then wait once with a shared deadline."""
    import psutil

    members = {p.pid: p for p in (*known, *process_members(root))}
    if not members:
        return
    def kill(member: Any) -> None:
        if member.is_running():
            member.kill()
    deadline = time.monotonic() + timeout
    pool = ThreadPoolExecutor(max_workers=len(members))
    futures = [pool.submit(kill, p) for p in members.values()]
    done, pending = wait(futures, timeout=max(0.0, deadline - time.monotonic()))
    pool.shutdown(wait=False, cancel_futures=True)
    for future in done:
        error = future.exception()
        if error is not None and not isinstance(error, psutil.NoSuchProcess):
            raise error
    # The caller owns the root's multiprocessing sentinel or Popen handle. On Linux,
    # psutil waiting on a direct child can reap it before that owner's waitpid.
    waitable = members_where(lambda p: p.pid != root and p.ppid() != os.getpid(),
                             list(members.values()))
    _, alive = psutil.wait_procs(waitable, timeout=max(0.0, deadline-time.monotonic()))
    running = members_where(lambda p: p.is_running() and p.status() != psutil.STATUS_ZOMBIE,
                            alive)
    if pending or running:
        raise ProbeFailed("configuration process tree did not stop within the grace budget")


def run_configuration(
    configuration: Configuration, profile: Profile, pins: object, shared: SourceManifest,
    extra: SourceManifest | None, work: Path, *, grace_seconds: float = watchdog.GRACE_SECONDS,
    untouched: SourceManifest | None = None, cgroup_root: Path | None = None,
    errors: list[BaseException] | None = None,
) -> dict[str, object]:
    """Run, monitor and completely stop one tree before reading its committed records."""
    from multiprocessing.connection import wait as wait_for_exit

    work.mkdir(parents=True, exist_ok=False)
    disk_start = watchdog.used_disk(work)
    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    start_signal = context.Event()
    process = context.Process(target=configuration_child,
        args=(configuration, profile, pins, shared, extra, work, untouched, sender, start_signal),
        name=f"cloudrun-probe-{configuration.label}")
    begin = time.perf_counter()
    _, ram, memory_source, usage_path = watchdog.memory_budget(cgroup_root)
    process.start()
    peak_rss: int | None = None
    peak_compared: int | None = None
    peak_scratch = 0
    members: dict[int, Any] = {}
    deadline = begin + configuration.timeout_seconds + grace_seconds
    aborted = False
    sampler = ThreadPoolExecutor(max_workers=1)
    try:
        while not wait_for_exit([process.sentinel], timeout=0) and time.perf_counter() < deadline:
            rss = sample_rss(cast(int, process.pid), sampler, deadline)
            if rss is not None:
                peak_rss = rss if peak_rss is None else max(peak_rss, rss)
            memory = watchdog.memory_sample(usage_path, rss)
            usage = memory.compared_memory_bytes
            if usage is not None:
                peak_compared = usage if peak_compared is None else max(peak_compared, usage)
            if usage is not None and usage > watchdog.RSS_FRACTION * ram:
                aborted = True
                break
            # A short configuration cannot finish before its first memory sample.
            start_signal.set()
            members.update({p.pid: p for p in process_members(cast(int, process.pid))})
            peak_scratch = max(peak_scratch, watchdog.used_disk(work) - disk_start)
            process.join(POLL_SECONDS)
        if not wait_for_exit([process.sentinel], timeout=0) and not aborted:
            (work / "truncated").write_text("", encoding="utf-8")
        stop_process_tree(cast(int, process.pid), timeout=grace_seconds, known=list(members.values()))
        if not wait_for_exit([process.sentinel], timeout=grace_seconds):
            raise ProbeFailed("configuration process did not stop within the grace budget")
        process.join(0)
        # The parent's sender remains open until after poll, avoiding an empty-pipe EOF.
        child_error = receiver.recv() if receiver.poll() else None
        if child_error is not None and errors is not None:
            errors.append(child_error)
        if aborted:
            outcome = ABORTED_RSS
        elif (work / "complete").exists() and process.exitcode == 0:
            outcome = COMPLETE
        elif (work / "truncated").exists():
            outcome = TRUNCATED
        else:
            outcome = FAILED
        record = summarize(work, configuration, outcome, shared)
        error_path = work / "child-result.json"
        record.update(error_fields=(status.error_fields(child_error) if child_error is not None else
                                    json.loads(error_path.read_bytes()) if error_path.is_file()
                                    else status.error_fields(None)),
            exit_code=process.exitcode, elapsed_seconds=time.perf_counter() - begin,
            peak_rss_bytes=peak_rss, peak_compared_memory_bytes=peak_compared, scratch_bytes=peak_scratch,
            effective_ram_bytes=ram, memory_source=memory_source)
        return record
    finally:
        sampler.shutdown(wait=False, cancel_futures=True)
        if not wait_for_exit([process.sentinel], timeout=0):
            stop_process_tree(cast(int, process.pid), timeout=grace_seconds,
                              known=list(members.values()))
            if wait_for_exit([process.sentinel], timeout=grace_seconds):
                process.join(0)
        sender.close()
        receiver.close()


def _timing_records(work: Path) -> list[dict[str, object]]:
    found = []
    for part in ("shared", "extra", "copy"):
        folder = work / part / "timings"
        if folder.is_dir():
            found += [json.loads(path.read_bytes()) for path in sorted(folder.glob("*.json"))]
    return found


def _per_million(seconds: float, numel: int) -> float | None:
    return seconds / numel * MILLION if numel else None


def summarize(work: Path, configuration: Configuration, outcome: str,
              shared: SourceManifest) -> dict[str, object]:
    """Per-layer cost, warm-up and per-tensor hashes, from what the configuration wrote."""
    records = _timing_records(work)
    runs = [json.loads(path.read_bytes()) for path in sorted(work.glob("run-*.json"))]
    per_layer: dict[str, dict[str, dict[str, float]]] = {"encode": {}, "validate": {}}
    wall: dict[str, dict[str, float]] = {"encode": {"seconds": 0.0, "numel": 0},
                                         "validate": {"seconds": 0.0, "numel": 0}}
    warmup: list[dict[str, object]] = []
    for run in runs:
        phase = cast(str, run["phase"])
        mine = [r for r in records if r["phase"] == phase]
        kind = phase.split("-")[0]
        if mine and not phase.endswith("-copy"):
            first = min(cast(float, r["start_wall"]) for r in mine)
            last = max(cast(float, r["end_wall"]) for r in mine)
            wall[kind]["seconds"] += last - first
            wall[kind]["numel"] += sum(cast(int, r["numel"]) for r in mine if r["role"])
            workers: dict[str, float] = {}
            for r in mine:
                pid = str(r["pid"])
                workers[pid] = min(workers.get(pid, float("inf")), cast(float, r["start_wall"]))
            start = cast(float, run["start_wall"])
            warmup.append({
                "phase": phase,
                "pool_to_first_task_seconds": first - start,
                "per_worker_seconds": {pid: value - start for pid, value in sorted(workers.items())},
            })
        for r in mine:
            if not r["role"]:
                continue
            match = _LAYER.match(cast(str, r["name"]))
            layer = match.group(1) if match else "other"
            cell = per_layer[kind].setdefault(layer, {"seconds": 0.0, "numel": 0})
            cell["seconds"] += cast(float, r["seconds"])
            cell["numel"] += cast(int, r["numel"])
    shared_names = {tensor.name for tensor in shared.tensors}
    tensors = sorted(
        (
            {key: r[key] for key in ("name", "seconds", "numel", "payload_sha256",
                                     "decoded_sha256") if key in r}
            for r in records if str(r["phase"]).startswith("encode") and r["role"]
        ),
        key=lambda row: str(row["name"]),
    )
    return {
        "label": configuration.label,
        "configuration": asdict(configuration),
        "status": outcome,
        "shared_hashes": {
            str(row["name"]): {"payload_sha256": row["payload_sha256"],
                               "decoded_sha256": row["decoded_sha256"]}
            for row in tensors if row["name"] in shared_names
        },
        "tensors": tensors,
        "untouched_copy": [
            {"name": r["name"], "seconds": r["seconds"], "numel": r["numel"]}
            for r in records if str(r["phase"]).startswith("encode") and not r["role"]
        ],
        "worker_seconds_per_million": {
            kind: {
                layer: _per_million(cell["seconds"], int(cell["numel"]))
                for layer, cell in sorted(layers.items(), key=lambda item: item[0])
            }
            for kind, layers in per_layer.items()
        },
        "wall_seconds_per_million": {
            kind: _per_million(cell["seconds"], int(cell["numel"])) for kind, cell in wall.items()
        },
        "warmup": warmup,
    }


def compare_executors(records: Sequence[Mapping[str, object]],
                      shared: Sequence[str]) -> dict[str, object]:
    """Compare the shared-tensor hashes of every configuration that finished all of them.

    Refuses fewer than ``SHARED_COUNT`` distinct shared tensors and any differing hash. A
    configuration that did not finish them is excluded from the comparison and from cost
    selection; a truncated one that did is compared but is never a cost candidate.
    """
    if len(shared) < SHARED_COUNT or len(set(shared)) != len(shared):
        raise ProbeRefused(f"the probe needs at least {SHARED_COUNT} distinct shared tensors")
    finished = [
        record for record in records
        if all(name in cast(Mapping[str, object], record["shared_hashes"]) for name in shared)
    ]
    reference: dict[str, object] | None = None
    for record in finished:
        hashes = {name: cast(Mapping[str, object], record["shared_hashes"])[name]
                  for name in shared}
        if reference is None:
            reference = hashes
        elif hashes != reference:
            raise ProbeRefused(f"shared-tensor hashes differ in configuration {record['label']}")
    return {
        "shared": list(shared),
        "compared": [record["label"] for record in finished],
        "excluded": [record["label"] for record in records if record not in finished],
        "cost_candidates": [record["label"] for record in finished
                            if record["status"] == COMPLETE],
        "agreement": len(finished) >= 2,
    }


def run_probe(
    *,
    profile: Profile,
    model: Path,
    out: Path,
    configurations: Sequence[Configuration],
    shared: Sequence[str],
    extra: Sequence[str] = (),
    model_pins: Path | None = None,
    run_id: str | None = None,
    hf_job_id: str | None = None,
    flavor: str | None = None,
    bootstrap: Mapping[str, object] | None = None,
    grace_seconds: float = watchdog.GRACE_SECONDS,
    publish_to: Path | None = None,
    cgroup_root: Path | None = None,
) -> dict[str, object]:
    """The probe stage: audit the source once, run each configuration, compare, write probe.json."""
    identity = status.StageIdentity(
        stage="probe", arm=Arm.MAGNITUDE.value, profile=profile.name, mode=None, run_id=run_id,
        hf_job_id=hf_job_id,
    )
    provenance = status.Provenance(None, None, None, None, None, profile.revision, "cpu", flavor)
    result: dict[str, object] = {}
    with evidence_status(out, identity, provenance, publish_to):
        if bootstrap is not None:
            status.update_provenance(status.provenance_from_record(
                dict(bootstrap), model_revision=profile.revision, device="cpu", flavor=flavor))
        if (out / arms.PROBE_FILE).exists():
            raise FileExistsError("probe.json already exists")
        if len(shared) < SHARED_COUNT or len(set(shared)) != len(shared):
            raise ProbeRefused(f"the probe needs at least {SHARED_COUNT} distinct shared tensors")
        if not configurations:
            raise ProbeRefused("the probe needs at least one --configuration")
        pins = load_input_pins(profile, model_pins)
        source = inputs.resolve_model(model, profile, model_pins).source
        shared_slice = probe_slice(source, shared)
        if any(t.role is None for t in shared_slice.tensors):
            raise ProbeRefused("shared tensors must be projections")
        ordered_extra = list(extra) if extra else stratified_targets(profile, exclude=shared)
        untouched_names = [t.name for t in source.tensors if t.role is None][:1]
        untouched = probe_slice(source, untouched_names) if untouched_names else None
        records: list[dict[str, object]] = []
        errors: list[BaseException] = []
        result = {"format": FORMAT, "profile": profile.name, "model_revision": profile.revision,
                  "run_id": run_id, "configurations": records, "comparison": {"agreement": False}}
        for number, configuration in enumerate(configurations):
            needed = max(2 * configuration.workers - len(shared), 0)
            names = [name for name in ordered_extra if name not in shared][:needed]
            if len(names) < needed:
                raise ProbeRefused(f"{configuration.label} needs {needed} extra tensors")
            extra_slice = probe_slice(source, names) if names else None
            if extra_slice is not None and any(t.role is None for t in extra_slice.tensors):
                raise ProbeRefused("extra tensors must be projections")
            work = out / WORK_DIR / f"{number:02d}-{configuration.executor}-{configuration.workers}"
            configuration_record = run_configuration(configuration, profile, pins, shared_slice,
                extra_slice, work, grace_seconds=grace_seconds, untouched=untouched,
                cgroup_root=cgroup_root, errors=errors)
            atomic_record(out / f"probe-configuration-{number:02d}.json", configuration_record)
            records.append(configuration_record)
            atomic_record(out / arms.PROBE_FILE, result)
            shutil.rmtree(work)
        (out / WORK_DIR).rmdir()
        result["comparison"] = compare_executors(records, shared)
        atomic_record(out / arms.PROBE_FILE, result)
        failed = [str(record["label"]) for record in records if record["status"] == FAILED]
        if errors:
            raise errors[0]
        if failed:
            raise ProbeFailed("configurations failed: " + ", ".join(failed))
        if not cast(Mapping[str, object], result["comparison"])["agreement"]:
            raise ProbeFailed("probe did not establish executor agreement", refusal_id="probe-no-agreement")
    return result


def run_command(args: argparse.Namespace) -> int:
    """``python -m cloudrun probe``: the production entry; registered profiles only (F34)."""
    from cloudrun.stages import check_registered, parse_inputs

    identity = status.StageIdentity("probe", args.arm, args.profile, None, args.run_id,
                                    args.hf_job_id)
    provenance = status.Provenance(None, None, None, None, None, None, "cpu", args.flavor)
    with evidence_status(args.out, identity, provenance, args.publish_to):
        bootstrap_record = (None if args.bootstrap_record is None else
                            runtime.read_bootstrap_record(args.bootstrap_record))
        profile = check_registered(profile_named(args.profile))
        named = parse_inputs(args.inputs)
        if set(named) != {"model"}:
            raise ProbeRefused("the probe takes --inputs model=<dir> only")
        run_probe(
            profile=profile,
            model=named["model"],
            out=args.out,
            configurations=[parse_configuration(text) for text in args.configurations],
            shared=list(args.shared),
            extra=list(args.extra),
            run_id=args.run_id,
            hf_job_id=args.hf_job_id,
            flavor=args.flavor,
            bootstrap=bootstrap_record,
            cgroup_root=args.cgroup_root,
        )
        return 0
