"""Streaming fixed Magnitude+Uniform3 fit10 and independent exhaustive replay.

Numerical kernels stay byte-identical. Only bounded serialization/reader and
hash primitives are shared by encoding, replay and standalone decoding.
"""
from __future__ import annotations

import functools
import hashlib
import math
import multiprocessing
import shutil
import struct
import sys
import tempfile
import time
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import (
    FIRST_COMPLETED,
    Executor,
    Future,
    ProcessPoolExecutor,
    ThreadPoolExecutor,
    wait,
)
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager
from dataclasses import dataclass, field
from multiprocessing.process import BaseProcess
from pathlib import Path
from typing import BinaryIO, cast

import numpy as np
from numpy.typing import NDArray

from quantlab import hf32_contract as C
from quantlab import hf32_decoder as D
from quantlab import protected
from quantlab.codebook_numerics import coefficients, fit_groups
from quantlab.codec import BitWriter
from quantlab.hf32_contract import HF32Error
from quantlab.hf32_source import (
    SourceManifest,
    SourceTensor,
    checked_regular_file,
    derive_tensor_specs,
    file_digests,
    iter_source_tensors,
    iter_word_groups,
    load_input_pins,
)

# Frozen files and protected bodies (PLAN.md A1, P2b) are checked whenever this module loads.
protected.check_tree(Path(__file__).resolve().parents[1])

F64 = NDArray[np.float64]
U16 = NDArray[np.uint16]
BOOL = NDArray[np.bool_]
Progress = Callable[[int, int, str], None]
DIAGNOSTIC = struct.Struct("<dbBH")
KERNEL_HASHES = {
    "numerics.py": "cd572c7f2d542a618c0cc0610095d6faa001ae2f53f2cf24cf38df45dcf4a741",
    "codebook_numerics.py": "d2fc654e5189002098e41902e615eb721328a00015c3486da50a35ba6acc1707",
    "codec.py": "fcd8a57852c120a7058abefc5fa10bbf63d00eb242208109686fa5de39fc5845",
}
# Run configuration (PLAN.md P2b); neither value enters any manifest field.
MAX_WORKERS = 32
EXECUTORS = ("thread", "process")


def _freeze() -> None:
    root = Path(__file__).resolve().parent
    for name, checksum in KERNEL_HASHES.items():
        if file_digests(root / name)[1] != checksum:
            raise HF32Error(C.ErrorCode.FREEZE_MISMATCH, check=C.Check.RUNTIME)
    if Path(fit_groups.__code__.co_filename).resolve() != root / "codebook_numerics.py":
        raise HF32Error(C.ErrorCode.FREEZE_MISMATCH, check=C.Check.RUNTIME)


def _source(source: SourceManifest, workers: int, profile: C.Profile,
            executor: str = "thread") -> None:
    if (not 0 < C.uint(workers, MAX_WORKERS) or type(executor) is not str
            or executor not in EXECUTORS or source.revision != profile.revision):
        raise HF32Error(C.ErrorCode.CONFIG, check=C.Check.SOURCE_CONFIG)
    C.check_tied_alias(profile, {t.name: t.sha256 for t in source.tensors},
                       check=C.Check.SOURCE_TENSOR)
    specs = profile.tensor_specs()
    if [t.name for t in iter_source_tensors(source)] != list(specs):
        raise HF32Error(check=C.Check.SOURCE_TENSOR)
    for tensor in source.tensors:
        if (C.TensorSpec(tensor.shape, tensor.role) != specs[tensor.name]
                or tensor.nbytes != specs[tensor.name].numel * 2):
            raise HF32Error(check=C.Check.SOURCE_TENSOR, tensor_name=tensor.name)
        maximum = (C.MAX_UNTOUCHED_PAYLOAD_BYTES if tensor.role is None
                   else C.MAX_TARGET_PAYLOAD_BYTES)
        if tensor.nbytes > maximum:
            raise HF32Error(C.ErrorCode.RESOURCE_CAP, check=C.Check.PAYLOAD,
                            tensor_name=tensor.name)


def _raw_blocks(path: Path) -> Iterator[bytes]:
    with path.open("rb") as stream:
        while raw := stream.read(C.BLOCK_BYTES):
            yield raw


def _file_record(path: Path, root: Path) -> dict[str, object]:
    nbytes, checksum, _ = file_digests(path)
    return {"path": path.relative_to(root).as_posix(), "nbytes": nbytes, "sha256": checksum}


def _tensor_entry(tensor: SourceTensor, index: int, checksum: str, protected: int) -> dict[str, object]:
    numel = math.prod(tensor.shape)
    target = tensor.role is not None
    lengths = ({"mask": numel, "codes": numel - protected, "protected": protected,
                "scales": numel // 128} if target else {"words": numel})
    return {
        "name": tensor.name, "dtype": "BF16", "shape": list(tensor.shape), "role": tensor.role,
        "source_sha256": tensor.sha256, "decoded_sha256": checksum,
        "payloads": [f"tensors/{index:03d}.safetensors"], "group_count": numel // 128 if target else 0,
        "protected_count": protected, "stream_lengths": lengths, "hqq_meta_sha256": None,
    }


def _write_payload(path: Path, streams: dict[str, tuple[str, list[int], Path]]) -> None:
    header: dict[str, object] = {}
    cursor = 0
    for name, (dtype, shape, raw) in sorted(streams.items()):
        size = raw.stat().st_size
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [cursor, cursor + size]}
        cursor += size
    encoded = C.canonical_json(header).rstrip(b"\n")
    encoded += b" " * (-len(encoded) % 8)
    if len(encoded) > C.MAX_PAYLOAD_HEADER_BYTES:
        raise HF32Error(C.ErrorCode.RESOURCE_CAP, check=C.Check.PAYLOAD)
    with path.open("xb") as output:
        output.write(struct.pack("<Q", len(encoded)))
        output.write(encoded)
        for _, _, raw in (streams[name] for name in sorted(streams)):
            with raw.open("rb") as stream:
                shutil.copyfileobj(stream, output, length=C.BLOCK_BYTES)


def _spool_diagnostics(stream: BinaryIO, checked: _Checked) -> None:
    for mask, sse, step, invalid, no_eligible, all_zero in zip(
        checked.mask, checked.sse, checked.best_steps, checked.invalid_repeats,
        checked.no_eligible, checked.all_zero, strict=True,
    ):
        flags = int(invalid) + int(no_eligible) * 2 + int(all_zero) * 4
        stream.write(DIAGNOSTIC.pack(float(sse), int(step), flags, int(np.count_nonzero(mask))))


@dataclass
class _Statistics:
    groups: int = 0
    target: int = 0
    protected: int = 0
    no_eligible: int = 0
    all_zero: int = 0
    invalid: int = 0
    sse: float = 0.0
    histogram: list[int] = field(default_factory=lambda: [0] * 11)

    def read(self, path: Path, groups: int) -> None:
        seen = 0
        with path.open("rb") as stream:
            while raw := stream.read(DIAGNOSTIC.size):
                if len(raw) != DIAGNOSTIC.size:
                    raise HF32Error(check=C.Check.RECONSTRUCTION)
                sse, step, flags, protected = DIAGNOSTIC.unpack(raw)
                if (not math.isfinite(sse) or sse < 0 or not -1 <= step <= 10
                        or flags > 7 or protected > 128):
                    raise HF32Error(check=C.Check.RECONSTRUCTION)
                self.sse = self.sse + sse  # global sequential FP64 left fold
                self.groups += 1
                self.target += 128
                self.protected += protected
                self.invalid += bool(flags & 1)
                self.no_eligible += bool(flags & 2)
                self.all_zero += bool(flags & 4)
                if step >= 0:
                    self.histogram[step] += 1
                seen += 1
        if seen != groups:
            raise HF32Error(check=C.Check.RECONSTRUCTION)

    def record(self) -> dict[str, object]:
        eligible = self.target - self.protected
        return {"groups": self.groups, "target_elements": self.target,
                "protected_elements": self.protected, "eligible_elements": eligible,
                "no_eligible_groups": self.no_eligible,
                "all_zero_eligible_groups": self.all_zero,
                "invalid_repeat_groups": self.invalid,
                "first_best_step_histogram": self.histogram.copy(),
                "eligible_sse": self.sse, "preserved_sse": 0.0,
                "eligible_mse": self.sse / eligible if eligible else None,
                "all_target_mse": self.sse / self.target if self.target else None}


# Process executor, per worker process (PLAN.md P2b as amended by RU-A review 1, F1): the
# parent's audited manifest as the pool initializer delivered it, keyed by (snapshot, profile),
# and its pin-checked per-tensor view once ``_child_source`` has checked it.
_CHILD_RECEIVED: dict[tuple[Path, C.Profile], tuple[SourceManifest, object]] = {}
_CHILD_SOURCES: dict[tuple[Path, C.Profile], dict[str, tuple[int, SourceTensor]]] = {}
# Shared bound for each stop phase (after terminate, then after kill), regardless of pool size.
STOP_JOIN_SECONDS = 30.0


def _receive_source(source: SourceManifest, pins: object, profile: C.Profile) -> None:
    """Pool initializer: keep the parent's audited manifest in this worker, once per process.

    Nothing is checked here. An initializer exception only logs and ends the worker, so the
    parent would see ``BrokenProcessPool`` and lose the code; ``_child_source`` checks the
    manifest before this worker's first task instead, where a refusal is a coded ``HF32Error``.
    """
    _CHILD_RECEIVED[(source.snapshot, profile)] = (source, pins)


def _pinned_tensors(source: SourceManifest, pins: object,
                    profile: C.Profile) -> dict[str, tuple[int, SourceTensor]]:
    """Check what the pins determine about the parent's manifest; read no source data.

    The profile must be the registered one when its name is registered (a test profile has an
    unregistered name and is bound by its pins hash alone). The revision is the profile's. The
    pins (``None``: the profile's committed pins file) must hash to ``profile.pins_sha256``,
    and ``derive_tensor_specs`` gives the specs and layout they fix. Each file record must
    equal its pinned row (the sha256 where the row pins one). Each tensor, one at a time so
    that a slice of named tensors is accepted, must match its spec (shape, role, ``nbytes`` =
    2 x numel) and be bound to its pinned shard: ``shard_id`` from the ``weight_map`` or the
    profile's ``single_file``, ``path`` = snapshot / shard, ``file_sha256`` and the audited
    file size equal to that shard's pinned row. The result maps each name to its position.

    Each tensor's offset, per-tensor sha256 and dtype, the file-identity fields other than
    size, the manifest order and ``state_anchor`` stay the parent's word. The trusted parent
    derived them in its authenticated audit; the private spawn pipe carries that manifest.
    The ordering check rejects reordered or duplicate names, but does not re-derive the
    parent's order from the pins. Workers do not re-read the safetensors header or file hash.
    """
    if ((profile.name in C.PROFILES and C.profile_named(profile.name) != profile)
            or source.revision != profile.revision):
        raise HF32Error(C.ErrorCode.CONFIG, check=C.Check.SOURCE_CONFIG)
    expected = load_input_pins(profile) if pins is None else pins
    specs = derive_tensor_specs(expected, profile)
    fields = C.object_fields(expected)
    rows: dict[str, dict[str, object]] = {}
    for item in C.sequence(fields.get("files"), 1024):
        row = C.object_fields(item, {"path", "nbytes", "git_blob_oid", "sha256"})
        rows[C.relative_path(row["path"])] = row
    for record in source.files:
        row = rows.get(record.path, {})
        if (record.nbytes != row.get("nbytes")
                or row.get("sha256") is not None and record.sha256 != row["sha256"]):
            raise HF32Error(check=C.Check.SOURCE_FILE, shard_id=record.path)
    weights = (C.object_fields(fields.get("weight_map")) if profile.single_file is None
               else dict.fromkeys(specs, profile.single_file))
    result: dict[str, tuple[int, SourceTensor]] = {}
    for index, tensor in enumerate(iter_source_tensors(source)):
        spec = specs.get(tensor.name)
        shard = weights.get(tensor.name)
        row = rows.get(shard, {}) if type(shard) is str else {}
        if (spec is None or C.TensorSpec(tensor.shape, tensor.role) != spec
                or tensor.nbytes != spec.numel * 2
                or tensor.shard_id != shard
                or type(shard) is not str or tensor.path != source.snapshot / shard
                or tensor.file_sha256 is None or tensor.file_sha256 != row.get("sha256")
                or tensor.file_identity is None or tensor.file_identity[2] != row.get("nbytes")):
            raise HF32Error(check=C.Check.SOURCE_TENSOR, tensor_name=tensor.name,
                            shard_id=tensor.shard_id)
        result[tensor.name] = (index, tensor)
    return result


def _child_source(snapshot: Path, profile: C.Profile) -> dict[str, tuple[int, SourceTensor]]:
    """This worker's pin-checked copy of the parent's audited manifest, checked once per process.

    Trust chain: the pins (hash = ``profile.pins_sha256``) fix each file's sha256; the parent's
    authenticated pass over those files (``build_source_manifest``) derived every tensor's
    sha256 and the ``state_anchor``; this worker checks the received manifest against what the
    pins determine (``_pinned_tensors``) and then reads each tensor only through the audited
    file identity (``_stable_reader``) and that tensor's sha256, checked at the end of
    ``SourceTensor.blocks()`` / ``iter_word_groups()``. Workers do not re-derive per-tensor
    digests (the pins hold file hashes only) and read no source byte to start.
    """
    key = (snapshot, profile)
    if key not in _CHILD_SOURCES:
        if key not in _CHILD_RECEIVED:
            raise HF32Error(C.ErrorCode.CONFIG, check=C.Check.SOURCE_CONFIG)
        source, pins = _CHILD_RECEIVED[key]
        _CHILD_SOURCES[key] = _pinned_tensors(source, pins, profile)
    return _CHILD_SOURCES[key]


def _in_child(task: Callable[..., None], snapshot: Path, profile: C.Profile,
              index: int, tensor: SourceTensor, *extra: object) -> None:
    """Run ``task`` in a worker process on this worker's checked copy of ``tensor``.

    The per-task descriptor and its position must equal the copy the pool initializer
    delivered (``_child_source``), so a descriptor changed after the pool started is refused.
    The trust chain is ``_child_source``'s: pins, file sha256, the parent's authenticated
    pass, then the per-tensor sha256 and the ``state_anchor`` it derived.
    """
    own = _child_source(snapshot, profile).get(tensor.name)
    if own is None or own != (index, tensor):
        raise HF32Error(check=C.Check.SOURCE_TENSOR, tensor_name=tensor.name)
    task(index, own[1], *extra)


def _failure_note(error: BaseException, message: str, secondary: Exception | None = None) -> None:
    """Expose a secondary stop/cleanup failure without replacing the original exception."""
    if secondary is not None:
        try:
            message = f"{message}: {secondary}"
        except Exception:
            message = f"{message}: {type(secondary).__name__} (message unavailable)"
    try:
        error.add_note(message)
    except Exception:
        pass
    try:
        print(message, file=sys.stderr, flush=True)
    except Exception:
        pass


def _wait_workers(processes: Sequence[BaseProcess], error: BaseException) -> list[BaseProcess]:
    """Join all snapshotted workers within one shared deadline; retain unknown liveness."""
    from multiprocessing.connection import wait as wait_for_exit

    deadline = time.monotonic() + STOP_JOIN_SECONDS
    for process in processes:
        try:
            process.join(max(0.0, deadline - time.monotonic()))
        except Exception as stop_error:
            _failure_note(error, "HF32 worker join failed", stop_error)
    survivors = []
    for process in processes:
        try:
            # The executor's manager may have reaped a dead child before join. Its
            # sentinel still reports exit even when multiprocessing's cache does not.
            alive = process.is_alive() and not wait_for_exit([process.sentinel], timeout=0)
        except Exception as stop_error:
            _failure_note(error, "HF32 worker liveness failed", stop_error)
            alive = True  # an unconfirmed exit still needs a kill and a final warning
        if alive:
            survivors.append(process)
    return survivors


def _stop(pool: Executor, error: BaseException) -> None:
    """Cancel queued work, terminate all processes, wait, kill survivors, then wait again.

    Each wait phase shares one ``STOP_JOIN_SECONDS`` deadline across the whole snapshot.
    Stop failures and final survivors are reported on ``error`` and stderr. No process-pool
    context exit or unbounded shutdown follows this path. Threads cannot be stopped: their
    bounded in-flight tasks finish before scratch cleanup. The caller re-raises ``error``.
    """
    processes: list[BaseProcess] = []
    try:
        if isinstance(pool, ProcessPoolExecutor):
            processes = list((pool._processes or {}).values())
    except Exception as stop_error:
        _failure_note(error, "HF32 worker snapshot failed", stop_error)
    try:
        pool.shutdown(wait=not isinstance(pool, ProcessPoolExecutor), cancel_futures=True)
    except Exception as stop_error:
        _failure_note(error, "HF32 pool shutdown failed", stop_error)
    for process in processes:
        try:
            process.terminate()
        except Exception as stop_error:
            _failure_note(error, "HF32 worker terminate failed", stop_error)
    survivors = _wait_workers(processes, error)
    for process in survivors:
        try:
            process.kill()
        except Exception as stop_error:
            _failure_note(error, "HF32 worker kill failed", stop_error)
    for process in _wait_workers(survivors, error):
        try:
            pid = process.pid
        except Exception:
            pid = None
        _failure_note(error, f"HF32 worker still alive after stop deadlines: pid={pid}")


@contextmanager
def _scratch(prefix: str, parent: Path) -> Iterator[Path]:
    """Clean scratch on both paths; only a successful body can raise its cleanup error."""
    temporary = tempfile.TemporaryDirectory(prefix=prefix, dir=parent)
    try:
        yield Path(temporary.name)
    except BaseException as error:
        try:
            temporary.cleanup()
        except Exception as cleanup_error:
            _failure_note(error, "HF32 scratch cleanup failed", cleanup_error)
        raise
    else:
        temporary.cleanup()


def _run(source: SourceManifest, workers: int, task: Callable[..., None],
         progress: Progress | None, *, executor: str = "thread",
         profile: C.Profile | None = None, pins: object = None,
         entries: Sequence[object] | None = None) -> None:
    """Submit ``task(index, tensor[, entries[index]])`` and check completed indices.

    ``thread`` runs the tasks in this process on the parent's descriptors. ``process`` runs
    them in ``workers`` spawned processes: ``task`` must be picklable (a ``functools.partial``
    over a module-level function). The pool initializer sends this ``source`` (the parent's
    audited manifest, or a slice of its tensors) to each worker once; before its first task a
    worker checks it against the ``profile`` pins (``pins``; ``None``: the committed pins
    file) without reading source data, and each task's descriptor must equal that copy
    (``_in_child``). Trust chain: pins -> file sha256 -> the parent's authenticated pass ->
    per-tensor sha256 and ``state_anchor``; reads stay bound to the audited file identity and
    the tensor's sha256, the thread executor's trust level, and workers re-derive no digest.

    At the first failing ``wait()`` batch, any non-``BrokenProcessPool`` exception (including
    a coded ``HF32Error``) wins over ``BrokenProcessPool``; within either class the lowest
    source index wins. This is a batch rule, not chronological ordering. Queued tasks are
    cancelled and processes stopped (``_stop``), then the chosen type and message are
    re-raised unchanged. In-flight threads finish before return. On success, the sorted
    completed indices must equal ``0..len(source.tensors)-1``, else
    ``HF32Error(COUNT, check=worker)`` is raised. This detects missing or repeated completed
    indices; it does not prove exactly-once execution inside a submitted task.
    """
    # Only workers futures/descriptors are live. Completed values remain on disk.
    pool: Executor
    call: Callable[..., None]
    if executor == "thread":
        pool, call = ThreadPoolExecutor(max_workers=workers), task
    elif executor == "process" and profile is not None:
        pool = ProcessPoolExecutor(max_workers=workers,
                                   mp_context=multiprocessing.get_context("spawn"),
                                   initializer=_receive_source,
                                   initargs=(source, pins, profile))
        call = functools.partial(_in_child, task, source.snapshot, profile)
    else:
        raise HF32Error(C.ErrorCode.CONFIG, check=C.Check.SOURCE_CONFIG)
    pending: dict[Future[None], int] = {}
    iterator = enumerate(iter_source_tensors(source))
    done: list[int] = []
    def submit() -> None:
        item = next(iterator, None)
        if item is not None:
            index, tensor = item
            extra = () if entries is None else (entries[index],)
            pending[pool.submit(call, index, tensor, *extra)] = index
    try:
        for _ in range(workers):
            submit()
        while pending:
            finished, _ = wait(pending, return_when=FIRST_COMPLETED)
            ordered = sorted(finished, key=pending.__getitem__)
            failures: list[tuple[int, BaseException]] = []
            for future in ordered:
                try:
                    future.result()
                except BaseException as error:
                    failures.append((pending[future], error))
            if failures:
                raise min(failures, key=lambda row: (
                    isinstance(row[1], BrokenProcessPool), row[0]))[1]
            for future in ordered:
                index = pending.pop(future)
                done.append(index)
                if progress is not None:
                    progress(len(done), len(source.tensors), source.tensors[index].name)
                submit()
        pool.shutdown(wait=True)
    except BaseException as error:
        try:
            _stop(pool, error)
        except Exception as stop_error:
            _failure_note(error, "HF32 worker stop failed", stop_error)
        raise
    if sorted(done) != list(range(len(source.tensors))):
        raise HF32Error(C.ErrorCode.COUNT, check=C.Check.WORKER)


def _encode_tensor(index: int, tensor: SourceTensor, package: Path, scratch: Path) -> None:
    prefix = scratch / f"{index:03d}"
    temporary = scratch / f"streams-{index:03d}"
    temporary.mkdir()
    protected = 0
    checksum = hashlib.sha256()
    path = package / f"tensors/{index:03d}.safetensors"
    if tensor.role is None:
        # Stream large untouched values directly; no whole tensor allocation/spool.
        with path.open("xb") as output:
            output.write(D.dense_header("words", tensor.shape))
            for raw in tensor.blocks():
                output.write(raw)
                checksum.update(raw)
    else:
        streams = {name: temporary / name
                   for name in ("codes", "mask", "protected", "scales", "coefficients")}
        streams["coefficients"].write_bytes(coefficients("uniform").astype("<f8").tobytes())
        with (streams["codes"].open("xb") as codes, streams["mask"].open("xb") as masks,
              streams["protected"].open("xb") as exact, streams["scales"].open("xb") as scales,
              prefix.with_suffix(".raw").open("xb") as expected,
              prefix.with_suffix(".diag").open("xb") as diagnostics):
            code_writer, mask_writer = BitWriter(3, codes), BitWriter(1, masks)
            for batch in iter_word_groups(tensor):
                words = np.frombuffer(batch.raw, dtype="<u2").reshape(-1, 128)
                checked = fit_groups(words, "uniform", selection="magnitude")
                code_writer.extend(checked.codes[~checked.mask])
                mask_writer.extend(checked.mask.reshape(-1).astype(np.uint8))
                exact.write(words[checked.mask].astype("<u2").tobytes())
                scales.write(checked.scales.astype("<f4").tobytes())
                raw = checked.words.astype("<u2").tobytes()
                expected.write(raw)
                checksum.update(raw)
                protected += int(np.count_nonzero(checked.mask))
                _spool_diagnostics(diagnostics, cast(_Checked, checked))
            code_writer.finish()
            mask_writer.finish()
        numel = math.prod(tensor.shape)
        _write_payload(path, {
            "codes": ("U8", [(numel - protected) * 3 // 8 +
                            bool((numel - protected) * 3 % 8)], streams["codes"]),
            "mask": ("U8", [(numel + 7) // 8], streams["mask"]),
            "protected": ("U16", [protected], streams["protected"]),
            "scales": ("F32", [numel // 128], streams["scales"]),
            "coefficients": ("F64", [7], streams["coefficients"]),
        })
    maximum = C.MAX_UNTOUCHED_PAYLOAD_BYTES if tensor.role is None else C.MAX_TARGET_PAYLOAD_BYTES
    if path.stat().st_size > maximum:
        raise HF32Error(C.ErrorCode.RESOURCE_CAP, check=C.Check.PAYLOAD)
    prefix.with_suffix(".json").write_bytes(C.canonical_json(
        _tensor_entry(tensor, index, checksum.hexdigest(), protected)))
    # Remove only the known temporary streams owned by this worker.
    for stream in temporary.iterdir():
        stream.unlink()
    temporary.rmdir()


def _fold(source: SourceManifest, scratch: Path) -> tuple[str, dict[str, object]]:
    statistics = _Statistics()
    def records() -> Iterator[tuple[str, tuple[int, ...], Iterator[bytes]]]:
        for index, tensor in enumerate(iter_source_tensors(source)):
            if tensor.role is not None:
                statistics.read(scratch / f"{index:03d}.diag", math.prod(tensor.shape) // 128)
                yield tensor.name, tensor.shape, _raw_blocks(scratch / f"{index:03d}.raw")
            else:
                yield tensor.name, tensor.shape, tensor.blocks()
    anchor = C.streamed_state_anchor(records())
    return anchor, statistics.record()


def _summary(package: Path, anchor: str, diagnostics: dict[str, object]) -> dict[str, object]:
    files = C.inventory_regular_files(package)
    return {"state_anchor": anchor, "manifest_sha256": file_digests(package / "manifest.json")[1],
            "files": [{"path": f.path, "nbytes": f.nbytes, "sha256": f.sha256} for f in files],
            "package_bytes": sum(f.nbytes for f in files), "diagnostics": diagnostics}


def encode_magnitude(source: SourceManifest, package: Path, workers: int = 1,
                     progress: Progress | None = None, *,
                     profile: C.Profile, executor: str = "thread",
                     pins: object = None) -> dict[str, object]:
    """Build one exclusive package; all source readers are exhausted before return.

    progress(done,total,tensor_name) identifies a closed local payload, including
    out-of-order workers. Only a successful return establishes the complete
    package/source checks; a completion callback is not a final root receipt.
    The source must be ``profile``'s; the manifest is parsed against it.
    ``workers`` (1..32) and ``executor`` (``thread`` or ``process``) change no output
    byte; ``pins`` (default: the profile's pins file) are what process workers check this
    audited ``source`` against before they read it (``_run``).
    """
    _source(source, workers, profile, executor)
    _freeze()
    package.mkdir(parents=True, exist_ok=False)
    (package / "tensors").mkdir()
    for name in ("hf32_contract.py", "hf32_decoder.py"):
        shutil.copyfile(Path(__file__).with_name(name), package / name)
    # Copy all audited non-weight assets, excluding the obsolete source weight index.
    for row in source.files:
        if row.path.endswith(".safetensors") or row.path == "model.safetensors.index.json":
            continue
        path = package / C.relative_path(row.path)
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source.snapshot / row.path, path)
        if _file_record(path, package) != {"path": row.path, "nbytes": row.nbytes,
                                         "sha256": row.sha256}:
            raise HF32Error(check=C.Check.SOURCE_FILE, shard_id=row.path)
    with _scratch("hf32-fit-", package.parent) as scratch:
        _run(source, workers, functools.partial(_encode_tensor, package=package, scratch=scratch),
             progress, executor=executor, profile=profile, pins=pins)
        anchor, diagnostics = _fold(source, scratch)
        (package / "diagnostics.json").write_bytes(C.canonical_json(diagnostics))
        tensors = [C.read_json((scratch / f"{index:03d}.json").read_bytes())
                   for index in range(len(source.tensors))]
        files = C.inventory_regular_files(package, max_files=C.MAX_PACKAGE_FILES - 1)
        manifest = {
            "schema_version": 1, "format": "cloud32-magnitude-v1", "arm": "magnitude",
            "source_pin": source.revision, "contract_sha256": D.CONTRACT_SHA256,
            "source_anchor": source.state_anchor, "decoded_anchor": anchor,
            "files": [{"path": f.path, "nbytes": f.nbytes, "sha256": f.sha256} for f in files],
            "tensors": tensors,
        }
        raw = C.canonical_json(manifest)
        C.parse_package_manifest(raw, expected_contract_sha256=D.CONTRACT_SHA256,
                                 expected_source_pin=source.revision, profile=profile)
        (package / "manifest.json").write_bytes(raw)
    if C.streamed_state_anchor((t.name, t.shape, t.blocks())
                                for t in iter_source_tensors(source)) != source.state_anchor:
        raise HF32Error(check=C.Check.SOURCE_TENSOR)
    return _summary(package, anchor, diagnostics)


def _manifest(package: Path, source: SourceManifest, profile: C.Profile) -> C.PackageManifest:
    path = package / "manifest.json"
    checked_regular_file(path)
    with path.open("rb") as stream:
        raw = stream.read(C.MAX_MANIFEST_BYTES + 1)
    manifest = C.parse_package_manifest(raw, expected_contract_sha256=D.CONTRACT_SHA256,
                                        expected_source_pin=source.revision, profile=profile)
    if (manifest.arm is not C.Arm.MAGNITUDE or manifest.source_anchor != source.state_anchor
            or {t.name for t in manifest.tensors} != {t.name for t in source.tensors}):
        raise HF32Error(check=C.Check.PACKAGE)
    files = C.inventory_regular_files(
        package, expected_paths={f.path for f in manifest.files} | {"manifest.json"})
    if tuple(f for f in files if f.path != "manifest.json") != manifest.files:
        raise HF32Error(check=C.Check.PACKAGE)
    known = {f.path: f for f in files}
    for name in ("hf32_contract.py", "hf32_decoder.py"):
        if name not in known or known[name].sha256 != file_digests(
                Path(__file__).with_name(name))[1]:
            raise HF32Error(C.ErrorCode.FREEZE_MISMATCH, check=C.Check.PACKAGE)
    source_assets = {f.path: f for f in source.files
                     if not f.path.endswith(".safetensors")
                     and f.path != "model.safetensors.index.json"}
    expected = {f"tensors/{i:03d}.safetensors" for i in range(len(source.tensors))}
    expected |= set(source_assets) | {"manifest.json", "hf32_contract.py", "hf32_decoder.py",
                                    "diagnostics.json"}
    if set(known) != expected or any(known[name] != row for name, row in source_assets.items()):
        raise HF32Error(check=C.Check.PACKAGE)
    return manifest


def _validate_tensor(index: int, tensor: SourceTensor, entry: C.TensorEntry,
                     package: Path, scratch: Path) -> None:
    if (entry.name != tensor.name or entry.shape != tensor.shape or entry.role != tensor.role
            or entry.source_sha256 != tensor.sha256
            or entry.payloads != (f"tensors/{index:03d}.safetensors",)):
        raise HF32Error(check=C.Check.RECONSTRUCTION, tensor_name=tensor.name)
    checksum = hashlib.sha256()
    try:
        with D.PayloadReader(package / entry.payloads[0], entry) as payload:
            if tensor.role is None:
                # Both streams share bounded block size; exhaust both, including tail checks.
                source_blocks, decoded_blocks = tensor.blocks(), payload.blocks()
                from itertools import zip_longest
                for original, decoded in zip_longest(source_blocks, decoded_blocks):
                    if original is None or decoded is None or original != decoded:
                        raise HF32Error(check=C.Check.RECONSTRUCTION, tensor_name=tensor.name)
                    checksum.update(decoded)
            else:
                codes_at = exact_at = 0
                with ((scratch / f"{index:03d}.raw").open("xb") as expected,
                      (scratch / f"{index:03d}.diag").open("xb") as diagnostics):
                    for batch in iter_word_groups(tensor):
                        original = np.frombuffer(batch.raw, dtype="<u2").reshape(-1, 128)
                        checked = _verify_fit(original, _verify_coefficients("uniform"), False,
                                              selection="magnitude")
                        count = original.size
                        group_start = batch.start_row * tensor.shape[1] // 128
                        mask = payload.packed("mask", batch.start_row * tensor.shape[1],
                                              count, 1).astype(np.bool_).reshape(-1, 128)
                        n, p = int(np.count_nonzero(~mask)), int(np.count_nonzero(mask))
                        codes = payload.packed("codes", codes_at, n, 3)
                        exact = payload.read("protected", exact_at * 2, p * 2)
                        scales = payload.read("scales", group_start * 4, len(checked.scales) * 4)
                        if (not np.array_equal(mask, checked.mask)
                                or not np.array_equal(codes, checked.codes[~checked.mask])
                                or exact != original[checked.mask].astype("<u2").tobytes()
                                or scales != checked.scales.astype("<f4").tobytes()):
                            raise HF32Error(check=C.Check.RECONSTRUCTION, tensor_name=tensor.name,
                                            chunk_range=(batch.start_row, batch.stop_row))
                        raw = checked.words.astype("<u2").tobytes()
                        expected.write(raw)
                        checksum.update(raw)
                        _spool_diagnostics(diagnostics, checked)
                        codes_at += n
                        exact_at += p
                    if (codes_at != dict(entry.stream_lengths)["codes"]
                            or exact_at != entry.protected_count):
                        raise HF32Error(check=C.Check.RECONSTRUCTION, tensor_name=tensor.name)
            if checksum.hexdigest() != entry.decoded_sha256:
                raise HF32Error(check=C.Check.RECONSTRUCTION, tensor_name=tensor.name)
    except D.ContractError as error:
        raise HF32Error(check=C.Check.PAYLOAD, tensor_name=tensor.name) from error


def validate_magnitude(source: SourceManifest, package: Path, workers: int = 1,
                       progress: Progress | None = None, *,
                       profile: C.Profile, executor: str = "thread",
                       pins: object = None) -> dict[str, object]:
    """Replay every source group without fitter calls; return the expected anchor.

    Pass this anchor to the separately frozen standalone decoder in a fresh
    process before loading/scoring. This source replay is not remote durability.
    progress(done,total,tensor_name) runs after that tensor's reader closes;
    complete replay proof is available only after successful return.
    The source and the package manifest must be ``profile``'s.
    ``workers``, ``executor`` and ``pins`` work as in ``encode_magnitude``.
    """
    _source(source, workers, profile, executor)
    # Hash checks do not call or inspect a potentially patched fitter callable.
    for name, checksum in KERNEL_HASHES.items():
        if file_digests(Path(__file__).with_name(name))[1] != checksum:
            raise HF32Error(C.ErrorCode.FREEZE_MISMATCH, check=C.Check.RUNTIME)
    manifest = _manifest(package, source, profile)
    before = C.inventory_regular_files(package)
    with _scratch("hf32-replay-", package.parent) as scratch:
        _run(source, workers,
             functools.partial(_validate_tensor, package=package, scratch=scratch), progress,
             executor=executor, profile=profile, pins=pins, entries=manifest.tensors)
        anchor, diagnostics = _fold(source, scratch)
    expected_diagnostics = C.canonical_json(diagnostics)
    with (package / "diagnostics.json").open("rb") as stream:
        actual_diagnostics = stream.read(len(expected_diagnostics) + 1)
    if (anchor != manifest.decoded_anchor or
            actual_diagnostics != expected_diagnostics
            or C.inventory_regular_files(package) != before
            or C.streamed_state_anchor((t.name, t.shape, t.blocks())
                                      for t in iter_source_tensors(source)) != source.state_anchor):
        raise HF32Error(check=C.Check.RECONSTRUCTION)
    return _summary(package, anchor, diagnostics)


def _verify_coefficients(ruler: str) -> F64:
    # Independent literal source; do not call encoder or decoder table functions.
    positive = ([float.fromhex("0x1.5555555555555p-2"),
                 float.fromhex("0x1.5555555555555p-1"), 1.0] if ruler == "uniform" else
                [float.fromhex("0x1.8722191a02d61p-2"),
                 float.fromhex("0x1.3c6ef372fe94fp-1"), 1.0])
    return np.array([-positive[2], -positive[1], -positive[0], 0.0, *positive], dtype=np.float64)


def _verify_expand(words: U16) -> F64:
    return np.left_shift(words.astype(np.uint32), 16).view(np.float32).astype(np.float64)


def _verify_round(values: F64) -> U16:
    with np.errstate(invalid="ignore", over="ignore"):
        bits = values.astype(np.float32).view(np.uint32)
        bias = np.uint32(32767) + np.bitwise_and(np.right_shift(bits, 16), 1)
        result: U16 = np.right_shift(bits + bias, 16).astype(np.uint16)
        return result


@dataclass
class _Checked:
    mask: BOOL
    codes: NDArray[np.uint8]
    words: U16
    scales: NDArray[np.float32]
    sse: F64
    best_steps: NDArray[np.int64]
    invalid_repeats: BOOL
    no_eligible: BOOL
    all_zero: BOOL


def _verify_fit(original: U16, coeff: F64, prime: bool, *,
                selection: str | None = None) -> _Checked:
    """Exhaustive separate implementation, including eleven-candidate selection.

    Nearest decisions exhaust all7 rounded levels using an ordered distance axis.
    FP64 accumulation explicitly visits each eligible original index in order.
    """
    if selection not in (None, "magnitude") or (prime and selection is not None):
        raise ValueError("closed verification selection required")
    source = _verify_expand(original)
    if not np.isfinite(source).all():
        raise ValueError("finite source required")
    maxima = np.max(np.abs(source), axis=1)
    labels = np.zeros(original.shape, dtype=np.int64)
    nonzero = maxima != 0
    labels[nonzero] = np.minimum(127, np.floor(
        np.abs(source[nonzero]) / (maxima[nonzero, None] / 127.0) + 0.5)).astype(np.int64)
    prime_labels = np.array([number for number in range(2, 128)
                             if all(number % d for d in range(2, int(number ** 0.5) + 1))])
    protected = np.isin(labels, prime_labels) if prime or selection == "magnitude" else np.zeros_like(original, dtype=np.bool_)
    if selection == "magnitude":
        counts = np.count_nonzero(protected, axis=1)
        # Independent ranking: lexicographic keys (negative magnitude,index),
        # then inverse permutation; encoder uses stable argsort/scatter instead.
        order = np.lexsort((np.broadcast_to(np.arange(128), source.shape), -np.abs(source)), axis=1)
        ranks = np.argsort(order, axis=1)
        protected = ranks < counts[:, None]
    active = ~protected
    no_eligible: BOOL = np.asarray(~active.any(axis=1), dtype=np.bool_)
    initial = np.max(np.where(active, np.abs(source), 0.0), axis=1)
    all_zero = ~no_eligible & (initial == 0)
    ordinary = ~(no_eligible | all_zero)
    current = np.where(ordinary, initial, 1).astype(np.float32)
    saved_scale = current.copy()
    saved_error = np.where(ordinary, np.inf, 0.0)
    saved_codes = np.full(original.shape, 3, dtype=np.uint8)
    saved_words = original.copy()
    saved_words[active] = 0
    saved_step = np.full(len(original), -1, dtype=np.int64)
    repeated = np.zeros(len(original), dtype=np.bool_)
    priority = np.array([3, 2, 4, 1, 5, 0, 6], dtype=np.int64)
    for position in range(11):
        level_words = _verify_round(np.multiply(current.astype(np.float64)[:, None], coeff))
        levels = _verify_expand(level_words)
        distances = np.abs(source[:, :, None] - levels[:, None, priority])
        codes = priority[np.argmin(distances, axis=2)].astype(np.uint8)
        codes[~active] = 3
        reconstructed = np.take_along_axis(level_words, codes.astype(np.int64), axis=1)
        delta = np.subtract(source, _verify_expand(reconstructed))
        squared = np.multiply(delta, delta)
        error = np.zeros(len(original), dtype=np.float64)
        for index in range(128):
            included = active[:, index]
            error[included] = np.add(error[included], squared[included, index])
        improved = ordinary & (error < saved_error)
        saved_error[improved] = error[improved]
        saved_scale[improved] = current[improved]
        saved_codes[improved] = codes[improved]
        saved_words[improved] = np.where(protected[improved], original[improved],
                                         reconstructed[improved])
        saved_step[improved] = position
        if position == 10:
            continue
        numerator = np.zeros(len(original), dtype=np.float64)
        denominator = np.zeros(len(original), dtype=np.float64)
        for index in range(128):
            included = active[:, index]
            c = coeff[codes[included, index]]
            products = np.multiply(source[included, index], c)
            squares = np.multiply(c, c)
            numerator[included] = np.add(numerator[included], products)
            denominator[included] = np.add(denominator[included], squares)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            update = np.divide(numerator, denominator).astype(np.float32)
        with np.errstate(over="ignore", invalid="ignore"):
            update_words = _verify_round(np.multiply(update.astype(np.float64)[:, None], coeff))
        valid = ((denominator > 0) & np.isfinite(update) & (update > 0)
                 & np.isfinite(_verify_expand(update_words)).all(axis=1))
        repeated |= ordinary & ~valid
        replace = ordinary & valid
        current[replace] = update[replace]
    return _Checked(protected, saved_codes, saved_words, saved_scale, saved_error, saved_step,
                    repeated, no_eligible, all_zero)
