"""Stages ``encode``, ``validate``, ``decode``, ``score`` and ``publish`` (PLAN.md P6).

One ``python -m cloudrun <stage> [<stage> ...]`` runs a chain of stages in ``arms.STAGES`` order
with one ``--out`` folder (layout: ``cloudrun.arms``). Each stage writes its own start and end
status lines; the first stage's body checks the whole request first, so a refused request still
ends with a status line and a non-zero exit. Nothing is caught: an error ends its stage's status
with ``ok: false``, and the chain stops there. Output/publish overlap is refused before the
first status line; the job log retains that traceback.

- ``encode`` audits the pinned source (``inputs.resolve_model``) and writes ``package/`` on
  job-local disk, never tmpfs (``runtime.environment_facts`` of ``--out`` is checked and goes
  into the validation summary); the codec scratch sits beside it in ``--out``. Magnitude: ``encode_magnitude``
  (CPU); HQQ: ``encode_hqq`` on ``cuda:0`` with the vendored runtime (``vendor/`` checked against
  ``hqq-deps.json``, again after the stage); Original: its manifest only.
- ``validate`` runs the full validator and writes ``validation-summary.json``: the validated
  anchor, the manifest SHA-256, the file inventory with bytes, and the target stream bytes
  (``stream_bytes``, RU-A F7), from which bits per target weight is
  ``8 * target_payload_bytes / target_elements``.
- ``decode`` checks the input manifest's SHA-256 against the validation summary (from ``--out``,
  or the encode job's prefix given as ``--inputs input-run=<dir>``), checks the package's decoder
  and contract bytes against this code archive and, for HQQ, the package's vendored runtime
  against the pinned ``hqq-deps.json`` records (the decoder imports it), runs the package's own
  standalone decoder in a fresh process with the profile name (RU-A F6), and builds the dense
  ``SourceManifest`` (``cloudrun.dense``) on job-local disk.
- ``score`` is ``cloudrun.score`` (P5), given the dense source, the validated anchor and the
  input run's identities for a decoded arm.
- ``publish`` copies the outputs to the job's mounted prefix and re-hashes them there.

Encode and validate run under ``cloudrun.watchdog``. Workers and executor (RU-A F40): ``process``
whenever ``workers > 1``; ``thread`` with ``workers > 1`` is refused (it ran at about 0.5x in
P2b's measurement); both apply to Magnitude only. Entry points take only the registered profile
objects (``check_registered``, RU-A F34). Import order: ``cloudrun.score`` (which runs
``dense_transformers_imports``) is the first module here to load transformers.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import cast

from cloudrun import arms, inputs, runtime, status, watchdog
from cloudrun.arms import StageRefused as StageRefused
from cloudrun.dense import dense_source
from cloudrun.publish import FailurePublisher, check_output_separation, publish, publish_terminal
from quantlab import hf32_contract as C
from quantlab.hf32_contract import PROFILES, Arm, FileRecord, Profile, profile_named
from quantlab.hf32_source import SourceManifest, file_digests, load_input_pins

CODE_ROOT = Path(__file__).resolve().parents[1]
SUMMARY_FORMAT = "cloudrun-validation-summary-v1"
SUMMARY_KEYS = frozenset({"format", "profile", "model_revision", "arm", "mode", "run_id",
    "hf_job_id", "validated_anchor", "source_anchor", "manifest_sha256", "manifest_nbytes",
    "files_root", "files", "package_bytes", "stream_bytes", "validator", "executor", "workers",
    "encode_environment", "provenance"})
MANIFEST = "manifest.json"
MAX_SUMMARY_BYTES = 8 * 1024 * 1024
# The decoder runs as a fresh, isolated interpreter that writes no bytecode.
DECODER_PREFIX: tuple[str, ...] = (sys.executable, "-I", "-B")
DECODER_OUTPUT_BYTES = 64 * 1024


class DecodeFailed(Exception):
    """The standalone decoder exited non-zero or reported another anchor."""

    def __init__(self, message: str, *, refusal_id: str) -> None:
        self.refusal_id = refusal_id
        super().__init__(message)


@dataclass(frozen=True)
class StageRequest:
    """One chain. Every path enters here; tests may point the pins and code root elsewhere."""

    stages: tuple[str, ...]
    arm: Arm
    profile: Profile
    mode: str
    out: Path
    inputs: Mapping[str, Path] = field(default_factory=dict)
    allow_test: str | None = None
    publish_to: Path | None = None
    data_layout: str | None = None
    device: str | None = None
    executor: str | None = None
    workers: int = 1
    abort_after_projected_seconds: int | None = None
    decode_timeout_seconds: float | None = None
    cgroup_root: Path | None = None
    run_id: str | None = None
    hf_job_id: str | None = None
    flavor: str | None = None
    bootstrap: Mapping[str, object] | None = None
    model_pins: Path | None = None
    dataset_pins: Path | None = None
    dataset_pins_sha256: str | None = None
    code_root: Path = CODE_ROOT
    decoder_prefix: tuple[str, ...] = DECODER_PREFIX


@dataclass
class Chain:
    """State shared by the stages of one chain."""

    request: StageRequest
    executor: str = "thread"
    source: SourceManifest | None = None
    pins: dict[str, object] | None = None
    dog: watchdog.Watchdog | None = None
    dense: SourceManifest | None = None
    input_summary: dict[str, object] | None = None
    results: dict[str, object] = field(default_factory=dict)
    status_records: list[dict[str, object]] = field(default_factory=list)


# --------------------------------------------------------------------------- request checks


def check_registered(profile: Profile) -> Profile:
    """Production entry points take only the registered profile objects (RU-A F34)."""
    if PROFILES.get(profile.name) is not profile:
        raise StageRefused(
            f"profile {profile.name!r} is not a registered profile object",
            refusal_id="profile-unregistered",
        )
    return profile


def choose_executor(arm: Arm, workers: object, executor: str | None) -> str:
    """``process`` whenever workers > 1; ``thread`` with workers > 1 is refused (RU-A F40)."""
    if type(workers) is not int or not 1 <= workers <= arms.MAX_WORKERS:
        raise StageRefused(
            f"--workers must be an int from 1 to {arms.MAX_WORKERS}", refusal_id="workers-range"
        )
    if arm is not Arm.MAGNITUDE:
        if workers != 1 or executor is not None:
            raise StageRefused(
                "--workers and --executor apply to the magnitude arm only", refusal_id="executor-arm"
            )
        return "thread"
    if executor is not None and executor not in arms.EXECUTORS:
        raise StageRefused(f"unknown executor {executor!r}", refusal_id="executor-unknown")
    if executor == "thread" and workers > 1:
        raise StageRefused(
            "the thread executor with --workers > 1 is refused: it ran at about 0.5x (P2b)",
            refusal_id="thread-workers",
        )
    return executor if executor is not None else ("process" if workers > 1 else "thread")


def check_request(request: StageRequest) -> str:
    """Every rule that does not need an input's bytes; returns the executor."""
    stages = request.stages
    if not arms.chain_is_ordered(stages):
        raise StageRefused(
            "stages must be named once each, in the order " + " ".join(arms.STAGES),
            refusal_id="chain-order",
        )
    arms.check_mode(request.mode, request.profile.name, request.allow_test)
    if request.run_id is not None and arms.RUN_ID_PATTERN.fullmatch(request.run_id) is None:
        raise StageRefused("run id does not match the shared pattern", refusal_id="run-id-invalid")
    unknown = sorted(set(request.inputs) - set(arms.INPUT_NAMES))
    if unknown:
        raise StageRefused("unknown --inputs names: " + ", ".join(unknown), refusal_id="inputs-unknown")
    for stage in stages:
        missing = [name for name in arms.REQUIRED_INPUTS[stage] if name not in request.inputs]
        if missing:
            raise StageRefused(
                f"{stage} needs --inputs " + ", ".join(f"{m}=DIR" for m in missing),
                refusal_id="inputs-required",
            )
        for name in arms.REQUIRED_BY_STAGE.get(stage, ()):
            if getattr(request, name) is None:
                raise StageRefused(f"{stage} needs --{name.replace('_', '-')}", refusal_id="argument-required")
    if "score" in stages and request.arm is not Arm.ORIGINAL and "decode" not in stages:
        raise StageRefused(
            "a decoded arm is scored in the chain that decodes it (dense is local)",
            refusal_id="score-needs-decode",
        )
    if request.publish_to is not None and "publish" not in stages:
        raise StageRefused(
            "--publish-to is accepted only with the publish stage", refusal_id="publish-target-stage"
        )
    if request.arm is not Arm.ORIGINAL and request.profile.name in PROFILES:
        for stage in stages:
            for name in arms.CODEC_REQUIRED_BY_STAGE.get(stage, ()):
                if getattr(request, name) is None:
                    raise StageRefused(f"{stage} needs --{name.replace('_', '-')}", refusal_id="abort-limit-required")
    if ("score" in stages and arms.ARM_MAP[request.arm.value].device.startswith("cuda")
            and any(stage in stages for stage in ("encode", "validate"))):
        raise StageRefused(
            "CUDA encode or validate cannot share a process with score", refusal_id="cuda-score-chain"
        )
    for name in ("abort_after_projected_seconds", "decode_timeout_seconds"):
        value = getattr(request, name)
        if value is not None and (value <= 0 or not float(value) < float("inf")):
            raise StageRefused(
                f"--{name.replace('_', '-')} must be finite and positive", refusal_id="time-bound-invalid"
            )
    return choose_executor(request.arm, request.workers, request.executor)


# --------------------------------------------------------------------------- chain


def run_chain(request: StageRequest) -> dict[str, object]:
    """Run the stages in order; the codec stages (encode, validate) under one watchdog."""
    return _run_chain(request)


def _run_chain(value: StageRequest | argparse.Namespace) -> dict[str, object]:
    """Open the first stage before any fallible preparation, and publish failures after its end."""
    if value.publish_to is not None:
        check_output_separation(value.out, value.publish_to)
    if isinstance(value, argparse.Namespace):
        initial = status.StageIdentity(value.command, value.arm, value.profile, value.mode,
                                       value.run_id, value.hf_job_id)
        initial_provenance = status.Provenance(*[None] * 8)
    else:
        initial = _identity(value, next(iter(value.stages), "request"))
        initial_provenance = status.Provenance(None, None, None, None, None,
                                              value.profile.revision,
                                              arms.ARM_MAP[value.arm.value].device, value.flavor)
    chain: Chain | None = None
    publisher: FailurePublisher | None = None
    completed = False
    records: list[dict[str, object]] = []

    def measure() -> status.Resources:
        return status.Resources() if chain is None else _meter(chain, initial.stage)()

    try:
        with status.stage_status(value.out, initial, initial_provenance, meter=measure, records=records):
            if value.publish_to is not None:
                publisher = FailurePublisher(value.out, value.publish_to, run_id=value.run_id,
                                             records=records)
                publisher.start()
            request = build_request(value) if isinstance(value, argparse.Namespace) else value
            if isinstance(value, argparse.Namespace):
                check_registered(request.profile)
            chain = Chain(request, status_records=records)
            status.update_provenance(provenance(request, arms.ARM_MAP[request.arm.value].device))
            chain.executor = check_request(request)
            codec = [s for s in request.stages if s in ("encode", "validate")]
            if codec and request.arm is not Arm.ORIGINAL:
                chain.dog = watchdog.Watchdog(
                    request.out, total_units=len(codec) * (target_elements(request.profile) + 1),
                    abort_after_projected_seconds=request.abort_after_projected_seconds,
                    cgroup_root=request.cgroup_root, publish_to=request.publish_to,
                    run_id=request.run_id,
                    failure_publisher=publisher,
                )
                status.set_refusal_provider(lambda: _watchdog_refusal(chain))
                chain.dog.start()
            _reset_cuda_peak(chain, request.stages[0])
            STAGES[request.stages[0]](chain, True)
            _finish_watchdog_stage(chain, request.stages[0])
        for stage in request.stages[1:]:
            if stage not in ("encode", "validate") and chain.dog is not None:
                chain.dog.stop()
            _reset_cuda_peak(chain, stage)
            with _stage(chain, stage):
                STAGES[stage](chain, False)
            if chain.dog is not None:
                chain.dog.check()
        completed = True
        return chain.results
    finally:
        error = sys.exception()
        if chain is not None and chain.dog is not None:
            chain.dog.stop()
        if publisher is not None:
            publisher.finish(not completed and error is not None)


def target_elements(profile: Profile) -> int:
    return sum(spec.numel for spec in profile.tensor_specs().values() if spec.role is not None)


def _identity(request: StageRequest, stage: str) -> status.StageIdentity:
    return status.StageIdentity(
        stage=stage,
        arm=request.arm.value,
        profile=request.profile.name,
        mode=request.mode,
        run_id=request.run_id,
        hf_job_id=request.hf_job_id,
    )


def provenance(request: StageRequest, device: str | None) -> status.Provenance:
    """Code identities from the verified bootstrap record, or null when none was given."""
    if request.bootstrap is not None:
        return status.provenance_from_record(
            dict(request.bootstrap),
            model_revision=request.profile.revision,
            device=device,
            flavor=request.flavor,
        )
    return status.Provenance(
        source_sha=None,
        archive_sha256=None,
        hub_commit_sha=None,
        lock_sha256=None,
        image_digest=None,
        model_revision=request.profile.revision,
        device=device,
        flavor=request.flavor,
    )


def _meter(chain: Chain, stage: str) -> status.Meter:
    def measure() -> status.Resources:
        dog = chain.dog
        return status.Resources(
            bytes_written=status.bytes_under(chain.request.out),
            process_peak_rss_bytes=None if dog is None else dog.peak_rss,
            peak_cuda_bytes=_peak_cuda(chain.request.device if stage == "score" else
                                        arms.ARM_MAP[chain.request.arm.value].device),
            scratch_disk_bytes=None if dog is None else dog.peak_scratch,
        )

    return measure


def _peak_cuda(device: str | None) -> int | None:
    if device is None or not device.startswith("cuda") or "torch" not in sys.modules:
        return None
    import torch

    initialized = torch.cuda.is_initialized()  # type: ignore[no-untyped-call]  # unannotated
    return int(torch.cuda.max_memory_allocated(device)) if initialized else None


def _reset_cuda_peak(chain: Chain, stage: str) -> None:
    device = (chain.request.device if stage == "score" else
              arms.ARM_MAP[chain.request.arm.value].device)
    if device is not None and device.startswith("cuda") and "torch" in sys.modules:
        import torch

        if torch.cuda.is_initialized():  # type: ignore[no-untyped-call]
            torch.cuda.reset_peak_memory_stats(device)


def _watchdog_refusal(chain: Chain | None) -> str | None:
    if chain is None or chain.dog is None or chain.dog.aborted is None:
        return None
    return watchdog.abort_identifier(chain.dog.aborted)


def _finish_watchdog_stage(chain: Chain, stage: str) -> None:
    dog = chain.dog
    if dog is not None:
        later = chain.request.stages[chain.request.stages.index(stage) + 1:]
        if not any(name in ("encode", "validate") for name in later):
            # Join any in-flight sample before committing the last codec stage's outcome.
            dog.stop()
        dog.check()


@contextmanager
def _stage(chain: Chain, stage: str) -> Iterator[None]:
    request = chain.request
    device = request.device if stage == "score" else arms.ARM_MAP[request.arm.value].device
    with status.stage_status(request.out, _identity(request, stage), provenance(request, device),
                             meter=_meter(chain, stage), records=chain.status_records):
        status.set_refusal_provider(lambda: _watchdog_refusal(chain))
        yield
        _finish_watchdog_stage(chain, stage)


def _begin(chain: Chain, first: bool) -> None:
    if first:
        chain.executor = check_request(chain.request)


# --------------------------------------------------------------------------- inputs


def _source(chain: Chain) -> tuple[SourceManifest, dict[str, object]]:
    """The audited source and its pins, once per chain."""
    if chain.source is None or chain.pins is None:
        request = chain.request
        model = request.inputs["model"]
        chain.pins = load_input_pins(request.profile, request.model_pins)
        chain.source = inputs.resolve_model(model, request.profile, request.model_pins).source
    return chain.source, chain.pins


def hqq_dependencies(code_root: Path) -> tuple[Path, tuple[FileRecord, ...]]:
    """The vendored HQQ tree and its pinned records (``runtime.HQQ_DEPS_SHA256``)."""
    rows = runtime.read_hqq_deps(code_root / runtime.HQQ_DEPS)
    records = tuple(
        FileRecord(str(row["path"]), cast(int, row["nbytes"]), str(row["sha256"])) for row in rows
    )
    return code_root / runtime.VENDOR_DIR, records


def _progress(chain: Chain, source: SourceManifest) -> Callable[[int, int, str], None]:
    units = {t.name: (C.TensorSpec(t.shape, t.role).numel if t.role else 0) for t in source.tensors}
    dog = chain.dog

    def report(done: int, total: int, name: str) -> None:
        if dog is not None:
            dog.progress(name, done, total, units[name])

    return report


def _phase(chain: Chain, name: str) -> None:
    if chain.dog is not None:
        chain.dog.set_phase(name)


def _credit(chain: Chain) -> None:
    if chain.dog is not None:
        chain.dog.credit(1)


def original_manifest_bytes(source: SourceManifest, profile: Profile) -> bytes:
    """The canonical Original manifest (``hf32_hqq.build_original_manifest``) as bytes."""
    from quantlab import hf32_hqq, hf32_hqq_decoder

    entries = [
        hf32_hqq.tensor_wire(t, t.path.relative_to(source.snapshot).as_posix(), t.sha256)
        for t in source.tensors
    ]
    raw = C.canonical_json(
        hf32_hqq.manifest_wire(
            source, profile.revision, "original", source.state_anchor, source.files, entries
        )
    )
    built = hf32_hqq.build_original_manifest(source, source_pin=profile.revision, profile=profile)
    parsed = C.parse_package_manifest(
        raw,
        expected_contract_sha256=hf32_hqq_decoder.CONTRACT_SHA256,
        expected_source_pin=profile.revision,
        profile=profile,
    )
    if parsed != built:
        raise StageRefused(
            "the Original manifest bytes differ from build_original_manifest",
            refusal_id="original-manifest",
        )
    return raw


def _write_exclusive(path: Path, raw: bytes) -> None:
    with path.open("xb") as handle:
        handle.write(raw)


def _read_bounded(path: Path, limit: int) -> bytes:
    with path.open("rb") as handle:
        raw = handle.read(limit + 1)
    if len(raw) > limit:
        raise StageRefused(f"{path.name} is larger than {limit} bytes", refusal_id="read-cap")
    return raw


def _contract_sha256() -> str:
    from quantlab import hf32_decoder

    return hf32_decoder.CONTRACT_SHA256


def parse_manifest(raw: bytes, profile: Profile) -> C.PackageManifest:
    return C.parse_package_manifest(
        raw,
        expected_contract_sha256=_contract_sha256(),
        expected_source_pin=profile.revision,
        profile=profile,
    )


# --------------------------------------------------------------------------- encode


def check_disk(out: Path, cgroup_root: Path | None = None) -> dict[str, object]:
    """Environment facts of ``--out``; refuse a tmpfs output folder (RAM-backed)."""
    facts = (runtime.environment_facts(out) if cgroup_root is None
             else runtime.environment_facts(out, cgroup_root))
    filesystem = cast(Mapping[str, object], facts["workdir_filesystem"])
    if filesystem.get("fstype") == "tmpfs":
        raise StageRefused(
            "encode writes to job-local disk, never tmpfs: --out is on tmpfs", refusal_id="filesystem-tmpfs"
        )
    if not filesystem.get("fstype"):
        raise StageRefused(
            "encode needs a known filesystem type for --out", refusal_id="filesystem-unknown"
        )
    return facts


def encode(chain: Chain, first: bool) -> None:
    request = chain.request
    with _stage(chain, "encode"):
        _begin(chain, first)
        facts = check_disk(request.out, request.cgroup_root)
        source, pins = _source(chain)
        package = request.out / arms.PACKAGE_DIR
        spec = arms.ARM_MAP[request.arm.value]
        _phase(chain, "encode")
        if request.arm is Arm.ORIGINAL:
            package.mkdir(exist_ok=False)
            _write_exclusive(package / MANIFEST, original_manifest_bytes(source, request.profile))
        elif request.arm is Arm.MAGNITUDE:
            from quantlab import hf32_codec

            hf32_codec.encode_magnitude(
                source,
                package,
                request.workers,
                _progress(chain, source),
                profile=request.profile,
                executor=chain.executor,
                pins=pins,
            )
        else:
            from quantlab import hf32_hqq
            from quantlab.hf32_hqq import verify_dependencies

            dependencies, records = hqq_dependencies(request.code_root)
            scratch = request.out / arms.HQQ_SCRATCH_DIR
            hf32_hqq.encode_hqq(
                source,
                package,
                dependencies,
                dependency_files=records,
                source_pin=request.profile.revision,
                scratch=scratch,
                progress=_progress(chain, source),
                profile=request.profile,
                nbits=cast(int, spec.nbits),
            )
            shutil.rmtree(scratch)
            verify_dependencies(dependencies, records)
        _credit(chain)
        chain.results["encode"] = {
            "manifest_sha256": file_digests(package / MANIFEST)[1],
            "environment": facts,
        }


# --------------------------------------------------------------------------- validate


def _payload_spans(path: Path) -> tuple[int, dict[str, tuple[int, int]]]:
    """Header length and data spans of one Safetensors file; spans must tile the data exactly."""
    with path.open("rb") as handle:
        prefix = handle.read(8)
        if len(prefix) != 8:
            raise StageRefused(f"{path.name}: no Safetensors header", refusal_id="payload-header-missing")
        length = struct.unpack("<Q", prefix)[0]
        if not 0 < length <= C.MAX_SOURCE_HEADER_BYTES:
            raise StageRefused(
                f"{path.name}: header length outside the allowed range", refusal_id="payload-header-length"
            )
        header = C.read_json(handle.read(length), limit=C.MAX_SOURCE_HEADER_BYTES)
    spans: dict[str, tuple[int, int]] = {}
    for name, value in header.items():
        if name == "__metadata__":
            continue
        row = C.object_fields(value, {"dtype", "shape", "data_offsets"})
        start, stop = (C.uint(item) for item in C.sequence(row["data_offsets"], 2))
        spans[name] = (start, stop)
    cursor = 0
    for start, stop in sorted(spans.values()):
        if start != cursor or stop < start:
            raise StageRefused(f"{path.name}: data spans do not tile the data", refusal_id="payload-spans")
        cursor = stop
    if 8 + length + cursor != path.stat().st_size:
        raise StageRefused(
            f"{path.name}: header plus data spans differ from the file size", refusal_id="payload-file-size"
        )
    return length, spans


def stream_bytes(manifest: C.PackageManifest, root: Path) -> dict[str, object]:
    """Target and untouched payload bytes per stream, from the hash-bound manifest and the
    payload headers (RU-A F7). Every payload file is checked: 8 + header + spans = file size,
    and its size equals the manifest's record. Magnitude streams: codes, mask, protected,
    scales, coefficients; HQQ: packed, scale, zero; Original: the BF16 ``words`` of each tensor
    in its shard. Coefficients are reported separately from the registered compressed-arm
    numerator. Bits per target weight = 8 * target_payload_bytes / target_elements."""
    sizes = {row.path: row.nbytes for row in manifest.files}
    files: dict[str, tuple[int, dict[str, tuple[int, int]]]] = {}
    target: dict[str, int] = {}
    untouched: dict[str, int] = {}
    elements = 0
    for entry in manifest.tensors:
        relative = entry.payloads[0]
        if relative not in files:
            path = root / relative
            if path.stat().st_size != sizes[relative]:
                raise StageRefused(
                    f"{relative}: size differs from the manifest record", refusal_id="payload-manifest-size"
                )
            files[relative] = _payload_spans(path)
        _, spans = files[relative]
        if manifest.arm is Arm.ORIGINAL:
            start, stop = spans[entry.name]
            streams = {"words": stop - start}
        else:
            streams = {name: stop - start for name, (start, stop) in spans.items()}
        bucket = target if entry.role is not None else untouched
        for name, nbytes in streams.items():
            bucket[name] = bucket.get(name, 0) + nbytes
        if entry.role is not None:
            elements += C.TensorSpec(entry.shape, entry.role).numel
    if set(target) - {"codes", "mask", "protected", "scales", "packed", "scale", "zero",
                      "words", "coefficients"}:
        raise StageRefused("target payload has an unregistered stream", refusal_id="target-stream")
    return {
        "target_elements": elements,
        "target_stream_bytes": dict(sorted(target.items())),
        "target_payload_bytes": sum(size for name, size in target.items()
                                    if name in {"codes", "mask", "protected", "scales",
                                                "packed", "scale", "zero", "words"}),
        "coefficients_bytes": target.get("coefficients", 0),
        "untouched_stream_bytes": dict(sorted(untouched.items())),
        "untouched_payload_bytes": sum(untouched.values()),
        "payload_header_bytes": sum(8 + length for length, _ in files.values()),
        "payload_files": len(files),
    }


def _file_rows(rows: list[FileRecord]) -> list[dict[str, object]]:
    ordered = sorted(rows, key=lambda row: row.path.encode("utf-8"))
    return [{"path": row.path, "nbytes": row.nbytes, "sha256": row.sha256} for row in ordered]


def validate(chain: Chain, first: bool) -> None:
    request = chain.request
    with _stage(chain, "validate"):
        _begin(chain, first)
        source, pins = _source(chain)
        package = request.out / arms.PACKAGE_DIR
        raw = _read_bounded(package / MANIFEST, C.MAX_MANIFEST_BYTES)
        manifest_sha256 = hashlib.sha256(raw).hexdigest()
        manifest_row = FileRecord(MANIFEST, len(raw), manifest_sha256)
        spec = arms.ARM_MAP[request.arm.value]
        _phase(chain, "validate")
        validator: dict[str, object]
        anchor: str | None
        if request.arm is Arm.ORIGINAL:
            if raw != original_manifest_bytes(source, request.profile):
                raise StageRefused(
                    "package/manifest.json is not the source's Original manifest",
                    refusal_id="original-source-manifest",
                )
            anchor, files_root = source.state_anchor, "model"
            files = _file_rows([*source.files])
            validator = {"original_manifest_rederived": True}
            payload_root = source.snapshot
        elif request.arm is Arm.MAGNITUDE:
            from quantlab import hf32_codec

            result = hf32_codec.validate_magnitude(
                source,
                package,
                request.workers,
                _progress(chain, source),
                profile=request.profile,
                executor=chain.executor,
                pins=pins,
            )
            anchor, files_root = cast(str, result["state_anchor"]), "package"
            files = cast(list[dict[str, object]], result["files"])
            validator = {"diagnostics": result["diagnostics"]}
            payload_root = package
        else:
            from quantlab import hf32_hqq
            from quantlab.hf32_hqq import verify_dependencies

            dependencies, records = hqq_dependencies(request.code_root)
            validator = hf32_hqq.validate_hqq(
                source,
                package,
                dependencies,
                dependency_files=records,
                source_pin=request.profile.revision,
                expected_manifest_sha256=manifest_sha256,
                progress=_progress(chain, source),
                profile=request.profile,
                nbits=cast(int, spec.nbits),
            )
            verify_dependencies(dependencies, records)
            anchor, files_root = None, "package"
            files = []
            payload_root = package
        _credit(chain)
        manifest = parse_manifest(raw, request.profile)
        if anchor is None:
            # HQQ: validate_hqq replayed every tensor's decoded digest; the manifest's anchor
            # over them is recomputed from the dense tensors at decode.
            anchor, files = manifest.decoded_anchor, _file_rows([*manifest.files, manifest_row])
            check_hqq_file_set(manifest, source, request.code_root)
            check_package_vendor(package, request.code_root)
        if manifest.arm is not request.arm:
            raise StageRefused(
                f"package arm {manifest.arm.value} is not {request.arm.value}", refusal_id="package-arm"
            )
        summary: dict[str, object] = {
            "format": SUMMARY_FORMAT,
            "profile": request.profile.name,
            "model_revision": request.profile.revision,
            "arm": request.arm.value,
            "mode": request.mode,
            "run_id": request.run_id,
            "hf_job_id": request.hf_job_id,
            "validated_anchor": anchor,
            "source_anchor": source.state_anchor,
            "manifest_sha256": manifest_sha256,
            "manifest_nbytes": len(raw),
            "files_root": files_root,
            "files": files,
            "package_bytes": sum(cast(int, row["nbytes"]) for row in files),
            "stream_bytes": stream_bytes(manifest, payload_root),
            "validator": validator,
            "executor": chain.executor if request.arm is Arm.MAGNITUDE else None,
            "workers": request.workers,
            "encode_environment": cast(
                Mapping[str, object], chain.results.get("encode", {})
            ).get("environment"),
            "provenance": asdict(provenance(request, spec.device)),
        }
        _write_exclusive(request.out / arms.VALIDATION_SUMMARY, C.canonical_json(summary))
        chain.results["validate"] = summary


# --------------------------------------------------------------------------- decode


def decoder_environment(environment: Mapping[str, str]) -> dict[str, str]:
    """Keep runtime/CUDA configuration; remove HF variables and token names."""
    return {name: value for name, value in environment.items()
            if not name.upper().startswith(("HF_", "AWS_", "HUGGING"))
            and not name.upper().endswith(("TOKEN", "_API_KEY", "_SECRET", "_PASSWORD",
                                          "_CREDENTIAL", "_CREDENTIALS"))}


def _decode_child(command: list[str], timeout: float | None) -> subprocess.CompletedProcess[str]:
    """Drain both pipes while retaining at most 64 KiB each; always reap a timed-out child."""
    from cloudrun.probe import POLL_SECONDS, process_members, stop_process_tree

    buffers = [bytearray(), bytearray()]
    overflow = [False, False]
    overflowed = threading.Event()
    child = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             env=decoder_environment(os.environ))
    members: dict[int, object] = {}
    def drain(index: int) -> None:
        pipe = child.stdout if index == 0 else child.stderr
        assert pipe is not None
        while chunk := pipe.read(8192):
            room = DECODER_OUTPUT_BYTES - len(buffers[index])
            buffers[index].extend(chunk[:room])
            overflow[index] |= len(chunk) > room
            if overflow[index]:
                overflowed.set()

    readers = [threading.Thread(target=drain, args=(index,), daemon=True) for index in (0, 1)]
    deadline = None if timeout is None else time.monotonic() + timeout
    try:
        for reader in readers:
            reader.start()
        while child.poll() is None:
            members.update({p.pid: p for p in process_members(child.pid)})
            remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
            if remaining == 0:
                assert timeout is not None
                raise subprocess.TimeoutExpired(command, timeout)
            if overflowed.wait(POLL_SECONDS if remaining is None else min(POLL_SECONDS, remaining)):
                raise DecodeFailed("decoder output exceeds the capture bound",
                                   refusal_id="decode-output-limit")
    finally:
        try:
            if child.poll() is None or any(overflow):
                stop_process_tree(child.pid, timeout=watchdog.GRACE_SECONDS,
                                  known=list(members.values()))
            code = child.wait(timeout=watchdog.GRACE_SECONDS)
        finally:
            join_deadline = time.monotonic() + watchdog.GRACE_SECONDS
            for reader in readers:
                if reader.ident is not None:
                    reader.join(max(0.0, join_deadline - time.monotonic()))
            if any(reader.is_alive() for reader in readers):
                stop_process_tree(child.pid, timeout=max(0.0, join_deadline - time.monotonic()),
                                  known=list(members.values()))
                if sys.exception() is None:
                    raise DecodeFailed("decoder pipe readers did not stop", refusal_id="decode-pipes-timeout")
            else:
                for pipe in (child.stdout, child.stderr):
                    if pipe is not None:
                        pipe.close()
    stdout, stderr = (bytes(buffer).decode("utf-8", errors="replace") for buffer in buffers)
    if any(overflow):
        sys.stderr.write(stderr)
        raise DecodeFailed("decoder output exceeds the capture bound", refusal_id="decode-output-limit")
    return subprocess.CompletedProcess(command, code, stdout, stderr)


def read_summary(root: Path, request: StageRequest) -> dict[str, object]:
    """The encode job's validation summary; it must name this arm and profile."""
    summary = C.read_json(
        _read_bounded(root / arms.VALIDATION_SUMMARY, MAX_SUMMARY_BYTES), limit=MAX_SUMMARY_BYTES
    )
    if set(summary) != SUMMARY_KEYS:
        raise StageRefused("validation summary has missing or extra keys", refusal_id="summary-schema")
    if summary.get("format") != SUMMARY_FORMAT:
        raise StageRefused("validation summary has another format", refusal_id="summary-format")
    if (summary.get("arm"), summary.get("profile")) != (request.arm.value, request.profile.name):
        raise StageRefused(
            "validation summary names another arm or profile", refusal_id="summary-arm-profile"
        )
    summary_run_id = summary.get("run_id")
    if (not isinstance(summary_run_id, str)
            or arms.RUN_ID_PATTERN.fullmatch(summary_run_id) is None):
        raise StageRefused("validation summary needs a nonempty run_id", refusal_id="summary-run-id")
    if summary.get("mode") != request.mode:
        raise StageRefused("validation summary names another mode", refusal_id="summary-mode")
    if summary.get("model_revision") != request.profile.revision:
        raise StageRefused(
            "validation summary names another model revision", refusal_id="summary-model-revision"
        )
    C.digest(summary["manifest_sha256"])
    C.digest(summary["validated_anchor"])
    return summary


def decoder_command(
    arm: Arm, package: Path, dense: Path, anchor: str, profile: Profile, manifest_sha256: str
) -> list[str]:
    """The standalone decoder's command line, profile name last (RU-A F6)."""
    decoder = arms.ARM_MAP[arm.value].decoder
    if decoder is None:
        raise StageRefused(f"the {arm.value} arm has no decoder", refusal_id="decoder-missing")
    script = str(package / decoder)
    if arm is Arm.MAGNITUDE:
        return [script, str(package), str(dense), anchor, profile.name]
    return [script, str(package), str(dense), anchor, profile.revision, manifest_sha256,
            profile.name]


def _check_decoder_bytes(package: Path, decoder: str, code_root: Path) -> None:
    """The package's decoder and contract must be this archive's bytes."""
    for name in (decoder, "hf32_contract.py"):
        if file_digests(package / name)[1] != file_digests(code_root / "quantlab" / name)[1]:
            raise StageRefused(
                f"package {name} differs from this code archive's copy", refusal_id="decoder-code-mismatch"
            )


def check_hqq_file_set(
    manifest: C.PackageManifest, source: SourceManifest, code_root: Path
) -> None:
    """An HQQ package holds exactly what ``encode_hqq`` writes: one payload per tensor, the
    source's copied assets, the decoder, the contract, the vendored subset and the manifest.
    (``verify_package`` checks the files against the manifest, not this set.)"""
    from quantlab.hf32_hqq import ASSETS, vendor_paths

    dependencies, records = hqq_dependencies(code_root)
    expected = {f"tensors/{index:04d}.safetensors" for index in range(len(source.tensors))}
    expected |= {row.path for row in source.files if row.path in ASSETS}
    expected |= {"hf32_hqq_decoder.py", "hf32_contract.py"}
    expected |= {"vendor/" + name for name in vendor_paths(dependencies, records)}
    listed = {row.path for row in manifest.files}
    if listed != expected:
        raise StageRefused(
            "package file check: the HQQ package's files differ from what encode writes "
            f"(missing: {sorted(expected - listed)}; extra: {sorted(listed - expected)})",
            refusal_id="hqq-file-set",
        )


def check_package_vendor(package: Path, code_root: Path) -> None:
    """HQQ decode imports ``hqq``, ``termcolor`` and ``einops`` from ``package/vendor``. Those bytes
    must be exactly the pinned subset that ``encode_hqq`` copies (``hf32_hqq.vendor_paths`` of the
    ``hqq-deps.json`` records, at the same relative paths): every file present with its pinned
    size and SHA-256, and no other file, bytecode caches included. Links fail the inventory."""
    from quantlab.hf32_hqq import vendor_paths

    dependencies, records = hqq_dependencies(code_root)
    pinned = {row.path: row for row in records}
    expected = {name: pinned[name] for name in vendor_paths(dependencies, records)}
    observed = {row.path: row for row in C.inventory_regular_files(package / "vendor")}
    if observed != expected:
        missing = sorted(set(expected) - set(observed))
        extra = sorted(set(observed) - set(expected))
        changed = sorted(p for p in set(expected) & set(observed) if expected[p] != observed[p])
        raise StageRefused(
            "package vendor check: the vendored HQQ runtime differs from the pinned records "
            f"(missing: {missing}; extra: {extra}; changed: {changed})",
            refusal_id="hqq-vendor",
        )


def checked_input_manifest(package: Path, summary: Mapping[str, object]) -> tuple[bytes, str]:
    """Bind the bounded manifest bytes to the encode job's validation summary."""
    raw = _read_bounded(package / MANIFEST, C.MAX_MANIFEST_BYTES)
    manifest_sha256 = hashlib.sha256(raw).hexdigest()
    if manifest_sha256 != summary["manifest_sha256"]:
        raise StageRefused(
            "input manifest SHA-256 differs from the validation summary", refusal_id="input-manifest-hash"
        )
    return raw, manifest_sha256


def decode(chain: Chain, first: bool) -> None:
    request = chain.request
    with _stage(chain, "decode"):
        _begin(chain, first)
        root = request.inputs.get("input-run", request.out)
        summary = read_summary(root, request)
        package = root / arms.PACKAGE_DIR
        raw, manifest_sha256 = checked_input_manifest(package, summary)
        chain.input_summary = summary
        anchor = cast(str, summary["validated_anchor"])
        if request.arm is Arm.ORIGINAL:
            chain.results["decode"] = {"dense": None, "anchor": anchor}
            return
        decoder = cast(str, arms.ARM_MAP[request.arm.value].decoder)
        _check_decoder_bytes(package, decoder, request.code_root)
        if arms.ARM_MAP[request.arm.value].nbits is not None:
            check_package_vendor(package, request.code_root)
        dense = request.out / arms.DENSE_DIR
        executable = package
        if request.arm is Arm.MAGNITUDE:
            executable = request.out / arms.DECODER_CODE_DIR
            executable.mkdir()
            for name in (decoder, "hf32_contract.py"):
                with (package / name).open("rb") as reader, (executable / name).open("xb") as writer:
                    shutil.copyfileobj(reader, writer)
            _check_decoder_bytes(executable, decoder, request.code_root)
        arguments = decoder_command(request.arm, package, dense, anchor, request.profile,
                                    manifest_sha256)
        arguments[0] = str(executable / decoder)
        command = [
            *request.decoder_prefix,
            *arguments,
        ]
        completed = _decode_child(command, request.decode_timeout_seconds)
        sys.stderr.write(completed.stderr)
        sys.stderr.flush()
        if completed.returncode != 0:
            raise DecodeFailed(
                f"{decoder} exited {completed.returncode}: {completed.stdout.strip()[-500:]}",
                refusal_id="decode-child-exit",
            )
        reported = json.loads(completed.stdout)
        if not isinstance(reported, dict) or reported.get("state_anchor") != anchor:
            raise DecodeFailed(f"{decoder} reported another state anchor", refusal_id="decode-anchor")
        entries = json.loads(raw)["tensors"]
        chain.dense = dense_source(dense, entries, anchor, profile=request.profile)
        chain.results["decode"] = {"dense": str(dense), "anchor": anchor}


# --------------------------------------------------------------------------- score and publish


def score_stage(chain: Chain, first: bool) -> None:
    """``cloudrun.score.run_score`` writes the score status lines; a chain that starts with score
    checks its request inside them (``precheck``)."""
    request = chain.request
    from cloudrun import score

    summary = chain.input_summary
    def input_validation() -> Mapping[str, object]:
        if summary is not None:
            return summary
        root = request.inputs["input-run"]
        checked = read_summary(root, request)
        checked_input_manifest(root / arms.PACKAGE_DIR, checked)
        return checked

    decoded = request.arm is not Arm.ORIGINAL
    score_request = score.ScoreRequest(
        arm=request.arm,
        profile=request.profile,
        mode=request.mode,
        allow_test=request.allow_test,
        # A missing input is refused by the request check (``precheck``) before any use.
        model_dir=cast(Path, request.inputs.get("model")),
        data_layout=cast(str, request.data_layout),
        data_roots={
            "wikitext": cast(Path, request.inputs.get("wikitext")),
            "arc": cast(Path, request.inputs.get("arc")),
        },
        reference_root=cast(Path, request.inputs.get("reference")),
        out=request.out,
        device=cast(str, request.device),
        run_id=request.run_id,
        hf_job_id=request.hf_job_id,
        flavor=request.flavor,
        model_pins=request.model_pins,
        dataset_pins=request.dataset_pins or inputs.DATASET_PINS_PATH,
        dataset_pins_sha256=request.dataset_pins_sha256 or inputs.DATASET_PINS_SHA256,
        input_validation=input_validation if summary or "input-run" in request.inputs else None,
        source=chain.dense if decoded else None,
        anchor=cast(str, summary["validated_anchor"]) if decoded and summary else None,
        input_run_id=cast("str | None", summary["run_id"]) if summary else None,
        input_manifest_sha256=(
            cast(str, summary["manifest_sha256"]) if summary else None
        ),
    )
    chain.results["score"] = score.run_score(
        score_request,
        provenance(request, request.device),
        precheck=(lambda: _begin(chain, first)) if first else None,
    )


def publish_stage(chain: Chain, first: bool) -> None:
    request = chain.request
    with _stage(chain, "publish"):
        _begin(chain, first)
        chain.results["publish"] = publish(
            request.out, cast(Path, request.publish_to), run_id=request.run_id
        )
        status.set_end_writer(lambda end: publish_terminal(
            request.out, cast(Path, request.publish_to), record=end))


STAGES: Mapping[str, Callable[[Chain, bool], None]] = {
    "encode": encode,
    "validate": validate,
    "decode": decode,
    "score": score_stage,
    "publish": publish_stage,
}


# --------------------------------------------------------------------------- command line


def parse_inputs(values: object) -> dict[str, Path]:
    """``NAME=DIR`` pairs; each name once, from ``arms.INPUT_NAMES``."""
    pairs: dict[str, Path] = {}
    for value in cast(list[str], values or []):
        name, separator, folder = value.partition("=")
        if not separator or not folder or name not in arms.INPUT_NAMES:
            raise StageRefused(
                f"--inputs takes NAME=DIR with NAME in {', '.join(arms.INPUT_NAMES)}",
                refusal_id="inputs-syntax",
            )
        if name in pairs:
            raise StageRefused(f"--inputs names {name} twice", refusal_id="inputs-duplicate")
        pairs[name] = Path(folder)
    return pairs


def build_request(args: argparse.Namespace) -> StageRequest:
    bootstrap = (
        None if args.bootstrap_record is None
        else runtime.read_bootstrap_record(args.bootstrap_record)
    )
    return StageRequest(
        stages=(args.command, *args.then),
        arm=Arm(args.arm),
        profile=profile_named(args.profile),
        mode=args.mode,
        out=args.out,
        inputs=parse_inputs(args.inputs),
        allow_test=args.allow_test,
        publish_to=args.publish_to,
        data_layout=args.data_layout,
        device=args.device,
        executor=args.executor,
        workers=args.workers,
        abort_after_projected_seconds=args.abort_after_projected_seconds,
        decode_timeout_seconds=args.decode_timeout_seconds,
        cgroup_root=args.cgroup_root,
        run_id=args.run_id,
        hf_job_id=args.hf_job_id,
        flavor=args.flavor,
        bootstrap=bootstrap,
    )


def run_command(args: argparse.Namespace) -> int:
    """``python -m cloudrun <stage> [<stage> ...]``: the production entry of every stage."""
    _run_chain(args)
    return 0
