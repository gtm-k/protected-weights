"""Tensor-at-a-time native HQQ packages (4 or 8 bits) and actual Original inventory."""

from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import math
import os
import shutil
import stat
import struct
import sys
import tempfile
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType
from typing import cast

import torch
from safetensors.torch import load_file, save_file

from quantlab.hf32_contract import (
    HQQ_NBITS,
    MAX_PACKAGE_FILES,
    MAX_PAYLOAD_HEADER_BYTES,
    MAX_TARGET_PAYLOAD_BYTES,
    MAX_UNTOUCHED_PAYLOAD_BYTES,
    Arm,
    Check,
    ErrorCode,
    FileRecord,
    HF32Error,
    PackageManifest,
    Profile,
    TensorSpec,
    canonical_json,
    check_tied_alias,
    digest,
    inventory_regular_files,
    parse_package_manifest,
    relative_path,
    streamed_state_anchor,
)
from quantlab.hf32_hqq_decoder import (
    CONTRACT_SHA256,
    dense_blocks,
    packed_count,
    payload_header,
    raw_hash,
    validate_arrays,
    validate_metadata,
)
from quantlab.hf32_source import (
    SourceManifest,
    SourceTensor,
    file_digests,
    iter_source_tensors,
)

PINS = {"hqq": "0.2.8.post1", "termcolor": "3.1.0", "einops": "0.8.1"}
ASSETS = {
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
}
# A Hub model repo also holds these at its top level, and the pins do not list them. They are too
# small to hold weights, so ignoring them cannot make Original's storage look smaller.
HUB_ONLY_FILES = frozenset({".gitattributes", "LICENSE", "README.md"})
HUB_ONLY_MAX_BYTES = 1 << 20
Progress = Callable[[int, int, str], None]


def hqq_arm(nbits: int) -> Arm:
    """The HQQ arm of a bit width (``HQQ_NBITS``: 4 -> hqq4, 8 -> hqq8); any other fails."""
    for arm, width in HQQ_NBITS.items():
        if type(nbits) is int and nbits == width:
            return arm
    raise HF32Error(ErrorCode.CONFIG, check=Check.PAYLOAD)


def target_payload_bound(numel: int, nbits: int) -> int:
    """Upper bound of one target payload file: packed codes, scale and zero, and header."""
    hqq_arm(nbits)
    return packed_count(numel, nbits) + numel // 128 * 8 + 8 + MAX_PAYLOAD_HEADER_BYTES


def verify_dependencies(root: Path, expected: tuple[FileRecord, ...]) -> None:
    """Caller supplies the frozen runtime/build inventory, never trust new hashes."""
    # The frozen uv dependency installation has regular cache hardlinks. These
    # are read-only inputs authenticated to the supplied hashes, never package
    # outputs (whose shared inventory deliberately forbids all hardlinks).
    if (
        not expected
        or len(expected) > MAX_PACKAGE_FILES
        or sum(row.nbytes for row in expected) > MAX_TARGET_PAYLOAD_BYTES
        or [row.path for row in expected] != sorted({row.path for row in expected})
    ):
        raise HF32Error(ErrorCode.FREEZE_MISMATCH, check=Check.RUNTIME)
    for row in expected:
        relative_path(row.path)
        digest(row.sha256)
        if type(row.nbytes) is not int or row.nbytes < 0 or Path(row.path).suffix == ".pyc":
            raise HF32Error(check=Check.RUNTIME)
    frozen = {row.path for row in expected}
    observed = []
    count = 0
    for ancestor in (root, *root.parents):
        info = ancestor.lstat()
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
            raise HF32Error(check=Check.RUNTIME)
    for path in sorted(root.rglob("*"), key=lambda p: p.relative_to(root).as_posix()):
        count += 1
        if count > MAX_PACKAGE_FILES:
            raise HF32Error(ErrorCode.RESOURCE_CAP, check=Check.RUNTIME)
        before = path.lstat()
        if stat.S_ISLNK(before.st_mode) or getattr(before, "st_file_attributes", 0) & 0x400:
            raise HF32Error(check=Check.RUNTIME)
        if stat.S_ISDIR(before.st_mode):
            continue
        if not stat.S_ISREG(before.st_mode):
            raise HF32Error(check=Check.RUNTIME)
        relative = path.relative_to(root).as_posix()
        # These bytes are deliberately NOT imported. Only the verified files
        # enter the cache-free private runtime below; no cache is copied.
        if relative not in frozen and path.parent.name == "__pycache__" and path.suffix == ".pyc":
            continue
        checksum = hashlib.sha256()
        with path.open("rb") as handle:
            opened = os.fstat(handle.fileno())
            if (opened.st_dev, opened.st_ino) != (before.st_dev, before.st_ino):
                raise HF32Error(check=Check.RUNTIME)
            for raw in iter(lambda: handle.read(1024 * 1024), b""):
                checksum.update(raw)
        after = path.lstat()
        if (after.st_size, after.st_mtime_ns, after.st_ino) != (
            before.st_size,
            before.st_mtime_ns,
            before.st_ino,
        ):
            raise HF32Error(check=Check.RUNTIME)
        observed.append(
            FileRecord(path.relative_to(root).as_posix(), before.st_size, checksum.hexdigest())
        )
    if tuple(observed) != expected or not observed:
        raise HF32Error(ErrorCode.FREEZE_MISMATCH, check=Check.RUNTIME)
    for name, version in PINS.items():
        distribution = importlib.metadata.PathDistribution(root / f"{name}-{version}.dist-info")
        if distribution.version != version:
            raise HF32Error(ErrorCode.FREEZE_MISMATCH, check=Check.RUNTIME)


@contextmanager
def native_runtime(dependencies: Path, expected: tuple[FileRecord, ...]) -> Iterator[ModuleType]:
    """Execute only copied, reverified frozen bytes; never read input pyc caches."""
    verify_dependencies(dependencies, expected)
    if any(name.split(".")[0] in PINS for name in sys.modules):
        raise HF32Error(ErrorCode.FREEZE_MISMATCH, check=Check.RUNTIME)
    with tempfile.TemporaryDirectory(prefix="hf32-hqq-") as temporary:
        root = Path(temporary)
        for row in expected:
            target = root / row.path
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(dependencies / row.path, target)
        verify_dependencies(root, expected)
        previous_bytecode = sys.dont_write_bytecode
        previous_aten = sys.modules.get("hqq_aten")
        sys.dont_write_bytecode = True
        sys.modules["hqq_aten"] = None  # type: ignore[assignment]
        sys.path.insert(0, str(root))
        os.environ.setdefault("USERNAME", "quantlab-worker")
        try:
            module = importlib.import_module("hqq.core.quantize")
            for name in ("hqq", "termcolor", "einops", "hqq.core.quantize"):
                imported = importlib.import_module(name)
                if not Path(str(imported.__file__)).resolve().is_relative_to(root):
                    raise HF32Error(ErrorCode.FREEZE_MISMATCH, check=Check.RUNTIME)
            yield module
            verify_dependencies(root, expected)
        finally:
            sys.path.remove(str(root))
            sys.dont_write_bytecode = previous_bytecode
            for name in list(sys.modules):
                if name.split(".")[0] in PINS:
                    del sys.modules[name]
            if previous_aten is None:
                sys.modules.pop("hqq_aten", None)
            else:
                sys.modules["hqq_aten"] = previous_aten


def check_output_paths(source: Path, package: Path, scratch: Path) -> None:
    paths = [path.resolve() for path in (source, package, scratch)]
    for index, path in enumerate(paths):
        for other in paths[index + 1 :]:
            if path.is_relative_to(other) or other.is_relative_to(path):
                raise HF32Error(check=Check.PACKAGE)
    for path in (package, scratch):
        for ancestor in (path.absolute(), *path.absolute().parents):
            if ancestor.exists() and (
                ancestor.is_symlink() or getattr(ancestor.lstat(), "st_file_attributes", 0) & 0x400
            ):
                raise HF32Error(check=Check.PACKAGE)
        if path.exists():
            raise HF32Error(check=Check.PACKAGE)


def package_bounds(
    specs: Mapping[str, TensorSpec], vendor_files: int, *, nbits: int
) -> dict[str, int]:
    """Metadata-only bounds at bit width ``nbits``; called before any allocation or write."""
    hqq_arm(nbits)
    target = [spec for spec in specs.values() if spec.role is not None]
    untouched = [spec for spec in specs.values() if spec.role is None]
    if type(vendor_files) is not int or vendor_files < 1 or not specs or not target:
        raise HF32Error(check=Check.PACKAGE)
    largest_target = max(target_payload_bound(spec.numel, nbits) for spec in target)
    largest_untouched = max(
        (2 * spec.numel + 8 + MAX_PAYLOAD_HEADER_BYTES for spec in untouched), default=0
    )
    # Six source assets, one decoder, one byte-identical contract, one manifest.
    count = len(specs) + vendor_files + len(ASSETS) + 3
    if (
        count > MAX_PACKAGE_FILES
        or largest_target > MAX_TARGET_PAYLOAD_BYTES
        or largest_untouched > MAX_UNTOUCHED_PAYLOAD_BYTES
        or any(spec.numel % 256 for spec in target)
    ):
        raise HF32Error(ErrorCode.RESOURCE_CAP, check=Check.PACKAGE)
    return {
        "target_files": len(target),
        "untouched_files": len(untouched),
        "files": count,
        "largest_target_payload": largest_target,
        "largest_untouched_payload": largest_untouched,
    }


def original_inventory(source: SourceManifest) -> dict[str, object]:
    """Count the actual source receipt in place, with no duplicate or thin proxy."""
    listed = {row.path for row in source.files}
    actual = tuple(
        row
        for row in inventory_regular_files(source.snapshot)
        if row.path in listed or row.path not in HUB_ONLY_FILES or row.nbytes > HUB_ONLY_MAX_BYTES
    )
    if actual != source.files:
        raise HF32Error(check=Check.SOURCE_FILE)
    return {
        "complete_bytes": sum(row.nbytes for row in source.files),
        "file_count": len(source.files),
        "files": [file_wire(row) for row in source.files],
    }


def _check_source(source: SourceManifest, profile: Profile) -> None:
    specs = profile.tensor_specs()
    if source.revision != profile.revision or [
        (t.name, TensorSpec(t.shape, t.role)) for t in iter_source_tensors(source)
    ] != list(specs.items()):
        raise HF32Error(check=Check.SOURCE_TENSOR)
    check_tied_alias(profile, {t.name: t.sha256 for t in source.tensors}, check=Check.SOURCE_TENSOR)
    if (
        streamed_state_anchor((t.name, t.shape, t.blocks()) for t in source.tensors)
        != source.state_anchor
    ):
        raise HF32Error(check=Check.STATE_ANCHOR)


def build_original_manifest(
    source: SourceManifest, *, source_pin: str, profile: Profile
) -> PackageManifest:
    _check_source(source, profile)
    original_inventory(source)
    entries = []
    for tensor in source.tensors:
        relative = tensor.path.relative_to(source.snapshot).as_posix()
        if relative not in {row.path for row in source.files}:
            raise HF32Error(check=Check.PACKAGE)
        entries.append(tensor_wire(tensor, relative, tensor.sha256))
    raw = canonical_json(
        manifest_wire(source, source_pin, "original", source.state_anchor, source.files, entries)
    )
    return parse_package_manifest(
        raw, expected_contract_sha256=CONTRACT_SHA256, expected_source_pin=source_pin,
        profile=profile,
    )


def read_target(tensor: SourceTensor, *, nbits: int) -> torch.Tensor:
    spec = TensorSpec(tensor.shape, tensor.role)
    hqq_arm(nbits)
    if (
        spec.role is None
        or spec.numel % 256
        or tensor.nbytes != 2 * spec.numel
        or target_payload_bound(spec.numel, nbits) > MAX_TARGET_PAYLOAD_BYTES
    ):
        raise HF32Error(ErrorCode.RESOURCE_CAP, check=Check.PAYLOAD, tensor_name=tensor.name)
    output = torch.empty(spec.shape, dtype=torch.bfloat16)
    raw = output.reshape(-1).view(torch.uint8)
    offset = 0
    for block in tensor.blocks():
        if offset + len(block) > tensor.nbytes:
            raise HF32Error(check=Check.SOURCE_TENSOR, tensor_name=tensor.name)
        raw[offset : offset + len(block)].copy_(
            torch.frombuffer(bytearray(block), dtype=torch.uint8)
        )
        offset += len(block)
    if offset != tensor.nbytes:
        raise HF32Error(check=Check.SOURCE_TENSOR, tensor_name=tensor.name)
    return output


def native_quantize(
    tensor: torch.Tensor,
    dependencies: Path,
    dependency_files: tuple[FileRecord, ...],
    *,
    nbits: int,
) -> tuple[dict[str, torch.Tensor], dict[str, object], torch.Tensor]:
    """Exact historical FP32 CUDA preset at ``nbits`` (4 or 8); never a CPU fallback.

    Only ``nbits`` varies; every other preset literal and the dequantization lines are
    276daef's (the P3 preset-equality test compares them with the golden file).
    """
    hqq_arm(nbits)
    if (
        tensor.dtype != torch.bfloat16
        or tensor.device.type != "cpu"
        or tensor.ndim != 2
        or tensor.shape[1] % 128
        or tensor.numel() % 256
        or not torch.isfinite(tensor).all()
    ):
        raise HF32Error(check=Check.PAYLOAD)
    if target_payload_bound(tensor.numel(), nbits) > MAX_TARGET_PAYLOAD_BYTES:
        raise HF32Error(ErrorCode.RESOURCE_CAP, check=Check.PAYLOAD)
    with native_runtime(dependencies, dependency_files) as native:
        quantizer = native.Quantizer
        if not torch.cuda.is_available():
            raise HF32Error(ErrorCode.CONFIG, check=Check.RUNTIME)
        source = tensor.to(dtype=torch.float32, device="cuda:0")
        packed, meta = quantizer.quantize(
            source,
            nbits=nbits,
            channel_wise=True,
            group_size=128,
            axis=1,
            optimize=True,
            round_zero=False,
            bitpack=True,
            view_as_float=False,
            compute_dtype=torch.float32,
            device="cuda:0",
        )
        del source
        meta["compute_dtype"] = torch.float32
        output = cast(torch.Tensor, quantizer.dequantize(packed, meta))
        if output.dtype != torch.float32 or not torch.isfinite(output).all():
            raise HF32Error(check=Check.RECONSTRUCTION)
        metadata: dict[str, object] = {}
        for key, value in meta.items():
            if isinstance(value, torch.Tensor):
                if key not in {"scale", "zero"}:
                    raise HF32Error(check=Check.PAYLOAD)
                metadata[key] = str(value.dtype).removeprefix("torch.")
            elif isinstance(value, torch.dtype):
                metadata[key] = str(value).removeprefix("torch.")
            elif isinstance(value, torch.Size):
                metadata[key] = list(value)
            elif value is None or type(value) in {str, bool, int, float}:
                metadata[key] = value
            else:
                raise HF32Error(check=Check.PAYLOAD)
        arrays = {
            "packed": packed.detach().cpu().contiguous(),
            "scale": meta["scale"].detach().cpu().contiguous(),
            "zero": meta["zero"].detach().cpu().contiguous(),
        }
        validate_metadata(canonical_json(metadata), tuple(tensor.shape), nbits=nbits)
        validate_arrays(arrays, tuple(tensor.shape), nbits=nbits)
        decoded = output.to(device="cpu", dtype=torch.bfloat16)
        return arrays, metadata, decoded


def file_wire(row: FileRecord) -> dict[str, object]:
    return {"path": row.path, "nbytes": row.nbytes, "sha256": row.sha256}


def tensor_wire(
    tensor: SourceTensor,
    relative: str,
    decoded_sha: str,
    *,
    metadata: dict[str, object] | None = None,
) -> dict[str, object]:
    count = math.prod(tensor.shape)
    return {
        "name": tensor.name,
        "dtype": "BF16",
        "shape": list(tensor.shape),
        "role": tensor.role,
        "source_sha256": tensor.sha256,
        "decoded_sha256": decoded_sha,
        "payloads": [relative],
        "group_count": 0 if metadata is None else count // 128,
        "protected_count": 0,
        "stream_lengths": {"words": count}
        if metadata is None
        else {
            "packed": packed_count(count, cast(int, metadata["nbits"])),
            "scale": count // 128,
            "zero": count // 128,
        },
        "hqq_meta_sha256": None
        if metadata is None
        else hashlib.sha256(canonical_json(metadata)).hexdigest(),
    } | ({} if metadata is None else {"nbits": metadata["nbits"]})


def manifest_wire(
    source: SourceManifest,
    source_pin: str,
    arm: str,
    decoded_anchor: str,
    files: tuple[FileRecord, ...],
    entries: list[dict[str, object]],
) -> dict[str, object]:
    return {
        "schema_version": 1,
        "format": f"cloud32-{arm}-v1",
        "arm": arm,
        "source_pin": digest(source_pin, 40),
        "contract_sha256": CONTRACT_SHA256,
        "source_anchor": source.state_anchor,
        "decoded_anchor": decoded_anchor,
        "files": [file_wire(row) for row in files],
        "tensors": entries,
    }


def vendor_paths(dependencies: Path, expected: tuple[FileRecord, ...]) -> tuple[str, ...]:
    names = []
    for row in expected:
        parts = row.path.split("/")
        if parts[0] in PINS or (
            parts[0] in {f"{k}-{v}.dist-info" for k, v in PINS.items()}
            and any(token in parts[-1].lower() for token in ("license", "copying", "notice"))
        ):
            names.append(row.path)
    for name, version in PINS.items():
        if not any(path.startswith(f"{name}-{version}.dist-info/") for path in names):
            raise HF32Error(check=Check.RUNTIME)
    return tuple(names)


def _write_untouched(tensor: SourceTensor, path: Path) -> None:
    if tensor.nbytes + MAX_PAYLOAD_HEADER_BYTES + 8 > MAX_UNTOUCHED_PAYLOAD_BYTES:
        raise HF32Error(ErrorCode.RESOURCE_CAP, check=Check.PAYLOAD, tensor_name=tensor.name)
    header = canonical_json(
        {
            tensor.name: {
                "dtype": "BF16",
                "shape": list(tensor.shape),
                "data_offsets": [0, tensor.nbytes],
            }
        }
    ).rstrip(b"\n")
    header += b" " * (-len(header) % 8)
    if len(header) > MAX_PAYLOAD_HEADER_BYTES:
        raise HF32Error(ErrorCode.RESOURCE_CAP, check=Check.PAYLOAD)
    with path.open("xb") as handle:
        handle.write(struct.pack("<Q", len(header)))
        handle.write(header)
        for raw in tensor.blocks():
            handle.write(raw)



def _copy_frozen_file(source: Path, destination: Path, expected: FileRecord) -> None:
    """Bind packaged bytes to the original record, before inventory publication."""
    shutil.copyfile(source, destination)
    nbytes, sha, _ = file_digests(destination)
    if (nbytes, sha) != (expected.nbytes, expected.sha256):
        raise HF32Error(ErrorCode.FREEZE_MISMATCH, check=Check.PACKAGE, shard_id=expected.path)


def encode_hqq(
    source: SourceManifest,
    package: Path,
    dependencies: Path,
    *,
    dependency_files: tuple[FileRecord, ...],
    source_pin: str,
    scratch: Path,
    progress: Progress | None = None,
    profile: Profile,
    nbits: int,
) -> PackageManifest:
    """Write the ``hqq4`` or ``hqq8`` package of ``source``, as ``nbits`` selects."""
    arm = hqq_arm(nbits)
    check_output_paths(source.snapshot, package, scratch)
    check_output_paths(dependencies, package, scratch)
    _check_source(source, profile)
    original_inventory(source)
    verify_dependencies(dependencies, dependency_files)
    vendor = vendor_paths(dependencies, dependency_files)
    package_bounds(profile.tensor_specs(), len(vendor), nbits=nbits)
    package.mkdir(parents=True, exist_ok=False)
    scratch.mkdir(parents=True, exist_ok=False)
    (package / "tensors").mkdir()
    for name in ("hf32_hqq_decoder.py", "hf32_contract.py"):
        shutil.copyfile(Path(__file__).with_name(name), package / name)
    if hashlib.sha256((package / "hf32_contract.py").read_bytes()).hexdigest() != CONTRACT_SHA256:
        raise HF32Error(ErrorCode.FREEZE_MISMATCH, check=Check.PACKAGE)
    for row in source.files:
        if row.path in ASSETS:
            nbytes, sha, _ = file_digests(source.snapshot / row.path)
            if (nbytes, sha) != (row.nbytes, row.sha256):
                raise HF32Error(check=Check.SOURCE_FILE, shard_id=row.path)
            _copy_frozen_file(source.snapshot / row.path, package / row.path, row)
    frozen_dependencies = {row.path: row for row in dependency_files}
    for name in vendor:
        destination = package / "vendor" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        _copy_frozen_file(dependencies / name, destination, frozen_dependencies[name])
    entries = []
    for index, tensor in enumerate(iter_source_tensors(source)):
        relative = f"tensors/{index:04d}.safetensors"
        path = package / relative
        spool = scratch / f"{index:04d}.safetensors"
        if tensor.role is None:
            _write_untouched(tensor, path)
            shutil.copyfile(path, spool)
            entries.append(tensor_wire(tensor, relative, tensor.sha256))
        else:
            original = read_target(tensor, nbits=nbits)
            arrays, meta, decoded = native_quantize(
                original, dependencies, dependency_files, nbits=nbits
            )
            del original
            save_file(
                arrays, str(path), metadata={"hqq_meta": canonical_json(meta).decode("utf-8")}
            )
            save_file({tensor.name: decoded}, str(spool))
            entries.append(tensor_wire(tensor, relative, raw_hash(decoded), metadata=meta))
            payload_header(
                path,
                shape=tensor.shape,
                meta_sha256=cast(str, entries[-1]["hqq_meta_sha256"]),
                nbits=nbits,
            )
            del arrays, decoded
        if progress is not None:
            progress(index + 1, len(source.tensors), tensor.name)
    decoded_anchor = streamed_state_anchor(
        (
            tensor.name,
            tensor.shape,
            dense_blocks(scratch / f"{index:04d}.safetensors", tensor.name, tensor.shape),
        )
        for index, tensor in enumerate(source.tensors)
    )
    files = inventory_regular_files(package, max_files=MAX_PACKAGE_FILES - 1)
    raw = canonical_json(
        manifest_wire(source, source_pin, arm.value, decoded_anchor, files, entries)
    )
    manifest = parse_package_manifest(
        raw, expected_contract_sha256=CONTRACT_SHA256, expected_source_pin=source_pin,
        profile=profile,
    )
    (package / "manifest.json").write_bytes(raw)
    inventory_regular_files(package)
    return manifest


def validate_hqq(
    source: SourceManifest,
    package: Path,
    dependencies: Path,
    *,
    dependency_files: tuple[FileRecord, ...],
    source_pin: str,
    expected_manifest_sha256: str,
    progress: Progress | None = None,
    profile: Profile,
    nbits: int,
) -> dict[str, object]:
    """Replay every source target through native HQQ and compare serialized arrays.

    The package's arm must be the one ``nbits`` selects (``hqq4`` or ``hqq8``).
    """
    from quantlab.hf32_hqq_decoder import verify_package

    arm = hqq_arm(nbits)
    _check_source(source, profile)
    manifest = verify_package(
        package,
        expected_source_pin=source_pin,
        expected_manifest_sha256=expected_manifest_sha256,
        profile=profile,
    )
    if manifest.arm.value != arm.value:
        raise HF32Error(check=Check.PACKAGE)
    if manifest.source_anchor != source.state_anchor:
        raise HF32Error(check=Check.STATE_ANCHOR)
    for index, (tensor, entry) in enumerate(zip(source.tensors, manifest.tensors, strict=True)):
        if tensor.sha256 != entry.source_sha256:
            raise HF32Error(check=Check.RECONSTRUCTION, tensor_name=tensor.name)
        path = package / entry.payloads[0]
        if tensor.role is None:
            checksum = hashlib.sha256()
            for raw in dense_blocks(path, tensor.name, tensor.shape):
                checksum.update(raw)
            if checksum.hexdigest() != tensor.sha256:
                raise HF32Error(check=Check.RECONSTRUCTION, tensor_name=tensor.name)
        else:
            original = read_target(tensor, nbits=nbits)
            arrays, metadata, decoded = native_quantize(
                original, dependencies, dependency_files, nbits=nbits
            )
            del original
            actual = load_file(str(path), device="cpu")
            meta = payload_header(
                path, shape=tensor.shape, meta_sha256=entry.hqq_meta_sha256, nbits=nbits
            )
            if (
                metadata != meta
                or any(not torch.equal(actual[key], arrays[key]) for key in arrays)
                or raw_hash(decoded) != entry.decoded_sha256
            ):
                raise HF32Error(check=Check.RECONSTRUCTION, tensor_name=tensor.name)
            del arrays, actual, decoded
        if progress is not None:
            progress(index + 1, len(source.tensors), tensor.name)
    verify_package(
        package,
        expected_source_pin=source_pin,
        expected_manifest_sha256=expected_manifest_sha256,
        profile=profile,
    )
    return {
        "targets": sum(t.role is not None for t in source.tensors),
        "untouched": sum(t.role is None for t in source.tensors),
        "per_tensor_validated": True,
    }
