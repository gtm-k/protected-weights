"""Pinned raw source audit and bounded tensor readers; no model loading.

Every entry takes a source ``Profile`` (``hf32_contract.PROFILES``): its pins hash,
model identity, architecture, weight layout and tied aliases.
"""

from __future__ import annotations

import hashlib
import math
import os
import stat
import struct
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import BinaryIO, cast

from quantlab.hf32_contract import (
    BLOCK_BYTES,
    MAX_MANIFEST_BYTES,
    MAX_SOURCE_HEADER_BYTES,
    Check,
    ErrorCode,
    FileRecord,
    HF32Error,
    Profile,
    TensorSpec,
    canonical_json,
    check_tied_alias,
    finite_bf16,
    object_fields,
    read_json,
    relative_path,
    sequence,
    streamed_state_anchor,
    uint,
)

CONFIG_ROOT = Path(__file__).resolve().parents[1] / "configs"
FileIdentity = tuple[int, int, int, int, int, int, int]


def pins_path(profile: Profile) -> Path:
    """The committed pins file of ``profile`` under ``configs/``."""
    return CONFIG_ROOT / relative_path(profile.pins_file)


def load_input_pins(profile: Profile, path: Path | None = None) -> dict[str, object]:
    raw = _read_metadata(pins_path(profile) if path is None else path, limit=MAX_MANIFEST_BYTES)
    if hashlib.sha256(raw).hexdigest() != profile.pins_sha256:
        raise HF32Error(ErrorCode.FREEZE_MISMATCH, check=Check.SOURCE_CONFIG)
    return read_json(raw)


def derive_tensor_specs(expected_contract: object, profile: Profile) -> dict[str, TensorSpec]:
    """Require the profile's exact reviewed pins before touching snapshot/data bytes.

    The pins must hash to ``profile.pins_sha256`` and name its model and revision; the
    pinned config must hold every ``profile.config_fields()`` value. A sharded profile
    needs a ``weight_map`` over its tensors with ``shard_count`` shards; a single-file
    profile needs ``single_file`` and no index.
    """
    if hashlib.sha256(canonical_json(expected_contract)).hexdigest() != profile.pins_sha256:
        raise HF32Error(ErrorCode.CONFIG, check=Check.SOURCE_CONFIG)
    pins = object_fields(expected_contract)
    config = object_fields(pins.get("config"))
    if (
        pins.get("model_id") != profile.model_id
        or pins.get("revision") != profile.revision
        or config.get("attention_bias") is not False
        or any(
            type(config.get(key)) is not type(value) or config.get(key) != value
            for key, value in profile.config_fields().items()
        )
    ):
        raise HF32Error(ErrorCode.CONFIG, check=Check.SOURCE_CONFIG)
    specs = profile.tensor_specs()
    if profile.single_file is None:
        if "single_file" in pins or type(pins.get("weight_map")) is not dict:
            raise HF32Error(check=Check.SOURCE_INDEX)
        weights = object_fields(pins["weight_map"])
        if (
            set(weights) != set(specs)
            or len(set(weights.values())) != profile.shard_count
        ):
            raise HF32Error(check=Check.SOURCE_INDEX)
    elif (
        pins.get("single_file") != profile.single_file
        or "weight_map" in pins
        or "index_sha256" in pins
    ):
        raise HF32Error(check=Check.SOURCE_INDEX)
    if sum(2 * item.numel for item in specs.values()) != uint(pins.get("total_tensor_bytes")):
        raise HF32Error(check=Check.SOURCE_CONFIG)
    return specs


def checked_regular_file(path: Path) -> os.stat_result:
    """Reject links/reparse points in every ancestor and hardlinked file aliases."""
    try:
        path = path.absolute()
        for item in (path, *path.parents):
            info = item.lstat()
            if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
                raise HF32Error(check=Check.SOURCE_FILE)
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise HF32Error(check=Check.SOURCE_FILE)
        return info
    except (OSError, UnicodeError) as error:
        raise HF32Error(check=Check.SOURCE_FILE) from error


def _identity(info: os.stat_result) -> FileIdentity:
    return (
        info.st_dev,
        info.st_ino,
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
        info.st_mode,
        info.st_nlink,
    )


@contextmanager
def _stable_reader(
    path: Path, expected_identity: FileIdentity | None = None
) -> Iterator[tuple[BinaryIO, int]]:
    """Compare pathname and opened file identity before and after bounded reads."""
    before = checked_regular_file(path)
    if expected_identity is not None and _identity(before) != expected_identity:
        raise HF32Error(check=Check.SOURCE_FILE)
    with path.open("rb") as handle:
        if _identity(os.fstat(handle.fileno())) != _identity(before):
            raise HF32Error(check=Check.SOURCE_FILE)
        yield handle, before.st_size
        after = os.fstat(handle.fileno())
    if _identity(after) != _identity(before) or _identity(checked_regular_file(path)) != _identity(
        before
    ):
        raise HF32Error(check=Check.SOURCE_FILE)



class _DigestReader:
    """Hash exactly the bytes returned or skipped by a forward-only consumer."""

    def __init__(self, handle: BinaryIO, size: int) -> None:
        self.handle = handle
        self.size = size
        self.position = 0
        self.checksum = hashlib.sha256()

    def read(self, size: int) -> bytes:
        if size < 0:
            raise HF32Error(check=Check.SOURCE_FILE)
        raw = self.handle.read(size)
        self.checksum.update(raw)
        self.position += len(raw)
        return raw

    def seek(self, offset: int) -> int:
        # Skipped bytes are part of the same authenticated stream, never reread.
        if not self.position <= offset <= self.size:
            raise HF32Error(check=Check.SOURCE_FILE)
        while self.position < offset:
            if not self.read(min(BLOCK_BYTES, offset - self.position)):
                raise HF32Error(check=Check.SOURCE_FILE)
        return self.position

    def tell(self) -> int:
        return self.position


@contextmanager
def _authenticated_reader(
    path: Path, expected_identity: FileIdentity | None = None,
    expected_sha256: str | None = None,
) -> Iterator[tuple[BinaryIO, int]]:
    """Authenticate consumed bytes to the audited receipt on full exhaustion.

    Inspection derives tensor digests from this same full-shard pass, so later
    fully exhausted span readers authenticate their actual bytes to that basis.
    Skipped regions use bounded reads and no disk scratch. Unpinned standalone
    inspection remains a raw-header primitive.
    """
    with _stable_reader(path, expected_identity) as (handle, size):
        if expected_sha256 is None:
            yield handle, size
        else:
            reader = _DigestReader(handle, size)
            yield cast(BinaryIO, reader), size
            reader.seek(size)
            if reader.read(1) or reader.checksum.hexdigest() != expected_sha256:
                raise HF32Error(check=Check.SOURCE_FILE)


def _read_metadata(
    path: Path, *, limit: int, expected_identity: FileIdentity | None = None,
    expected_sha256: str | None = None,
) -> bytes:
    """Bound allocation before hashing/parsing; keep the audited identity pinned."""
    if not 0 < uint(limit, MAX_MANIFEST_BYTES):
        raise HF32Error(check=Check.SOURCE_FILE)
    try:
        with _stable_reader(path, expected_identity) as (handle, file_size):
            if not 0 < file_size <= limit:
                raise HF32Error(check=Check.SOURCE_FILE)
            raw = handle.read(limit + 1)
            if len(raw) != file_size or len(raw) > limit:
                raise HF32Error(check=Check.SOURCE_FILE)
        if expected_sha256 is not None and hashlib.sha256(raw).hexdigest() != expected_sha256:
            raise HF32Error(check=Check.SOURCE_FILE)
        return raw
    except OSError as error:
        raise HF32Error(check=Check.SOURCE_FILE) from error


def file_digests(path: Path) -> tuple[int, str, str]:
    """One bounded pass verifies actual SHA256 and Git blob framing/OID."""
    before = checked_regular_file(path)
    sha = hashlib.sha256()
    git = hashlib.sha1(b"blob " + str(before.st_size).encode("ascii") + b"\0")
    try:
        with path.open("rb") as handle:
            opened = os.fstat(handle.fileno())
            if (opened.st_dev, opened.st_ino) != (before.st_dev, before.st_ino):
                raise HF32Error(check=Check.SOURCE_FILE)
            for raw in iter(lambda: handle.read(min(BLOCK_BYTES, before.st_size + 1)), b""):
                sha.update(raw)
                git.update(raw)
            after = os.fstat(handle.fileno())
        final = checked_regular_file(path)
        if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
            after.st_dev,
            after.st_ino,
            after.st_size,
            after.st_mtime_ns,
        ) or (final.st_dev, final.st_ino, final.st_size, final.st_mtime_ns) != (
            before.st_dev,
            before.st_ino,
            before.st_size,
            before.st_mtime_ns,
        ):
            raise HF32Error(check=Check.SOURCE_FILE)
    except OSError as error:
        raise HF32Error(check=Check.SOURCE_FILE) from error
    return before.st_size, sha.hexdigest(), git.hexdigest()


def audit_pinned_files(
    root: Path, expected: object, *, identities: dict[str, FileIdentity] | None = None
) -> tuple[FileRecord, ...]:
    """Open only declared input paths; package inventories stay separately strict."""
    rows = [
        object_fields(item, {"path", "nbytes", "git_blob_oid", "sha256"})
        for item in sequence(expected, 1024)
    ]
    paths = [relative_path(item["path"]) for item in rows]
    if len(paths) != len(set(paths)):
        raise HF32Error(check=Check.SOURCE_FILE)
    result: list[FileRecord] = []
    for row in rows:
        name = relative_path(row["path"])
        try:
            before = _identity(checked_regular_file(root / name))
            if before[2] != uint(row["nbytes"]):
                raise HF32Error(check=Check.SOURCE_FILE)
            nbytes, sha, git = file_digests(root / name)
            if _identity(checked_regular_file(root / name)) != before:
                raise HF32Error(check=Check.SOURCE_FILE)
            if nbytes != uint(row["nbytes"]):
                raise HF32Error(check=Check.SOURCE_FILE)
            if (
                row["sha256"] is None
                and git != row["git_blob_oid"]
                or row["sha256"] is not None
                and sha != row["sha256"]
            ):
                raise HF32Error(check=Check.SOURCE_FILE)
            result.append(FileRecord(name, nbytes, sha))
            if identities is not None:
                identities[name] = before
        except HF32Error as error:
            raise HF32Error(error.code, check=Check.SOURCE_FILE, shard_id=name) from error
    return tuple(sorted(result, key=lambda item: item.path.encode("utf-8")))


@dataclass(frozen=True)
class SourceTensor:
    path: Path
    name: str
    shape: tuple[int, ...]
    role: str | None
    offset: int
    nbytes: int
    sha256: str
    shard_id: str | None = None
    # Original audited receipt/identity; sha256 is derived in its authenticated pass.
    file_identity: FileIdentity | None = None
    file_sha256: str | None = None

    def blocks(self) -> Iterator[bytes]:
        checksum = hashlib.sha256()
        try:
            with _stable_reader(self.path, self.file_identity) as (handle, _):
                handle.seek(self.offset)
                remaining = self.nbytes
                while remaining:
                    raw = handle.read(min(BLOCK_BYTES, remaining))
                    if not raw or len(raw) % 2:
                        raise HF32Error(check=Check.SOURCE_TENSOR)
                    finite_bf16(raw)
                    checksum.update(raw)
                    remaining -= len(raw)
                    yield raw
        except (HF32Error, OSError) as error:
            code = error.code if isinstance(error, HF32Error) else ErrorCode.INTEGRITY
            check = (
                Check.SOURCE_FILE
                if isinstance(error, OSError)
                or isinstance(error, HF32Error) and error.check is Check.SOURCE_FILE
                else Check.SOURCE_TENSOR
            )
            raise HF32Error(
                code, check=check, tensor_name=None if check is Check.SOURCE_FILE else self.name,
                shard_id=self.shard_id,
            ) from error
        if checksum.hexdigest() != self.sha256:
            raise HF32Error(
                check=Check.SOURCE_TENSOR, tensor_name=self.name, shard_id=self.shard_id
            )


def _bf16_span_digest(handle: BinaryIO, nbytes: int) -> str:
    """Audit exactly one bounded BF16 span from the current file position."""
    checksum = hashlib.sha256()
    remaining = nbytes
    while remaining:
        raw = handle.read(min(BLOCK_BYTES, remaining))
        if not raw or len(raw) % 2:
            raise HF32Error(check=Check.SOURCE_TENSOR)
        finite_bf16(raw)
        checksum.update(raw)
        remaining -= len(raw)
    return checksum.hexdigest()


def inspect_safetensor(
    path: Path, expected: Mapping[str, TensorSpec], *,
    expected_identity: FileIdentity | None = None, file_sha256: str | None = None,
) -> tuple[SourceTensor, ...]:
    """General raw-header primitive; the production entry pins32B first."""
    active_check = Check.SOURCE_HEADER
    active_tensor: str | None = None
    try:
        with _authenticated_reader(path, expected_identity, file_sha256) as (handle, file_size):
            prefix = handle.read(8)
            if len(prefix) != 8:
                raise HF32Error(check=Check.SOURCE_HEADER)
            length = struct.unpack("<Q", prefix)[0]
            if not 0 < length <= MAX_SOURCE_HEADER_BYTES or 8 + length > file_size:
                raise HF32Error(check=Check.SOURCE_HEADER)
            header = read_json(handle.read(length), limit=MAX_SOURCE_HEADER_BYTES)
            if "__metadata__" in header:
                meta = object_fields(header.pop("__metadata__"))
                if any(type(value) is not str for value in meta.values()):
                    raise HF32Error(check=Check.SOURCE_HEADER)
            if set(header) != set(expected) or not header:
                raise HF32Error(check=Check.SOURCE_HEADER)
            spans: list[tuple[int, int, str, TensorSpec]] = []
            for name, spec in expected.items():
                active_tensor = name
                row = object_fields(header[name], {"dtype", "shape", "data_offsets"})
                shape = tuple(uint(item, 2**31 - 1) for item in sequence(row["shape"], 8))
                pair = sequence(row["data_offsets"], 2)
                if len(pair) != 2 or row["dtype"] != "BF16" or shape != spec.shape:
                    raise HF32Error(check=Check.SOURCE_HEADER)
                start, stop = (uint(item) for item in pair)
                if stop < start or stop - start != 2 * spec.numel or 8 + length + stop > file_size:
                    raise HF32Error(check=Check.SOURCE_HEADER)
                spans.append((start, stop, name, spec))
            active_tensor = None
            cursor = 0
            for start, stop, _, _ in sorted(spans):
                if start != cursor:
                    raise HF32Error(check=Check.SOURCE_HEADER)
                cursor = stop
            if 8 + length + cursor != file_size:
                raise HF32Error(check=Check.SOURCE_HEADER)
            result = []
            # Read physical order so the tensor digests share the authenticated file pass.
            for start, stop, name, spec in sorted(spans):
                active_check, active_tensor = Check.SOURCE_TENSOR, name
                handle.seek(8 + length + start)
                checksum = _bf16_span_digest(handle, stop - start)
                result.append(
                    SourceTensor(
                        path,
                        name,
                        spec.shape,
                        spec.role,
                        8 + length + start,
                        stop - start,
                        checksum,
                        file_identity=expected_identity,
                        file_sha256=file_sha256,
                    )
                )
            active_check, active_tensor = Check.SOURCE_HEADER, None
        return tuple(sorted(result, key=lambda item: item.name.encode("utf-8")))
    except (HF32Error, OSError, ValueError, struct.error) as error:
        code = error.code if isinstance(error, HF32Error) else ErrorCode.INTEGRITY
        check = (
            Check.SOURCE_FILE
            if isinstance(error, OSError)
            or isinstance(error, HF32Error) and error.check is Check.SOURCE_FILE
            else active_check
        )
        raise HF32Error(
            code, check=check, tensor_name=None if check is Check.SOURCE_FILE else active_tensor
        ) from error


@dataclass(frozen=True)
class SourceManifest:
    snapshot: Path
    revision: str
    files: tuple[FileRecord, ...]
    tensors: tuple[SourceTensor, ...]
    state_anchor: str


def build_source_manifest(
    snapshot: Path, expected_contract: object, *, profile: Profile
) -> SourceManifest:
    """Audit the pinned snapshot of ``profile`` and return its tensor descriptors and anchor."""
    specs = derive_tensor_specs(expected_contract, profile)
    pins = object_fields(expected_contract)
    identities: dict[str, FileIdentity] = {}
    files = audit_pinned_files(snapshot, pins["files"], identities=identities)
    metadata_bytes = {}
    metadata_files = [("config.json", "config_sha256", Check.SOURCE_CONFIG)]
    if profile.single_file is None:
        metadata_files.append(("model.safetensors.index.json", "index_sha256", Check.SOURCE_INDEX))
    for name, key, check in metadata_files:
        try:
            audited = next(item for item in files if item.path == name)
            if audited.sha256 != pins[key]:
                raise HF32Error(check=check)
            metadata_bytes[name] = _read_metadata(
                snapshot / name, limit=audited.nbytes, expected_identity=identities[name],
                expected_sha256=audited.sha256,
            )
        except HF32Error as error:
            raise HF32Error(
                error.code, check=Check.SOURCE_FILE if error.check is Check.SOURCE_FILE else check,
                shard_id=name,
            ) from error
    try:
        config = read_json(metadata_bytes["config.json"])
        if config != pins["config"]:
            raise HF32Error(check=Check.SOURCE_CONFIG)
    except HF32Error as error:
        raise HF32Error(error.code, check=Check.SOURCE_CONFIG, shard_id="config.json") from error
    if profile.single_file is None:
        try:
            index = object_fields(
                read_json(metadata_bytes["model.safetensors.index.json"]),
                {"metadata", "weight_map"},
            )
            if index["weight_map"] != pins["weight_map"]:
                raise HF32Error(check=Check.SOURCE_INDEX)
            metadata = object_fields(index["metadata"], {"total_size"})
            if uint(metadata["total_size"]) != pins["total_tensor_bytes"]:
                raise HF32Error(check=Check.SOURCE_INDEX)
        except HF32Error as error:
            raise HF32Error(
                error.code, check=Check.SOURCE_INDEX, shard_id="model.safetensors.index.json"
            ) from error
        weights = object_fields(pins["weight_map"])
    else:
        weights = {name: profile.single_file for name in specs}
    shards = sorted(
        {relative_path(value) for value in weights.values()}, key=lambda name: name.encode()
    )
    tensors: list[SourceTensor] = []
    for shard in shards:
        expected = {name: specs[name] for name in specs if weights[name] == shard}
        try:
            audited = next(item for item in files if item.path == shard)
            inspected = inspect_safetensor(
                snapshot / shard, expected, expected_identity=identities[shard],
                file_sha256=audited.sha256,
            )
        except HF32Error as error:
            raise HF32Error(
                error.code,
                check=error.check,
                shard_id=shard,
                tensor_name=error.tensor_name if error.tensor_name in expected else None,
            ) from error
        tensors.extend(replace(item, shard_id=shard) for item in inspected)
    tensors.sort(key=lambda item: item.name.encode("utf-8"))
    if [item.name for item in tensors] != list(specs):
        raise HF32Error(check=Check.SOURCE_TENSOR)
    check_tied_alias(
        profile, {item.name: item.sha256 for item in tensors}, check=Check.SOURCE_TENSOR
    )
    anchor = streamed_state_anchor((item.name, item.shape, item.blocks()) for item in tensors)
    for audited in files:
        try:
            path = snapshot / audited.path
            if _identity(checked_regular_file(path)) != identities[audited.path]:
                raise HF32Error(check=Check.SOURCE_FILE)
            size, checksum, _ = file_digests(path)
            if size != audited.nbytes or checksum != audited.sha256:
                raise HF32Error(check=Check.SOURCE_FILE)
            if _identity(checked_regular_file(path)) != identities[audited.path]:
                raise HF32Error(check=Check.SOURCE_FILE)
        except HF32Error as error:
            raise HF32Error(
                error.code, check=Check.SOURCE_FILE, shard_id=audited.path
            ) from error
    return SourceManifest(snapshot, profile.revision, files, tuple(tensors), anchor)


def iter_source_tensors(manifest: SourceManifest) -> Iterator[SourceTensor]:
    """Descriptors only, in physical UTF8 order; no whole-model values in RAM."""
    previous = b""
    for tensor in manifest.tensors:
        try:
            name = relative_path(tensor.name).encode("utf-8")
        except HF32Error as error:
            raise HF32Error(error.code, check=Check.SOURCE_TENSOR) from error
        if name <= previous:
            raise HF32Error(check=Check.SOURCE_TENSOR)
        previous = name
        yield tensor


@dataclass(frozen=True)
class WordBatch:
    start_row: int
    stop_row: int
    raw: bytes


def iter_word_groups(tensor: SourceTensor, rows: int = 8) -> Iterator[WordBatch]:
    """BF16LE row batches; at most8 rows and the final partial batch."""
    if not 0 < uint(rows, 8) or len(tensor.shape) != 2 or tensor.shape[1] % 128:
        raise HF32Error(check=Check.SOURCE_TENSOR)
    row_bytes = tensor.shape[1] * 2
    if rows * row_bytes > 256 * 1024 * 1024:
        raise HF32Error(ErrorCode.RESOURCE_CAP, check=Check.SOURCE_TENSOR)
    checksum = hashlib.sha256()
    try:
        with _stable_reader(tensor.path, tensor.file_identity) as (handle, _):
            handle.seek(tensor.offset)
            for start in range(0, tensor.shape[0], rows):
                stop = min(start + rows, tensor.shape[0])
                raw = handle.read((stop - start) * row_bytes)
                if len(raw) != (stop - start) * row_bytes:
                    raise HF32Error(check=Check.SOURCE_TENSOR)
                finite_bf16(raw)
                checksum.update(raw)
                yield WordBatch(start, stop, raw)
    except (HF32Error, OSError) as error:
        code = error.code if isinstance(error, HF32Error) else ErrorCode.INTEGRITY
        check = (
                Check.SOURCE_FILE
                if isinstance(error, OSError)
                or isinstance(error, HF32Error) and error.check is Check.SOURCE_FILE
                else Check.SOURCE_TENSOR
            )
        raise HF32Error(
            code, check=check, tensor_name=None if check is Check.SOURCE_FILE else tensor.name,
            shard_id=tensor.shard_id,
        ) from error
    if checksum.hexdigest() != tensor.sha256 or math.prod(tensor.shape) * 2 != tensor.nbytes:
        raise HF32Error(
            check=Check.SOURCE_TENSOR, tensor_name=tensor.name, shard_id=tensor.shard_id
        )
