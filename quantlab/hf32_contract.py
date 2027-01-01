"""Shared cloud32 wire primitives; safe to load directly by pinned file path.

This sidecar uses only the standard library. Standalone consumers must bind its
file hash before loading it and must not import quantlab to obtain it. It also
holds the source profiles (``PROFILES``): the pinned model identity, layout and
architecture that the source, codec, loaders and decoders take as an argument.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
import struct
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import cast

MAX_MANIFEST_BYTES = 8 * 1024 * 1024
MAX_RECEIPT_BYTES = 2 * 1024 * 1024
MAX_SOURCE_HEADER_BYTES = 1024 * 1024
MAX_PAYLOAD_HEADER_BYTES = 64 * 1024
MAX_TARGET_PAYLOAD_BYTES = 384 * 1024 * 1024
MAX_UNTOUCHED_PAYLOAD_BYTES = 2 * 1024 * 1024 * 1024
MAX_PACKAGE_FILES = 1024
MAX_STUDY_FILES = 8192
BLOCK_BYTES = 1024 * 1024
UINT64_MAX = 2**64 - 1
TARGET_ROLES = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)


class ErrorCode(StrEnum):
    INTEGRITY = "INTEGRITY"
    CONFIG = "CONFIG"
    COUNT = "COUNT"
    NONFINITE = "NONFINITE"
    NUMERIC_INVALID = "NUMERIC_INVALID"
    RESOURCE_CAP = "RESOURCE_CAP"
    TIMEOUT = "TIMEOUT"
    WORKER_EXIT = "WORKER_EXIT"
    FREEZE_MISMATCH = "FREEZE_MISMATCH"
    PROTOCOL_INVALID = "PROTOCOL_INVALID"
    BASELINE_UNAVAILABLE = "BASELINE_UNAVAILABLE"
    EXPOSURE_NOT_ARMED = "EXPOSURE_NOT_ARMED"
    BUDGET_INSUFFICIENT = "BUDGET_INSUFFICIENT"
    NOT_RUN = "NOT_RUN"


class Stage(StrEnum):
    A = "A"
    B = "B"
    C = "C"
    D = "D"
    E = "E"


class Check(StrEnum):
    SCHEMA = "schema"
    SOURCE_CONFIG = "source_config"
    SOURCE_INDEX = "source_index"
    SOURCE_FILE = "source_file"
    SOURCE_HEADER = "source_header"
    SOURCE_TENSOR = "source_tensor"
    STATE_ANCHOR = "state_anchor"
    DATASET_FILE = "dataset_file"
    REFERENCE = "reference"
    PROTOCOL = "protocol"
    PACKAGE = "package"
    PAYLOAD = "payload"
    RECONSTRUCTION = "reconstruction"
    LOAD = "load"
    DEV_SMOKE = "dev_smoke"
    RUNTIME = "runtime"
    REQUEST = "request"
    CLAIM = "claim"
    HANDOFF = "handoff"
    EXPOSURE = "exposure"
    RAW_SCORE = "raw_score"
    REPORT = "report"
    RESOURCE = "resource"
    DEADLINE = "deadline"
    WORKER = "worker"


class HF32Error(Exception):
    """Coded failures retain no free-text reason or exception representation."""

    def __init__(
        self,
        code: ErrorCode = ErrorCode.INTEGRITY,
        *,
        check: Check = Check.SCHEMA,
        stage: Stage | None = None,
        shard_id: str | None = None,
        tensor_name: str | None = None,
        chunk_range: tuple[int, int] | None = None,
    ) -> None:
        self.code = ErrorCode(code)
        self.check = Check(check)
        self.stage = None if stage is None else Stage(stage)
        self.shard_id = shard_id
        self.tensor_name = tensor_name
        self.chunk_range = chunk_range
        super().__init__(self.code.value)


def uint(value: object, maximum: int = UINT64_MAX) -> int:
    if type(value) is not int or not 0 <= value <= maximum:
        raise HF32Error()
    return value


def object_fields(value: object, keys: set[str] | None = None) -> dict[str, object]:
    if type(value) is not dict or not all(type(key) is str for key in value):
        raise HF32Error()
    result = cast(dict[str, object], value)
    if keys is not None and set(result) != keys:
        raise HF32Error()
    return result


def sequence(value: object, maximum: int) -> list[object]:
    if type(value) is not list or len(value) > maximum:
        raise HF32Error()
    return cast(list[object], value)


def digest(value: object, length: int = 64) -> str:
    if (
        type(value) is not str
        or len(value) != length
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise HF32Error()
    return value


def relative_path(value: object) -> str:
    if type(value) is not str or not value:
        raise HF32Error()
    try:
        encoded = value.encode("utf-8")
    except UnicodeError as error:
        raise HF32Error() from error
    if len(encoded) > 256:
        raise HF32Error()
    if (
        any(ord(character) < 32 or ord(character) == 127 for character in value)
        or "\\" in value
        or ":" in value
        or any(part in {"", ".", ".."} for part in value.split("/"))
    ):
        raise HF32Error()
    return value


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise HF32Error()
        result[key] = value
    return result


def _invalid_constant(value: str) -> object:
    raise HF32Error()


def _finite_float(value: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise HF32Error()
    return result


def read_json(raw: bytes, *, limit: int = MAX_MANIFEST_BYTES) -> dict[str, object]:
    if type(raw) is not bytes or not 0 < len(raw) <= limit or raw.startswith(b"\xef\xbb\xbf"):
        raise HF32Error()
    try:
        parsed: object = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_invalid_constant,
            parse_float=_finite_float,
        )
        return object_fields(parsed)
    except (UnicodeError, ValueError, RecursionError) as error:
        raise HF32Error() from error


def canonical_json(value: object) -> bytes:
    try:
        return (
            json.dumps(
                value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
            )
            + "\n"
        ).encode("utf-8")
    except (TypeError, ValueError, UnicodeError, RecursionError) as error:
        raise HF32Error() from error


@dataclass(frozen=True)
class FileRecord:
    path: str
    nbytes: int
    sha256: str


def parse_file_record(value: object) -> FileRecord:
    row = object_fields(value, {"path", "nbytes", "sha256"})
    return FileRecord(relative_path(row["path"]), uint(row["nbytes"]), digest(row["sha256"]))


def _file_records(value: object, expected_paths: set[str], maximum: int) -> tuple[FileRecord, ...]:
    files = tuple(parse_file_record(row) for row in sequence(value, maximum))
    names = [row.path for row in files]
    if (
        names != sorted(set(names), key=lambda name: name.encode("utf-8"))
        or set(names) != expected_paths
    ):
        raise HF32Error()
    return files


@dataclass(frozen=True)
class DigestReceipt:
    attempt_id: str
    stage: Stage
    source_pin: str
    runtime_sha256: str
    inputs_sha256: str
    manifest_sha256: str
    state_anchor: str
    files: tuple[FileRecord, ...]


def parse_digest_receipt(raw: bytes, *, expected_paths: set[str]) -> DigestReceipt:
    """Parse bounded digest metadata only; trust still requires the parent's hash."""
    row = object_fields(
        read_json(raw, limit=MAX_RECEIPT_BYTES),
        {
            "schema_version",
            "attempt_id",
            "stage",
            "source_pin",
            "runtime_sha256",
            "inputs_sha256",
            "manifest_sha256",
            "state_anchor",
            "files",
        },
    )
    if uint(row["schema_version"]) != 1:
        raise HF32Error()
    attempt = row["attempt_id"]
    if type(attempt) is not str or re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", attempt) is None:
        raise HF32Error()
    try:
        stage = Stage(row["stage"]) if type(row["stage"]) is str else None
    except ValueError as error:
        raise HF32Error() from error
    if stage is None:
        raise HF32Error()
    return DigestReceipt(
        attempt,
        stage,
        digest(row["source_pin"], 40),
        digest(row["runtime_sha256"]),
        digest(row["inputs_sha256"]),
        digest(row["manifest_sha256"]),
        digest(row["state_anchor"]),
        _file_records(row["files"], expected_paths, MAX_STUDY_FILES),
    )


def safe_error_record(
    error: BaseException,
    *,
    known_tensors: set[str] | frozenset[str] = frozenset(),
    known_shards: set[str] | frozenset[str] = frozenset(),
) -> dict[str, object]:
    """Never read exception text; named coordinates require an external allowlist."""
    if type(error) is not HF32Error:
        return {
            "code": ErrorCode.WORKER_EXIT.value,
            "stage": None,
            "check_id": Check.WORKER.value,
            "tensor_name": None,
            "shard_id": None,
            "chunk_range": None,
        }
    assert isinstance(error, HF32Error)
    if (error.tensor_name is not None and error.tensor_name not in known_tensors) or (
        error.shard_id is not None and error.shard_id not in known_shards
    ):
        raise HF32Error()
    for coordinate in (error.tensor_name, error.shard_id):
        if coordinate is not None:
            relative_path(coordinate)
    span: list[int] | None = None
    if error.chunk_range is not None:
        if type(error.chunk_range) is not tuple or len(error.chunk_range) != 2:
            raise HF32Error()
        start, stop = (uint(item) for item in error.chunk_range)
        if start >= stop:
            raise HF32Error()
        span = [start, stop]
    return {
        "code": ErrorCode(error.code).value,
        "stage": None if error.stage is None else Stage(error.stage).value,
        "check_id": Check(error.check).value,
        "tensor_name": error.tensor_name,
        "shard_id": error.shard_id,
        "chunk_range": span,
    }


def _linked(info: os.stat_result) -> bool:
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_file_attributes", 0) & 0x400)


def inventory_regular_files(
    root: Path,
    *,
    expected_paths: set[str] | None = None,
    max_files: int = MAX_PACKAGE_FILES,
) -> tuple[FileRecord, ...]:
    """Hash actual regular files, including final manifest bytes; reject links."""
    if not 0 < uint(max_files, MAX_STUDY_FILES):
        raise HF32Error()
    records: list[FileRecord] = []
    directories = 0

    def visit(directory: Path) -> None:
        nonlocal directories
        info = directory.lstat()
        if _linked(info) or not stat.S_ISDIR(info.st_mode):
            raise HF32Error(check=Check.SOURCE_FILE)
        directories += 1
        if directories > MAX_STUDY_FILES:
            raise HF32Error(ErrorCode.COUNT)
        with os.scandir(directory) as entries:
            for entry in entries:
                path = Path(entry.path)
                item = path.lstat()
                if _linked(item):
                    raise HF32Error(check=Check.SOURCE_FILE)
                if stat.S_ISDIR(item.st_mode):
                    visit(path)
                    continue
                if not stat.S_ISREG(item.st_mode) or item.st_nlink != 1:
                    raise HF32Error(check=Check.SOURCE_FILE)
                if len(records) >= max_files:
                    raise HF32Error(ErrorCode.COUNT)
                name = relative_path(path.relative_to(root).as_posix())
                checksum = hashlib.sha256()
                with path.open("rb") as stream:
                    opened = os.fstat(stream.fileno())
                    if (opened.st_dev, opened.st_ino) != (item.st_dev, item.st_ino):
                        raise HF32Error(check=Check.SOURCE_FILE)
                    for block in iter(lambda: stream.read(BLOCK_BYTES), b""):
                        checksum.update(block)
                    final = os.fstat(stream.fileno())
                if (
                    final.st_size != item.st_size
                    or final.st_mtime_ns != item.st_mtime_ns
                    or _linked(path.lstat())
                ):
                    raise HF32Error(check=Check.SOURCE_FILE)
                records.append(FileRecord(name, uint(final.st_size), checksum.hexdigest()))

    try:
        for ancestor in (root, *root.parents):
            if _linked(ancestor.lstat()):
                raise HF32Error(check=Check.SOURCE_FILE)
        visit(root)
    except (OSError, ValueError, RecursionError) as error:
        raise HF32Error(check=Check.SOURCE_FILE) from error
    records.sort(key=lambda row: row.path.encode("utf-8"))
    if expected_paths is not None and {row.path for row in records} != expected_paths:
        raise HF32Error(check=Check.SOURCE_FILE)
    return tuple(records)


def finite_bf16(raw: bytes) -> None:
    """Check complete little-endian BF16 words without numeric libraries."""
    if type(raw) is not bytes or len(raw) % 2:
        raise HF32Error(check=Check.STATE_ANCHOR)
    # Only high bytes 0x7f/0xff can carry exponent 255. C-level searches avoid a
    # Python loop over every ordinary word and use at most one half-block copy.
    high = raw[1::2]
    for marker in (bytes((0x7F,)), bytes((0xFF,))):
        index = high.find(marker)
        while index >= 0:
            if raw[index * 2] & 0x80:
                raise HF32Error(ErrorCode.NONFINITE, check=Check.STATE_ANCHOR)
            index = high.find(marker, index + 1)


def streamed_state_anchor(
    records: Iterable[tuple[str, Sequence[int], Iterable[bytes]]],
) -> str:
    """Historical state_digest framing over strictly UTF8-ordered BF16LE bytes."""
    checksum = hashlib.sha256()
    previous: bytes | None = None
    try:
        for name, shape, blocks in records:
            if type(name) is not str or not name or len(name.encode("utf-8")) > 256:
                raise HF32Error(check=Check.STATE_ANCHOR)
            encoded = name.encode("utf-8")
            if previous is not None and encoded <= previous:
                raise HF32Error(check=Check.STATE_ANCHOR)
            previous = encoded
            if type(shape) not in (tuple, list) or len(shape) > 8:
                raise HF32Error(check=Check.STATE_ANCHOR)
            dimensions = tuple(uint(dimension, 2**31 - 1) for dimension in shape)
            size = uint(2 * math.prod(dimensions))
            checksum.update(struct.pack("<I", len(encoded)) + encoded)
            checksum.update(struct.pack("<I", 4) + b"BF16")
            checksum.update(struct.pack("<I", len(dimensions)))
            for dimension in dimensions:
                checksum.update(struct.pack("<Q", dimension))
            checksum.update(struct.pack("<Q", size))
            seen = 0
            carry = b""
            for block in blocks:
                if type(block) is not bytes or len(block) > BLOCK_BYTES:
                    raise HF32Error(check=Check.STATE_ANCHOR)
                seen += len(block)
                if seen > size:
                    raise HF32Error(check=Check.STATE_ANCHOR)
                checksum.update(block)
                complete = carry + block
                stop = len(complete) - len(complete) % 2
                finite_bf16(complete[:stop])
                carry = complete[stop:]
            if seen != size or carry:
                raise HF32Error(check=Check.STATE_ANCHOR)
    except (TypeError, ValueError, UnicodeError, OverflowError, struct.error) as error:
        raise HF32Error(check=Check.STATE_ANCHOR) from error
    return checksum.hexdigest()


@dataclass(frozen=True)
class TensorSpec:
    shape: tuple[int, ...]
    role: str | None

    def __post_init__(self) -> None:
        if type(self.shape) is not tuple or not 0 < len(self.shape) <= 8:
            raise HF32Error()
        if any(uint(dim, 2**31 - 1) == 0 for dim in self.shape):
            raise HF32Error()
        if self.role is not None and (
            type(self.role) is not str
            or self.role not in TARGET_ROLES
            or len(self.shape) != 2
            or self.shape[1] % 128
        ):
            raise HF32Error()
        uint(2 * self.numel)

    @property
    def numel(self) -> int:
        return math.prod(self.shape)


@dataclass(frozen=True)
class Profile:
    """One pinned source model: identity, pins file, weight layout and Qwen3 architecture.

    ``tensor_specs`` derives every physical tensor from the architecture fields, and the
    source checks ``config_fields`` against the pinned ``config.json``. ``single_file``
    names the one weight file of a single-file layout; ``None`` means a sharded layout
    with an index and ``shard_count`` shards. ``PROFILES`` holds exactly the two model
    profiles, so a test-only profile is never selectable by name.
    """

    name: str
    model_id: str
    revision: str
    pins_file: str
    pins_sha256: str
    shard_count: int
    single_file: str | None
    tie_word_embeddings: bool
    num_hidden_layers: int
    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    vocab_size: int

    def __post_init__(self) -> None:
        if (
            type(self.name) is not str
            or re.fullmatch(r"[a-z0-9][a-z0-9.-]{0,63}", self.name) is None
            or type(self.model_id) is not str
            or not self.model_id
            or type(self.tie_word_embeddings) is not bool
            or (self.single_file is not None and self.shard_count != 1)
        ):
            raise HF32Error(ErrorCode.CONFIG, check=Check.SOURCE_CONFIG)
        digest(self.revision, 40)
        digest(self.pins_sha256)
        relative_path(self.pins_file)
        if self.single_file is not None:
            relative_path(self.single_file)
        dimensions = (
            self.shard_count,
            self.num_hidden_layers,
            self.hidden_size,
            self.intermediate_size,
            self.num_attention_heads,
            self.num_key_value_heads,
            self.head_dim,
            self.vocab_size,
        )
        if any(uint(value, 2**31 - 1) == 0 for value in dimensions):
            raise HF32Error(ErrorCode.CONFIG, check=Check.SOURCE_CONFIG)

    def config_fields(self) -> dict[str, object]:
        """The ``config.json`` values this profile fixes; the source checks each one."""
        return {
            "tie_word_embeddings": self.tie_word_embeddings,
            "num_hidden_layers": self.num_hidden_layers,
            "hidden_size": self.hidden_size,
            "intermediate_size": self.intermediate_size,
            "num_attention_heads": self.num_attention_heads,
            "num_key_value_heads": self.num_key_value_heads,
            "head_dim": self.head_dim,
            "vocab_size": self.vocab_size,
        }

    def tensor_specs(self) -> dict[str, TensorSpec]:
        """Every physical tensor in UTF-8 name order; ``lm_head`` is stored even when tied."""
        hidden, inner = self.hidden_size, self.intermediate_size
        attention = self.num_attention_heads * self.head_dim
        key_value = self.num_key_value_heads * self.head_dim
        specs = {
            name: TensorSpec(shape, None)
            for name, shape in (
                ("lm_head.weight", (self.vocab_size, hidden)),
                ("model.embed_tokens.weight", (self.vocab_size, hidden)),
                ("model.norm.weight", (hidden,)),
            )
        }
        shapes = (
            (attention, hidden),
            (key_value, hidden),
            (key_value, hidden),
            (hidden, attention),
            (inner, hidden),
            (inner, hidden),
            (hidden, inner),
        )
        for layer in range(self.num_hidden_layers):
            prefix = f"model.layers.{layer}."
            for role, shape in zip(TARGET_ROLES, shapes, strict=True):
                specs[prefix + role + ".weight"] = TensorSpec(shape, role)
            for name, norm_shape in (
                ("input_layernorm", (hidden,)),
                ("post_attention_layernorm", (hidden,)),
                ("self_attn.q_norm", (self.head_dim,)),
                ("self_attn.k_norm", (self.head_dim,)),
            ):
                specs[prefix + name + ".weight"] = TensorSpec(norm_shape, None)
        return dict(sorted(specs.items(), key=lambda item: item[0].encode("utf-8")))

    def tied_groups(self) -> list[list[str]]:
        """Alias groups whose names must hold one byte digest (one storage once loaded)."""
        if self.tie_word_embeddings:
            return [["lm_head.weight", "model.embed_tokens.weight"]]
        return []


QWEN3_32B = Profile(
    name="qwen3-32b",
    model_id="Qwen/Qwen3-32B",
    revision="9216db5781bf21249d130ec9da846c4624c16137",
    pins_file="hf32-input-pins.json",
    pins_sha256="bdabac6358b710f9bef50c7c9bc333f695fa90e047c37a8fd4c4cc708620c3f1",
    shard_count=17,
    single_file=None,
    tie_word_embeddings=False,
    num_hidden_layers=64,
    hidden_size=5120,
    intermediate_size=25600,
    num_attention_heads=64,
    num_key_value_heads=8,
    head_dim=128,
    vocab_size=151936,
)
QWEN3_06B = Profile(
    name="qwen3-0.6b",
    model_id="Qwen/Qwen3-0.6B",
    revision="c1899de289a04d12100db370d81485cdf75e47ca",
    pins_file="q06b-input-pins.json",
    pins_sha256="393396f43bcebcabdb94d5852bf81ed9dd9a61c2183302fb5e6f6bc5a772e5ec",
    shard_count=1,
    single_file="model.safetensors",
    tie_word_embeddings=True,
    num_hidden_layers=28,
    hidden_size=1024,
    intermediate_size=3072,
    num_attention_heads=16,
    num_key_value_heads=8,
    head_dim=128,
    vocab_size=151936,
)
PROFILES: Mapping[str, Profile] = MappingProxyType(
    {profile.name: profile for profile in (QWEN3_32B, QWEN3_06B)}
)


def profile_named(name: object) -> Profile:
    """The ``--profile`` lookup: one of the two model profiles, never a test-only one."""
    if type(name) is not str or name not in PROFILES:
        raise HF32Error(ErrorCode.CONFIG, check=Check.SOURCE_CONFIG)
    return PROFILES[name]


def qwen32_tensor_specs() -> dict[str, TensorSpec]:
    """The fixed 32B architecture, as a wrapper of the ``qwen3-32b`` profile."""
    return QWEN3_32B.tensor_specs()


def check_tied_alias(profile: Profile, digests: Mapping[str, str], *, check: Check) -> None:
    """Each tied alias group of ``profile`` must carry one digest across all of its names."""
    for group in profile.tied_groups():
        values = {digests.get(name) for name in group}
        if None in values or len(values) != 1:
            raise HF32Error(check=check, tensor_name=group[0])


class Arm(StrEnum):
    ORIGINAL = "original"
    HQQ4 = "hqq4"
    HQQ8 = "hqq8"
    MAGNITUDE = "magnitude"


# Bit width of each HQQ arm; its target tensor entries carry it as ``nbits``.
HQQ_NBITS: Mapping[Arm, int] = MappingProxyType({Arm.HQQ4: 4, Arm.HQQ8: 8})
PACKAGE_FORMATS: Mapping[Arm, str] = MappingProxyType(
    {
        Arm.ORIGINAL: "cloud32-original-v1",
        Arm.HQQ4: "cloud32-hqq4-v1",
        Arm.HQQ8: "cloud32-hqq8-v1",
        Arm.MAGNITUDE: "cloud32-magnitude-v1",
    }
)


@dataclass(frozen=True)
class TensorEntry:
    name: str
    shape: tuple[int, ...]
    role: str | None
    source_sha256: str
    decoded_sha256: str
    payloads: tuple[str, ...]
    group_count: int
    protected_count: int
    stream_lengths: tuple[tuple[str, int], ...]
    hqq_meta_sha256: str | None
    nbits: int | None = None


def parse_tensor_entry(value: object, *, arm: Arm, files: set[str]) -> TensorEntry:
    """Validate one tensor; package parsing additionally checks the profile's full set.

    Logical stream lengths count values/bits, before the final byte-tail padding:
    codes count eligible3-bit values, mask counts bits, protected counts BF16
    words, scales counts FP32 values. HQQ lengths count native array elements.
    An HQQ target entry also carries ``nbits``, its arm's bit width (``HQQ_NBITS``);
    no other entry has that key.
    """
    keys = {
        "name",
        "dtype",
        "shape",
        "role",
        "source_sha256",
        "decoded_sha256",
        "payloads",
        "group_count",
        "protected_count",
        "stream_lengths",
        "hqq_meta_sha256",
    }
    fields = object_fields(value)
    hqq_target = arm in HQQ_NBITS and fields.get("role") is not None
    if hqq_target:
        keys.add("nbits")
    row = object_fields(fields, keys)
    name = relative_path(row["name"])
    if "/" in name or row["dtype"] != "BF16":
        raise HF32Error()
    shape = tuple(uint(item, 2**31 - 1) for item in sequence(row["shape"], 8))
    role = row["role"]
    if role is not None and type(role) is not str:
        raise HF32Error()
    spec = TensorSpec(shape, role)
    payloads = tuple(relative_path(item) for item in sequence(row["payloads"], 1))
    if len(payloads) != 1 or not set(payloads) <= files:
        raise HF32Error()
    groups = uint(row["group_count"])
    protected = uint(row["protected_count"], spec.numel)
    lengths = object_fields(row["stream_lengths"])
    lengths_checked = {key: uint(item) for key, item in lengths.items()}
    meta = None if row["hqq_meta_sha256"] is None else digest(row["hqq_meta_sha256"])
    if arm is Arm.MAGNITUDE and role is not None:
        expected = {
            "codes": spec.numel - protected,
            "mask": spec.numel,
            "protected": protected,
            "scales": spec.numel // 128,
        }
        if groups != spec.numel // 128 or lengths_checked != expected or meta is not None:
            raise HF32Error()
    elif hqq_target:
        if (
            groups != spec.numel // 128
            or protected != 0
            or meta is None
            or type(row["nbits"]) is not int
            or row["nbits"] != HQQ_NBITS[arm]
            or set(lengths_checked) != {"packed", "scale", "zero"}
            or any(item == 0 for item in lengths_checked.values())
        ):
            raise HF32Error()
    elif groups or protected or meta is not None or lengths_checked != {"words": spec.numel}:
        raise HF32Error()
    source = digest(row["source_sha256"])
    decoded = digest(row["decoded_sha256"])
    if (role is None or arm is Arm.ORIGINAL) and source != decoded:
        raise HF32Error()
    return TensorEntry(
        name,
        shape,
        role,
        source,
        decoded,
        payloads,
        groups,
        protected,
        tuple(sorted(lengths_checked.items())),
        meta,
        HQQ_NBITS[arm] if hqq_target else None,
    )


@dataclass(frozen=True)
class PackageManifest:
    arm: Arm
    source_pin: str
    contract_sha256: str
    source_anchor: str
    decoded_anchor: str
    files: tuple[FileRecord, ...]
    tensors: tuple[TensorEntry, ...]


def parse_package_manifest(
    raw: bytes, *, expected_contract_sha256: str, expected_source_pin: str, profile: Profile
) -> PackageManifest:
    """Closed full-model manifest of one profile, excluding its own unhashed bytes.

    The external digest receipt inventories the final manifest too. All other
    actual files must equal this inventory; callers compare fresh file hashes.
    The source pin must equal both the caller's pin and the profile revision, the
    tensors must be the profile's list, and tied aliases must share one digest.
    """
    row = object_fields(
        read_json(raw),
        {
            "schema_version",
            "format",
            "arm",
            "source_pin",
            "contract_sha256",
            "source_anchor",
            "decoded_anchor",
            "files",
            "tensors",
        },
    )
    try:
        arm = Arm(row["arm"]) if type(row["arm"]) is str else None
    except ValueError as error:
        raise HF32Error() from error
    if arm is None or uint(row["schema_version"]) != 1:
        raise HF32Error()
    if row["format"] != PACKAGE_FORMATS[arm]:
        raise HF32Error()
    source_pin = digest(row["source_pin"], 40)
    if source_pin != digest(expected_source_pin, 40) or source_pin != profile.revision:
        raise HF32Error(ErrorCode.FREEZE_MISMATCH, check=Check.PACKAGE)
    contract_sha = digest(row["contract_sha256"])
    if contract_sha != digest(expected_contract_sha256):
        raise HF32Error()
    files = tuple(parse_file_record(item) for item in sequence(row["files"], MAX_PACKAGE_FILES - 1))
    paths = [item.path for item in files]
    if not files or paths != sorted(set(paths), key=lambda name: name.encode("utf-8")):
        raise HF32Error()
    if "manifest.json" in paths:
        raise HF32Error()
    specs = profile.tensor_specs()
    tensors = tuple(
        parse_tensor_entry(item, arm=arm, files=set(paths))
        for item in sequence(row["tensors"], len(specs))
    )
    # Plain value comparison: a decoder's file-loaded contract has its own TensorSpec class.
    if [item.name for item in tensors] != list(specs) or any(
        (item.shape, item.role) != (specs[item.name].shape, specs[item.name].role)
        for item in tensors
    ):
        raise HF32Error()
    if arm is not Arm.ORIGINAL and len({item.payloads[0] for item in tensors}) != len(specs):
        raise HF32Error()
    check_tied_alias(
        profile, {item.name: item.source_sha256 for item in tensors}, check=Check.PACKAGE
    )
    if arm is not Arm.ORIGINAL:
        file_sizes = {item.path: item.nbytes for item in files}
        for tensor in tensors:
            maximum = (
                MAX_UNTOUCHED_PAYLOAD_BYTES if tensor.role is None else MAX_TARGET_PAYLOAD_BYTES
            )
            if not 0 < file_sizes[tensor.payloads[0]] <= maximum:
                raise HF32Error(
                    ErrorCode.RESOURCE_CAP, check=Check.PAYLOAD, tensor_name=tensor.name
                )
    source_anchor = digest(row["source_anchor"])
    decoded_anchor = digest(row["decoded_anchor"])
    if arm is Arm.ORIGINAL and source_anchor != decoded_anchor:
        raise HF32Error()
    return PackageManifest(
        arm,
        source_pin,
        contract_sha,
        source_anchor,
        decoded_anchor,
        files,
        tensors,
    )
