"""Shared physical-state hashing and safe pilot error fields."""

from __future__ import annotations

import hashlib
import struct
from collections.abc import Sequence
from enum import StrEnum

import numpy as np
import torch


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
    NOT_RUN = "NOT_RUN"


class ErrorSection(StrEnum):
    UNKNOWN = "unknown"
    SETUP = "setup"
    STATE = "state"
    CODEC = "codec"
    VALIDATION = "validation"
    DECODE = "decode"
    LOAD = "load"
    SMOKE = "smoke"
    WIKITEXT = "wikitext"
    ARC = "arc"
    COMPARISON = "comparison"
    REPORT = "report"
    FREEZE = "freeze"
    EXPOSURE = "exposure"
    AUDIT = "audit"
    WORKER = "worker"


class PilotError(Exception):
    """A contract failure with safe fields; keep raw detail in local logs only."""

    def __init__(
        self,
        code: ErrorCode,
        section: ErrorSection = ErrorSection.UNKNOWN,
        *,
        indices: Sequence[int] = (),
    ) -> None:
        self.code = ErrorCode(code)
        self.section = ErrorSection(section)
        self.indices = tuple(indices)
        super().__init__(self.code.value)


_EXCEPTION_CLASSES: dict[type[BaseException], str] = {
    PilotError: "PilotError",
    ValueError: "ValueError",
    TypeError: "TypeError",
    RuntimeError: "RuntimeError",
    OSError: "OSError",
    FileNotFoundError: "FileNotFoundError",
    TimeoutError: "TimeoutError",
    MemoryError: "MemoryError",
}


def safe_error_summary(
    error: BaseException,
    *,
    code: ErrorCode | str | None = None,
    section: ErrorSection | str | None = None,
    indices: Sequence[int] | None = None,
) -> str:
    """Format only reviewed tokens/uint64 indices, without reading exception text.

    Unknown classes and sections map to Error/unknown. Unknown codes map to the
    existing WORKER_EXIT code. Whole index tokens are omitted at the 160 limit.
    """
    if type(error) is PilotError:
        assert isinstance(error, PilotError)
        code = error.code if code is None else code
        section = error.section if section is None else section
        indices = error.indices if indices is None else indices
    codes = {entry.value: entry.value for entry in ErrorCode}
    sections = {entry.value: entry.value for entry in ErrorSection}
    code_token = codes.get(code, "WORKER_EXIT") if isinstance(code, str) else "WORKER_EXIT"
    section_token = sections.get(section, "unknown") if isinstance(section, str) else "unknown"
    result = f"{code_token} {_EXCEPTION_CLASSES.get(type(error), 'Error')} {section_token}"
    for index in () if indices is None else indices:
        if type(index) is not int or not 0 <= index <= 0xFFFFFFFFFFFFFFFF:
            continue
        suffix = (" indices=" if " indices=" not in result else ",") + str(index)
        if len(result) + len(suffix) > 160:
            break
        result += suffix
    return result


def state_digest(state: dict[str, torch.Tensor]) -> str:
    """Hash canonical BF16 physical tensors in UTF8-byte lexical name order.

    Framing: uint32LE name length/name, uint32LE token length/ASCII BF16,
    uint32LE rank, uint64LE dimensions, uint64LE byte length/raw BF16LE bytes.
    Copies preserve BF16 words including negative zero; aliases receive no dedup.
    """
    digest = hashlib.sha256()
    try:
        names = sorted(state, key=lambda name: name.encode("utf-8"))
    except (AttributeError, UnicodeError) as error:
        raise PilotError(ErrorCode.INTEGRITY, ErrorSection.STATE) from error
    for name in names:
        tensor = state[name]
        if not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.bfloat16:
            raise PilotError(ErrorCode.INTEGRITY, ErrorSection.STATE)
        if tensor.layout != torch.strided or tensor.device.type == "meta":
            raise PilotError(ErrorCode.INTEGRITY, ErrorSection.STATE)
        values = tensor.detach().cpu().contiguous()
        if not bool(torch.isfinite(values).all()):
            raise PilotError(ErrorCode.NONFINITE, ErrorSection.STATE)
        name_bytes = name.encode("utf-8")
        # NumPy cannot expose BF16 directly. View words before endian conversion.
        words = values.reshape(-1).view(torch.int16).numpy().astype(np.dtype("<i2"), copy=False)
        raw = words.data.cast("B")
        try:
            digest.update(struct.pack("<I", len(name_bytes)))
            digest.update(name_bytes)
            digest.update(struct.pack("<I", 4))
            digest.update(b"BF16")
            digest.update(struct.pack("<I", values.ndim))
            for dimension in values.shape:
                digest.update(struct.pack("<Q", dimension))
            digest.update(struct.pack("<Q", raw.nbytes))
        except struct.error as error:
            raise PilotError(ErrorCode.INTEGRITY, ErrorSection.STATE) from error
        digest.update(raw)
        raw.release()
        del raw, words, values
    return digest.hexdigest()
