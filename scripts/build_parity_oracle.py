"""Build the cloud32-v2 Qwen3-0.6B parity oracle from archived JSON evidence (plan phase P4).

The oracle is the external anchor that the L1 parity run (P7) compares against. It is built
from three authoritative archived folders and checked against the close-out reports:

* Magnitude: ``runs/magnitude-20261015-01``;
* HQQ4: ``runs/comparison-20261015-02``;
* Original: ``runs/magnitude-20261015-01/baseline-evidence/confirmation/original`` (its score
  record is ``summary.json`` key ``baselines.original`` in the same run folder).

The builder reads archived JSON records and hashes the bytes of each arm's ``items.jsonl`` and
``nll.npy``. It never opens a package payload binary (those are no longer local) and imports
only the standard library: no ``quantlab.hf32_*`` and no ``cloudrun`` module. Paths enter only
by argument. Every check fails closed with :class:`OracleError`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import struct
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any, NoReturn

SCHEMA_VERSION = 1
ORACLE_KIND = "cloud32-v2-parity-oracle"
PROFILE = "qwen3-0.6b"
ORACLE_FILE = "oracle.json"
SUMS_FILE = "SHA256SUMS"

N_TARGETS = 299_077  # WikiText scored prediction targets
N_ITEMS = 2_376  # ARC-Easy test questions
N_TENSORS = 311
N_TARGET_TENSORS = 196
N_UNTOUCHED_TENSORS = 115

MAGNITUDE_RUN = "runs/magnitude-20261015-01"
COMPARISON_RUN = "runs/comparison-20261015-02"
MAGNITUDE_LABEL = "magnitude-uniform3-fit10"
HQQ4_LABEL = "hqq4"
ORIGINAL_EVIDENCE = "baseline-evidence/confirmation/original"
MAGNITUDE_PACKAGE = f"packages/{MAGNITUDE_LABEL}"
HQQ4_PACKAGE = f"packages/{HQQ4_LABEL}"

REFERENCED_ARMS = ("original", "hqq4", "magnitude")
NEW_ARMS = {"hqq8": "none (new arm)"}
ARM_ORDER = (*REFERENCED_ARMS, *NEW_ARMS)

# Row labels of the full-results table in FINAL-STUDY-REPORT.md.
REPORT_ROWS = {
    "original": "Original BF16",
    "hqq4": "HQQ4 preset",
    "magnitude": "Magnitude + Uniform3 fit10",
}

# Stream byte formulas of the archived encoders, written into the oracle.
STREAM_FORMULAS = {
    "magnitude": {
        "codes": "ceil(3 * (numel - protected_elements) / 8) per target tensor (U8, LSB-first)",
        "mask": "ceil(numel / 8) per target tensor (U8, one bit per element)",
        "protected": "2 * protected_elements per target tensor (archived stream name 'exact', U16)",
        "scales": "4 * numel / 128 per target tensor (F32, one per group of 128)",
        "codebook": "8 * 7 once per package (F64 levels, archived tensor 'codebook')",
        "words": "2 * numel per untouched tensor (BF16)",
    },
    "hqq4": {
        "packed": "numel * nbits / 8 per target tensor (metadata packing, U8)",
        "scale": "numel / group_size * itemsize(metadata.scale) per target tensor",
        "zero": "numel / group_size * itemsize(metadata.zero) per target tensor",
        "words": "2 * numel per untouched tensor (BF16)",
    },
    "original": {
        "words": "2 * numel per tensor (BF16, both tied copies stored)",
    },
}
ENCODER_SITES = {
    "magnitude": "quantlab/codebook.py:178 (row decoded_sha256); state_sha256 at :197",
    "hqq4": "quantlab/comparison.py:222 (entry decoded_sha256); state_sha256 at :230",
}

FRAMING_SPEC = (
    "SHA-256 over tensors in UTF-8 byte order of their names. Per tensor: uint32LE name length, "
    "UTF-8 name, uint32LE 4, ASCII 'BF16', uint32LE rank, uint64LE each dimension, uint64LE byte "
    "length, raw little-endian BF16 words. Tied aliases are hashed once under each name (no "
    "dedup); signed zeros keep their bit patterns."
)
FRAMING_REFERENCES = (
    "quantlab/__init__.py:108-147 state_digest",
    "quantlab/codebook_decoder.py:106-121 state_hash",
)

_DTYPE_BYTES = {"float16": 2, "bfloat16": 2, "float32": 4}
_SHA256 = re.compile(r"[0-9a-f]{64}")
_STAMP = re.compile(r"\d{8}T\d{6}Z")
_BF16_EXPONENT = 0x7F80


class OracleError(Exception):
    """A fail-closed input, consistency or schema error of the parity oracle."""


@dataclass(frozen=True)
class Pin:
    """A plan-pinned expected value set (PLAN.md P4 'Pinned expected values')."""

    ppl: float
    correct_norm_count: int
    state_prefix: str | None


PINNED: Mapping[str, Pin] = {
    "original": Pin(18.176556402153462, 1323, None),
    "hqq4": Pin(24.22705146056321, 1125, "7a887170"),
    "magnitude": Pin(19.228288743536336, 1387, "cd03351e"),
}


def _fail(message: str) -> NoReturn:
    raise OracleError(message)


# --------------------------------------------------------------------------- strict JSON


def loads_strict(text: str, where: str) -> Any:
    """Parse JSON, refusing duplicate keys and non-finite constants."""

    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in items:
            if key in result:
                _fail(f"duplicate key '{key}' in {where}")
            result[key] = value
        return result

    def constant(token: str) -> NoReturn:
        _fail(f"non-finite JSON constant {token} in {where}")

    try:
        return json.loads(text, object_pairs_hook=pairs, parse_constant=constant)
    except json.JSONDecodeError as error:
        _fail(f"invalid JSON in {where}: {error.msg}")


def _is_empty(value: Any) -> bool:
    return value is None or (isinstance(value, str | list | dict) and len(value) == 0)


def require(record: Mapping[str, Any], key: str, where: str) -> Any:
    """Read a key that must be present and non-empty (null, '', [] and {} are empty)."""
    if not isinstance(record, Mapping):
        _fail(f"not an object: {where}")
    if key not in record:
        _fail(f"missing key '{key}' in {where}")
    value = record[key]
    if _is_empty(value):
        _fail(f"empty key '{key}' in {where}")
    return value


def req_int(record: Mapping[str, Any], key: str, where: str) -> int:
    value = require(record, key, where)
    if type(value) is not int:
        _fail(f"key '{key}' in {where} is not an integer")
    return value


def req_float(record: Mapping[str, Any], key: str, where: str) -> float:
    value = require(record, key, where)
    if type(value) is not float or not math.isfinite(value):
        _fail(f"key '{key}' in {where} is not a finite float")
    return value


def req_str(record: Mapping[str, Any], key: str, where: str) -> str:
    value = require(record, key, where)
    if type(value) is not str:
        _fail(f"key '{key}' in {where} is not a string")
    return value


def req_sha(record: Mapping[str, Any], key: str, where: str) -> str:
    value = req_str(record, key, where)
    if not _SHA256.fullmatch(value):
        _fail(f"key '{key}' in {where} is not a SHA-256 hex digest")
    return value


def req_bool(record: Mapping[str, Any], key: str, where: str) -> bool:
    value = require(record, key, where)
    if type(value) is not bool:
        _fail(f"key '{key}' in {where} is not a boolean")
    return value


def req_map(record: Mapping[str, Any], key: str, where: str) -> dict[str, Any]:
    value = require(record, key, where)
    if not isinstance(value, dict):
        _fail(f"key '{key}' in {where} is not an object")
    return value


def req_list(record: Mapping[str, Any], key: str, where: str) -> list[Any]:
    value = require(record, key, where)
    if not isinstance(value, list):
        _fail(f"key '{key}' in {where} is not a list")
    return value


def req_path(record: Mapping[str, Any], keys: Sequence[str], where: str) -> Any:
    """Follow a key path; every step must be present and non-empty."""
    value: Any = record
    walked = where
    for key in keys:
        value = require(value, key, walked)
        walked = f"{walked}.{key}"
    return value


def req_shape(record: Mapping[str, Any], key: str, where: str) -> tuple[int, ...]:
    items = req_list(record, key, where)
    if any(type(item) is not int or item <= 0 for item in items):
        _fail(f"key '{key}' in {where} is not a positive integer shape")
    return tuple(items)


# --------------------------------------------------------------------------- files


def sha256_file(path: Path) -> tuple[str, int]:
    """SHA-256 and byte length of a file's bytes (the bytes are not parsed)."""
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
            size += len(block)
    return digest.hexdigest(), size


class Archive:
    """Read-only view of the artifacts root that records every input it reads."""

    def __init__(self, root: Path) -> None:
        if not root.is_dir():
            _fail("artifacts root is not a directory")
        self.root = root
        self.inputs: dict[str, dict[str, Any]] = {}

    def path(self, relative: str) -> Path:
        parts = PurePosixPath(relative).parts
        if (
            not relative
            or str(PurePosixPath(relative)) != relative
            or relative.startswith("/")
            or "\\" in relative
            or ":" in relative
            or any(part in ("", ".", "..") for part in parts)
        ):
            _fail(f"unsafe archive path: {relative}")
        return self.root.joinpath(*parts)

    def json(self, relative: str) -> Any:
        path = self.path(relative)
        if not path.is_file():
            _fail(f"missing archived file: {relative}")
        raw = path.read_bytes()
        self._record(relative, hashlib.sha256(raw).hexdigest(), len(raw), "json")
        return loads_strict(raw.decode("utf-8"), relative)

    def hash_only(self, relative: str) -> tuple[str, int]:
        path = self.path(relative)
        if not path.is_file():
            _fail(f"missing archived file: {relative}")
        sha, size = sha256_file(path)
        self._record(relative, sha, size, "hashed")
        return sha, size

    def exists(self, relative: str) -> bool:
        return self.path(relative).exists()

    def _record(self, relative: str, sha: str, size: int, kind: str) -> None:
        previous = self.inputs.get(relative)
        row = {"path": relative, "sha256": sha, "bytes": size, "read": kind}
        if previous is not None and (previous["sha256"], previous["bytes"]) != (sha, size):
            _fail(f"archived file changed during the build: {relative}")
        self.inputs[relative] = row


# --------------------------------------------------------------------------- state framing


def framed_state_digest(entries: Iterable[tuple[str, Sequence[int], bytes]]) -> str:
    """Hash (name, shape, raw BF16 little-endian bytes) entries in the given order."""
    digest = hashlib.sha256()
    for name, shape, raw in entries:
        label = name.encode("utf-8")
        if len(raw) != 2 * math.prod(shape):
            _fail(f"framing: byte length does not match shape for {name}")
        for (word,) in struct.iter_unpack("<H", raw):
            if word & _BF16_EXPONENT == _BF16_EXPONENT:
                _fail(f"framing: non-finite BF16 word in {name}")
        digest.update(struct.pack("<I", len(label)) + label + struct.pack("<I", 4) + b"BF16")
        digest.update(struct.pack("<I", len(shape)))
        for dimension in shape:
            digest.update(struct.pack("<Q", dimension))
        digest.update(struct.pack("<Q", len(raw)) + raw)
    return digest.hexdigest()


def state_sha256(state: Mapping[str, tuple[Sequence[int], bytes]]) -> str:
    """Canonical state digest: names in UTF-8 byte order, every alias hashed under its name."""
    names = sorted(state, key=lambda name: name.encode("utf-8"))
    return framed_state_digest((name, state[name][0], state[name][1]) for name in names)


def bf16_bytes(words: Sequence[int]) -> bytes:
    return struct.pack(f"<{len(words)}H", *words)


# Synthetic known-answer vectors, so that a later framing implementation can be checked.
FRAMING_VECTORS: tuple[tuple[str, tuple[tuple[str, tuple[int, ...], tuple[int, ...]], ...]], ...] = (
    (
        "tied alias pair, both names hashed",
        (
            ("lm_head.weight", (2, 2), (0x3F80, 0x4000, 0xBF80, 0x0000)),
            ("model.embed_tokens.weight", (2, 2), (0x3F80, 0x4000, 0xBF80, 0x0000)),
            ("model.norm.weight", (2,), (0x3F80, 0x3F00)),
        ),
    ),
    ("negative zero kept", (("w", (2,), (0x8000, 0x3F80)),)),
    ("positive zero", (("w", (2,), (0x0000, 0x3F80)),)),
    ("rank-2 shape (1, 2)", (("w", (1, 2), (0x0000, 0x3F80)),)),
)


def framing_record() -> dict[str, Any]:
    vectors = []
    for description, tensors in FRAMING_VECTORS:
        state = {name: (shape, bf16_bytes(words)) for name, shape, words in tensors}
        vectors.append(
            {
                "description": description,
                "tensors": [
                    {"name": name, "shape": list(shape), "bf16_words_hex": bf16_bytes(words).hex()}
                    for name, shape, words in tensors
                ],
                "sha256": state_sha256(state),
            }
        )
    return {"spec": FRAMING_SPEC, "references": list(FRAMING_REFERENCES), "test_vectors": vectors}


# --------------------------------------------------------------------------- close-out reports


def _number(text: str, where: str) -> float:
    try:
        value = float(text)
    except ValueError:
        _fail(f"not a number in {where}: {text}")
    if not math.isfinite(value):
        _fail(f"not a finite number in {where}: {text}")
    return value


def parse_final_report(text: str) -> dict[str, dict[str, Any]]:
    """Read PPL, ARC normalized accuracy (%) and complete bytes for the three arms."""
    rows: dict[str, dict[str, Any]] = {}
    for arm, label in REPORT_ROWS.items():
        pattern = re.compile(
            r"^\|[^|\n]*\|\s*" + re.escape(label) + r"\s*\|\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*\|"
            r"\s*([0-9]+)\s*\|\s*$",
            re.MULTILINE,
        )
        found = pattern.findall(text)
        if len(found) != 1:
            _fail(f"final report: expected one '{label}' row, found {len(found)}")
        ppl_text, pct_text, bytes_text = found[0]
        rows[arm] = {
            "row_label": label,
            "ppl_text": ppl_text,
            "ppl": _number(ppl_text, f"final report {label} PPL"),
            "arc_norm_pct": _number(pct_text, f"final report {label} ARC"),
            "complete_bytes": int(bytes_text),
        }
    return rows


def parse_closeout(text: str) -> dict[str, Any]:
    """Read the Magnitude PPL, ARC count, ARC % and package bytes of CLOSEOUT.md."""
    pattern = re.compile(
        r"Magnitude PPL\s*([0-9.]+),\s*ARC\s*([0-9]+)/([0-9]+)\s*\(([0-9.]+)%\),\s*"
        r"package\s*([0-9]+)B"
    )
    found = pattern.findall(text)
    if len(found) != 1:
        _fail(f"closeout: expected one Magnitude result line, found {len(found)}")
    ppl_text, count, total, pct, package = found[0]
    return {
        "ppl_text": ppl_text,
        "ppl": _number(ppl_text, "closeout PPL"),
        "correct_norm_count": int(count),
        "n": int(total),
        "arc_norm_pct": _number(pct, "closeout ARC"),
        "complete_bytes": int(package),
    }


def check_closeout(
    arms: Mapping[str, Mapping[str, Any]],
    report: Mapping[str, Mapping[str, Any]],
    closeout: Mapping[str, Any],
) -> None:
    """Each folder's PPL, counts and bytes must equal the close-out values exactly."""
    for arm in REFERENCED_ARMS:
        row, record = report[arm], arms[arm]
        n = record["n_items"]
        pct = record["correct_norm_count"] / n * 100
        if record["ppl"] != row["ppl"]:
            _fail(f"close-out mismatch: {arm} PPL {record['ppl']!r} != report {row['ppl_text']}")
        if pct != row["arc_norm_pct"]:
            _fail(f"close-out mismatch: {arm} ARC norm {record['correct_norm_count']}/{n}")
        if record["package_bytes"]["complete_bytes"] != row["complete_bytes"]:
            _fail(f"close-out mismatch: {arm} complete bytes")
    magnitude = arms["magnitude"]
    if (
        magnitude["ppl"] != closeout["ppl"]
        or magnitude["correct_norm_count"] != closeout["correct_norm_count"]
        or magnitude["n_items"] != closeout["n"]
        or magnitude["correct_norm_count"] / magnitude["n_items"] * 100 != closeout["arc_norm_pct"]
        or magnitude["package_bytes"]["complete_bytes"] != closeout["complete_bytes"]
    ):
        _fail("close-out mismatch: magnitude differs from CLOSEOUT.md")


# --------------------------------------------------------------------------- score records

WIKITEXT_FIELDS: dict[str, Callable[[Mapping[str, Any], str, str], Any]] = {
    "ppl": req_float,
    "mean_nll": req_float,
    "total_nll": req_float,
    "nll_sha256": req_sha,
    "nll_file": req_str,
    "target_count": req_int,
    "token_count": req_int,
    "token_sha256": req_sha,
    "joined_text_sha256": req_sha,
    "row_order_sha256": req_sha,
    "row_count": req_int,
}
ARC_FIELDS: dict[str, Callable[[Mapping[str, Any], str, str], Any]] = {
    "n": req_int,
    "correct_count": req_int,
    "correct_norm_count": req_int,
    "acc": req_float,
    "acc_norm": req_float,
    "choices_total": req_int,
    "items_sha256": req_sha,
    "items_file": req_str,
    "item_order_sha256": req_sha,
    "tokenization_sha256": req_sha,
    "merge_events": req_int,
}
SHARED_INPUT_FIELDS = (
    ("wikitext", "target_count"),
    ("wikitext", "token_count"),
    ("wikitext", "token_sha256"),
    ("wikitext", "joined_text_sha256"),
    ("wikitext", "row_order_sha256"),
    ("wikitext", "row_count"),
    ("arc", "n"),
    ("arc", "choices_total"),
    ("arc", "item_order_sha256"),
    ("arc", "tokenization_sha256"),
)


def score_block(
    archive: Archive,
    wikitext: Mapping[str, Any],
    arc: Mapping[str, Any],
    *,
    run: str,
    wikitext_where: str,
    arc_where: str,
    expected_nll_file: str,
    expected_items_file: str,
) -> dict[str, Any]:
    """Select the score fields by key, check counts and bind both evidence files by hash."""
    wiki = {key: read(wikitext, key, wikitext_where) for key, read in WIKITEXT_FIELDS.items()}
    items = {key: read(arc, key, arc_where) for key, read in ARC_FIELDS.items()}
    if wiki["nll_file"] != expected_nll_file or items["items_file"] != expected_items_file:
        _fail(f"evidence file path differs from the authoritative folder in {wikitext_where}")
    if wiki["target_count"] != N_TARGETS:
        _fail(f"{wikitext_where}: target_count {wiki['target_count']} != {N_TARGETS}")
    if items["n"] != N_ITEMS:
        _fail(f"{arc_where}: n {items['n']} != {N_ITEMS}")
    if items["acc_norm"] != items["correct_norm_count"] / items["n"]:
        _fail(f"{arc_where}: acc_norm does not equal correct_norm_count / n")
    if items["acc"] != items["correct_count"] / items["n"]:
        _fail(f"{arc_where}: acc does not equal correct_count / n")
    nll_path = f"{run}/{wiki['nll_file']}"
    items_path = f"{run}/{items['items_file']}"
    nll_sha, nll_bytes = archive.hash_only(nll_path)
    items_sha, items_bytes = archive.hash_only(items_path)
    if nll_sha != wiki["nll_sha256"]:
        _fail(f"nll.npy SHA-256 differs from the record: {nll_path}")
    if items_sha != items["items_sha256"]:
        _fail(f"items.jsonl SHA-256 differs from the record: {items_path}")
    ppl = wiki["ppl"]
    return {
        "ppl": ppl,
        "ppl_hex": float.hex(ppl),
        "correct_norm_count": items["correct_norm_count"],
        "correct_count": items["correct_count"],
        "items_sha256": items["items_sha256"],
        "item_order_sha256": items["item_order_sha256"],
        "nll_sha256": wiki["nll_sha256"],
        "tokenization_sha256": items["tokenization_sha256"],
        "token_sha256": wiki["token_sha256"],
        "n_targets": wiki["target_count"],
        "n_items": items["n"],
        "evidence_files": {
            "items_jsonl": {"path": items_path, "sha256": items_sha, "bytes": items_bytes},
            "nll_npy": {"path": nll_path, "sha256": nll_sha, "bytes": nll_bytes},
        },
        "scores": {"wikitext": wiki, "arc": items},
        "score_origin": {"wikitext": wikitext_where, "arc": arc_where},
    }


def check_scores_agree(
    block: Mapping[str, Any], wikitext: Mapping[str, Any], arc: Mapping[str, Any], where: str
) -> None:
    """A second archived copy of the score record must agree on the oracle fields."""
    if (
        req_float(wikitext, "ppl", where) != block["ppl"]
        or req_sha(wikitext, "nll_sha256", where) != block["nll_sha256"]
        or req_int(arc, "correct_norm_count", where) != block["correct_norm_count"]
        or req_int(arc, "correct_count", where) != block["correct_count"]
        or req_sha(arc, "items_sha256", where) != block["items_sha256"]
    ):
        _fail(f"archived score copies disagree: {where}")


# --------------------------------------------------------------------------- tensors & bytes


def _tensor_common(row: Mapping[str, Any], where: str) -> tuple[tuple[int, ...], bool, str]:
    return (
        req_shape(row, "shape", where),
        req_bool(row, "target", where),
        req_sha(row, "source_sha256", where),
    )


def check_tensor_counts(tensors: Mapping[str, Mapping[str, Any]], where: str) -> None:
    targets = sum(1 for row in tensors.values() if row["target"])
    if len(tensors) != N_TENSORS or targets != N_TARGET_TENSORS:
        _fail(
            f"{where}: {len(tensors)} tensors / {targets} targets, expected "
            f"{N_TENSORS} / {N_TARGET_TENSORS}"
        )
    names = list(tensors)
    if names != sorted(names, key=lambda name: name.encode("utf-8")):
        _fail(f"{where}: tensor names are not in UTF-8 byte order")


def magnitude_tensors(manifest: Mapping[str, Any], where: str) -> dict[str, dict[str, Any]]:
    rows = req_map(manifest, "tensors", where)
    tensors: dict[str, dict[str, Any]] = {}
    for name in sorted(rows, key=lambda label: label.encode("utf-8")):
        row_where = f"{where}.tensors.{name}"
        row = rows[name]
        shape, target, source = _tensor_common(row, row_where)
        numel = math.prod(shape)
        entry: dict[str, Any] = {
            "shape": list(shape),
            "target": target,
            "source_sha256": source,
            "decoded_sha256": req_sha(row, "decoded_sha256", row_where),
        }
        if target:
            protected = req_int(row, "protected_elements", row_where)
            if numel % 128 or not 0 <= protected <= numel:
                _fail(f"{row_where}: group or protected count out of range")
            entry["prefix"] = req_str(row, "prefix", row_where)
            entry["protected_elements"] = protected
            entry["stream_bytes"] = {
                "codes": (3 * (numel - protected) + 7) // 8,
                "mask": (numel + 7) // 8,
                "protected": 2 * protected,
                "scales": 4 * (numel // 128),
            }
        else:
            if entry["source_sha256"] != entry["decoded_sha256"]:
                _fail(f"{row_where}: untouched tensor changed")
            entry["stream_bytes"] = {"words": 2 * numel}
        tensors[name] = entry
    check_tensor_counts(tensors, where)
    return tensors


def hqq4_tensors(
    manifest: Mapping[str, Any], files: Mapping[str, Any], where: str
) -> dict[str, dict[str, Any]]:
    rows = req_map(manifest, "tensors", where)
    tensors: dict[str, dict[str, Any]] = {}
    used_files: set[str] = set()
    for name in sorted(rows, key=lambda label: label.encode("utf-8")):
        row_where = f"{where}.tensors.{name}"
        row = rows[name]
        shape, target, source = _tensor_common(row, row_where)
        numel = math.prod(shape)
        payload = req_str(row, "file", row_where)
        if payload in used_files:
            _fail(f"{row_where}: payload file shared by two tensors")
        used_files.add(payload)
        file_bytes = req_int(req_map(files, payload, f"{where}.files"), "bytes", where)
        entry: dict[str, Any] = {
            "shape": list(shape),
            "target": target,
            "source_sha256": source,
            "decoded_sha256": req_sha(row, "decoded_sha256", row_where),
            "payload_file": payload,
            "payload_file_bytes": file_bytes,
        }
        if target:
            metadata = req_map(row, "metadata", row_where)
            meta_where = f"{row_where}.metadata"
            nbits = req_int(metadata, "nbits", meta_where)
            group = req_int(metadata, "group_size", meta_where)
            packing = req_str(metadata, "packing", meta_where)
            scale = req_str(metadata, "scale", meta_where)
            zero = req_str(metadata, "zero", meta_where)
            if (
                nbits != 4
                or packing != f"{nbits}bit_u8"
                or group != 128
                or numel % group
                or (numel * nbits) % 8
                or scale not in _DTYPE_BYTES
                or zero not in _DTYPE_BYTES
                or req_shape(metadata, "shape", meta_where) != shape
            ):
                _fail(f"{meta_where}: unexpected HQQ metadata")
            groups = numel // group
            entry["metadata"] = {
                "nbits": nbits,
                "group_size": group,
                "packing": packing,
                "scale": scale,
                "zero": zero,
            }
            entry["stream_bytes"] = {
                "packed": numel * nbits // 8,
                "scale": groups * _DTYPE_BYTES[scale],
                "zero": groups * _DTYPE_BYTES[zero],
            }
        else:
            if entry["source_sha256"] != entry["decoded_sha256"]:
                _fail(f"{row_where}: untouched tensor changed")
            entry["stream_bytes"] = {"words": 2 * numel}
        overhead = file_bytes - sum(entry["stream_bytes"].values())
        if overhead <= 0:
            _fail(f"{row_where}: payload file is not larger than its derived streams")
        entry["container_overhead_bytes"] = overhead
        tensors[name] = entry
    check_tensor_counts(tensors, where)
    return tensors


def stream_totals(tensors: Mapping[str, Mapping[str, Any]]) -> dict[str, int]:
    totals: dict[str, int] = {}
    for row in tensors.values():
        for stream, nbytes in row["stream_bytes"].items():
            totals[stream] = totals.get(stream, 0) + nbytes
    return dict(sorted(totals.items()))


def file_inventory(record: Mapping[str, Any], where: str) -> dict[str, int]:
    files = req_map(record, "files", where)
    return {name: req_int(row, "bytes", f"{where}.files.{name}") for name, row in files.items()}


def payload_absence(archive: Archive, package: str, names: Iterable[str]) -> dict[str, Any]:
    """Check (by existence only, never opening) whether payload binaries are still local."""
    listed = sorted(names)
    present = [name for name in listed if archive.exists(f"{package}/{name}")]
    return {
        "payload_files": len(listed),
        "payload_files_local": len(present),
        "payload_binaries_local": bool(present),
        "note": (
            "payload binaries are no longer local; digests come from the archived manifest"
            if not present
            else "some payload binaries are local; the oracle still used only JSON records"
        ),
    }


# --------------------------------------------------------------------------- runtime


def archived_runtime(archive: Archive) -> tuple[dict[str, Any], dict[str, str]]:
    where = f"{MAGNITUDE_RUN}/freeze.json"
    freeze = archive.json(where)
    observed = req_map(freeze, "observed_runtime", where)
    runtime_where = f"{where}.observed_runtime"
    runtime: dict[str, Any] = {
        "source": f"{where}#observed_runtime",
        "source_sha256": archive.inputs[where]["sha256"],
        "python": req_str(observed, "python", runtime_where),
        "torch": req_str(observed, "torch", runtime_where),
        "cuda": req_str(observed, "cuda", runtime_where),
        "cudnn": req_str(observed, "cudnn", runtime_where),
        "driver_version": req_str(observed, "driver_version", runtime_where),
        "gpu_name": req_str(observed, "gpu_name", runtime_where),
        "gpu_total_memory_bytes": req_int(observed, "gpu_total_memory_bytes", runtime_where),
        "os_family": req_str(observed, "os_family", runtime_where),
    }
    packages = req_map(observed, "packages", runtime_where)
    if any(type(value) is not str or not value for value in packages.values()):
        _fail(f"{runtime_where}.packages: versions must be non-empty strings")
    return runtime, dict(sorted(packages.items()))


RUNTIME_NOTES = {
    "magnitude": "recorded by the Magnitude run itself",
    "original": (
        "Original scores were produced earlier and reused by the Magnitude run as baseline "
        "evidence; the plan's decision log names this freeze as the archived scoring runtime"
    ),
    "hqq4": (
        f"{COMPARISON_RUN}/freeze.json records no observed_runtime; the plan's decision log "
        "names this freeze as the archived scoring runtime"
    ),
}


# --------------------------------------------------------------------------- arms


def build_magnitude(archive: Archive, summary: Mapping[str, Any]) -> dict[str, Any]:
    run = MAGNITUDE_RUN
    manifest_path = f"{run}/{MAGNITUDE_PACKAGE}/manifest.json"
    manifest = archive.json(manifest_path)
    if (
        req_str(manifest, "format", manifest_path) != "codebook-fit10-v1"
        or req_str(manifest, "arm", manifest_path) != MAGNITUDE_LABEL
        or req_int(manifest, "group_size", manifest_path) != 128
        or len(req_list(manifest, "codebook_hex", manifest_path)) != 7
    ):
        _fail(f"{manifest_path}: unexpected format, arm, group size or codebook")
    tensors = magnitude_tensors(manifest, manifest_path)
    state = req_sha(manifest, "state_sha256", manifest_path)
    source_state = req_sha(manifest, "source_sha256", manifest_path)
    targets = [row for row in tensors.values() if row["target"]]
    if (
        sum(row["protected_elements"] for row in targets)
        != req_int(manifest, "protected_elements", manifest_path)
        or sum(math.prod(row["shape"]) for row in targets)
        != req_int(manifest, "target_elements", manifest_path)
        or sum(math.prod(row["shape"]) for row in tensors.values() if not row["target"])
        != req_int(manifest, "untouched_elements", manifest_path)
    ):
        _fail(f"{manifest_path}: element counts do not add up")

    decode_path = f"{run}/workers/{MAGNITUDE_LABEL}-decode/result.json"
    decode = archive.json(decode_path)
    manifest_row = req_path(decode, ("package_inventory", "manifest.json"), decode_path)
    manifest_input = archive.inputs[manifest_path]
    if (
        req_sha(decode, "state_sha256", decode_path) != state
        or req_bool(decode, "package_unchanged", decode_path) is not True
        or req_sha(manifest_row, "sha256", decode_path) != manifest_input["sha256"]
        or req_int(manifest_row, "bytes", decode_path) != manifest_input["bytes"]
    ):
        _fail(f"{decode_path}: decode worker did not check this manifest and state")
    score_worker_path = f"{run}/workers/{MAGNITUDE_LABEL}-score/result.json"
    load_path = f"{run}/scores/{MAGNITUDE_LABEL}/load.json"
    check_anchor_chain(archive, state, score_worker_path, load_path)

    wikitext_path = f"{run}/scores/{MAGNITUDE_LABEL}/wikitext-score.json"
    arc_path = f"{run}/scores/{MAGNITUDE_LABEL}/arc-score.json"
    block = score_block(
        archive,
        archive.json(wikitext_path),
        archive.json(arc_path),
        run=run,
        wikitext_where=wikitext_path,
        arc_where=arc_path,
        expected_nll_file=f"scores/{MAGNITUDE_LABEL}/wikitext/nll.npy",
        expected_items_file=f"scores/{MAGNITUDE_LABEL}/arc/items.jsonl",
    )
    row_where = f"{run}/summary.json.descriptive_results.rows.{MAGNITUDE_LABEL}"
    row = req_path(summary, ("descriptive_results", "rows", MAGNITUDE_LABEL), f"{run}/summary.json")
    scores = req_map(row, "scores", row_where)
    check_scores_agree(
        block,
        req_map(scores, "wikitext", f"{row_where}.scores"),
        req_map(scores, "arc", f"{row_where}.scores"),
        f"{row_where}.scores",
    )

    sizes = req_map(row, "sizes", row_where)
    sizes_where = f"{row_where}.sizes"
    files = file_inventory(manifest, manifest_path)
    streams = stream_totals(tensors)
    streams["codebook"] = 8 * 7
    target_streams = sum(
        sum(row["stream_bytes"].values()) for row in tensors.values() if row["target"]
    )
    untouched_streams = streams["words"]
    payload_files = {
        "targets.safetensors": files["targets.safetensors"],
        "untouched.safetensors": files["untouched.safetensors"],
    }
    package = package_bytes(
        "magnitude",
        streams,
        payload_files,
        complete=sum(files.values()) + manifest_input["bytes"],
        sizes=sizes,
        sizes_where=sizes_where,
    )
    target_overhead = payload_files["targets.safetensors"] - target_streams - streams["codebook"]
    untouched_overhead = payload_files["untouched.safetensors"] - untouched_streams
    if target_overhead <= 0 or untouched_overhead <= 0:
        _fail(f"{manifest_path}: payload files are not larger than their derived streams")
    package["container_overhead_by_file"] = {
        "targets.safetensors": target_overhead,
        "untouched.safetensors": untouched_overhead,
    }
    mask_record = req_int(sizes, "packed_mask_stream_bytes", sizes_where)
    if streams["mask"] != mask_record:
        _fail(f"{sizes_where}: derived mask stream differs from packed_mask_stream_bytes")
    package["archived_cross_checks"] = {"packed_mask_stream_bytes": mask_record}

    return {
        "reference": "archived",
        "archived_arm": MAGNITUDE_LABEL,
        "run_folder": run,
        "digest_field": "decoded_sha256",
        "state_sha256": state,
        "source_state_sha256": source_state,
        "tensors": tensors,
        "n_tensors": len(tensors),
        "n_target_tensors": len(targets),
        "n_untouched_tensors": len(tensors) - len(targets),
        "digest_origin": {
            "manifest": {**manifest_input, "entries": len(tensors)},
            "encoder": ENCODER_SITES["magnitude"],
            "decode_worker": {
                "path": decode_path,
                "sha256": archive.inputs[decode_path]["sha256"],
                "state_sha256": state,
                "package_unchanged": True,
                "manifest_sha256_checked": manifest_input["sha256"],
            },
            "anchor_chain": [manifest_path, decode_path, score_worker_path, load_path],
            "payload": payload_absence(
                archive,
                f"{run}/{MAGNITUDE_PACKAGE}",
                ("targets.safetensors", "untouched.safetensors"),
            ),
        },
        **block,
        "package_bytes": package,
    }


def check_anchor_chain(archive: Archive, state: str, score_worker: str, load: str) -> None:
    worker = archive.json(score_worker)
    loaded = archive.json(load)
    if (
        req_sha(worker, "anchor", score_worker) != state
        or req_sha(loaded, "state_sha256_before", load) != state
        or req_sha(loaded, "state_sha256_after", load) != state
    ):
        _fail(f"state anchor chain broken: {score_worker} / {load}")


def build_hqq4(archive: Archive, magnitude_summary: Mapping[str, Any]) -> dict[str, Any]:
    run = COMPARISON_RUN
    manifest_path = f"{run}/{HQQ4_PACKAGE}/manifest.json"
    manifest = archive.json(manifest_path)
    if (
        req_str(manifest, "format", manifest_path) != "comparison-v1"
        or req_str(manifest, "arm", manifest_path) != HQQ4_LABEL
        or req_int(manifest, "protected_elements", manifest_path) != 0
    ):
        _fail(f"{manifest_path}: unexpected format, arm or protected count")
    files = file_inventory(manifest, manifest_path)
    tensors = hqq4_tensors(manifest, req_map(manifest, "files", manifest_path), manifest_path)
    state = req_sha(manifest, "state_sha256", manifest_path)
    source_state = req_sha(manifest, "source_sha256", manifest_path)
    targets = [row for row in tensors.values() if row["target"]]
    if sum(math.prod(row["shape"]) for row in targets) != req_int(
        manifest, "target_elements", manifest_path
    ) or sum(math.prod(row["shape"]) for row in tensors.values() if not row["target"]) != req_int(
        manifest, "untouched_elements", manifest_path
    ):
        _fail(f"{manifest_path}: element counts do not add up")

    decode_path = f"{run}/workers/{HQQ4_LABEL}-decode/result.json"
    decode = archive.json(decode_path)
    if req_sha(decode, "state_sha256", decode_path) != state:
        _fail(f"{decode_path}: decode worker state differs from the manifest")
    score_worker_path = f"{run}/workers/{HQQ4_LABEL}-score/result.json"
    load_path = f"{run}/scores/{HQQ4_LABEL}/load.json"
    check_anchor_chain(archive, state, score_worker_path, load_path)

    wikitext_path = f"{run}/scores/{HQQ4_LABEL}/wikitext-score.json"
    arc_path = f"{run}/scores/{HQQ4_LABEL}/arc-score.json"
    block = score_block(
        archive,
        archive.json(wikitext_path),
        archive.json(arc_path),
        run=run,
        wikitext_where=wikitext_path,
        arc_where=arc_path,
        expected_nll_file=f"scores/{HQQ4_LABEL}/wikitext/nll.npy",
        expected_items_file=f"scores/{HQQ4_LABEL}/arc/items.jsonl",
    )
    worker = archive.json(score_worker_path)
    worker_scores = req_map(worker, "scores", score_worker_path)
    check_scores_agree(
        block,
        req_map(worker_scores, "wikitext", f"{score_worker_path}.scores"),
        req_map(worker_scores, "arc", f"{score_worker_path}.scores"),
        f"{score_worker_path}.scores",
    )

    # The Magnitude study reused this HQQ4 evidence; its recorded hashes must bind this folder.
    baseline_where = f"{MAGNITUDE_RUN}/summary.json.baselines.hqq4"
    baseline = req_path(magnitude_summary, ("baselines", "hqq4"), f"{MAGNITUDE_RUN}/summary.json")
    evidence = req_path(baseline, ("provenance", "evidence_hashes"), baseline_where)
    bound = {
        "packages/hqq4/manifest.json": manifest_path,
        "scores/hqq4/wikitext-score.json": wikitext_path,
        "scores/hqq4/arc-score.json": arc_path,
        "scores/hqq4/load.json": load_path,
        "scores/hqq4/wikitext/nll.npy": block["evidence_files"]["nll_npy"]["path"],
        "scores/hqq4/arc/items.jsonl": block["evidence_files"]["items_jsonl"]["path"],
        "workers/hqq4-score/result.json": score_worker_path,
    }
    for key, path in bound.items():
        if req_sha(evidence, key, f"{baseline_where}.provenance.evidence_hashes") != (
            archive.inputs[path]["sha256"]
        ):
            _fail(f"{baseline_where}: recorded hash of {key} differs from {path}")

    summary_path = f"{run}/summary.json"
    summary = archive.json(summary_path)
    row_where = f"{summary_path}.descriptive_results.rows.{HQQ4_LABEL}"
    sizes = req_path(summary, ("descriptive_results", "rows", HQQ4_LABEL, "sizes"), summary_path)
    sizes_where = f"{row_where}.sizes"
    payload_files = {
        "target_files": sum(row["payload_file_bytes"] for row in targets),
        "untouched_files": sum(
            row["payload_file_bytes"] for row in tensors.values() if not row["target"]
        ),
    }
    package = package_bytes(
        "hqq4",
        stream_totals(tensors),
        payload_files,
        complete=sum(files.values()) + archive.inputs[manifest_path]["bytes"],
        sizes=sizes,
        sizes_where=sizes_where,
    )
    package["container_overhead_by_file"] = {
        "target_files": sum(row["container_overhead_bytes"] for row in targets),
        "untouched_files": sum(
            row["container_overhead_bytes"] for row in tensors.values() if not row["target"]
        ),
    }
    baseline_complete = req_int(
        req_map(baseline, "sizes", baseline_where), "complete_bytes", f"{baseline_where}.sizes"
    )
    if baseline_complete != package["complete_bytes"]:
        _fail(f"{baseline_where}.sizes: complete bytes differ from {summary_path}")
    package["archived_cross_checks"] = {
        f"{MAGNITUDE_RUN}/summary.json baselines.hqq4.sizes.complete_bytes": baseline_complete
    }

    return {
        "reference": "archived",
        "archived_arm": HQQ4_LABEL,
        "run_folder": run,
        "digest_field": "decoded_sha256",
        "state_sha256": state,
        "source_state_sha256": source_state,
        "tensors": tensors,
        "n_tensors": len(tensors),
        "n_target_tensors": len(targets),
        "n_untouched_tensors": len(tensors) - len(targets),
        "digest_origin": {
            "manifest": {**archive.inputs[manifest_path], "entries": len(tensors)},
            "encoder": ENCODER_SITES["hqq4"],
            "decode_worker": {
                "path": decode_path,
                "sha256": archive.inputs[decode_path]["sha256"],
                "state_sha256": state,
            },
            "manifest_sha256_bound_by": f"{baseline_where}.provenance.evidence_hashes",
            "anchor_chain": [manifest_path, decode_path, score_worker_path, load_path],
            "payload": payload_absence(
                archive,
                f"{run}/{HQQ4_PACKAGE}",
                (row["payload_file"] for row in tensors.values()),
            ),
        },
        **block,
        "package_bytes": package,
    }


def build_original(
    archive: Archive,
    magnitude_summary: Mapping[str, Any],
    manifests: Mapping[str, tuple[str, Mapping[str, Any]]],
) -> dict[str, Any]:
    run = MAGNITUDE_RUN
    summary_path = f"{run}/summary.json"
    record_where = f"{summary_path}.baselines.original"
    record = req_path(magnitude_summary, ("baselines", "original"), summary_path)
    block = score_block(
        archive,
        req_map(record, "wikitext", record_where),
        req_map(record, "arc", record_where),
        run=run,
        wikitext_where=f"{record_where}.wikitext",
        arc_where=f"{record_where}.arc",
        expected_nll_file=f"{ORIGINAL_EVIDENCE}/wikitext/nll.npy",
        expected_items_file=f"{ORIGINAL_EVIDENCE}/arc/items.jsonl",
    )

    inventory_path = f"{run}/{MAGNITUDE_PACKAGE}/source_inventory.json"
    inventory = archive.json(inventory_path)
    freeze_path = f"{run}/freeze.json"
    freeze = archive.json(freeze_path)
    if req_sha(freeze, "inventory_sha256", freeze_path) != archive.inputs[inventory_path]["sha256"]:
        _fail(f"{inventory_path}: SHA-256 differs from {freeze_path} inventory_sha256")
    tensors: dict[str, dict[str, Any]] = {}
    for index, row in enumerate(req_list(inventory, "tensors", inventory_path)):
        row_where = f"{inventory_path}.tensors[{index}]"
        name = req_str(row, "name", row_where)
        if name in tensors:
            _fail(f"{row_where}: duplicate tensor name {name}")
        shape = req_shape(row, "shape", row_where)
        numel = math.prod(shape)
        if (
            req_str(row, "dtype", row_where) != "BF16"
            or req_int(row, "numel", row_where) != numel
            or req_int(row, "nbytes", row_where) != 2 * numel
        ):
            _fail(f"{row_where}: dtype, numel or nbytes inconsistent")
        tensors[name] = {
            "shape": list(shape),
            "target": req_bool(row, "target", row_where),
            "source_sha256": req_sha(row, "sha256", row_where),
            "stream_bytes": {"words": 2 * numel},
        }
    check_tensor_counts(tensors, inventory_path)

    # Both archived manifests must name the same source tensors, digests and whole-source state.
    source_states: set[str] = set()
    for label, (manifest_path, manifest) in manifests.items():
        rows = req_map(manifest, "tensors", manifest_path)
        if set(rows) != set(tensors):
            _fail(f"{manifest_path}: tensor names differ from {inventory_path}")
        for name, entry in tensors.items():
            row = rows[name]
            where = f"{manifest_path}.tensors.{name}"
            if (
                req_sha(row, "source_sha256", where) != entry["source_sha256"]
                or list(req_shape(row, "shape", where)) != entry["shape"]
                or req_bool(row, "target", where) != entry["target"]
            ):
                _fail(f"{where}: source tensor differs from {inventory_path} ({label})")
        source_states.add(req_sha(manifest, "source_sha256", manifest_path))
    if len(source_states) != 1:
        _fail("archived manifests disagree on the whole-source state digest")
    (source_state,) = source_states

    sizes_where = f"{record_where}.sizes"
    sizes = req_map(record, "sizes", record_where)
    source_file = req_str(inventory, "source_file", inventory_path)
    source_bytes = req_int(inventory, "source_bytes", inventory_path)
    source_file_sha = req_sha(inventory, "source_sha256", inventory_path)
    verified = {
        req_str(row, "path", f"{sizes_where}.verified_files"): row
        for row in req_list(sizes, "verified_files", sizes_where)
    }
    checkpoint = require(verified, source_file, f"{sizes_where}.verified_files")
    if (
        req_sha(checkpoint, "sha256", sizes_where) != source_file_sha
        or req_int(checkpoint, "nbytes", sizes_where) != source_bytes
    ):
        _fail(f"{sizes_where}: verified checkpoint differs from {inventory_path}")
    package = package_bytes(
        "original",
        stream_totals(tensors),
        {source_file: source_bytes},
        complete=sum(req_int(row, "nbytes", sizes_where) for row in verified.values()),
        sizes=sizes,
        sizes_where=sizes_where,
    )
    package["container_overhead_by_file"] = {source_file: package["container_overhead_bytes"]}
    checkpoint_bytes = req_int(sizes, "checkpoint_bytes", sizes_where)
    if checkpoint_bytes != source_bytes:
        _fail(f"{sizes_where}: checkpoint_bytes differ from the source file")
    package["archived_cross_checks"] = {"checkpoint_bytes": checkpoint_bytes}
    targets = sum(1 for row in tensors.values() if row["target"])
    return {
        "reference": "archived",
        "archived_arm": "original",
        "run_folder": f"{run}/{ORIGINAL_EVIDENCE}",
        "digest_field": "source_sha256",
        "state_sha256": source_state,
        "source_state_sha256": source_state,
        "tensors": tensors,
        "n_tensors": len(tensors),
        "n_target_tensors": targets,
        "n_untouched_tensors": len(tensors) - targets,
        "digest_origin": {
            "source_inventory": {**archive.inputs[inventory_path], "entries": len(tensors)},
            "inventory_sha256_bound_by": f"{freeze_path}#inventory_sha256",
            "state_sha256": (
                "manifest.source_sha256 of both archived manifests (state_digest of the source, "
                "quantlab/codebook.py:111; state_hash, quantlab/comparison.py:150); they agree"
            ),
            "cross_checked_manifests": [path for path, _ in manifests.values()],
        },
        "model": {
            "model_id": req_str(inventory, "model_id", inventory_path),
            "revision": req_str(inventory, "revision", inventory_path),
            "source_file": source_file,
            "source_file_sha256": source_file_sha,
            "source_bytes": source_bytes,
        },
        **block,
        "package_bytes": package,
    }


def package_bytes(
    arm: str,
    streams: dict[str, int],
    payload_files: dict[str, int],
    *,
    complete: int,
    sizes: Mapping[str, Any],
    sizes_where: str,
) -> dict[str, Any]:
    """Derived per-stream bytes plus archived file totals; overhead = payload - streams."""
    payload = sum(payload_files.values())
    recorded_payload = req_int(sizes, "payload_bytes", sizes_where)
    recorded_complete = req_int(sizes, "complete_bytes", sizes_where)
    if payload != recorded_payload:
        _fail(f"{sizes_where}: payload_bytes differ from the archived file inventory")
    if complete != recorded_complete:
        _fail(f"{sizes_where}: complete_bytes differ from the archived file inventory")
    if "nonpayload_bytes" in sizes and req_int(sizes, "nonpayload_bytes", sizes_where) != (
        complete - payload
    ):
        _fail(f"{sizes_where}: nonpayload_bytes inconsistent")
    overhead = payload - sum(streams.values())
    if overhead <= 0:
        _fail(f"{sizes_where}: payload is not larger than the derived streams")
    return {
        "derivation": (
            "streams are derived from archived manifest fields with the archived encoder layout; "
            "file totals are archived records; payload binaries were not read"
        ),
        "stream_formulas": STREAM_FORMULAS[arm],
        "streams_total": streams,
        "streams_total_bytes": sum(streams.values()),
        "payload_files": payload_files,
        "payload_bytes": payload,
        "nonpayload_bytes": complete - payload,
        "complete_bytes": complete,
        "container_overhead_bytes": overhead,
    }


# --------------------------------------------------------------------------- oracle


def build_oracle(artifacts_root: Path, final_report: Path, closeout: Path) -> dict[str, Any]:
    """Build and self-check the oracle in memory. Writes nothing."""
    archive = Archive(artifacts_root)
    report_sha, report_bytes = sha256_file(final_report)
    closeout_sha, closeout_bytes = sha256_file(closeout)
    report = parse_final_report(final_report.read_text(encoding="utf-8"))
    closeout_values = parse_closeout(closeout.read_text(encoding="utf-8"))

    magnitude_summary = archive.json(f"{MAGNITUDE_RUN}/summary.json")
    runtime, packages = archived_runtime(archive)
    magnitude = build_magnitude(archive, magnitude_summary)
    hqq4 = build_hqq4(archive, magnitude_summary)
    manifests = {
        "magnitude": (
            f"{MAGNITUDE_RUN}/{MAGNITUDE_PACKAGE}/manifest.json",
            archive.json(f"{MAGNITUDE_RUN}/{MAGNITUDE_PACKAGE}/manifest.json"),
        ),
        "hqq4": (
            f"{COMPARISON_RUN}/{HQQ4_PACKAGE}/manifest.json",
            archive.json(f"{COMPARISON_RUN}/{HQQ4_PACKAGE}/manifest.json"),
        ),
    }
    original = build_original(archive, magnitude_summary, manifests)
    arms: dict[str, dict[str, Any]] = {"original": original, "hqq4": hqq4, "magnitude": magnitude}

    for section, key in SHARED_INPUT_FIELDS:
        values = {arm: arms[arm]["scores"][section][key] for arm in REFERENCED_ARMS}
        if len(set(values.values())) != 1:
            _fail(f"arms disagree on shared input field {section}.{key}")
    for arm in REFERENCED_ARMS:
        if arms[arm]["source_state_sha256"] != original["state_sha256"]:
            _fail(f"{arm}: whole-source state digest differs from the Original")
        if arms[arm]["n_tensors"] != N_TENSORS:
            _fail(f"{arm}: tensor count")
        for name, row in arms[arm]["tensors"].items():
            if row["source_sha256"] != original["tensors"][name]["source_sha256"]:
                _fail(f"{arm}: source digest of {name} differs from the Original")
        arms[arm]["archived_runtime"] = {**runtime, "note": RUNTIME_NOTES[arm]}
    check_closeout(arms, report, closeout_values)

    oracle: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "kind": ORACLE_KIND,
        "profile": PROFILE,
        "model": original["model"],
        "arm_order": list(ARM_ORDER),
        "arms": {
            **{arm: arms[arm] for arm in REFERENCED_ARMS},
            **{arm: {"reference": reference} for arm, reference in NEW_ARMS.items()},
        },
        "n_targets": N_TARGETS,
        "n_items": N_ITEMS,
        "state_framing": framing_record(),
        "archived_runtime_packages": {
            "source": f"{MAGNITUDE_RUN}/freeze.json#observed_runtime.packages",
            "packages": packages,
        },
        "close_out": {
            "final_study_report": {
                "file": final_report.name,
                "sha256": report_sha,
                "bytes": report_bytes,
                "rows": {arm: report[arm] for arm in REFERENCED_ARMS},
            },
            "closeout": {
                "file": closeout.name,
                "sha256": closeout_sha,
                "bytes": closeout_bytes,
                "magnitude": closeout_values,
            },
            "result": "PPL, ARC normalized counts and complete bytes equal the close-out values",
        },
        "inputs": [archive.inputs[key] for key in sorted(archive.inputs)],
        "provenance": {
            "builder": "scripts/build_parity_oracle.py",
            "builder_sha256": sha256_file(Path(__file__))[0],
            "python": ".".join(str(part) for part in sys.version_info[:3]),
            "reads": "archived JSON records; items.jsonl and nll.npy hashed as bytes only",
        },
    }
    validate_oracle(oracle)
    check_pinned(oracle)
    return oracle


ARM_KEYS = frozenset(
    {
        "reference",
        "archived_arm",
        "run_folder",
        "digest_field",
        "state_sha256",
        "source_state_sha256",
        "tensors",
        "n_tensors",
        "n_target_tensors",
        "n_untouched_tensors",
        "digest_origin",
        "ppl",
        "ppl_hex",
        "correct_norm_count",
        "correct_count",
        "items_sha256",
        "item_order_sha256",
        "nll_sha256",
        "tokenization_sha256",
        "token_sha256",
        "n_targets",
        "n_items",
        "evidence_files",
        "scores",
        "score_origin",
        "package_bytes",
        "archived_runtime",
    }
)
ORIGINAL_EXTRA_KEYS = frozenset({"model"})
TOP_KEYS = frozenset(
    {
        "schema_version",
        "kind",
        "profile",
        "model",
        "arm_order",
        "arms",
        "n_targets",
        "n_items",
        "state_framing",
        "archived_runtime_packages",
        "close_out",
        "inputs",
        "provenance",
    }
)


def _no_empty(value: Any, where: str) -> None:
    if _is_empty(value):
        _fail(f"empty value at {where}")
    if isinstance(value, dict):
        for key, item in value.items():
            _no_empty(item, f"{where}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _no_empty(item, f"{where}[{index}]")
    elif isinstance(value, float) and not math.isfinite(value):
        _fail(f"non-finite value at {where}")


def validate_oracle(oracle: Mapping[str, Any]) -> None:
    """Schema check: exact key sets, no empty value anywhere, per-arm digest fields."""
    if set(oracle) != TOP_KEYS:
        missing = sorted(TOP_KEYS - set(oracle))
        extra = sorted(set(oracle) - TOP_KEYS)
        _fail(f"oracle keys: missing {missing}, unexpected {extra}")
    _no_empty(oracle, "oracle")
    if (
        oracle["schema_version"] != SCHEMA_VERSION
        or oracle["kind"] != ORACLE_KIND
        or oracle["profile"] != PROFILE
        or oracle["n_targets"] != N_TARGETS
        or oracle["n_items"] != N_ITEMS
        or oracle["arm_order"] != list(ARM_ORDER)
    ):
        _fail("oracle header fields differ from the expected constants")
    arms = req_map(oracle, "arms", "oracle")
    if set(arms) != set(ARM_ORDER):
        _fail(f"oracle arms {sorted(arms)} != {sorted(ARM_ORDER)}")
    for arm, reference in NEW_ARMS.items():
        if arms[arm] != {"reference": reference}:
            _fail(f"oracle arm {arm} must be marked reference: {reference}")
    for arm in REFERENCED_ARMS:
        block = arms[arm]
        where = f"oracle.arms.{arm}"
        expected = ARM_KEYS | (ORIGINAL_EXTRA_KEYS if arm == "original" else frozenset())
        if set(block) != expected:
            _fail(f"{where}: keys missing {sorted(expected - set(block))}")
        if block["reference"] != "archived":
            _fail(f"{where}: reference must be 'archived'")
        digest_field = "source_sha256" if arm == "original" else "decoded_sha256"
        if block["digest_field"] != digest_field:
            _fail(f"{where}: digest field must be {digest_field}")
        tensors = req_map(block, "tensors", where)
        if len(tensors) != N_TENSORS or block["n_tensors"] != N_TENSORS:
            _fail(f"{where}: expected {N_TENSORS} tensors")
        if sum(1 for row in tensors.values() if row["target"] is True) != N_TARGET_TENSORS:
            _fail(f"{where}: expected {N_TARGET_TENSORS} target tensors")
        for name, row in tensors.items():
            req_sha(row, digest_field, f"{where}.tensors.{name}")
            if arm == "original" and "decoded_sha256" in row:
                _fail(f"{where}.tensors.{name}: Original carries source_sha256 only")
        for key in ("state_sha256", "source_state_sha256", "items_sha256", "item_order_sha256",
                    "nll_sha256", "tokenization_sha256", "token_sha256"):
            req_sha(block, key, where)
        ppl = req_float(block, "ppl", where)
        if block["ppl_hex"] != float.hex(ppl):
            _fail(f"{where}: ppl_hex differs from ppl")
        for key in ("correct_norm_count", "correct_count"):
            count = req_int(block, key, where)
            if not 0 <= count <= N_ITEMS:
                _fail(f"{where}: {key} out of range")
        if block["n_targets"] != N_TARGETS or block["n_items"] != N_ITEMS:
            _fail(f"{where}: n_targets / n_items differ from {N_TARGETS} / {N_ITEMS}")
        for key in ("items_jsonl", "nll_npy"):
            evidence = req_map(req_map(block, "evidence_files", where), key, where)
            req_sha(evidence, "sha256", f"{where}.evidence_files.{key}")
            req_str(evidence, "path", f"{where}.evidence_files.{key}")
        if block["evidence_files"]["items_jsonl"]["sha256"] != block["items_sha256"] or (
            block["evidence_files"]["nll_npy"]["sha256"] != block["nll_sha256"]
        ):
            _fail(f"{where}: evidence file hashes differ from the score hashes")


def check_pinned(oracle: Mapping[str, Any], pinned: Mapping[str, Pin] = PINNED) -> None:
    """The plan-pinned PPL, ARC norm count and state-digest prefix of each arm."""
    arms = req_map(oracle, "arms", "oracle")
    for arm, pin in pinned.items():
        block = req_map(arms, arm, "oracle.arms")
        if block.get("ppl") != pin.ppl:
            _fail(f"pinned value mismatch: {arm} PPL {block.get('ppl')!r} != {pin.ppl!r}")
        if block.get("correct_norm_count") != pin.correct_norm_count:
            _fail(f"pinned value mismatch: {arm} ARC norm count")
        state = str(block.get("state_sha256", ""))
        if pin.state_prefix is not None and not state.startswith(pin.state_prefix):
            _fail(f"pinned value mismatch: {arm} state digest {state[:8]} != {pin.state_prefix}")


def oracle_bytes(oracle: Mapping[str, Any]) -> bytes:
    text = json.dumps(oracle, sort_keys=True, indent=1, ensure_ascii=True, allow_nan=False)
    return (text + "\n").encode("utf-8")


def load_oracle(path: Path) -> dict[str, Any]:
    """Strictly load, validate and pin-check an oracle file."""
    oracle = loads_strict(path.read_text(encoding="utf-8"), path.name)
    if not isinstance(oracle, dict):
        _fail(f"{path.name}: not a JSON object")
    validate_oracle(oracle)
    check_pinned(oracle)
    return oracle


def verify_sums(folder: Path) -> dict[str, str]:
    """Check SHA256SUMS against the folder's files; the folder holds exactly those files."""
    lines = (folder / SUMS_FILE).read_text(encoding="utf-8").splitlines()
    listed: dict[str, str] = {}
    for line in lines:
        match = re.fullmatch(r"([0-9a-f]{64})  ([A-Za-z0-9._-]+)", line)
        if match is None or match.group(2) in listed:
            _fail(f"{SUMS_FILE}: malformed or duplicate line")
        listed[match.group(2)] = match.group(1)
    present = {path.name for path in folder.iterdir()} - {SUMS_FILE}
    if set(listed) != present:
        _fail(f"{SUMS_FILE}: listed files differ from the folder")
    for name, sha in listed.items():
        if sha256_file(folder / name)[0] != sha:
            _fail(f"{SUMS_FILE}: SHA-256 mismatch for {name}")
    return listed


def write_oracle(oracle: Mapping[str, Any], artifacts_root: Path, stamp: str) -> Path:
    """Create runs/parity-oracle-<stamp>/ (never reusing a folder) with the oracle and sums."""
    if not _STAMP.fullmatch(stamp):
        _fail(f"stamp must look like 20261022T120000Z, got {stamp}")
    runs = artifacts_root / "runs"
    if not runs.is_dir():
        _fail("artifacts root has no runs/ folder")
    folder = runs / f"parity-oracle-{stamp}"
    try:
        folder.mkdir(exist_ok=False)
    except FileExistsError:
        _fail(f"output folder already exists: runs/{folder.name}")
    data = oracle_bytes(oracle)
    (folder / ORACLE_FILE).write_bytes(data)
    sums = f"{hashlib.sha256(data).hexdigest()}  {ORACLE_FILE}\n"
    (folder / SUMS_FILE).write_bytes(sums.encode("ascii"))
    verify_sums(folder)
    if load_oracle(folder / ORACLE_FILE) != json.loads(data):
        _fail("written oracle does not round-trip")
    return folder


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build the cloud32-v2 Qwen3-0.6B parity oracle from archived JSON evidence."
    )
    parser.add_argument("--artifacts-root", type=Path, required=True)
    parser.add_argument("--final-report", type=Path, required=True,
                        help="FINAL-STUDY-REPORT.md of the PRD checkout")
    parser.add_argument("--closeout", type=Path, required=True,
                        help="magnitude-study/CLOSEOUT.md of the PRD checkout")
    parser.add_argument("--stamp", help="UTC folder stamp; defaults to now")
    args = parser.parse_args(argv)
    stamp = args.stamp or datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    oracle = build_oracle(args.artifacts_root, args.final_report, args.closeout)
    oracle["provenance"]["generated_utc"] = stamp
    folder = write_oracle(oracle, args.artifacts_root, stamp)
    sums = verify_sums(folder)
    print(f"oracle folder: runs/{folder.name}")
    print(f"{ORACLE_FILE} sha256: {sums[ORACLE_FILE]}")
    print(f"{SUMS_FILE} sha256: {sha256_file(folder / SUMS_FILE)[0]}")
    for arm in REFERENCED_ARMS:
        block = oracle["arms"][arm]
        print(
            f"{arm}: ppl={block['ppl']!r} correct_norm_count={block['correct_norm_count']} "
            f"state_sha256={block['state_sha256']}"
        )
    print("hqq8: reference none (new arm)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
