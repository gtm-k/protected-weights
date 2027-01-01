"""Streaming prime/Fibonacci packages with exact raw BF16 protected storage."""

from __future__ import annotations

import io
import math
import shutil
import struct
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import BinaryIO, cast

import numpy as np
from numpy.typing import NDArray

from quantlab import ErrorCode, ErrorSection, PilotError
from quantlab.decoder import (
    ASSETS,
    PACKAGE_FILES,
    TRUSTED_INVENTORY_SHA256,
    DecodeError,
    FixtureAuthority,
    canonical_json,
    decode_checkpoint,
    parse_inventory,
    safetensor_spans,
    sha256_file,
)
from quantlab.numerics import GroupBatch, f64_to_bf16, quantize_rows, words_to_f64

__all__ = ["encode_checkpoint", "decode_checkpoint"]


class BitWriter:
    """Continuous LSB-first symbols; only the final byte receives zero padding."""

    def __init__(self, width: int, stream: BinaryIO | None = None) -> None:
        if width not in (1, 3):
            raise PilotError(ErrorCode.CONFIG, ErrorSection.CODEC)
        self.width = width
        self.stream = io.BytesIO() if stream is None else stream
        self.tail: NDArray[np.uint8] = np.empty(0, dtype=np.uint8)
        self.closed = False

    def extend(self, symbols: NDArray[np.uint8]) -> None:
        if self.closed or np.any(symbols >= (1 << self.width)):
            raise PilotError(ErrorCode.CONFIG, ErrorSection.CODEC)
        bits: NDArray[np.uint8] = ((symbols.reshape(-1, 1) >> np.arange(self.width)) & 1).astype(np.uint8).reshape(-1)
        bits = np.concatenate((self.tail, bits))
        complete = len(bits) // 8 * 8
        self.stream.write(np.packbits(bits[:complete], bitorder="little").tobytes())
        self.tail = bits[complete:].copy()

    def finish(self) -> bytes:
        if not self.closed:
            self.stream.write(np.packbits(self.tail, bitorder="little").tobytes())
            self.closed = True
        return self.stream.getvalue() if isinstance(self.stream, io.BytesIO) else b""


def _ordered_add(initial: float, values: NDArray[np.float64]) -> float:
    return float(
        np.cumsum(np.concatenate((np.array([initial]), values.reshape(-1))), dtype=np.float64)[-1]
    )


class Diagnostics:
    """Aggregate in tensor-name, group and level order, independent of row chunks."""

    def __init__(self) -> None:
        self.counts = dict.fromkeys(
            (
                "groups",
                "all_zero_groups",
                "all_eligible_zero_groups",
                "no_eligible_groups",
                "max_level_protected_groups",
                "scale_tie_groups",
                "clipped_count",
                "clipped_max_count",
                "eligible_zero_count",
                "new_zero_count",
                "negative_zero_to_positive_count",
            ),
            0,
        )
        self.chosen = dict.fromkeys(("2", "3", "5", "7"), 0)
        self.by_p = {
            p: dict.fromkeys(
                ("groups", "eligible_count", "eligible_zero_count", "clipped_count"), 0
            )
            for p in self.chosen
        }
        self.level_counts = np.zeros((128, 4), dtype=np.int64)
        self.level_sse = np.zeros(128, dtype=np.float64)
        self.counter = np.zeros(128, dtype=np.float64)
        self.max_ratio: float | None = None
        self.matrices: list[dict[str, object]] = []
        self.current: dict[str, object] = {}
        self.norm = 0.0
        self.sse = 0.0

    def begin(self, name: str) -> None:
        self.current = {"name": name, "source_count": 0, "protected_count": 0, "eligible_count": 0}
        self.norm = self.sse = 0.0

    def update(self, batch: GroupBatch) -> None:
        valid: NDArray[np.bool_] = np.asarray(np.arange(128)[None, :] < batch.lengths[:, None])
        protected = batch.mask
        eligible: NDArray[np.bool_] = np.asarray(valid & ~protected)
        no_eligible: NDArray[np.bool_] = np.asarray(~eligible.any(axis=1))
        decoded = words_to_f64(batch.words)
        zero = eligible & ((batch.words & 0x7FFF) == 0)
        clipped = eligible & (batch.raw_magnitude > 3)
        c = self.counts
        c["groups"] += len(batch.lengths)
        c["all_zero_groups"] += int(np.count_nonzero(batch.maximum == 0))
        c["all_eligible_zero_groups"] += int(
            np.count_nonzero(~no_eligible & np.all(~eligible | (batch.source == 0), axis=1))
        )
        c["no_eligible_groups"] += int(np.count_nonzero(no_eligible))
        c["max_level_protected_groups"] += int(
            np.count_nonzero(np.any(protected & (batch.levels == 127), axis=1))
        )
        c["scale_tie_groups"] += int(np.count_nonzero(batch.ties))
        c["clipped_count"] += int(np.count_nonzero(clipped))
        c["clipped_max_count"] += int(
            np.count_nonzero(clipped & (np.abs(batch.source) == batch.maximum[:, None]))
        )
        c["eligible_zero_count"] += int(np.count_nonzero(zero))
        c["new_zero_count"] += int(np.count_nonzero(zero & (batch.source != 0)))
        c["negative_zero_to_positive_count"] += int(
            np.count_nonzero(eligible & (batch.original_words == 0x8000) & (batch.words == 0))
        )
        if clipped.any():
            ratio = float(np.max((np.abs(batch.source) / batch.scales[:, None])[clipped]))
            self.max_ratio = ratio if self.max_ratio is None else max(self.max_ratio, ratio)
        for p in self.chosen:
            groups = batch.chosen_p == int(p)
            self.chosen[p] += int(np.count_nonzero(groups))
            self.by_p[p]["groups"] += int(np.count_nonzero(groups))
            self.by_p[p]["eligible_count"] += int(np.count_nonzero(eligible[groups]))
            self.by_p[p]["eligible_zero_count"] += int(np.count_nonzero(zero[groups]))
            self.by_p[p]["clipped_count"] += int(np.count_nonzero(clipped[groups]))
        self.current["source_count"] = cast(int, self.current["source_count"]) + int(
            np.count_nonzero(valid)
        )
        self.current["protected_count"] = cast(int, self.current["protected_count"]) + int(
            np.count_nonzero(protected)
        )
        self.current["eligible_count"] = cast(int, self.current["eligible_count"]) + int(
            np.count_nonzero(eligible)
        )
        self.norm = _ordered_add(self.norm, (batch.source[valid] ** 2))
        self.sse = _ordered_add(self.sse, batch.sse)
        # Histogram counts and per-group source-order errors; np.add.at is unbuffered.
        for column, selected in enumerate(
            (valid, protected, eligible, protected & no_eligible[:, None])
        ):
            self.level_counts[:, column] += np.bincount(batch.levels[selected], minlength=128)
        errors = np.where(eligible, (batch.source - decoded) ** 2, 0.0)
        with np.errstate(over="ignore", invalid="ignore"):
            raw = np.floor(np.abs(batch.source) / batch.scales[:, None].astype(np.float64) + 0.5)
            q = np.sign(batch.source) * np.minimum(3, raw)
            counter_words = f64_to_bf16(q * batch.scales[:, None].astype(np.float64))
            counter_values = words_to_f64(counter_words)
        active = protected & ~no_eligible[:, None]
        if not np.isfinite(counter_values[active]).all():
            raise PilotError(ErrorCode.NUMERIC_INVALID, ErrorSection.CODEC)
        counter = np.where(active, (batch.source - counter_values) ** 2, 0.0)
        grouped = np.zeros((len(batch.lengths), 128), dtype=np.float64)
        other = np.zeros_like(grouped)
        indices = np.repeat(np.arange(len(batch.lengths)), 128)
        np.add.at(grouped, (indices, batch.levels.reshape(-1)), errors.reshape(-1))
        np.add.at(other, (indices, batch.levels.reshape(-1)), counter.reshape(-1))
        for level in range(128):
            self.level_sse[level] = _ordered_add(float(self.level_sse[level]), grouped[:, level])
            self.counter[level] = _ordered_add(float(self.counter[level]), other[:, level])

    def end(self) -> None:
        self.current["sse"] = self.sse
        self.current["relative_frobenius_error"] = (
            math.sqrt(self.sse) / math.sqrt(self.norm) if self.norm else None
        )
        self.current["relative_frobenius_reason"] = None if self.norm else "ZERO_DENOMINATOR"
        self.matrices.append(self.current)

    def result(self) -> dict[str, object]:
        levels = [
            {
                "level": i,
                "source_count": int(self.level_counts[i, 0]),
                "protected_count": int(self.level_counts[i, 1]),
                "eligible_count": int(self.level_counts[i, 2]),
                "sse": float(self.level_sse[i]),
                "counterfactual_avoided_sse": None
                if self.level_counts[i, 3] and not self.level_counts[i, 1] - self.level_counts[i, 3]
                else float(self.counter[i]),
                "counterfactual_excluded_count": int(self.level_counts[i, 3]),
            }
            for i in range(128)
        ]
        return {
            **self.counts,
            "max_clipped_ratio": self.max_ratio,
            "chosen_p_counts": self.chosen,
            "by_p": self.by_p,
            "levels": levels,
            "matrices": self.matrices,
        }


def _files(directory: Path, names: list[str]) -> list[dict[str, object]]:
    return [
        {
            "path": name,
            "nbytes": (directory / name).stat().st_size,
            "sha256": sha256_file(directory / name),
        }
        for name in sorted(names)
    ]


def _encode(
    source_dir: Path,
    output_dir: Path,
    selector: str,
    inventory_raw: bytes,
    trusted_sha: str,
    authority: FixtureAuthority | None,
    chunk_rows: int,
    progress: Callable[[int, int, str], None] | None = None,
) -> dict[str, object]:
    if output_dir.exists() or output_dir.is_symlink() or not output_dir.parent.is_dir():
        raise PilotError(ErrorCode.CONFIG, ErrorSection.CODEC)
    attempt = output_dir.with_name(output_dir.name + ".attempt-" + uuid.uuid4().hex)
    attempt.mkdir()
    try:
        if (
            selector not in ("prime", "fibonacci", "union")
            or type(chunk_rows) is not int
            or not 1 <= chunk_rows <= 256
        ):
            raise PilotError(ErrorCode.CONFIG, ErrorSection.CODEC)
        if source_dir.is_symlink() or not source_dir.is_dir():
            raise PilotError(ErrorCode.INTEGRITY, ErrorSection.CODEC)
        source = source_dir / "model.safetensors"
        for name in ("model.safetensors", *ASSETS):
            path = source_dir / name
            if path.is_symlink() or not path.is_file():
                raise PilotError(ErrorCode.INTEGRITY, ErrorSection.CODEC)
        inventory = parse_inventory(inventory_raw, trusted_sha)
        if (
            source.stat().st_size != inventory.source_bytes
            or sha256_file(source) != inventory.source_sha256
        ):
            raise PilotError(ErrorCode.INTEGRITY, ErrorSection.CODEC)
        spans = safetensor_spans(source, inventory.tensors, check_hash=True)
        for name in ASSETS:
            shutil.copyfile(source_dir / name, attempt / name)
        (attempt / "source-inventory.json").write_bytes(inventory_raw)
        shutil.copyfile(Path(__file__).with_name("decoder.py"), attempt / "decoder.py")
        completed = 0
        total = len(inventory.tensors)
        untouched = [info for info in inventory.tensors if not info.target]
        header: dict[str, object] = {}
        offset = 0
        for info in untouched:
            header[info.name] = {
                "dtype": "BF16",
                "shape": list(info.shape),
                "data_offsets": [offset, offset + info.numel * 2],
            }
            offset += info.numel * 2
        raw_header = canonical_json(header, newline=False)
        raw_header += b" " * (-len(raw_header) % 8)
        with (attempt / "untouched.safetensors").open("wb") as dest, source.open("rb") as src:
            dest.write(struct.pack("<Q", len(raw_header)))
            dest.write(raw_header)
            for info in untouched:
                src.seek(spans[info.name][0])
                remaining = info.numel * 2
                while remaining:
                    block = src.read(min(1024 * 1024, remaining))
                    dest.write(block)
                    remaining -= len(block)
                dest.flush()
                completed += 1
                if progress is not None:
                    progress(completed, total, "codec")
        diagnostics = Diagnostics()
        records: list[dict[str, object]] = []
        offset = 0
        with (attempt / "payload.bin").open("wb") as payload:
            for info in inventory.tensors:
                if not info.target:
                    continue
                rows, width = info.shape
                words = np.memmap(
                    source, mode="r", offset=spans[info.name][0], dtype="<u2", shape=info.shape
                )
                paths = [attempt / (".stream-" + str(i)) for i in range(4)]
                protected_count = eligible_count = 0
                diagnostics.begin(info.name)
                with (
                    paths[0].open("wb") as mask_stream,
                    paths[1].open("wb") as exact_stream,
                    paths[2].open("wb") as code_stream,
                    paths[3].open("wb") as scale_stream,
                ):
                    mask_writer, code_writer = BitWriter(1, mask_stream), BitWriter(3, code_stream)
                    for start in range(0, rows, chunk_rows):
                        batch = quantize_rows(
                            np.asarray(words[start : start + chunk_rows]), selector
                        )
                        valid: NDArray[np.bool_] = np.asarray(np.arange(128)[None, :] < batch.lengths[:, None])
                        selected = batch.mask[valid]
                        mask_writer.extend(selected.astype(np.uint8))
                        exact_stream.write(
                            batch.original_words[valid][selected].astype("<u2").tobytes()
                        )
                        codes = (batch.q[valid][~selected] + 3).astype(np.uint8)
                        code_writer.extend(codes)
                        scale_stream.write(batch.scales.astype("<f4").tobytes())
                        protected_count += int(np.count_nonzero(selected))
                        eligible_count += len(codes)
                        diagnostics.update(batch)
                    mask_writer.finish()
                    code_writer.finish()
                diagnostics.end()
                record: dict[str, object] = {
                    "name": info.name,
                    "shape": list(info.shape),
                    "dtype": "BF16",
                    "numel": info.numel,
                    "rows": rows,
                    "width": width,
                    "groups": rows * ((width + 127) // 128),
                    "protected_count": protected_count,
                    "eligible_count": eligible_count,
                }
                for name, path in zip(("mask", "exact", "codes", "scales"), paths, strict=True):
                    count = path.stat().st_size
                    record[name] = {"offset": offset, "nbytes": count}
                    offset += count
                    with path.open("rb") as src:
                        shutil.copyfileobj(src, payload, length=1024 * 1024)
                    path.unlink()
                records.append(record)
                del words
                payload.flush()
                completed += 1
                if progress is not None:
                    progress(completed, total, "codec")
        manifest = {
            "schema_version": 1,
            "codec_version": "primefib-v1",
            "selector": selector,
            "source_sha256": inventory.source_sha256,
            "inventory_sha256": trusted_sha,
            "group_size": 128,
            "cast_path": "f64-f32-bf16-rne",
            "files": _files(attempt, list(PACKAGE_FILES)),
            "tensors": records,
        }
        (attempt / "manifest.json").write_bytes(canonical_json(manifest))
        from quantlab.validation import _validate

        verified = _validate(source_dir, attempt, authority)
        from quantlab.validation import diagnostics_match

        diag = diagnostics.result()
        if not diagnostics_match(diag, verified["verified_diagnostics"]):
            failure = PilotError(ErrorCode.INTEGRITY, ErrorSection.CODEC)
            failure.add_note("encoder diagnostic mismatch; stream=diagnostics")
            raise failure
        files = _files(attempt, [*PACKAGE_FILES, "manifest.json"])
        result: dict[str, object] = {
            "schema_version": 1,
            "selector": selector,
            "source_sha256": inventory.source_sha256,
            "package_files": files,
            "complete_bytes": sum(cast(int, x["nbytes"]) for x in files),
            "checkpoint_bytes": sum(
                cast(int, x["nbytes"])
                for x in files
                if x["path"]
                in (
                    "payload.bin",
                    "untouched.safetensors",
                    "manifest.json",
                    "source-inventory.json",
                )
            ),
            "target_numel": sum(x.numel for x in inventory.tensors if x.target),
            "protected_count": sum(cast(int, x["protected_count"]) for x in records),
            "eligible_count": sum(cast(int, x["eligible_count"]) for x in records),
            "diagnostics": diag,
            "payload_bytes": offset,
            "target_record_json_bytes": len(canonical_json(records, newline=False)),
        }
        attempt.rename(output_dir)
        return result
    except DecodeError as error:
        raise PilotError(ErrorCode.INTEGRITY, ErrorSection.CODEC, indices=error.indices) from error
    except (OSError, ValueError, TypeError, OverflowError) as error:
        raise PilotError(ErrorCode.INTEGRITY, ErrorSection.CODEC) from error


def encode_checkpoint(
    source_dir: Path, output_dir: Path, selector: str, inventory_path: Path,
    *, progress: Callable[[int, int, str], None] | None = None,
) -> dict[str, object]:
    try:
        if inventory_path.is_symlink() or inventory_path.stat().st_size > 1024 * 1024:
            raise PilotError(ErrorCode.INTEGRITY, ErrorSection.CODEC)
        raw = inventory_path.read_bytes()
    except OSError as error:
        raise PilotError(ErrorCode.INTEGRITY, ErrorSection.CODEC) from error
    return _encode(source_dir, output_dir, selector, raw, TRUSTED_INVENTORY_SHA256, None, 256, progress)


def _encode_fixture(
    source_dir: Path,
    output_dir: Path,
    selector: str,
    authority: FixtureAuthority,
    *,
    chunk_rows: int = 256,
    progress: Callable[[int, int, str], None] | None = None,
) -> dict[str, object]:
    return _encode(
        source_dir, output_dir, selector, authority.raw, authority.sha256, authority, chunk_rows, progress
    )
