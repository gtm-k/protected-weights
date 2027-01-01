"""Offline causal scoring of supplied live models with durable ordered evidence."""

from __future__ import annotations

import hashlib
import json
import math
import os
import struct
from collections.abc import Callable
from pathlib import Path
from typing import Protocol, cast

import numpy as np
import numpy.typing as npt
import torch
from scipy.stats import binomtest  # type: ignore[import-untyped]  # Pinned SciPy lacks stubs.

from quantlab import ErrorCode, ErrorSection, PilotError, state_digest
from quantlab.load import _aliases, _buffers, _deterministic_flags

Record = dict[str, object]
Progress = Callable[[int, int, str], None]
REFERENCE = Path("C:/Users/gowth/Documents/quantization/artifacts/reference")
REFERENCE_HASHES = {
    "model.py": "b8b1db336e168b53d9ca808fe837d5bf8943d9dca76a14cf747e4f3a22d50545",
    "task.py": "4c25a4f1949488483b833ce4fcf91cfd3e066084a9ea00079c6879ae3ba95657",
    "huggingface.py": "56d215b8f713d7579f9c7b58a9b8771b09c88e0e4fb8d1b6dd9068033b614b80",
    "arc_easy.yaml": "96da1d9efe1df88659481cedc13985cb347dc068554a2eae561303fa39bfab3f",
}


class Tokenizer(Protocol):
    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]: ...


def canonical_json(value: object) -> bytes:
    return (
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        )
        + "\n"
    ).encode("utf-8")


def _hash(value: object) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _references(reference_root: Path = REFERENCE) -> dict[str, str]:
    try:
        if (not reference_root.is_dir() or _linked(reference_root)
                or any(_linked(parent) for parent in reference_root.parents)):
            raise PilotError(ErrorCode.INTEGRITY, ErrorSection.AUDIT)
        for name, expected in REFERENCE_HASHES.items():
            path = contained_path(reference_root, reference_root / name)
            if not path.is_file() or file_sha256(path) != expected:
                raise PilotError(ErrorCode.INTEGRITY, ErrorSection.AUDIT)
    except OSError as error:
        raise PilotError(ErrorCode.INTEGRITY, ErrorSection.AUDIT) from error
    return dict(REFERENCE_HASHES)


def _linked(path: Path) -> bool:
    try:
        return path.is_symlink() or bool(getattr(path.lstat(), "st_file_attributes", 0) & 0x400)
    except FileNotFoundError:
        return False


def contained_path(root: Path, path: Path) -> Path:
    resolved = path.resolve()
    if not resolved.is_relative_to(root.resolve()) or _linked(path):
        raise PilotError(ErrorCode.INTEGRITY, ErrorSection.AUDIT)
    for parent in path.parents:
        if parent == root:
            break
        if _linked(parent):
            raise PilotError(ErrorCode.INTEGRITY, ErrorSection.AUDIT)
    return resolved


def _new_output(output_dir: Path, evidence_root: Path) -> Path:
    output = contained_path(evidence_root, output_dir)
    try:
        output.mkdir(parents=True, exist_ok=False)
    except FileExistsError as error:
        raise PilotError(ErrorCode.CONFIG, ErrorSection.AUDIT) from error
    return output


def _relative(path: Path, evidence_root: Path) -> str:
    return contained_path(evidence_root, path).relative_to(evidence_root.resolve()).as_posix()


def _finite(value: float) -> float:
    if not math.isfinite(value):
        raise PilotError(ErrorCode.NUMERIC_INVALID, ErrorSection.COMPARISON)
    return value


def _sum(values: list[float]) -> float:
    try:
        return _finite(math.fsum(values))
    except OverflowError as error:
        raise PilotError(ErrorCode.NUMERIC_INVALID, ErrorSection.COMPARISON) from error


def _exp(value: float) -> float:
    try:
        return _finite(math.exp(value))
    except OverflowError as error:
        raise PilotError(ErrorCode.NUMERIC_INVALID, ErrorSection.COMPARISON) from error


def _ids(tokenizer: Tokenizer, text: str) -> list[int]:
    ids = tokenizer.encode(text, add_special_tokens=False)
    if not isinstance(ids, list) or any(
        type(token) is not int or not 0 <= token <= 0xFFFFFFFF for token in ids
    ):
        raise PilotError(ErrorCode.PROTOCOL_INVALID, ErrorSection.AUDIT)
    return ids


def _wiki_input(
    tokenizer: Tokenizer, rows: list[str], max_targets: int | None
) -> tuple[list[int], Record]:
    if any(not isinstance(row, str) for row in rows) or (
        max_targets is not None and (type(max_targets) is not int or max_targets < 1)
    ):
        raise PilotError(ErrorCode.CONFIG, ErrorSection.WIKITEXT)
    joined = "\n\n".join(rows)
    ids = _ids(tokenizer, joined)
    if max_targets is not None:
        ids = ids[: max_targets + 1]
    if len(ids) < 2:
        raise PilotError(ErrorCode.COUNT, ErrorSection.WIKITEXT)
    token_hash = hashlib.sha256(b"".join(struct.pack("<I", token) for token in ids)).hexdigest()
    return ids, {
        "schema_version": 1,
        "row_count": len(rows),
        "row_order_sha256": _hash(rows),
        "joined_text_sha256": hashlib.sha256(joined.encode("utf-8")).hexdigest(),
        "token_count": len(ids),
        "target_count": len(ids) - 1,
        "token_sha256": token_hash,
        "max_targets": max_targets,
    }


def audit_wikitext_tokens(tokenizer: Tokenizer, rows: list[str], max_targets: int | None) -> Record:
    return _wiki_input(tokenizer, rows, max_targets)[1]


def wikitext_schedule(token_count: int) -> list[tuple[int, int, int]]:
    if type(token_count) is not int or token_count < 2:
        raise PilotError(ErrorCode.COUNT, ErrorSection.WIKITEXT)
    result = []
    for a in range(1, token_count, 512):
        b = min(a + 512, token_count)
        result.append((a, b, max(0, b - 2048)))
    return result


def _device(model: torch.nn.Module) -> torch.device:
    parameter = next(model.parameters(), None)
    return torch.device("cpu") if parameter is None else parameter.device


def _forward(model: torch.nn.Module, ids: list[int]) -> torch.Tensor:
    output = model(input_ids=torch.tensor([ids], dtype=torch.long, device=_device(model)))
    raw = getattr(output, "logits", None)
    if not isinstance(raw, torch.Tensor) or raw.ndim != 3 or raw.shape[:2] != (1, len(ids)):
        raise PilotError(ErrorCode.CONFIG, ErrorSection.WIKITEXT)
    if not bool(torch.isfinite(raw).all()):
        raise PilotError(ErrorCode.NONFINITE, ErrorSection.WIKITEXT)
    return raw[0]


def _nll(raw: torch.Tensor, positions: list[int], targets: list[int]) -> torch.Tensor:
    if any(token >= raw.shape[-1] for token in targets):
        raise PilotError(ErrorCode.PROTOCOL_INVALID, ErrorSection.AUDIT)
    selected = raw[positions].float()
    target = torch.tensor(targets, dtype=torch.long, device=raw.device)
    values = -torch.log_softmax(selected, dim=-1).gather(-1, target[:, None])[:, 0]
    if not bool(torch.isfinite(values).all()):
        raise PilotError(ErrorCode.NONFINITE, ErrorSection.WIKITEXT)
    return values


def _alignment(
    raw: torch.Tensor, positions: list[int], targets: list[int], values: torch.Tensor
) -> Record:
    ce = torch.nn.functional.cross_entropy(
        raw[positions].float(),
        torch.tensor(targets, dtype=torch.long, device=raw.device),
        reduction="none",
    )
    difference = (ce - values).abs()
    absolute = float(difference.max())
    relative = float((difference / ce.abs().clamp_min(torch.finfo(torch.float32).tiny)).max())
    if not torch.allclose(ce, values, atol=1e-5, rtol=1e-5):
        raise PilotError(ErrorCode.INTEGRITY, ErrorSection.SMOKE)
    return {
        "passed": True,
        "max_abs_diff": absolute,
        "max_rel_diff": relative,
        "atol": 1e-5,
        "rtol": 1e-5,
    }


def _live_invariants(model: torch.nn.Module) -> tuple[object, ...]:
    return (
        _deterministic_flags(),
        _aliases(model),
        _buffers(model),
        getattr(getattr(model, "config", None), "_attn_implementation", None),
        tuple((name, module.training) for name, module in model.named_modules()),
    )


def score_wikitext(
    model: torch.nn.Module,
    tokenizer: Tokenizer,
    rows: list[str],
    max_targets: int | None,
    output_dir: Path,
    evidence_root: Path,
    progress: Progress | None = None,
    alignment_check: bool = False,
) -> Record:
    ids, result = _wiki_input(tokenizer, rows, max_targets)
    output = _new_output(output_dir, evidence_root)
    before = state_digest(model.state_dict())
    invariants = _live_invariants(model)
    values: list[float] = []
    alignment: Record | None = None
    with (output / "partial-nll.jsonl").open("xb") as partial, torch.inference_mode():
        for a, b, c in wikitext_schedule(len(ids)):
            raw = _forward(model, ids[c:b])
            positions, targets = list(range(a - c - 1, b - c - 1)), ids[a:b]
            segment = _nll(raw, positions, targets)
            if alignment_check and a == 1:
                alignment = _alignment(raw, positions, targets, segment)
            numbers = segment.double().cpu().tolist()
            values.extend(numbers)
            partial.write(canonical_json({"a": a, "b": b, "nll": numbers}))
            partial.flush()
            os.fsync(partial.fileno())
            if progress is not None:
                progress(b - 1, len(ids) - 1, "wikitext")
    if (
        len(values) != len(ids) - 1
        or state_digest(model.state_dict()) != before
        or _live_invariants(model) != invariants
    ):
        raise PilotError(ErrorCode.INTEGRITY, ErrorSection.WIKITEXT)
    temporary = output / "nll.npy.tmp"
    with temporary.open("xb") as stream:
        np.save(stream, np.asarray(values, dtype=np.float64), allow_pickle=False)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(output / "nll.npy")
    total = _finite(_sum(values))
    mean = _finite(total / len(values))
    result.update(
        {
            "nll_file": _relative(output / "nll.npy", evidence_root),
            "nll_sha256": file_sha256(output / "nll.npy"),
            "total_nll": total,
            "mean_nll": mean,
            "ppl": _exp(mean),
            "alignment_check": alignment,
        }
    )
    return result


def encode_pair(
    tokenizer: Tokenizer, context: str, continuation: str
) -> tuple[list[int], list[int], bool, bool]:
    trailing = len(context) - len(context.rstrip())
    if trailing:
        continuation, context = context[-trailing:] + continuation, context[:-trailing]
    whole, ctx = _ids(tokenizer, context + continuation), _ids(tokenizer, context)
    cont = whole[len(ctx) :]
    prefix_mismatch = whole[: len(ctx)] != ctx
    merge = whole != ctx + _ids(tokenizer, continuation)
    return ctx, cont, merge, prefix_mismatch


def _choices(item: Record) -> tuple[str, str, list[str], list[str]]:
    item_id, question, choices = item.get("id"), item.get("question"), item.get("choices")
    if (
        not isinstance(item_id, str)
        or not isinstance(question, str)
        or not isinstance(choices, dict)
    ):
        raise PilotError(ErrorCode.PROTOCOL_INVALID, ErrorSection.ARC)
    texts, labels = choices.get("text"), choices.get("label")
    if (
        not isinstance(texts, list)
        or not isinstance(labels, list)
        or not texts
        or len(texts) != len(labels)
    ):
        raise PilotError(ErrorCode.PROTOCOL_INVALID, ErrorSection.ARC)
    if any(not isinstance(text, str) for text in texts + labels) or len(set(labels)) != len(labels):
        raise PilotError(ErrorCode.PROTOCOL_INVALID, ErrorSection.ARC)
    return item_id, question, cast(list[str], texts), cast(list[str], labels)


def _arc_input(
    tokenizer: Tokenizer, items: list[Record], reference_root: Path = REFERENCE
) -> tuple[list[Record], Record]:
    records: list[Record] = []
    item_ids: list[str] = []
    choice_counts: list[int] = []
    counters = {
        "prefix_mismatch_count": 0,
        "empty_context_count": 0,
        "empty_continuation_count": 0,
        "overlength_count": 0,
        "merge_events": 0,
    }
    raw_empty = False
    for item in items:
        item_id, question, choices, _ = _choices(item)
        if item_id in item_ids:
            raise PilotError(ErrorCode.PROTOCOL_INVALID, ErrorSection.ARC)
        item_ids.append(item_id)
        choice_counts.append(len(choices))
        contexts, continuations, lengths = [], [], []
        for text in choices:
            ctx, cont, merge, mismatch = encode_pair(
                tokenizer, f"Question: {question}\nAnswer:", " " + text
            )
            contexts.append(ctx)
            continuations.append(cont)
            lengths.append(len(text))
            raw_empty |= len(text) == 0
            counters["prefix_mismatch_count"] += int(mismatch)
            counters["empty_context_count"] += int(not ctx)
            counters["empty_continuation_count"] += int(not cont)
            counters["overlength_count"] += int(len(ctx) + len(cont) > 2048)
            counters["merge_events"] += int(merge)
        records.append(
            {
                "item_id": item_id,
                "context_ids": contexts,
                "continuation_ids": continuations,
                "character_lengths": lengths,
            }
        )
    result: Record = {
        "schema_version": 1,
        "n": len(items),
        "item_order_sha256": _hash(item_ids),
        "choices_total": sum(choice_counts),
        "choice_counts": choice_counts,
        "tokenization_sha256": _hash(records),
        **counters,
        "reference_hashes": _references(reference_root),
    }
    if not items or raw_empty or any(counters[key] for key in counters if key != "merge_events"):
        error = PilotError(ErrorCode.PROTOCOL_INVALID, ErrorSection.AUDIT)
        setattr(error, "audit", result)  # noqa: B010 - Retain audit on shared error without changing its API.
        raise error
    return records, result


def audit_arc_tokenization(
    tokenizer: Tokenizer, items: list[Record], *, reference_root: Path = REFERENCE
) -> Record:
    return _arc_input(tokenizer, items, reference_root)[1]


def _first_argmax(values: list[float]) -> int:
    return max(range(len(values)), key=values.__getitem__)


def score_arc(
    model: torch.nn.Module,
    tokenizer: Tokenizer,
    items: list[Record],
    output_dir: Path,
    evidence_root: Path,
    progress: Progress | None = None,
    smoke_items: int = 0,
    *,
    reference_root: Path = REFERENCE,
) -> Record:
    if smoke_items not in (0, 10) or (smoke_items == 10 and len(items) < 10):
        raise PilotError(ErrorCode.CONFIG, ErrorSection.SMOKE)
    # Tokenize once: these arrays, not a copied audit, are sent to forwards and hashed.
    token_records, audit = _arc_input(tokenizer, items, reference_root)
    output = _new_output(output_dir, evidence_root)
    before = state_digest(model.state_dict())
    invariants = _live_invariants(model)
    correct = correct_norm = 0
    smoke: list[Record] = []
    alignments: list[Record] = []
    consumed: list[Record] = []
    with (output / "items.jsonl").open("xb") as stream, torch.inference_mode():
        for index, (item, tokens) in enumerate(zip(items, token_records, strict=True)):
            item_id, _, choices, labels = _choices(item)
            gold = item.get("answerKey")
            if not isinstance(gold, str) or gold not in labels:
                raise PilotError(ErrorCode.PROTOCOL_INVALID, ErrorSection.ARC, indices=[index])
            gold_index = labels.index(gold)
            contexts = cast(list[list[int]], tokens["context_ids"])
            continuations = cast(list[list[int]], tokens["continuation_ids"])
            raw_scores: list[float] = []
            token_evidence: list[Record] = []
            for ctx, cont in zip(contexts, continuations, strict=True):
                raw = _forward(model, ctx + cont)
                positions = list(range(len(ctx) - 1, len(ctx) + len(cont) - 1))
                losses = _nll(raw, positions, cont)
                if index < smoke_items:
                    alignments.append(_alignment(raw, positions, cont, losses))
                logprobs = (-losses.double()).cpu().tolist()
                value = 0.0
                for logprob in logprobs:
                    value += logprob
                raw_scores.append(_finite(value))
                token_evidence.append({"continuation_token_ids": cont, "token_logprobs": logprobs})
            normalized = [
                _finite(value / len(choice))
                for value, choice in zip(raw_scores, choices, strict=True)
            ]
            prediction, norm_prediction = _first_argmax(raw_scores), _first_argmax(normalized)
            is_correct, is_norm = prediction == gold_index, norm_prediction == gold_index
            correct += int(is_correct)
            correct_norm += int(is_norm)
            record = {
                "item_id": item_id,
                "gold_choice": gold_index,
                "choice_labels": labels,
                "raw_scores": raw_scores,
                "norm_scores": normalized,
                "predicted": prediction,
                "predicted_norm": norm_prediction,
                "correct": is_correct,
                "correct_norm": is_norm,
                "tied_indices": [
                    i for i, value in enumerate(raw_scores) if value == raw_scores[prediction]
                ],
                "tied_norm_indices": [
                    i for i, value in enumerate(normalized) if value == normalized[norm_prediction]
                ],
            }
            stream.write(canonical_json(record))
            stream.flush()
            os.fsync(stream.fileno())
            consumed.append(tokens)
            if index < smoke_items:
                smoke.append(
                    {"item_id": item_id, "context_token_ids": contexts, "choices": token_evidence}
                )
            if progress is not None:
                progress(index + 1, len(items), "arc")
    if state_digest(model.state_dict()) != before or _live_invariants(model) != invariants:
        raise PilotError(ErrorCode.INTEGRITY, ErrorSection.ARC)
    smoke_path: Path | None = None
    alignment: Record | None = None
    if smoke_items:
        smoke_path = output / "arc-smoke-token-evidence.json"
        with smoke_path.open("xb") as stream:
            stream.write(
                canonical_json({"items": smoke, "reference_hashes": _references(reference_root)})
            )
            stream.flush()
            os.fsync(stream.fileno())
        alignment = {
            "passed": True,
            "max_abs_diff": max(cast(float, a["max_abs_diff"]) for a in alignments),
            "max_rel_diff": max(cast(float, a["max_rel_diff"]) for a in alignments),
            "atol": 1e-5,
            "rtol": 1e-5,
        }
    return {
        "schema_version": 1,
        "n": len(items),
        "item_order_sha256": _hash([r["item_id"] for r in consumed]),
        "choices_total": sum(len(cast(list[int], r["character_lengths"])) for r in consumed),
        "choice_counts": [len(cast(list[int], r["character_lengths"])) for r in consumed],
        "tokenization_sha256": _hash(consumed),
        "items_file": _relative(output / "items.jsonl", evidence_root),
        "items_sha256": file_sha256(output / "items.jsonl"),
        "acc": correct / len(items),
        "acc_norm": correct_norm / len(items),
        "correct_count": correct,
        "correct_norm_count": correct_norm,
        "merge_events": audit["merge_events"],
        "smoke_evidence_file": None if smoke_path is None else _relative(smoke_path, evidence_root),
        "smoke_evidence_sha256": None if smoke_path is None else file_sha256(smoke_path),
        "alignment_check": alignment,
    }


def paired_arc_bounds(g: int, losses: int, n: int) -> list[float]:
    if (
        any(type(value) is not int for value in (g, losses, n))
        or n <= 0
        or min(g, losses) < 0
        or g + losses > n
    ):
        raise PilotError(ErrorCode.COUNT, ErrorSection.COMPARISON)
    d = g + losses
    pi = binomtest(d, n).proportion_ci(confidence_level=1 - 0.05 / 6, method="exact")
    if d:
        theta = binomtest(g, d).proportion_ci(confidence_level=1 - 0.05 / 6, method="exact")
        theta_bounds = (theta.low, theta.high)
    else:
        theta_bounds = (0.0, 1.0)
    corners = [_finite(100 * p * (2 * t - 1)) for p in (pi.low, pi.high) for t in theta_bounds]
    return [min(corners), max(corners)]


def ppl_bootstrap(original: npt.NDArray[np.float64], custom: npt.NDArray[np.float64]) -> Record:
    if original.ndim != 1 or custom.shape != original.shape or not original.size:
        raise PilotError(ErrorCode.COUNT, ErrorSection.COMPARISON)
    if not np.isfinite(original).all() or not np.isfinite(custom).all():
        raise PilotError(ErrorCode.NONFINITE, ErrorSection.COMPARISON)
    counts = [min(4096, original.size - start) for start in range(0, original.size, 4096)]
    osums = [
        _finite(_sum(original[start : start + 4096].tolist()))
        for start in range(0, original.size, 4096)
    ]
    csums = [
        _finite(_sum(custom[start : start + 4096].tolist()))
        for start in range(0, custom.size, 4096)
    ]
    rng = np.random.Generator(np.random.PCG64(2129))
    draws = rng.integers(0, len(counts), size=(10000, len(counts)))
    replicates = []
    for draw in draws:
        denominator = sum(counts[int(index)] for index in draw)
        delta = (
            _sum([csums[int(index)] for index in draw]) / denominator
            - _sum([osums[int(index)] for index in draw]) / denominator
        )
        replicates.append(_exp(delta))
    interval = np.quantile(replicates, [0.025, 0.975], method="linear").tolist()
    return {
        "ppl_ratio": _exp(
            _sum(custom.tolist()) / custom.size - _sum(original.tolist()) / original.size
        ),
        "ppl_interval": [_finite(float(value)) for value in interval],
        "bootstrap_blocks": len(counts),
        "bootstrap_seed": 2129,
    }


def _evidence(root: Path, score: Record, field: str, hash_field: str) -> Path:
    path = score.get(field)
    if (
        not isinstance(path, str)
        or Path(path).is_absolute()
        or "\\" in path
        or ":" in path
        or not path
        or ".." in Path(path).parts
    ):
        raise PilotError(ErrorCode.INTEGRITY, ErrorSection.COMPARISON)
    resolved = contained_path(root, root / path)
    if file_sha256(resolved) != score.get(hash_field):
        raise PilotError(ErrorCode.INTEGRITY, ErrorSection.COMPARISON)
    return resolved


def _count(value: object, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise PilotError(ErrorCode.COUNT, ErrorSection.COMPARISON)
    return value


def _score_number(value: object) -> float:
    if type(value) not in (int, float):
        raise PilotError(ErrorCode.INTEGRITY, ErrorSection.COMPARISON)
    return _finite(float(cast(float, value)))


def _arc_records(score: Record, root: Path) -> list[Record]:
    path = _evidence(root, score, "items_file", "items_sha256")
    raw = path.read_bytes()
    if not raw.endswith(b"\n"):
        raise PilotError(ErrorCode.INTEGRITY, ErrorSection.COMPARISON)
    try:
        records = [json.loads(line.decode("utf-8")) for line in raw.split(b"\n")[:-1]]
    except (ValueError, UnicodeError) as error:
        raise PilotError(ErrorCode.INTEGRITY, ErrorSection.COMPARISON) from error
    keys = {
        "item_id",
        "gold_choice",
        "choice_labels",
        "raw_scores",
        "norm_scores",
        "predicted",
        "predicted_norm",
        "correct",
        "correct_norm",
        "tied_indices",
        "tied_norm_indices",
    }
    if len(records) != _count(score.get("n"), 1):
        raise PilotError(ErrorCode.COUNT, ErrorSection.COMPARISON)
    ids: list[str] = []
    choice_counts: list[int] = []
    for row in records:
        if not isinstance(row, dict) or set(row) != keys or not isinstance(row["item_id"], str):
            raise PilotError(ErrorCode.INTEGRITY, ErrorSection.COMPARISON)
        ids.append(row["item_id"])
        labels = row["choice_labels"]
        if (
            not isinstance(labels, list)
            or not labels
            or any(not isinstance(label, str) for label in labels)
            or len(set(labels)) != len(labels)
        ):
            raise PilotError(ErrorCode.INTEGRITY, ErrorSection.COMPARISON)
        choice_counts.append(len(labels))
        gold = _count(row["gold_choice"])
        if gold >= len(labels):
            raise PilotError(ErrorCode.COUNT, ErrorSection.COMPARISON)
        for field, prediction, correct, ties in (
            ("raw_scores", "predicted", "correct", "tied_indices"),
            ("norm_scores", "predicted_norm", "correct_norm", "tied_norm_indices"),
        ):
            numbers = row[field]
            if not isinstance(numbers, list) or len(numbers) != len(labels):
                raise PilotError(ErrorCode.COUNT, ErrorSection.COMPARISON)
            values = [_score_number(value) for value in numbers]
            predicted = _count(row[prediction])
            expected = _first_argmax(values)
            if (
                predicted != expected
                or type(row[correct]) is not bool
                or row[correct] != (expected == gold)
                or row[ties]
                != [index for index, value in enumerate(values) if value == values[expected]]
            ):
                raise PilotError(ErrorCode.INTEGRITY, ErrorSection.COMPARISON)
    if (
        len(set(ids)) != len(ids)
        or _hash(ids) != score.get("item_order_sha256")
        or choice_counts != score.get("choice_counts")
        or sum(choice_counts) != score.get("choices_total")
    ):
        raise PilotError(ErrorCode.COUNT, ErrorSection.COMPARISON)
    for field, count_field in (
        ("correct", "correct_count"),
        ("correct_norm", "correct_norm_count"),
    ):
        correct_total = sum(int(row[field]) for row in records)
        accuracy = "acc" if field == "correct" else "acc_norm"
        if correct_total != _count(score.get(count_field)) or _score_number(
            score.get(accuracy)
        ) != correct_total / len(records):
            raise PilotError(ErrorCode.COUNT, ErrorSection.COMPARISON)
    return cast(list[Record], records)


def _validated_nll(score: Record, root: Path) -> npt.NDArray[np.float64]:
    try:
        values = np.load(_evidence(root, score, "nll_file", "nll_sha256"), allow_pickle=False)
    except (OSError, ValueError) as error:
        raise PilotError(ErrorCode.INTEGRITY, ErrorSection.COMPARISON) from error
    count = _count(score.get("target_count"), 1)
    if (
        not isinstance(values, np.ndarray)
        or values.dtype != np.float64
        or values.shape != (count,)
        or _count(score.get("token_count"), 2) != count + 1
    ):
        raise PilotError(ErrorCode.COUNT, ErrorSection.COMPARISON)
    if not np.isfinite(values).all():
        raise PilotError(ErrorCode.NONFINITE, ErrorSection.COMPARISON)
    total = _sum(values.tolist())
    mean = _finite(total / count)
    if (
        total != _score_number(score.get("total_nll"))
        or mean != _score_number(score.get("mean_nll"))
        or _exp(mean) != _score_number(score.get("ppl"))
    ):
        raise PilotError(ErrorCode.INTEGRITY, ErrorSection.COMPARISON)
    return cast(npt.NDArray[np.float64], values)


def compare_scores(original: Record, custom: Record, sizes: Record, evidence_root: Path) -> Record:
    if sizes.get("verification_state") != "verified":
        raise PilotError(ErrorCode.INTEGRITY, ErrorSection.COMPARISON)
    ow, cw = cast(Record, original.get("wikitext")), cast(Record, custom.get("wikitext"))
    oa, ca = cast(Record, original.get("arc")), cast(Record, custom.get("arc"))
    if not all(isinstance(value, dict) for value in (ow, cw, oa, ca)):
        raise PilotError(ErrorCode.BASELINE_UNAVAILABLE, ErrorSection.COMPARISON)
    for fields, left, right in [
        (
            (
                "row_count",
                "row_order_sha256",
                "joined_text_sha256",
                "token_count",
                "target_count",
                "token_sha256",
                "max_targets",
            ),
            ow,
            cw,
        ),
        (
            (
                "n",
                "item_order_sha256",
                "choices_total",
                "choice_counts",
                "tokenization_sha256",
                "merge_events",
            ),
            oa,
            ca,
        ),
    ]:
        if any(field not in left or left[field] != right.get(field) for field in fields):
            raise PilotError(ErrorCode.FREEZE_MISMATCH, ErrorSection.COMPARISON)
    onll = _validated_nll(ow, evidence_root)
    cnll = _validated_nll(cw, evidence_root)
    result = ppl_bootstrap(onll, cnll)
    records = [_arc_records(score, evidence_root) for score in (oa, ca)]
    g = losses = 0
    for left, right in zip(records[0], records[1], strict=True):
        if left["item_id"] != right["item_id"] or left["gold_choice"] != right["gold_choice"]:
            raise PilotError(ErrorCode.COUNT, ErrorSection.COMPARISON)
        if type(left["correct_norm"]) is not bool or type(right["correct_norm"]) is not bool:
            raise PilotError(ErrorCode.INTEGRITY, ErrorSection.COMPARISON)
        g += int(right["correct_norm"] and not left["correct_norm"])
        losses += int(left["correct_norm"] and not right["correct_norm"])
    original_correct = sum(int(cast(bool, r["correct_norm"])) for r in records[0])
    custom_correct = sum(int(cast(bool, r["correct_norm"])) for r in records[1])
    if (
        original_correct != oa["correct_norm_count"]
        or custom_correct != ca["correct_norm_count"]
        or custom_correct - original_correct != g - losses
    ):
        raise PilotError(ErrorCode.COUNT, ErrorSection.COMPARISON)
    n = len(records[0])
    result.update(
        {
            "arc_delta_pp": _finite(100 * (g - losses) / n),
            "arc_bounds_pp": paired_arc_bounds(g, losses, n),
            "g": g,
            "l": losses,
            "n": n,
        }
    )
    return result
