from __future__ import annotations

import ast
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest
import torch
from scipy.stats import beta  # type: ignore[import-untyped]  # Pinned SciPy lacks bundled stubs.

from quantlab import ErrorCode, PilotError
from quantlab.evaluate import (
    audit_arc_tokenization,
    audit_wikitext_tokens,
    encode_pair,
    paired_arc_bounds,
    ppl_bootstrap,
    score_arc,
    score_wikitext,
    wikitext_schedule,
)

REFERENCE = Path("C:/Users/gowth/Documents/quantization/artifacts/reference")


class CharacterTokenizer:
    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        assert not add_special_tokens
        return [ord(c) % 16 for c in text]


class PositionModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(1, dtype=torch.bfloat16))
        self.inputs: list[list[int]] = []

    def forward(self, input_ids: torch.Tensor) -> SimpleNamespace:
        self.inputs.append(input_ids[0].tolist())
        positions = torch.arange(input_ids.shape[1], dtype=torch.float32)
        vocab = torch.arange(16, dtype=torch.float32)
        logits = (positions[:, None] % 19) * vocab[None, :] / 37 + input_ids[
            0, :, None
        ].float() * vocab[None, :] / 101
        return SimpleNamespace(logits=logits[None, :, :])


def arc_item(index: int = 0) -> dict[str, object]:
    return {
        "id": f"é-{index}",
        "question": "Why?",
        "choices": {"text": ["é", "e\u0301", "same", "same"], "label": ["1", "2", "3", "4"]},
        "answerKey": "1",
    }


def test_wikitext_all_targets_context_and_actual_hashes(tmp_path: Path) -> None:
    rows = ["x" * 2563, "", "é"]
    tokenizer, model = CharacterTokenizer(), PositionModel()
    ids = tokenizer.encode("\n\n".join(rows))
    result = score_wikitext(
        model, tokenizer, rows, None, tmp_path / "wiki", tmp_path, alignment_check=True
    )
    values = np.load(tmp_path / cast(str, result["nll_file"]))
    expected: list[float] = []
    independently_scheduled: list[tuple[int, int, int]] = []
    for a in range(1, len(ids), 512):
        b = min(a + 512, len(ids))
        c = max(0, b - 2048)
        independently_scheduled.append((a, b, c))
        for target in range(a, b):
            pos = target - c - 1
            vocabulary = torch.arange(16, dtype=torch.float32)
            raw = (
                torch.tensor(pos % 19, dtype=torch.float32) * vocabulary / 37
                + torch.tensor(ids[target - 1], dtype=torch.float32) * vocabulary / 101
            )
            expected.append(float(-torch.log_softmax(raw, -1)[ids[target]]))
    np.testing.assert_array_equal(values, expected)
    assert wikitext_schedule(len(ids)) == independently_scheduled
    assert model.inputs == [ids[c:b] for _, b, c in independently_scheduled]
    assert result["total_nll"] == math.fsum(expected)
    audit = audit_wikitext_tokens(tokenizer, rows, None)
    assert all(result[k] == v for k, v in audit.items())
    assert audit_wikitext_tokens(tokenizer, rows, 13)["target_count"] == 13
    assert result["alignment_check"] is not None


def test_progress_follows_fsync_and_no_resume(tmp_path: Path) -> None:
    def callback(completed: int, total: int, section: str) -> None:
        assert section == "wikitext" and completed == total == 9
        raw = (tmp_path / "wiki" / "partial-nll.jsonl").read_bytes()
        assert raw.endswith(b"\n") and len(json.loads(raw)["nll"]) == completed
        raise RuntimeError("synthetic death")

    with pytest.raises(RuntimeError):
        score_wikitext(
            PositionModel(),
            CharacterTokenizer(),
            ["x" * 10],
            None,
            tmp_path / "wiki",
            tmp_path,
            progress=callback,
        )
    assert not (tmp_path / "wiki" / "nll.npy").exists()
    with pytest.raises(PilotError):
        score_wikitext(
            PositionModel(), CharacterTokenizer(), ["xx"], None, tmp_path / "wiki", tmp_path
        )
    with pytest.raises(PilotError):
        score_wikitext(
            PositionModel(),
            CharacterTokenizer(),
            ["xx"],
            None,
            tmp_path / ".." / "outside",
            tmp_path,
        )


def test_reference_ast_encode_normalization_and_smoke(tmp_path: Path) -> None:
    # Extract TemplateLM._encode_pair only (model.py lines393..431), no module exec.
    module = ast.parse((REFERENCE / "model.py").read_text(encoding="utf-8"))
    cls = next(n for n in module.body if isinstance(n, ast.ClassDef) and n.name == "TemplateLM")
    method = next(
        n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_encode_pair"
    )
    namespace: dict[str, object] = {}
    exec(
        compile(ast.Module(body=[method], type_ignores=[]), str(REFERENCE / "model.py"), "exec"),
        namespace,
    )
    reference_pair = namespace["_encode_pair"]
    tokenizer = CharacterTokenizer()
    carrier = SimpleNamespace(backend="causal", tok_encode=tokenizer.encode)
    assert callable(reference_pair)
    assert encode_pair(tokenizer, "Question: x\nAnswer:  ", " é")[:2] == reference_pair(
        carrier, "Question: x\nAnswer:  ", " é"
    )
    # Extract normalization/prediction assignments from ConfigurableTask's actual method.
    task = ast.parse((REFERENCE / "task.py").read_text(encoding="utf-8"))
    configurable = next(
        n for n in task.body if isinstance(n, ast.ClassDef) and n.name == "ConfigurableTask"
    )
    processing = next(
        n
        for n in configurable.body
        if isinstance(n, ast.FunctionDef) and n.name == "process_results"
    )
    selected = [
        n
        for n in ast.walk(processing)
        if isinstance(n, ast.Assign)
        and any(
            isinstance(t, ast.Name) and t.id in {"completion_len", "pred", "pred_norm"}
            for t in n.targets
        )
    ]
    check = ast.Module(body=list[ast.stmt](selected), type_ignores=[])
    items = [arc_item(i) for i in range(10)]
    result = score_arc(
        PositionModel(), tokenizer, items, tmp_path / "arc", tmp_path, smoke_items=10
    )
    audit = audit_arc_tokenization(tokenizer, items)
    for field in (
        "n",
        "item_order_sha256",
        "choices_total",
        "choice_counts",
        "tokenization_sha256",
        "merge_events",
    ):
        assert result[field] == audit[field]
    records = [
        json.loads(line)
        for line in (tmp_path / cast(str, result["items_file"]))
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    smoke = json.loads(
        (tmp_path / cast(str, result["smoke_evidence_file"])).read_text(encoding="utf-8")
    )
    assert smoke["reference_hashes"] == audit["reference_hashes"]
    for item, record, evidence in zip(items, records, smoke["items"], strict=True):
        scores = []
        for choice in evidence["choices"]:
            value = 0.0
            for logprob in choice["token_logprobs"]:
                value += logprob
            scores.append(value)
        assert scores == record["raw_scores"]
        choices = cast(dict[str, list[str]], item["choices"])["text"]
        env: dict[str, object] = {"np": np, "choices": choices, "lls": np.array(scores)}
        exec(compile(check, str(REFERENCE / "task.py"), "exec"), env)
        assert int(cast(int, env["pred"])) == record["predicted"]
        assert int(cast(int, env["pred_norm"])) == record["predicted_norm"]
        assert record["norm_scores"] == [v / len(s) for v, s in zip(scores, choices, strict=True)]
        assert 2 in record["tied_indices"] if record["predicted"] == 2 else True
    assert result["alignment_check"] is not None


def test_arc_invalid_and_label_free_audit(tmp_path: Path) -> None:
    item = arc_item()
    item["answerKey"] = "not a label"
    assert audit_arc_tokenization(CharacterTokenizer(), [item])["n"] == 1
    with pytest.raises(PilotError):
        score_arc(PositionModel(), CharacterTokenizer(), [item], tmp_path / "bad", tmp_path)
    item["choices"] = {"text": [""], "label": ["A"]}
    with pytest.raises(PilotError) as failure:
        audit_arc_tokenization(CharacterTokenizer(), [item])
    assert failure.value.code == ErrorCode.PROTOCOL_INVALID
    assert cast(dict[str, object], vars(failure.value)["audit"])["empty_continuation_count"] == 0
    item["choices"] = {"text": ["x" * 2049], "label": ["A"]}
    with pytest.raises(PilotError):
        audit_arc_tokenization(CharacterTokenizer(), [item])


@pytest.mark.parametrize("g,losses,n", [(0, 0, 10), (0, 10, 10), (10, 0, 10), (2, 3, 11)])
def test_cp_independent_beta_corner_goldens(g: int, losses: int, n: int) -> None:
    d, alpha = g + losses, 0.05 / 6
    low_pi = 0.0 if d == 0 else float(beta.ppf(alpha / 2, d, n - d + 1))
    high_pi = 1.0 if d == n else float(beta.ppf(1 - alpha / 2, d + 1, n - d))
    low_theta = 0.0 if g == 0 else float(beta.ppf(alpha / 2, g, d - g + 1))
    high_theta = 1.0 if g == d else float(beta.ppf(1 - alpha / 2, g + 1, d - g))
    if d == 0:
        low_theta, high_theta = 0.0, 1.0
    corners = [100 * p * (2 * t - 1) for p in (low_pi, high_pi) for t in (low_theta, high_theta)]
    assert paired_arc_bounds(g, losses, n) == pytest.approx([min(corners), max(corners)])


def test_bootstrap_weighted_tail_reset_and_overflow() -> None:
    original = np.r_[np.full(4096, 2.0), np.full(3, 5.0)]
    custom = np.r_[np.full(4096, 2.02), np.full(3, 4.0)]
    draws = np.random.Generator(np.random.PCG64(2129)).integers(0, 2, size=(10000, 2))
    values = []
    for draw in draws:
        counts = [4096, 3]
        osums, csums = [8192.0, 15.0], [4096 * 2.02, 12.0]
        denominator = sum(counts[b] for b in draw)
        values.append(
            math.exp(
                math.fsum(csums[b] for b in draw) / denominator
                - math.fsum(osums[b] for b in draw) / denominator
            )
        )
    expected = np.quantile(values, [0.025, 0.975], method="linear")
    result = ppl_bootstrap(original, custom)
    assert result["ppl_interval"] == pytest.approx(expected)
    assert ppl_bootstrap(original, custom) == result
    with pytest.raises(PilotError) as failure:
        ppl_bootstrap(np.zeros(3), np.full(3, 1000.0))
    assert failure.value.code == ErrorCode.NUMERIC_INVALID


def test_reference_hashes_are_actual_files() -> None:
    result = audit_arc_tokenization(CharacterTokenizer(), [arc_item()])
    hashes = cast(dict[str, str], result["reference_hashes"])
    assert hashes == {
        name: hashlib.sha256((REFERENCE / name).read_bytes()).hexdigest() for name in hashes
    }


@pytest.mark.parametrize(
    "mode,counter",
    [
        ("prefix", "prefix_mismatch_count"),
        ("context", "empty_context_count"),
        ("continuation", "empty_continuation_count"),
    ],
)
def test_arc_rejects_token_invariants_with_retained_audit(mode: str, counter: str) -> None:
    class InvalidTokenizer(CharacterTokenizer):
        def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
            if mode == "context" and text.endswith("Answer:"):
                return []
            if mode == "continuation":
                return [1]
            if mode == "prefix":
                return [1 if text.endswith("Answer:") else 2, 3]
            return super().encode(text, add_special_tokens=add_special_tokens)

    with pytest.raises(PilotError) as failure:
        audit_arc_tokenization(InvalidTokenizer(), [arc_item()])
    assert failure.value.code == ErrorCode.PROTOCOL_INVALID
    assert cast(dict[str, object], vars(failure.value)["audit"])[counter] == 4


def test_arc_durable_death_actual_consumed_hash_and_first_ties(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    from quantlab.evaluate import canonical_json

    class UniformModel(PositionModel):
        def forward(self, input_ids: torch.Tensor) -> SimpleNamespace:
            self.inputs.append(input_ids[0].tolist())
            return SimpleNamespace(logits=torch.zeros((1, input_ids.shape[1], 16)))

    item = arc_item()
    item["choices"] = {"text": ["\u00e9", "a", "b"], "label": ["1", "2", "3"]}
    syncs: list[int] = []
    real_fsync = os.fsync

    def fsync(fd: int) -> None:
        real_fsync(fd)
        syncs.append(fd)

    monkeypatch.setattr(os, "fsync", fsync)

    def die(completed: int, total: int, section: str) -> None:
        assert syncs and completed == total == 1 and section == "arc"
        raw = (tmp_path / "dead/items.jsonl").read_bytes()
        assert raw.endswith(b"\n") and json.loads(raw)["predicted_norm"] == 0
        raise RuntimeError("synthetic interruption")

    with pytest.raises(RuntimeError):
        score_arc(
            UniformModel(), CharacterTokenizer(), [item], tmp_path / "dead", tmp_path, progress=die
        )
    model = UniformModel()
    score = score_arc(model, CharacterTokenizer(), [item], tmp_path / "arc", tmp_path)
    saved = json.loads((tmp_path / "arc/items.jsonl").read_bytes())
    assert saved["predicted"] == saved["predicted_norm"] == 0
    assert saved["tied_indices"] == saved["tied_norm_indices"] == [0, 1, 2]
    assert model.inputs == [
        CharacterTokenizer().encode("Question: Why?\nAnswer: " + choice)
        for choice in ["\u00e9", "a", "b"]
    ]
    context_length = len("Question: Why?\nAnswer:")
    record = [
        {
            "item_id": "\u00e9-0",
            "context_ids": [ids[:context_length] for ids in model.inputs],
            "continuation_ids": [ids[context_length:] for ids in model.inputs],
            "character_lengths": [1, 1, 1],
        }
    ]
    assert score["tokenization_sha256"] == hashlib.sha256(canonical_json(record)).hexdigest()
    assert score["choices_total"] == 3 and score["choice_counts"] == [3]


@pytest.mark.parametrize("section", ["wiki", "arc"])
def test_scorers_reject_nonfinite_live_logits(section: str, tmp_path: Path) -> None:
    class Nonfinite(PositionModel):
        def forward(self, input_ids: torch.Tensor) -> SimpleNamespace:
            return SimpleNamespace(logits=torch.full((1, input_ids.shape[1], 16), float("nan")))

    with pytest.raises(PilotError) as failure:
        if section == "wiki":
            score_wikitext(
                Nonfinite(), CharacterTokenizer(), ["abc"], None, tmp_path / section, tmp_path
            )
        else:
            score_arc(Nonfinite(), CharacterTokenizer(), [arc_item()], tmp_path / section, tmp_path)
    assert failure.value.code == ErrorCode.NONFINITE


@pytest.mark.parametrize("corruption", ["nll_total", "arc_prediction"])
def test_compare_requires_valid_consumed_evidence(corruption: str, tmp_path: Path) -> None:
    import copy

    from quantlab.evaluate import canonical_json, compare_scores

    wiki = score_wikitext(
        PositionModel(), CharacterTokenizer(), ["abcdefgh"], None, tmp_path / "wiki", tmp_path
    )
    arc = score_arc(
        PositionModel(),
        CharacterTokenizer(),
        [arc_item(i) for i in range(3)],
        tmp_path / "arc",
        tmp_path,
    )
    original: dict[str, object] = {"wikitext": wiki, "arc": arc}
    custom = copy.deepcopy(original)
    sizes: dict[str, object] = {"verification_state": "verified"}
    result = compare_scores(original, custom, sizes, tmp_path)
    assert result["g"] == result["l"] == 0 and result["n"] == 3
    assert result["arc_delta_pp"] == 0.0 and result["ppl_ratio"] == 1.0
    if corruption == "nll_total":
        cast(dict[str, object], custom["wikitext"])["total_nll"] = 0.0
    else:
        changed = cast(dict[str, object], custom["arc"])
        rows = [
            json.loads(line)
            for line in (tmp_path / "arc/items.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        rows[0]["predicted_norm"] = 99
        raw = b"".join(canonical_json(row) for row in rows)
        (tmp_path / "bad-items.jsonl").write_bytes(raw)
        changed.update(items_file="bad-items.jsonl", items_sha256=hashlib.sha256(raw).hexdigest())
    with pytest.raises(PilotError):
        compare_scores(original, custom, sizes, tmp_path)


def test_bootstrap_exact_draws_many_blocks_and_unequal_tail() -> None:
    original = np.full(8 * 4096 + 7, 2.0, dtype=np.float64)
    custom = np.concatenate(
        [np.full(4096, 2.0 + value / 100) for value in range(1, 9)] + [np.full(7, 2.8)]
    )
    draws = np.random.Generator(np.random.PCG64(2129)).integers(0, 9, size=(10000, 9))
    block_counts = [4096] * 8 + [7]
    original_sums = [8192.0] * 8 + [14.0]
    custom_sums = [math.fsum([2.0 + value / 100] * 4096) for value in range(1, 9)] + [
        math.fsum([2.8] * 7)
    ]
    replicates = []
    for draw in draws:
        denominator = sum(block_counts[int(index)] for index in draw)
        replicates.append(
            math.exp(
                math.fsum(custom_sums[int(i)] for i in draw) / denominator
                - math.fsum(original_sums[int(i)] for i in draw) / denominator
            )
        )
    expected = np.quantile(replicates, [0.025, 0.975], method="linear")
    first = ppl_bootstrap(original, custom)
    assert first["ppl_interval"] == expected.tolist()
    assert first["ppl_ratio"] == math.exp(math.fsum(custom.tolist()) / len(custom) - 2.0)
    assert first["bootstrap_blocks"] == 9
    assert ppl_bootstrap(original, custom) == ppl_bootstrap(original, custom) == first


@pytest.mark.parametrize("ids", [[-1], [True], [2**32], [1.0]])
def test_invalid_token_ids_rejected(ids: list[object]) -> None:
    class InvalidTokenizer:
        def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
            return cast(list[int], ids)

    with pytest.raises(PilotError) as failure:
        audit_wikitext_tokens(InvalidTokenizer(), ["abc"], None)
    assert failure.value.code == ErrorCode.PROTOCOL_INVALID


def test_compare_paired_integer_gain_loss_counts(tmp_path: Path) -> None:
    from quantlab.evaluate import compare_scores

    class PredictionModel(PositionModel):
        def __init__(self, preferred: int) -> None:
            super().__init__()
            self.preferred = preferred

        def forward(self, input_ids: torch.Tensor) -> SimpleNamespace:
            raw = torch.zeros((1, input_ids.shape[1], 16))
            raw[:, :, self.preferred] = 3.0
            return SimpleNamespace(logits=raw)

    items: list[dict[str, object]] = [
        {
            "id": str(index),
            "question": "Why?",
            "choices": {"text": ["a", "b", "c"], "label": ["1", "2", "3"]},
            "answerKey": gold,
        }
        for index, gold in enumerate(["1", "2", "2", "3", "3"])
    ]
    ow = score_wikitext(
        PredictionModel(1), CharacterTokenizer(), ["abcd"], None, tmp_path / "ow", tmp_path
    )
    cw = score_wikitext(
        PredictionModel(2), CharacterTokenizer(), ["abcd"], None, tmp_path / "cw", tmp_path
    )
    oa = score_arc(PredictionModel(1), CharacterTokenizer(), items, tmp_path / "oa", tmp_path)
    ca = score_arc(PredictionModel(2), CharacterTokenizer(), items, tmp_path / "ca", tmp_path)
    result = compare_scores(
        {"wikitext": ow, "arc": oa},
        {"wikitext": cw, "arc": ca},
        {"verification_state": "verified"},
        tmp_path,
    )
    assert (
        result["g"] == 2
        and result["l"] == 1
        and result["n"] == 5
        and result["arc_delta_pp"] == 20.0
    )
    assert cast(int, ca["correct_norm_count"]) - cast(int, oa["correct_norm_count"]) == 1


def test_development_truncates_ids_after_full_tokenization(tmp_path: Path) -> None:
    import struct

    class RecordedTokenizer(CharacterTokenizer):
        def __init__(self) -> None:
            self.texts: list[str] = []

        def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
            self.texts.append(text)
            return super().encode(text, add_special_tokens=add_special_tokens)

    rows = ["a" * 9000, "", "z"]
    tokenizer = RecordedTokenizer()
    model = PositionModel()
    result = score_wikitext(model, tokenizer, rows, 8192, tmp_path / "dev", tmp_path)
    assert tokenizer.texts == ["\n\n".join(rows)]
    assert result["token_count"] == 8193 and result["target_count"] == 8192
    assert result["token_sha256"] == hashlib.sha256(struct.pack("<I", 1) * 8193).hexdigest()
    assert len(np.load(tmp_path / "dev/nll.npy")) == 8192
    assert len(model.inputs) == 16 and model.inputs[-1] == [1] * 2048


@pytest.mark.parametrize("section", ["wikitext", "arc"])
def test_scorers_detect_progress_callback_live_state_mutation(section: str, tmp_path: Path) -> None:
    model = PositionModel()

    def progress(completed: int, expected: int, kind: str) -> None:
        assert kind == section and completed <= expected
        with torch.no_grad():
            model.anchor.add_(1)

    with pytest.raises(PilotError) as caught:
        if section == "wikitext":
            score_wikitext(
                model, CharacterTokenizer(), ["abcd"], None, tmp_path / "wiki", tmp_path, progress
            )
        else:
            score_arc(
                model, CharacterTokenizer(), [arc_item()], tmp_path / "arc", tmp_path, progress
            )
    assert caught.value.code == ErrorCode.INTEGRITY
    if section == "wikitext":
        assert (tmp_path / "wiki/partial-nll.jsonl").exists()
        assert not (tmp_path / "wiki/nll.npy").exists()
    else:
        assert (tmp_path / "arc/items.jsonl").read_bytes().endswith(b"\n")


@pytest.mark.parametrize("choice_count", [3, 5])
def test_arc_joint_merge_with_valid_prefix_and_raw_choice_lengths(
    choice_count: int, tmp_path: Path
) -> None:
    class JointTokenizer:
        def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
            assert not add_special_tokens
            if text.startswith("Question:"):
                # Joint encoding merges the delimiter with a choice without changing context IDs.
                return [1, 2, 3] if text.endswith("Answer:") else [1, 2, 3, 4]
            return [5] * len(text)

    texts = ["é", "e\u0301", "long"] + (["xxxx", "yyyyy"] if choice_count == 5 else [])
    item: dict[str, object] = {
        "id": "joint",
        "question": "Why?",
        "choices": {"text": texts, "label": [str(i) for i in range(choice_count)]},
        "answerKey": "2",
    }
    audit = audit_arc_tokenization(JointTokenizer(), [item])
    assert audit["merge_events"] == choice_count and audit["prefix_mismatch_count"] == 0
    result = score_arc(PositionModel(), JointTokenizer(), [item], tmp_path / "joint", tmp_path)
    row = json.loads((tmp_path / "joint/items.jsonl").read_text(encoding="utf-8"))
    assert result["choice_counts"] == [choice_count]
    assert row["predicted"] == 0 and row["tied_indices"] == list(range(choice_count))
    assert row["predicted_norm"] == choice_count - 1
    assert row["norm_scores"] == [row["raw_scores"][i] / len(text) for i, text in enumerate(texts)]


def test_fp64_derived_sum_overflow_is_numeric_invalid() -> None:
    from quantlab.evaluate import _sum

    with pytest.raises(PilotError) as caught:
        _sum([1e308, 1e308])
    assert caught.value.code == ErrorCode.NUMERIC_INVALID


@pytest.mark.parametrize("section", ["wikitext", "arc"])
@pytest.mark.parametrize("change", ["buffer", "alias", "flag", "attention"])
def test_scorer_boundary_rejects_callback_invariant_changes(
    section: str, change: str, tmp_path: Path
) -> None:
    class ObservableToy(PositionModel):
        positions: torch.Tensor

        def __init__(self) -> None:
            super().__init__()
            self.mirror = self.anchor
            self.config = SimpleNamespace(_attn_implementation="eager")
            self.register_buffer("positions", torch.arange(4), persistent=False)

    model = ObservableToy()
    prior_tf32 = torch.backends.cuda.matmul.allow_tf32

    def callback(completed: int, expected: int, kind: str) -> None:
        assert kind == section and completed <= expected
        if change == "buffer":
            model.positions.add_(1)
        elif change == "alias":
            model.mirror = torch.nn.Parameter(model.anchor.detach().clone())
        elif change == "flag":
            torch.backends.cuda.matmul.allow_tf32 = not prior_tf32
        else:
            model.config._attn_implementation = "sdpa"

    try:
        with pytest.raises(PilotError) as caught:
            if section == "wikitext":
                score_wikitext(
                    model,
                    CharacterTokenizer(),
                    ["abcd"],
                    None,
                    tmp_path / "wiki",
                    tmp_path,
                    callback,
                )
            else:
                score_arc(
                    model, CharacterTokenizer(), [arc_item()], tmp_path / "arc", tmp_path, callback
                )
        assert caught.value.code == ErrorCode.INTEGRITY
        if section == "wikitext":
            assert not (tmp_path / "wiki/nll.npy").exists()
        else:
            assert (tmp_path / "arc/items.jsonl").read_bytes().endswith(b"\n")
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prior_tf32


def test_arc_unicode_separators_scorer_comparison_roundtrip(tmp_path: Path) -> None:
    from quantlab.evaluate import canonical_json, compare_scores

    ids = ["line" + chr(0x2028) + "separator", "paragraph" + chr(0x2029) + "separator"]
    items = [arc_item(index) for index in range(2)]
    for item, item_id in zip(items, ids, strict=True):
        item["id"] = item_id
    scores: list[dict[str, object]] = []
    for name in ("original", "custom"):
        wiki = score_wikitext(
            PositionModel(), CharacterTokenizer(), ["abcd"], None,
            tmp_path / (name + "-wiki"), tmp_path,
        )
        arc = score_arc(
            PositionModel(), CharacterTokenizer(), items, tmp_path / (name + "-arc"), tmp_path,
        )
        raw = (tmp_path / (name + "-arc/items.jsonl")).read_bytes()
        assert raw.count(bytes([10])) == 2 and raw.endswith(bytes([10]))
        records = [json.loads(record.decode("utf-8")) for record in raw.split(bytes([10]))[:-1]]
        assert [record["item_id"] for record in records] == ids
        assert raw == b"".join(canonical_json(record) for record in records)
        assert chr(0x2028).encode("utf-8") in raw and chr(0x2029).encode("utf-8") in raw
        scores.append({"wikitext": wiki, "arc": arc})
    result = compare_scores(scores[0], scores[1], {"verification_state": "verified"}, tmp_path)
    assert result["g"] == result["l"] == 0 and result["n"] == 2
    assert result["arc_delta_pp"] == 0.0 and result["ppl_ratio"] == 1.0


@pytest.mark.parametrize("framing", ["missing_final_lf", "empty_record", "extra_record", "malformed_utf8"])
def test_arc_comparison_rejects_invalid_lf_framing(framing: str, tmp_path: Path) -> None:
    from quantlab.evaluate import compare_scores

    wiki = score_wikitext(
        PositionModel(), CharacterTokenizer(), ["abcd"], None, tmp_path / "wiki", tmp_path,
    )
    arc = score_arc(PositionModel(), CharacterTokenizer(), [arc_item()], tmp_path / "arc", tmp_path)
    raw = (tmp_path / "arc/items.jsonl").read_bytes()
    if framing == "missing_final_lf":
        raw = raw[:-1]
    elif framing == "empty_record":
        raw += bytes([10])
    elif framing == "extra_record":
        raw += raw
    else:
        raw = raw.replace("é".encode(), bytes([255]), 1)
    (tmp_path / "invalid-items.jsonl").write_bytes(raw)
    invalid = dict(arc, items_file="invalid-items.jsonl", items_sha256=hashlib.sha256(raw).hexdigest())
    with pytest.raises(PilotError) as failure:
        compare_scores(
            {"wikitext": wiki, "arc": arc}, {"wikitext": wiki, "arc": invalid},
            {"verification_state": "verified"}, tmp_path,
        )
    expected = ErrorCode.COUNT if framing == "extra_record" else ErrorCode.INTEGRITY
    assert failure.value.code == expected
