"""P10a contract fixtures. All scores and inventories here are synthetic."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from cloudrun import aggregate as A
from cloudrun import arms, inputs, limits, runtime, score, status
from quantlab import PilotError
from quantlab.evaluate import REFERENCE_HASHES, Tokenizer
from quantlab.hf32_contract import PROFILES, Arm
from quantlab.hf32_source import load_input_pins

Record = dict[str, Any]
LITERAL_FINGERPRINT_FIELDS = (
    "device", "flavor", "driver", "torch", "cuda", "cudnn",
    "attention_implementation", "deterministic_flags", "cuda_matmul_allow_tf32",
    "cudnn_allow_tf32", "reference_hashes", "model_dtype", "placement",
)


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def write_json(path: Path, row: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(A.canonical_json(row))


SOURCE_ANCHORS = {
    "qwen3-0.6b": "f721eb5889dbc0af8be196a5129a7c33920c1cfb3f95441f35b4219f915af7eb",
    "qwen3-32b": "c7a84f512f1ecc91632a60d5f59c78088397488357365c010de23adcc3d13966",
}


def validated_anchor(profile: str, arm: str) -> str:
    return SOURCE_ANCHORS[profile] if arm == "original" else digest(arm.encode())


def synthetic_protocol() -> Record:
    audits = json.loads(Path("configs/hf32-input-pins.json").read_bytes())["protocol"]["audits"]
    wiki = audits["wikitext-audit.json"]["fields"]
    arc = audits["arc-audit.json"]["fields"]
    return {"wikitext": {k: wiki[k] for k in ("schema_version", "row_count", "row_order_sha256",
        "joined_text_sha256", "token_count", "target_count", "token_sha256", "max_targets")},
        "arc": {**{k: arc[k] for k in ("schema_version", "n", "tokenization_sha256", "merge_events")},
                "choices_total": 2 * score.FINAL_ITEMS,
                "item_order_sha256": digest(A.canonical_json([f"synthetic-{i}" for i in range(score.FINAL_ITEMS)]))}}


def make_run(root: Path, arm: str, profile: str = "qwen3-0.6b") -> tuple[Path, Path]:
    """Independent synthetic protocol, distinct anchors, scores and storage per arm."""
    selected = PROFILES[profile]
    pins: Record = load_input_pins(selected)
    template = Path(__file__).parent / "launcher/fixtures/score-summary.json"
    row: Record = json.loads(template.read_bytes())
    encoded, scored = root / f"encode-{arm}", root / f"score-{arm}"
    row.update(profile=profile, model_id=selected.model_id, model_revision=selected.revision,
               model_pins_sha256=selected.pins_sha256, config_sha256=pins["config_sha256"],
               arm=arm, mode="final", split="test", max_targets=None,
               n_targets=score.FINAL_TARGETS, n_items=score.FINAL_ITEMS,
               run_id=f"score-{arm}", hf_job_id="synthetic-job",
               input_run_id=f"encode-{arm}", input_manifest_sha256="c" * 64,
               loaded_state_anchor=validated_anchor(profile, arm))
    row["load"] = {"state_sha256_before": validated_anchor(profile, arm), "buffer_hashes": {},
                   "tied_storage_groups": selected.tied_groups()}
    row["provenance"].update(source_sha="1" * 40, archive_sha256="2" * 64,
                             hub_commit_sha="3" * 40, lock_sha256="4" * 64,
                             image_digest="sha256:" + "5" * 64)
    row["fingerprint"] = {
        "device": "synthetic GPU", "flavor": "synthetic", "driver": "1.0",
        "torch": "2.8.0", "cuda": "12.8", "cudnn": 91002,
        "attention_implementation": "eager", "deterministic_flags": dict(score.EXPECTED_FLAGS),
        "cuda_matmul_allow_tf32": False, "cudnn_allow_tf32": False,
        "reference_hashes": dict(REFERENCE_HASHES), "model_dtype": "torch.bfloat16",
        "placement": {"device": "cuda:0", "single_device": True, "device_map": None},
    }
    dataset_pins: Record = inputs.load_dataset_pins()
    row["dataset_pins_sha256"] = inputs.DATASET_PINS_SHA256
    row["datasets"] = {name: {"split": "test", **{
        key: dataset_pins["datasets"][name]["splits"]["test"][key]
        for key in ("nbytes", "sha256")}} for name in inputs.DATASETS}
    protocol: Record = json.loads(Path("configs/hf32-input-pins.json").read_bytes())["protocol"]["audits"]
    wiki = dict(protocol["wikitext-audit.json"]["fields"])
    mean = {"original": 2.0, "magnitude": 2.06, "hqq4": 2.03, "hqq8": 2.005}[arm]
    values = np.full(score.FINAL_TARGETS, mean, dtype=np.float64)
    nll_path = scored / "score/wikitext/nll.npy"
    nll_path.parent.mkdir(parents=True)
    np.save(nll_path, values, allow_pickle=False)
    total = math.fsum(values.tolist())
    wiki.update(nll_file="score/wikitext/nll.npy", nll_sha256=digest(nll_path.read_bytes()),
                total_nll=total, mean_nll=total / len(values), ppl=math.exp(total / len(values)))
    correct = {"original": 1400, "magnitude": 1380, "hqq4": 1340, "hqq8": 1395}[arm]
    records = [{"item_id": f"synthetic-{i}", "gold_choice": 0, "choice_labels": ["A", "B"],
                "raw_scores": [1.0, 0.0], "norm_scores": [1.0, 0.0] if i < correct else [0.0, 1.0],
                "predicted": 0, "predicted_norm": int(i >= correct), "correct": True, "correct_norm": i < correct,
                "tied_indices": [0], "tied_norm_indices": [int(i >= correct)]} for i in range(score.FINAL_ITEMS)]
    items_path = scored / "score/arc/items.jsonl"
    items_path.parent.mkdir(parents=True)
    items_path.write_bytes(b"".join(A.canonical_json(item) for item in records))
    arc = dict(protocol["arc-audit.json"]["fields"])
    arc.update(n=score.FINAL_ITEMS, item_order_sha256=digest(A.canonical_json(
        [r["item_id"] for r in records])), choice_counts=[2] * score.FINAL_ITEMS,
        choices_total=2 * score.FINAL_ITEMS, items_file="score/arc/items.jsonl",
        items_sha256=digest(items_path.read_bytes()), correct_count=score.FINAL_ITEMS,
        correct_norm_count=correct, acc=1.0, acc_norm=correct / score.FINAL_ITEMS)
    row.update(wikitext=wiki, arc=arc, ppl=wiki["ppl"], acc=1.0, acc_norm=correct / score.FINAL_ITEMS,
               correct_count=score.FINAL_ITEMS, correct_norm_count=correct)
    row["nll"] = {"path": wiki["nll_file"], "sha256": wiki["nll_sha256"], "dtype": "<f8",
                  "count": score.FINAL_TARGETS, "nbytes": nll_path.stat().st_size}
    row["items"] = {"path": arc["items_file"], "sha256": arc["items_sha256"], "dtype": "jsonl",
                    "count": score.FINAL_ITEMS, "nbytes": items_path.stat().st_size}
    write_json(scored / arms.SCORE_SUMMARY, row)
    files = [{key: f[key] for key in ("path", "nbytes", "sha256")}
             for f in pins["files"] if f["path"].endswith(".safetensors") or f["path"] in A.ASSET_NAMES]
    target_elements = sum(t.numel for t in selected.tensor_specs().values() if t.role is not None)
    payload = target_elements * {"original": 64, "magnitude": 32, "hqq4": 20, "hqq8": 33}[arm] // 32
    if arm != "original":
        files = [f for f in files if f["path"] in A.ASSET_NAMES]
        count = 707 if profile == "qwen3-32b" else 1
        files += [{"path": f"tensors/{i:03d}.safetensors", "nbytes": payload // count + int(i < payload % count), "sha256": "b" * 64} for i in range(count)]
        files += [
                  {"path": "hf32_decoder.py", "nbytes": 100, "sha256": "d" * 64},
                  {"path": "manifest.json", "nbytes": 100, "sha256": "c" * 64}]
    if arm == "original" and profile == "qwen3-32b":
        files = [{key: f[key] for key in ("path", "nbytes", "sha256")} for f in pins["files"]]
        for file in files:
            if file["sha256"] is None:
                file["sha256"] = "e" * 64
    validation = {"format": "cloudrun-validation-summary-v1", "arm": arm, "profile": profile,
                  "mode": "final", "model_revision": selected.revision,
                  "run_id": f"encode-{arm}", "hf_job_id": None,
                  "source_anchor": SOURCE_ANCHORS[profile], "validated_anchor": validated_anchor(profile, arm),
                  "manifest_sha256": "c" * 64, "manifest_nbytes": 100,
                  "files_root": "model" if arm == "original" else "package",
                  "files": files, "package_bytes": sum(f["nbytes"] for f in files),
                  "stream_bytes": {"target_payload_bytes": payload, "target_elements": target_elements},
                  "provenance": copy.deepcopy(row["provenance"])}
    write_json(encoded / arms.VALIDATION_SUMMARY, validation)
    return encoded, scored


@pytest.fixture
def runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    result = [p for arm in arms.ARMS for p in make_run(tmp_path, arm)]
    monkeypatch.setattr(A, "protocol_pins", synthetic_protocol)
    monkeypatch.setenv("CLOUDRUN_SOURCE_SHA", "6" * 40)
    monkeypatch.setenv("CLOUDRUN_ARCHIVE_SHA256", "9" * 64)
    return result


def edit_score(runs: list[Path], arm: str, change: Any) -> None:
    path = next(p / arms.SCORE_SUMMARY for p in runs if p.name == f"score-{arm}")
    row = json.loads(path.read_bytes())
    change(row)
    write_json(path, row)


def body(runs: list[Path]) -> Record:
    return cast(Record, A.aggregate(runs)["body"])


def test_fingerprint_constant_and_allowed_model_differences_are_literal() -> None:
    assert score.FINGERPRINT_FIELDS == LITERAL_FINGERPRINT_FIELDS, "frozen fingerprint fields"
    assert A.fingerprint_fields() == LITERAL_FINGERPRINT_FIELDS
    assert A.ALLOWED_MODEL_DIFFERENCES == ("arm", "model_id", "model_revision"), "allowed model differences"


def test_p5_summary_writer_emits_exact_fingerprint_keys(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    model = torch.nn.Linear(2, 2).to(dtype=torch.bfloat16)
    model.config = type("Config", (), {"_attn_implementation": "eager"})()
    monkeypatch.setattr(score, "_deterministic_flags", lambda: dict(score.EXPECTED_FLAGS))
    monkeypatch.setattr(runtime, "_driver_version", lambda: None)
    monkeypatch.setattr(score, "_references", lambda **kwargs: dict(REFERENCE_HASHES))
    fingerprint = score.runtime_fingerprint(model, "cpu", None, tmp_path)
    assert tuple(fingerprint) == LITERAL_FINGERPRINT_FIELDS
    _, scored = make_run(tmp_path / "writer", "original")
    base = json.loads((scored / arms.SCORE_SUMMARY).read_bytes())
    selected = PROFILES["qwen3-0.6b"]
    request = score.ScoreRequest(arm=Arm.ORIGINAL, profile=selected, mode="final",
        allow_test=selected.name, model_dir=tmp_path, data_layout="hub", data_roots={},
        reference_root=tmp_path, out=scored, device="cpu")
    prepared = score.Prepared(split="test", max_targets=None, rows=[], items=[],
        tokenizer=cast(Tokenizer, None), config_sha256=base["config_sha256"],
        dataset_files=inputs.dataset_files(inputs.load_dataset_pins(), {name: tmp_path for name in inputs.DATASETS}, "hub", "test"),
        audits={name: {} for name in score.AUDIT_NAMES})
    load = {**base["load"], "state_sha256_after": base["loaded_state_anchor"]}
    provenance = status.Provenance(**base["provenance"])
    for bucket, expected in A.protocol_pins().items():
        base[bucket].update(expected)
    summary = score._summary(request, provenance, prepared, load, fingerprint, fingerprint,
                             base["wikitext"], base["arc"])
    path = scored / "emitted-summary.json"
    score.write_record(path, summary, scored)
    assert set(json.loads(path.read_bytes())["fingerprint"]) == set(LITERAL_FINGERPRINT_FIELDS)
    A.check_score_metadata(summary)


@pytest.mark.parametrize("field", score.FINGERPRINT_FIELDS)
def test_each_fingerprint_difference_refuses(runs: list[Path], field: str) -> None:
    edit_score(runs, "magnitude", lambda r: r["fingerprint"].update({field: "different"}))
    with pytest.raises(A.AggregateRefused, match="fingerprint"):
        body(runs)


@pytest.mark.parametrize("field,value", [
    ("cudnn", 91002.0), ("cuda_matmul_allow_tf32", 0), ("cudnn_allow_tf32", 0),
    ("placement", {"device": "cuda:0", "single_device": 1, "device_map": None}),
])
def test_fingerprint_json_type_difference_refuses(runs: list[Path], field: str, value: object) -> None:
    edit_score(runs, "magnitude", lambda r: r["fingerprint"].update({field: value}))
    with pytest.raises(A.AggregateRefused, match="fingerprint"):
        body(runs)


def test_archive_identity_accepts_distinct_source_commits_with_equal_job_bytes(runs: list[Path]) -> None:
    # PLAN.md "Three identities": code revision for comparison means archive hash.
    # A scripts-only commit can change source SHA without changing a job byte.
    edit_score(runs, "magnitude", lambda r: r["provenance"].update(source_sha="7" * 40))
    result = A.aggregate(runs)
    assert result["body"]["score_revision"] == "2" * 64
    assert result["body"] == A.aggregate(list(reversed(runs)))["body"]
    assert {r["source_sha"] for r in result["provenance"]["provenance_runs"]
            if "source_sha" in r} == {"1" * 40, "7" * 40}


@pytest.mark.parametrize("field", ["archive_sha256", "lock_sha256", "image_digest"])
def test_mixed_revision_lock_image_and_retag_refuse(runs: list[Path], field: str) -> None:
    value = "7" * (40 if field == "source_sha" else 64)
    if field == "image_digest":
        value = "sha256:" + value
    edit_score(runs, "magnitude", lambda r: r["provenance"].update({field: value}))
    with pytest.raises(A.AggregateRefused, match="revision|identity"):
        body(runs)


def test_dev_summary_refuses(runs: list[Path]) -> None:
    edit_score(runs, "magnitude", lambda r: r.update(mode="dev"))
    with pytest.raises(A.AggregateRefused, match="final"):
        body(runs)


def test_duplicate_run_id_refuses(runs: list[Path]) -> None:
    edit_score(runs, "magnitude", lambda r: r.update(run_id="score-original"))
    with pytest.raises(A.AggregateRefused, match="duplicate.*run"):
        body(runs)


def test_duplicate_scale_arm_refuses(runs: list[Path], tmp_path: Path) -> None:
    import shutil

    extra = tmp_path / "repeat"
    shutil.copytree(runs[1], extra)
    row = json.loads((extra / arms.SCORE_SUMMARY).read_bytes())
    row["run_id"] = "repeat-original"
    write_json(extra / arms.SCORE_SUMMARY, row)
    with pytest.raises(A.AggregateRefused, match="exactly one"):
        body([*runs, extra])


@pytest.mark.parametrize("field", ["loaded_state_anchor", "input_manifest_sha256", "input_run_id"])
def test_join_mismatch_is_incomplete(runs: list[Path], field: str) -> None:
    edit_score(runs, "magnitude", lambda r: r.update({field: "8" * 64}))
    row = body(runs)["scales"]["qwen3-0.6b"]["arms"]["magnitude"]
    assert row["classification"] == limits.INCOMPLETE, "mismatched binding incomplete"
    assert row["binding_state"] != "bound"
    assert "ppl" not in row


def test_missing_arm_is_incomplete(runs: list[Path]) -> None:
    result = body([p for p in runs if p.name != "score-magnitude"])
    assert result["scales"]["qwen3-0.6b"]["arms"]["magnitude"]["classification"] == "INCOMPLETE", "missing arm incomplete"
    assert all(r["classification"] == "INCOMPLETE"
               for r in result["scales"]["qwen3-32b"]["arms"].values())


@pytest.mark.parametrize("field", ["format", "mode", "profile", "arm", "model_revision"])
def test_join_validation_identity_mismatch_is_incomplete(runs: list[Path], field: str) -> None:
    path = next(p / arms.VALIDATION_SUMMARY for p in runs if p.name == "encode-magnitude")
    row = json.loads(path.read_bytes())
    row[field] = "different"
    write_json(path, row)
    assert body(runs)["scales"]["qwen3-0.6b"]["arms"]["magnitude"]["classification"] == "INCOMPLETE", "validation identity binding"


def test_duplicate_validation_run_id_refuses(runs: list[Path]) -> None:
    path = next(p / arms.VALIDATION_SUMMARY for p in runs if p.name == "encode-magnitude")
    row = json.loads(path.read_bytes())
    row["run_id"] = "encode-original"
    write_json(path, row)
    with pytest.raises(A.AggregateRefused, match="duplicate.*validation"):
        body(runs)


def test_missing_validation_keeps_score_incomplete(runs: list[Path]) -> None:
    result = body([p for p in runs if p.name != "encode-magnitude"])
    row = result["scales"]["qwen3-0.6b"]["arms"]["magnitude"]
    assert row == {"classification": "INCOMPLETE", "binding_state": "missing validation"}, "missing validation binding"


def test_null_binding_refuses_on_06b_original(runs: list[Path]) -> None:
    edit_score(runs, "original", lambda r: r.update(input_run_id=None, input_manifest_sha256=None))
    with pytest.raises(A.AggregateRefused, match="null binding"):
        body(runs)


def test_score_only_32b_original_is_unbound_by_design(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, runs: list[Path]) -> None:
    _, scored = make_run(tmp_path / "large", "original", "qwen3-32b")
    row = json.loads((scored / arms.SCORE_SUMMARY).read_bytes())
    row.update(input_run_id=None, input_manifest_sha256=None)
    write_json(scored / arms.SCORE_SUMMARY, row)
    result = body([scored])["scales"]["qwen3-32b"]["arms"]["original"]
    assert result["binding_state"] == "unbound by design", "score-only Original binding"
    assert result["classification"] != "INCOMPLETE"
    assert result["package_bytes"] > 0
    row["load"]["state_sha256_before"] = "9" * 64
    write_json(scored / arms.SCORE_SUMMARY, row)
    with pytest.raises(A.AggregateRefused, match="source anchor"):
        body([scored])


def test_alias_counted_twice_refuses(runs: list[Path]) -> None:
    edit_score(runs, "original", lambda r: r["load"]["tied_storage_groups"].append(
        ["lm_head.weight", "model.embed_tokens.weight"]))
    with pytest.raises(A.AggregateRefused, match="alias"):
        body(runs)


def test_inventory_duplicate_path_refuses(runs: list[Path]) -> None:
    path = next(p / arms.VALIDATION_SUMMARY for p in runs if p.name == "encode-magnitude")
    row = json.loads(path.read_bytes())
    row["files"].append(row["files"][0])
    row["package_bytes"] += row["files"][0]["nbytes"]
    write_json(path, row)
    with pytest.raises(A.AggregateRefused, match="inventory"):
        body(runs)


def test_truncated_nll_refuses(runs: list[Path]) -> None:
    path = runs[1] / "score/wikitext/nll.npy"
    path.write_bytes(path.read_bytes()[:-8])
    with pytest.raises(A.AggregateRefused, match="evidence"):
        body(runs)


def test_ppl_recompute_is_full_float(runs: list[Path]) -> None:
    edit_score(runs, "original", lambda r: r.update(ppl=math.nextafter(r["ppl"], math.inf)))
    with pytest.raises(A.AggregateRefused, match="PPL.*recompute"):
        body(runs)


def test_arc_predictions_are_recomputed(runs: list[Path]) -> None:
    path = runs[1] / "score/arc/items.jsonl"
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    rows[0]["predicted_norm"] = 1
    raw = b"".join(A.canonical_json(row) for row in rows)
    path.write_bytes(raw)
    edit_score(runs, "original", lambda r: (r["items"].update(sha256=digest(raw)),
               r["arc"].update(items_sha256=digest(raw))))
    with pytest.raises(PilotError):
        body(runs)


@pytest.mark.parametrize("field", ["n_targets", "n_items", "model_id", "model_revision", "model_pins_sha256", "dataset_pins_sha256", "config_sha256"])
def test_final_counts_and_pins_refuse(runs: list[Path], field: str) -> None:
    edit_score(runs, "original", lambda r: r.update({field: 1 if field.startswith("n_") else "bad"}))
    with pytest.raises(A.AggregateRefused, match="count|pin"):
        A.check_score_metadata(json.loads((runs[1] / arms.SCORE_SUMMARY).read_bytes()))


@pytest.mark.parametrize("ratio,delta,n,arm_bytes,label", [
    (1.05, -47, 2376, 99, "WITHIN"), (1.0500000000000002, -47, 2376, 99, "OUTSIDE"),
    (1.0, -48, 2376, 99, "OUTSIDE"), (1.0, -50, 2500, 99, "WITHIN"),
    (1.0, 0, 2376, 100, "OUTSIDE"),
])
def test_inclusive_boundaries_and_integer_margins(ratio: float, delta: int, n: int, arm_bytes: int, label: str) -> None:
    row = A.classification(limits.ArmResult(ratio, 1000 + delta, arm_bytes),
                           limits.ArmResult(1.0, 1000, 100), n)
    assert row["classification"] == label, "inclusive classification boundary"
    assert row["arc_margin_numerator"] == delta * 100 - limits.ARC_CHANGE_MIN_PP * n
    assert row["reduction_bytes"] == 100 - arm_bytes
    assert row["ppl_margin"] == limits.PPL_RATIO_MAX - ratio


def test_storage_denominators_and_decoder_hashes(runs: list[Path]) -> None:
    rows = body(runs)["scales"]["qwen3-0.6b"]["arms"]
    physical = sum(t.numel for t in PROFILES["qwen3-0.6b"].tensor_specs().values())
    alias = PROFILES["qwen3-0.6b"].tensor_specs()["lm_head.weight"].numel
    assert rows["original"]["unique_parameters"] == physical - alias, "unique parameter denominator"
    assert rows["original"]["package_bytes"] == 1519182365
    assert rows["magnitude"]["bits_per_target_weight"] == 8.0
    assert rows["magnitude"]["package_bits_per_parameter"] == 8 * rows["magnitude"]["package_bytes"] / (physical - alias)
    assert rows["magnitude"]["decoder_file_hashes"] == [{"path": "hf32_decoder.py", "sha256": "d" * 64}]


@pytest.mark.parametrize("hqq8_bits,matched", [(7.5, True), (math.nextafter(7.5, -math.inf), False)])
def test_storage_match_boundary(hqq8_bits: float, matched: bool) -> None:
    assert A.matched_storage(8.0, hqq8_bits)["storage_matched"] is matched, "storage match boundary"


@pytest.mark.parametrize("ratio,delta,plausible", [(1.02, -25, True), (1.0200000000000002, -25, False), (1.0, -26, False)])
def test_hqq8_plausibility_boundaries(ratio: float, delta: int, plausible: bool) -> None:
    assert limits.hqq8_plausibility(ratio, 1.0, 1000 + delta, 1000, 2500).plausible is plausible, "HQQ8 inclusive bounds"


def test_hqq8_breach_keeps_values_and_other_arms(runs: list[Path], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(limits, "hqq8_plausibility", lambda *args: limits.Plausibility(False, 2.0, False, True))
    result = body(runs)["scales"]["qwen3-0.6b"]["arms"]
    assert result["hqq8"]["plausibility"]["plausible"] is False, "HQQ8 values must survive breach"
    assert result["hqq8"]["ppl"] > 0 and result["magnitude"]["classification"] == "OUTSIDE"
    text = capsys.readouterr().out
    assert "HQQ8 plausibility breach" in text and "ratio=2.0" in text and "delta_count=-5" in text and "n=2376" in text


def test_body_is_deterministic_and_provenance_is_unhashed(runs: list[Path], tmp_path: Path) -> None:
    first = A.aggregate(runs, run_id="aggregate-1")
    second = A.aggregate(list(reversed(runs)), run_id="aggregate-2")
    assert first["body"] == second["body"], "deterministic body"
    assert first["sha256"] == digest(A.canonical_json(first["body"])) == second["sha256"]
    # Integration requires a fresh aggregate job to reproduce the whole file.
    # The job's own ID is in its ledger; input run IDs remain in provenance.
    assert A.canonical_json(first) == A.canonical_json(second), "whole-file replay"
    edit_score(runs, "original", lambda r: r.update(hf_job_id="another-synthetic-job"))
    third = A.aggregate(runs, run_id="aggregate-3")
    assert first["body"] == third["body"]
    assert first["provenance"] != third["provenance"]
    text = A.canonical_json(first["body"]).decode()
    assert '"run_id"' not in text and '"hf_job_id"' not in text and '"utc"' not in text
    assert first["body"]["source_sha"] == "6" * 40, "aggregate source revision"
    assert first["body"]["score_revision"] == "2" * 64
    out = tmp_path / "aggregate.json"
    A.write_aggregate(out, first)
    assert json.loads(out.read_bytes()) == first
    with pytest.raises(FileExistsError):
        A.write_aggregate(out, first)


def test_compare_scores_receives_joined_inventories(runs: list[Path], monkeypatch: pytest.MonkeyPatch) -> None:
    from quantlab import evaluate

    real = evaluate.compare_scores
    observed: list[Record] = []

    def compare(original: Record, custom: Record, sizes: Record, root: Path) -> Record:
        observed.append(sizes)
        return real(original, custom, sizes, root)

    monkeypatch.setattr(evaluate, "compare_scores", compare)
    result = body(runs)["scales"]["qwen3-0.6b"]["arms"]
    assert len(observed) == 3
    assert all(r["verification_state"] == "verified" and r["original"]["package_bytes"] == result["original"]["package_bytes"] for r in observed), "joined comparison inventory"
    assert result["magnitude"]["comparisons"]["ppl_interval"] == [float(format(math.exp(0.06), ".12g"))] * 2


def test_full_aggregate_writer_output_passes_real_pull(runs: list[Path], tmp_path: Path) -> None:
    from cloudrun.launcher import pull

    out = tmp_path / "aggregate.json"
    A.write_aggregate(out, A.aggregate(runs))
    pull.validate_bytes("aggregate.json", out.read_bytes())
    text = out.read_text(encoding="utf-8")
    for key in ("raw_scores", "norm_scores", "choice_counts", "per_item_predictions", "nll_file", "items_file"):
        assert f'"{key}"' not in text


def test_driver_drift_requires_two_bit_identical_32b_originals(runs: list[Path], tmp_path: Path) -> None:
    import shutil

    encoded, scored = make_run(tmp_path / "large", "original", "qwen3-32b")
    repeat = tmp_path / "driver-repeat"
    shutil.copytree(scored, repeat)
    row = json.loads((repeat / arms.SCORE_SUMMARY).read_bytes())
    row["run_id"] = "driver-repeat"
    row["fingerprint"]["driver"] = "2.0"
    write_json(repeat / arms.SCORE_SUMMARY, row)
    result = body([encoded, scored, repeat])["scales"]["qwen3-32b"]
    assert result["driver_drift"] is True
    assert result["drivers"] == [{"driver": "1.0"}, {"driver": "2.0"}]
    row["nll"]["sha256"] = "0" * 64
    write_json(repeat / arms.SCORE_SUMMARY, row)
    with pytest.raises(A.AggregateRefused):
        body([encoded, scored, repeat])


@pytest.mark.parametrize("fault", ["same_driver", "other_fingerprint", "nll_hash", "items_hash"])
def test_32b_original_duplicate_refuses_without_content_proof(runs: list[Path], tmp_path: Path, fault: str) -> None:
    import shutil

    encoded, scored = make_run(tmp_path / "large", "original", "qwen3-32b")
    repeat = tmp_path / "driver-repeat"
    shutil.copytree(scored, repeat)
    row = json.loads((repeat / arms.SCORE_SUMMARY).read_bytes())
    row["run_id"] = "driver-repeat"
    row["fingerprint"]["driver"] = "2.0"
    if fault == "same_driver":
        row["fingerprint"]["driver"] = "1.0"
    elif fault == "other_fingerprint":
        row["fingerprint"]["cudnn"] += 1
    elif fault == "nll_hash":
        path = repeat / row["nll"]["path"]
        values = np.load(path, allow_pickle=False)
        values[0] += 0.5
        np.save(path, values, allow_pickle=False)
        total = math.fsum(values.tolist())
        ppl = math.exp(total / len(values))
        row["ppl"] = ppl
        row["wikitext"].update(total_nll=total, mean_nll=total / len(values), ppl=ppl,
                                nll_sha256=digest(path.read_bytes()))
        row["nll"].update(sha256=digest(path.read_bytes()), nbytes=path.stat().st_size)
    else:
        path = repeat / row["items"]["path"]
        records = [json.loads(line) for line in path.read_bytes().splitlines()]
        records[0].update(raw_scores=[0.0, 1.0], norm_scores=[0.0, 1.0],
                          predicted=1, predicted_norm=1, correct=False, correct_norm=False,
                          tied_indices=[1], tied_norm_indices=[1])
        path.write_bytes(b"".join(A.canonical_json(r) for r in records))
        for field in ("correct_count", "correct_norm_count"):
            row[field] -= 1
            row["arc"][field] -= 1
        row["acc"] = row["arc"]["acc"] = row["correct_count"] / row["n_items"]
        row["acc_norm"] = row["arc"]["acc_norm"] = row["correct_norm_count"] / row["n_items"]
        row["arc"]["items_sha256"] = digest(path.read_bytes())
        row["items"].update(sha256=digest(path.read_bytes()), nbytes=path.stat().st_size)
    write_json(repeat / arms.SCORE_SUMMARY, row)
    with pytest.raises(A.AggregateRefused, match="exactly one"):
        body([encoded, scored, repeat])


def test_32b_driver_difference_needs_original_proof(runs: list[Path], tmp_path: Path) -> None:
    inputs32 = [p for arm in ("original", "magnitude") for p in make_run(tmp_path / "large", arm, "qwen3-32b")]
    edit_score(inputs32, "magnitude", lambda r: r["fingerprint"].update(driver="2.0"))
    with pytest.raises(A.AggregateRefused, match="fingerprint"):
        body(inputs32)


def test_driver_exception_only_ignores_driver_and_records_each_arm(runs: list[Path], tmp_path: Path) -> None:
    import shutil

    inputs32 = [p for arm in ("original", "magnitude") for p in make_run(tmp_path / "large", arm, "qwen3-32b")]
    repeat = tmp_path / "driver-repeat"
    shutil.copytree(inputs32[1], repeat)
    row = json.loads((repeat / arms.SCORE_SUMMARY).read_bytes())
    row["run_id"] = "driver-repeat"
    row["fingerprint"]["driver"] = "2.0"
    write_json(repeat / arms.SCORE_SUMMARY, row)
    edit_score(inputs32, "magnitude", lambda r: r["fingerprint"].update(driver="2.0"))
    result = body([*inputs32, repeat])["scales"]["qwen3-32b"]
    assert result["arms"]["magnitude"]["driver"] == "2.0"
    edit_score(inputs32, "magnitude", lambda r: r["fingerprint"].update(torch="other"))
    with pytest.raises(A.AggregateRefused, match="fingerprint"):
        body([*inputs32, repeat])


@pytest.mark.parametrize("fault", ["before", "both", "half_binding", "missing_validation"])
def test_every_driver_probe_must_have_its_original_source_binding(runs: list[Path], tmp_path: Path, fault: str) -> None:
    import shutil

    _, scored = make_run(tmp_path / "large", "original", "qwen3-32b")
    first = json.loads((scored / arms.SCORE_SUMMARY).read_bytes())
    first.update(input_run_id=None, input_manifest_sha256=None)
    write_json(scored / arms.SCORE_SUMMARY, first)
    repeat = tmp_path / "driver-repeat"
    shutil.copytree(scored, repeat)
    row = copy.deepcopy(first)
    row["run_id"] = "driver-repeat"
    row["fingerprint"]["driver"] = "2.0"
    write_json(repeat / arms.SCORE_SUMMARY, row)
    assert body([scored, repeat])["scales"]["qwen3-32b"]["driver_drift"] is True
    if fault == "half_binding":
        row["input_manifest_sha256"] = "c" * 64
    elif fault == "missing_validation":
        row.update(input_run_id="missing", input_manifest_sha256="c" * 64)
    else:
        row["load"]["state_sha256_before"] = "b" * 64
        if fault == "both":
            row["loaded_state_anchor"] = "b" * 64
    write_json(repeat / arms.SCORE_SUMMARY, row)
    with pytest.raises(A.AggregateRefused):
        body([scored, repeat])


def test_revision_requires_environment_or_archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CLOUDRUN_SOURCE_SHA", raising=False)
    monkeypatch.delenv("CLOUDRUN_ARCHIVE_SHA256", raising=False)
    with pytest.raises(A.AggregateRefused, match="revision"):
        A.own_revision(tmp_path)
    write_json(tmp_path / "ARCHIVE.json", {"source_sha": "1" * 40, "archive_sha256": "2" * 64})
    assert A.own_revision(tmp_path) == {"source_sha": "1" * 40, "aggregate_revision": "2" * 64}


def test_archived_06b_limit_arithmetic_on_archived_rows() -> None:
    root = os.environ.get("QUANTLAB_ARTIFACTS_ROOT")
    if root is None:
        pytest.skip("needs archived 0.6B source records through QUANTLAB_ARTIFACTS_ROOT")
    archive = Path(root).parent / ".review/magnitude-pilot/phase-c/independent-aggregate.json"
    if not archive.is_file():
        pytest.skip("needs archived independent 0.6B aggregate beside QUANTLAB_ARTIFACTS_ROOT")
    rows = json.loads(archive.read_bytes())["rows"]
    original = rows["original"]
    baseline = limits.ArmResult(original["ppl"], original["arc_correct"], original["complete_bytes"])
    for arm, expected in (("magnitude-uniform3-fit10", 28.7037), ("hqq4", 42.53)):
        row = rows[arm]
        classified = A.classification(limits.ArmResult(row["ppl"], row["arc_correct"], row["complete_bytes"]), baseline, row["arc_n"])
        assert classified["classification"] == "OUTSIDE"
        reduction = 100 * classified["reduction_bytes"] / original["complete_bytes"]
        assert round(reduction, 4 if arm.startswith("magnitude") else 2) == expected
        if arm.startswith("magnitude"):
            assert round(classified["ppl_ratio"], 4) == 1.0579


def test_archived_l2_regression_when_prd_is_available() -> None:
    root = os.environ.get("QUANTLAB_PRD_ROOT")
    if root is None:
        pytest.skip("needs real P8b records under QUANTLAB_PRD_ROOT; synthetic gates do not require them")
    record = Path(root) / "cloud32-v2/.evidence/p8b/step8-d11-result.json"
    if not record.is_file():
        pytest.skip("needs real P8b step8-d11-result.json under QUANTLAB_PRD_ROOT")
    result = json.loads(record.read_bytes())
    assert result["deltas"]["magnitude"]["class_on_ppl_and_arc_l2"] == "OUTSIDE"
    assert round(result["deltas"]["magnitude"]["ppl_ratio_l1"], 4) == 1.0579
    assert result["deltas"]["hqq4"]["class_on_ppl_and_arc_l2"] == "OUTSIDE"


def edit_validation(runs: list[Path], arm: str, change: Any) -> None:
    path = next(p / arms.VALIDATION_SUMMARY for p in runs if p.name == f"encode-{arm}")
    row = json.loads(path.read_bytes())
    change(row)
    write_json(path, row)


def test_distinct_arm_wiring_and_original_class(runs: list[Path]) -> None:
    rows = body(runs)["scales"]["qwen3-0.6b"]["arms"]
    original = rows["original"]
    assert original["classification"] == "OUTSIDE", "Original keeps frozen class"
    for arm, mean, correct, label in (("magnitude", 2.06, 1380, "OUTSIDE"), ("hqq4", 2.03, 1340, "OUTSIDE"), ("hqq8", 2.005, 1395, "WITHIN")):
        row = rows[arm]
        assert row.get("binding_state") == "bound", "distinct source and validated anchor join"
        total = math.fsum([mean] * score.FINAL_TARGETS)
        ratio = math.exp(total / score.FINAL_TARGETS) / math.exp(2.0)
        delta = correct - 1400
        expected_bytes = sum(f["nbytes"] for f in json.loads(next(p / arms.VALIDATION_SUMMARY for p in runs if p.name == f"encode-{arm}").read_bytes())["files"])
        reduction = 1519182365 - expected_bytes
        assert row["ppl_ratio"] == ratio, "classification argument order / PPL ratio"
        assert row["arc_delta_count"] == delta, "normalized count wiring"
        assert row["package_bytes"] == expected_bytes
        assert row["reduction_bytes"] == reduction, "reduction argument order"
        assert row["reduction_percent"] == 100 * reduction / 1519182365, "reduction denominator"
        assert row["classification"] == label
        assert row["ppl_margin"] == 1.05 - ratio
        assert row["arc_margin_numerator"] == delta * 100 + 2 * 2376
        assert row["arc_margin_pp"] == (delta * 100 + 2 * 2376) / 2376
        if arm == "hqq8":
            assert row["plausibility"]["ppl_ratio"] == ratio, "plausibility argument order"
    assert len({r["package_bytes"] for r in rows.values()}) == 4, "per-arm storage fixtures must differ"


@pytest.mark.parametrize("field", ["source_anchor", "manifest_file_hash", "manifest_file_bytes", "archive_sha256", "lock_sha256", "image_digest"])
def test_validation_evidence_binding(runs: list[Path], field: str) -> None:
    def change(v: Record) -> None:
        if field == "source_anchor":
            v[field] = "8" * 64
        elif field.startswith("manifest_file"):
            entry = next(f for f in v["files"] if f["path"] == "manifest.json")
            entry["sha256" if field.endswith("hash") else "nbytes"] = "8" * 64 if field.endswith("hash") else 101
            v["package_bytes"] = sum(f["nbytes"] for f in v["files"])
        else:
            v["provenance"][field] = "8" * 64
    edit_validation(runs, "magnitude", change)
    row = body(runs)["scales"]["qwen3-0.6b"]["arms"]["magnitude"]
    assert row == {"classification": "INCOMPLETE", "binding_state": "binding mismatch"}, field


@pytest.mark.parametrize("field", ["source_anchor", "validated_anchor", "files", "provenance", "manifest_nbytes"])
def test_missing_validation_field_refuses(runs: list[Path], field: str) -> None:
    edit_validation(runs, "magnitude", lambda v: v.pop(field))
    with pytest.raises(A.AggregateRefused, match="validation.*required"):
        body(runs)


@pytest.mark.parametrize("path", ["hf32_decoder.py", "vendor/hqq/file.dat"])
def test_null_code_hash_refuses(runs: list[Path], path: str) -> None:
    def change(v: Record) -> None:
        v["files"].append({"path": path, "nbytes": 0, "sha256": None}) if path.startswith("vendor/") else next(f for f in v["files"] if f["path"] == path).update(sha256=None)
    edit_validation(runs, "magnitude", change)
    with pytest.raises(A.AggregateRefused, match="code.*hash"):
        body(runs)


def test_validation_summary_hashes_and_absent_job_ids(runs: list[Path]) -> None:
    provenance = A.aggregate(runs)["provenance"]["provenance_runs"]
    for root in runs[::2]:
        v = json.loads((root / arms.VALIDATION_SUMMARY).read_bytes())
        row = next(r for r in provenance if r["run_id"] == v["run_id"])
        assert row["sha256"] == digest((root / arms.VALIDATION_SUMMARY).read_bytes()), "validation file hash"
        assert "hf_job_id" not in row, "null job ids omitted"


def test_empty_input_directory_refuses(runs: list[Path], tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(A.AggregateRefused, match="neither.*summary"):
        body([*runs, empty])


def test_job_requires_archive_revision_local_diagnostic_allows_none(runs: list[Path], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CLOUDRUN_ARCHIVE_SHA256")
    assert A.aggregate(runs)["body"]["aggregate_revision"] is None
    with pytest.raises(A.AggregateRefused, match="run-id.*aggregate_revision"):
        A.aggregate(runs, run_id="aggregate-job")


@pytest.mark.parametrize("field,value", [("deterministic_flags", {}), ("cuda_matmul_allow_tf32", True), ("cudnn_allow_tf32", True), ("attention_implementation", "sdpa"), ("model_dtype", "torch.float32")])
def test_protocol_runtime_values_refuse_even_when_all_arms_match(runs: list[Path], field: str, value: object) -> None:
    for arm in arms.ARMS:
        edit_score(runs, arm, lambda r: r["fingerprint"].update({field: value}))
    with pytest.raises(A.AggregateRefused, match="fingerprint.*protocol"):
        body(runs)


@pytest.mark.parametrize("field", ["attention_implementation", "cuda", "cudnn", "cuda_matmul_allow_tf32", "cudnn_allow_tf32", "deterministic_flags", "model_dtype", "reference_hashes", "torch"])
def test_cross_scale_protocol_equality(runs: list[Path], tmp_path: Path, field: str) -> None:
    _, scored = make_run(tmp_path / "large", "original", "qwen3-32b")
    row = json.loads((scored / arms.SCORE_SUMMARY).read_bytes())
    row.update(input_run_id=None, input_manifest_sha256=None, run_id="large-original")
    row["fingerprint"][field] = "different"
    scores = [A.Score(p, json.loads((p / arms.SCORE_SUMMARY).read_bytes())) for p in [*runs[1::2], scored]]
    scores[-1].summary.update(row)
    with pytest.raises(A.AggregateRefused, match="across scales.*" + field):
        A.check_identity(scores)


@pytest.mark.parametrize("field", ["protocol", "datasets", "split", "max_targets", "format"])
def test_protocol_and_summary_shape_pins(runs: list[Path], field: str) -> None:
    row = json.loads((runs[1] / arms.SCORE_SUMMARY).read_bytes())
    if field == "protocol":
        row["arc"]["tokenization_sha256"] = "9" * 64
    elif field == "datasets":
        row["datasets"]["arc"]["sha256"] = "9" * 64
    else:
        row[field] = 5 if field == "max_targets" else "other"
    with pytest.raises(A.AggregateRefused, match="protocol pin|dataset pins|final test"):
        A.check_score_metadata(row)


def test_same_arm_same_run_duplicate(runs: list[Path]) -> None:
    with pytest.raises(A.AggregateRefused, match="duplicate.*score run"):
        body([*runs, runs[1]])


def test_fsum_is_used_for_seeded_random_nll(runs: list[Path]) -> None:
    path = runs[1] / "score/wikitext/nll.npy"
    values = np.random.default_rng(73).uniform(0.0, 4.0, score.FINAL_TARGETS)
    assert math.fsum(values.tolist()) != sum(values.tolist())
    np.save(path, values, allow_pickle=False)
    total = math.fsum(values.tolist())
    def change(row: Record) -> None:
        row["ppl"] = math.exp(total / len(values))
        row["wikitext"].update(ppl=row["ppl"], total_nll=total, mean_nll=total / len(values), nll_sha256=digest(path.read_bytes()))
        row["nll"]["sha256"] = digest(path.read_bytes())
    edit_score(runs, "original", change)
    A.recompute_score(A.Score(runs[1], json.loads((runs[1] / arms.SCORE_SUMMARY).read_bytes())))


def test_original_assets_match_frozen_writer() -> None:
    from quantlab.hf32_hqq import ASSETS

    assert A.ASSET_NAMES == ASSETS
    for profile in PROFILES:
        inventory = A.inventory(None, profile, "original")
        assert {f["path"] for f in inventory["file_inventory"] if not f["path"].endswith(".safetensors")} == ASSETS


def test_four_arm_32b_shape_pull_and_source_pin(runs: list[Path], tmp_path: Path) -> None:
    from cloudrun.launcher import pull

    inputs32 = [p for arm in arms.ARMS for p in make_run(tmp_path / "large", arm, "qwen3-32b")]
    edit_score(inputs32, "original", lambda r: r.update(input_run_id=None, input_manifest_sha256=None))
    result = A.aggregate(inputs32[1:])
    rows = result["body"]["scales"]["qwen3-32b"]["arms"]
    assert {a: rows[a]["classification"] for a in arms.ARMS} == {"original": "OUTSIDE", "magnitude": "OUTSIDE", "hqq4": "OUTSIDE", "hqq8": "WITHIN"}
    assert {a: rows[a]["binding_state"] for a in arms.ARMS} == {a: "unbound by design" if a == "original" else "bound" for a in arms.ARMS}
    assert all(sum(f["path"].startswith("tensors/") for f in rows[a]["file_inventory"]) == 707 for a in arms.ARMS if a != "original")
    raw = A.canonical_json(result)
    assert len(raw) < 1_000_000, "32B aggregate byte cap"
    pull.validate_bytes("aggregate.json", raw)
    edit_score(inputs32, "original", lambda r: (r.update(loaded_state_anchor="8" * 64), r["load"].update(state_sha256_before="8" * 64)))
    with pytest.raises(A.AggregateRefused, match="source anchor.*loaded_state_anchor.*pinned"):
        A.aggregate(inputs32[1:])


def test_bound_32b_original_registered_storage_set(runs: list[Path], tmp_path: Path) -> None:
    encoded, scored = make_run(tmp_path / "large", "original", "qwen3-32b")
    validation = json.loads((encoded / arms.VALIDATION_SUMMARY).read_bytes())
    assert len(validation["files"]) == 24
    row = body([encoded, scored])["scales"]["qwen3-32b"]["arms"]["original"]
    assert len(row["file_inventory"]) == 23, "source index must not count"
    assert all(f["sha256"] is not None for f in row["file_inventory"]), "null pins take computed hashes"
    actual = {f["path"]: f for f in validation["files"]}
    assert all(f["sha256"] == actual[f["path"]]["sha256"] for f in row["file_inventory"]), "computed source asset hashes"
    assert row["package_bytes"] == sum(f["nbytes"] for f in cast(Record, load_input_pins(PROFILES["qwen3-32b"]))["files"] if f["path"].endswith(".safetensors") or f["path"] in A.ASSET_NAMES), "32B counted storage bytes"
    validation["files"].append({"path": "unregistered.bin", "sha256": "e" * 64, "nbytes": 1})
    validation["package_bytes"] += 1
    write_json(encoded / arms.VALIDATION_SUMMARY, validation)
    with pytest.raises(A.AggregateRefused, match="Original inventory"):
        body([encoded, scored])


def test_comparison_export_rounding_only(runs: list[Path], monkeypatch: pytest.MonkeyPatch) -> None:
    from quantlab import evaluate

    monkeypatch.setattr(evaluate, "compare_scores", lambda *args: {"ppl_ratio": 1.123456789012345, "ppl_interval": [1.0000000000000002, 1.9999999999999998], "arc_delta_pp": -1.123456789012345, "arc_bounds_pp": [-1.4047862611339668, 0.123456789012345], "g": 2, "l": 3, "n": 2376})
    rows = body(runs)["scales"]["qwen3-0.6b"]["arms"]
    assert rows["magnitude"]["comparisons"] == {"ppl_ratio": 1.12345678901, "ppl_interval": [1.0, 2.0], "arc_delta_pp": -1.12345678901, "arc_interval": [-1.40478626113, 0.123456789012], "g": 2, "l": 3, "n_items": 2376}, "comparison rounding"
    assert rows["magnitude"]["ppl_ratio"] != 1.12345678901, "classifier inputs must not be rounded"
    assert rows["magnitude"]["fingerprint_sha256"] == digest(A.canonical_json(json.loads((runs[3] / arms.SCORE_SUMMARY).read_bytes())["fingerprint"]))
    assert "fingerprint" not in rows["magnitude"]


def test_exact_ppl_refusal_has_platform_diagnostics(runs: list[Path]) -> None:
    edit_score(runs, "original", lambda r: r.update(ppl=math.nextafter(r["ppl"], math.inf)))
    with pytest.raises(A.AggregateRefused) as error:
        body(runs)
    text = str(error.value)
    assert all(word in text for word in ("summary", "recomputed", "ULP distance=1.0", "libc=", "CPU=")), "PPL refusal diagnostics"


def prd_evidence() -> Path:
    root = os.environ.get("QUANTLAB_PRD_ROOT")
    if root is None:
        pytest.skip("needs four real L2 validation and four score summaries, without NLL, under QUANTLAB_PRD_ROOT/cloud32-v2/.evidence/p10a/l2-summaries")
    path = Path(root) / "cloud32-v2"
    if not (path / ".evidence/p10a/l2-summaries").is_dir():
        pytest.skip("needs four real L2 validation and four score summaries under QUANTLAB_PRD_ROOT")
    return path


def test_real_source_anchor_pins_and_cross_scale_protocol() -> None:
    root = prd_evidence()
    assert A.SOURCE_ANCHORS == SOURCE_ANCHORS
    plan = (root / "PLAN.md").read_text(encoding="utf-8")
    validations = [json.loads(p.read_bytes()) for p in (root / ".evidence/p10a/l2-summaries").rglob(arms.VALIDATION_SUMMARY)]
    assert len(validations) == 4
    assert all(v["source_anchor"] == SOURCE_ANCHORS["qwen3-0.6b"] for v in validations)
    dev = json.loads((root / ".evidence/l3-dev-20261101T032850Z-37a2421c/score-summary.json").read_bytes())
    assert dev["loaded_state_anchor"] == SOURCE_ANCHORS["qwen3-32b"]
    assert all(anchor[:8] in plan for anchor in SOURCE_ANCHORS.values())
    for p in (root / ".evidence/p10a/l2-summaries").rglob("score-summary.json"):
        row = json.loads(p.read_bytes())
        assert all(row["fingerprint"][f] == dev["fingerprint"][f] for f in A.CROSS_SCALE_FIELDS)


def test_real_l2_summaries_enter_assemble(monkeypatch: pytest.MonkeyPatch) -> None:
    root = prd_evidence() / ".evidence/p10a/l2-summaries"
    validations = {}
    for path in root.rglob(arms.VALIDATION_SUMMARY):
        row = json.loads(path.read_bytes())
        row["_summary_sha256"] = digest(path.read_bytes())
        validations[row["run_id"]] = row
    scores = [A.Score(path.parents[1], json.loads(path.read_bytes())) for path in root.rglob("score-summary.json")]
    assert len(scores) == len(validations) == 4
    for entry in scores:
        A.check_score_metadata(entry.summary)
    # This evidence folder deliberately holds summaries only; integration uses real NLL separately.
    monkeypatch.setattr(A, "compare_joined", lambda *args: {})
    rows = A.assemble(scores, validations, {"source_sha": "1" * 40, "aggregate_revision": None})["body"]["scales"]["qwen3-0.6b"]
    magnitude, hqq4, hqq8 = (rows["arms"][arm] for arm in ("magnitude", "hqq4", "hqq8"))
    assert magnitude["package_bytes"] == 1083167713
    assert magnitude["reduction_percent"] == 100 * (1519182365 - 1083167713) / 1519182365
    assert magnitude["ppl_ratio"] == 1.05773858625827
    assert magnitude["classification"] == hqq4["classification"] == "OUTSIDE"
    assert hqq4["package_bytes"] == 873131481
    assert hqq4["reduction_percent"] == 100 * (1519182365 - 873131481) / 1519182365
    assert hqq8["plausibility"]["plausible"] is True
    assert rows["storage_matched"] is True


def test_unbound_original_compares_validation_source_anchors(tmp_path: Path) -> None:
    _, root = make_run(tmp_path, "original", "qwen3-32b")
    row = json.loads((root / arms.SCORE_SUMMARY).read_bytes())
    row.update(input_run_id=None, input_manifest_sha256=None)
    with pytest.raises(A.AggregateRefused, match="validation source anchor"):
        A.join(A.Score(root, row), {"other": {"profile": "qwen3-32b", "source_anchor": "8" * 64}})


@pytest.mark.parametrize("fault", ["missing", "nbytes", "sha256"])
def test_bound_original_counted_file_mismatch(runs: list[Path], tmp_path: Path, fault: str) -> None:
    encoded, scored = make_run(tmp_path / "large", "original", "qwen3-32b")
    validation = json.loads((encoded / arms.VALIDATION_SUMMARY).read_bytes())
    file = next(f for f in validation["files"] if f["path"].endswith(".safetensors"))
    if fault == "missing":
        validation["files"].remove(file)
    else:
        file[fault] = 1 if fault == "nbytes" else "8" * 64
    validation["package_bytes"] = sum(f["nbytes"] for f in validation["files"])
    write_json(encoded / arms.VALIDATION_SUMMARY, validation)
    with pytest.raises(A.AggregateRefused, match="Original inventory"):
        body([encoded, scored])


def test_missing_unbound_validation_source_anchor_refuses(tmp_path: Path) -> None:
    _, root = make_run(tmp_path, "original", "qwen3-32b")
    row = json.loads((root / arms.SCORE_SUMMARY).read_bytes())
    row.update(input_run_id=None, input_manifest_sha256=None)
    with pytest.raises(A.AggregateRefused, match="validation source anchor"):
        A.join(A.Score(root, row), {"other": {"profile": "qwen3-32b"}})


@pytest.mark.parametrize("field", ["target_payload_bytes", "stream_type"])
def test_missing_validation_stream_field_refuses(runs: list[Path], field: str) -> None:
    edit_validation(runs, "magnitude", lambda v: v.update(stream_bytes=None) if field == "stream_type" else v["stream_bytes"].pop(field))
    with pytest.raises(A.AggregateRefused, match="validation required|inventory count"):
        body(runs)


def test_unbound_source_anchor_pin_is_independent_of_validations(tmp_path: Path) -> None:
    _, root = make_run(tmp_path, "original", "qwen3-32b")
    row = json.loads((root / arms.SCORE_SUMMARY).read_bytes())
    row.update(input_run_id=None, input_manifest_sha256=None, loaded_state_anchor="8" * 64)
    row["load"]["state_sha256_before"] = "8" * 64
    with pytest.raises(A.AggregateRefused, match="source anchor.*loaded_state_anchor.*pinned"):
        A.join(A.Score(root, row), {})


def test_null_asset_hash_is_allowed(runs: list[Path]) -> None:
    edit_validation(runs, "magnitude", lambda v: next(f for f in v["files"] if f["path"] == "config.json").update(sha256=None))
    row = body(runs)["scales"]["qwen3-0.6b"]["arms"]["magnitude"]
    assert row["binding_state"] == "bound"
    assert next(f for f in row["file_inventory"] if f["path"] == "config.json")["sha256"] is None


@pytest.mark.parametrize("field", ["profile", "arm"])
def test_missing_validation_provenance_identity_refuses(runs: list[Path], field: str) -> None:
    edit_validation(runs, "magnitude", lambda v: v.pop(field))
    with pytest.raises(A.AggregateRefused, match="validation.*required"):
        body(runs)
