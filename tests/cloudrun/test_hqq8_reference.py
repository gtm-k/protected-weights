"""Reference provenance and all-target statistics, using small real payload files."""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import os
import shlex
import shutil
import struct
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from safetensors import safe_open
from safetensors.numpy import load_file, save_file

from cloudrun import inputs, parity, runtime, stages
from quantlab import hf32_contract as C
from quantlab.hf32_source import SourceManifest, inspect_safetensor
from scripts import build_hqq8_reference as B
from tests.cloudrun.test_parity import (
    BASE_PPL,
    L1_FAULTS,
    change_ppl,
    checksum,
    compare,
    damage_l1,
    edit_json,
    make_case,
    update_items,
    write_json,
)
from tests.hf32.support import synthetic_profile, write_shard


@pytest.fixture
def reference_case(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    specs = {"a.weight": C.TensorSpec((2, 128), "mlp.up_proj"),
             "b.weight": C.TensorSpec((2, 128), "mlp.up_proj"),
             "norm.weight": C.TensorSpec((128,), None)}
    profile = synthetic_profile(specs, name="test-hqq8", aliases=())
    parity_case = make_case(tmp_path / "parity", profile)
    model, run = tmp_path / "model", parity_case["run"]
    model.mkdir()
    raw_a = struct.pack("<HH", 0xBF00, 0x3F00) * 128  # -0.5, +0.5; range 1
    raw_b = raw_a[:256] + struct.pack("<HH", 0xBF80, 0x4000) * 64  # last group: -1, +2; range 3
    raw_norm = struct.pack("<H", 0x3F80) * 128
    write_shard(model / "source.safetensors", [(name, specs[name].shape, raw)
                                              for name, raw in zip(specs, (raw_a, raw_b, raw_norm), strict=True)])
    tensors = tuple(inspect_safetensor(model / "source.safetensors", specs))
    anchor = C.streamed_state_anchor((t.name, t.shape, t.blocks()) for t in tensors)
    file = C.FileRecord("source.safetensors", (model / "source.safetensors").stat().st_size,
                        parity.sha256(model / "source.safetensors"))
    source = SourceManifest(model, profile.revision, (file,), tensors, anchor)
    package = run / "hqq8/package"
    package.mkdir(parents=True, exist_ok=True)
    entries, files = [], []
    for index, tensor in enumerate(tensors):
        path = package / f"tensor-{index}.safetensors"
        meta = None
        if tensor.role is None:
            write_shard(path, [(tensor.name, tensor.shape, raw_norm)])
            lengths = {"words": 128}
        else:
            scale, zero, high = (0.25, 2.0, 4) if index == 0 else (0.125, 8.0, 24)
            arrays = {"packed": np.tile(np.array([0, high], dtype="u1"), 128).reshape(2, 128),
                      "scale": np.full((2, 1), scale, dtype="<f2"),
                      "zero": np.full((2, 1), zero, dtype="<f2")}
            if index == 1:
                arrays["packed"][0] = np.tile(np.array([0, 4], dtype="u1"), 64)
                arrays["scale"][0, 0] = 0.25
                arrays["zero"][0, 0] = 2.0
            meta = {"nbits": 8, "group_size": 128, "axis": 1, "shape": list(tensor.shape),
                    "scale": "float16", "zero": "float16", "packing": "8bit_u8",
                    "unpack_view_dtype": "uint8", "view_as_float": False, "compute_dtype": "float32"}
            save_file(arrays, str(path), metadata={"hqq_meta": C.canonical_json(meta).decode()})
            lengths = {"packed": 256, "scale": 2, "zero": 2}
        files.append({"path": path.name, "nbytes": path.stat().st_size, "sha256": parity.sha256(path)})
        entries.append({"name": tensor.name, "dtype": "BF16", "shape": list(tensor.shape),
                        "role": tensor.role, "source_sha256": tensor.sha256,
                        "decoded_sha256": tensor.sha256, "payloads": [path.name],
                        "group_count": 0 if meta is None else 2, "protected_count": 0,
                        "stream_lengths": lengths,
                        "hqq_meta_sha256": None if meta is None else hashlib.sha256(C.canonical_json(meta)).hexdigest(),
                        **({"nbits": 8} if meta else {})})
    wire = {"schema_version": 1, "format": "cloud32-hqq8-v1", "arm": "hqq8",
            "source_pin": profile.revision, "contract_sha256": stages._contract_sha256(),
            "source_anchor": anchor, "decoded_anchor": anchor, "files": files, "tensors": entries}
    write_json(package / "manifest.json", wire)
    validation = parity.read_json(run / "hqq8/validation-summary.json")
    validation.update(validated_anchor=anchor, manifest_sha256=parity.sha256(package / "manifest.json"))
    write_json(run / "hqq8/validation-summary.json", validation)
    original_path = run / "original/package/manifest.json"
    original = parity.read_json(original_path)
    original.update(source_anchor=anchor, decoded_anchor=anchor)
    write_json(original_path, original)
    original_validation = parity.read_json(run / "original/validation-summary.json")
    original_validation.update(validated_anchor=anchor, manifest_sha256=parity.sha256(original_path))
    write_json(run / "original/validation-summary.json", original_validation)
    for arm in ("original", "hqq8"):
        summary = parity.read_json(run / arm / "scored/score/score-summary.json")
        summary["loaded_state_anchor"] = anchor
        summary["input_manifest_sha256"] = parity.sha256(run / arm / "package/manifest.json")
        write_json(run / arm / "scored/score/score-summary.json", summary)
    oracle = parity.read_json(parity_case["oracle"])
    oracle["arms"]["original"]["state_sha256"] = anchor
    write_json(parity_case["oracle"], oracle)
    parity_path = tmp_path / "written-l1-parity.json"
    assert not compare(parity_case, out=parity_path)["stop"], "the reference fixture requires a real passing L1 comparison"
    monkeypatch.setattr(parity, "ORACLE_SHA256", checksum(parity_case["oracle"]))
    golden = tmp_path / "golden.json"
    golden.write_bytes(b'{"synthetic": true}\n')
    monkeypatch.setattr(inputs, "resolve_model", lambda *args, **kwargs: SimpleNamespace(source=source))
    monkeypatch.setattr(B, "runtime_facts", lambda path: {
        "device": "synthetic", "driver": "test", "torch": "test", "hqq8_golden_sha256": parity.sha256(path)})
    manifest, _ = parity.load_manifest(run / "hqq8", profile, set(specs))
    return {"run": run, "model": model, "golden": golden, "out": run / "hqq8-reference.json",
            "profile": profile, "source": source, "manifest": manifest, "package": package,
            "parity_path": parity_path, "parity_case": parity_case}


def build(case: dict[str, Any]) -> dict[str, Any]:
    return B.build_reference(run=case["run"], parity_path=case["parity_path"], model=case["model"], golden=case["golden"],
                             out=case["out"], profile=case["profile"])


@pytest.mark.parametrize("fault", L1_FAULTS)
def test_reference_refuses_unadmitted_l1(reference_case: dict[str, Any], fault: str) -> None:
    damage_l1(reference_case["parity_case"], reference_case["parity_path"], fault)
    refused = False
    try:
        build(reference_case)
    except parity.ParityRefused:
        refused = True
    assert refused, "reference must refuse unadmitted L1: " + fault
    assert not reference_case["out"].exists(), "refused L1 must not emit a reference"


def test_reference_admits_l1_before_reading_source(reference_case: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    def refuse(*args: Any) -> str:
        calls.append(args)
        raise parity.ParityRefused("admission sentinel")
    monkeypatch.setattr(parity, "admit_l1", refuse)
    refused = False
    try:
        build(reference_case)
    except parity.ParityRefused as error:
        refused = str(error) == "admission sentinel"
    assert refused and calls == [(reference_case["run"], reference_case["parity_path"], reference_case["profile"])], "the builder must admit L1 before reading source, payloads or runtime"


def test_reference_uses_external_report_and_keeps_first_report(reference_case: dict[str, Any]) -> None:
    first = reference_case["run"] / "parity.json"
    write_json(first, {"format": "cloudrun-parity-v2", "stop": False, "exact": True})
    before = first.read_bytes()
    record = {}
    try:
        record = build(reference_case)
    except parity.ParityRefused:
        pass
    assert record.get("l1_parity_sha256") == checksum(reference_case["parity_path"]), "the builder must name the explicitly admitted report"
    assert first.read_bytes() == before, "the run's original parity report must stay unchanged"


def test_reference_cli_requires_explicit_parity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(B, "build_reference", lambda **kwargs: {"plausibility": {"plausible": True}, "target_statistics": {"n_targets": 2}})
    args = ["--run-folder", str(tmp_path), "--model", str(tmp_path), "--golden", str(tmp_path / "golden"),
            "--out", str(tmp_path / "reference.json"), "--profile", "qwen3-0.6b"]
    code: object = 0
    try:
        B.main(args)
    except SystemExit as error:
        code = error.code
    assert code == 2, "the reference builder requires an explicit --parity FILE"


def test_reference_cli_forwards_explicit_parity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    def build_spy(**kwargs: Any) -> dict[str, Any]:
        calls.append(kwargs)
        return {"plausibility": {"plausible": True}, "target_statistics": {"n_targets": 2}}
    monkeypatch.setattr(B, "build_reference", build_spy)
    path = tmp_path / "external-parity.json"
    args = ["--run-folder", str(tmp_path), "--model", str(tmp_path), "--golden", str(tmp_path / "golden"),
            "--parity", str(path), "--out", str(tmp_path / "reference.json"), "--profile", "qwen3-0.6b"]
    assert B.main(args) == 0
    assert len(calls) == 1 and calls[0].get("parity_path") == path, "the builder CLI must forward the explicit L1 report path"


@pytest.mark.parametrize("field", ["wikitext.token_sha256", "arc.tokenization_sha256", "arc.item_order_sha256"])
@pytest.mark.parametrize("remove", [False, True])
def test_reference_refuses_changed_or_missing_input_hash(reference_case: dict[str, Any], field: str, remove: bool) -> None:
    edit_json(reference_case["run"] / "hqq8/scored/score/score-summary.json", field, "0" * 64, remove=remove)
    refused = False
    try:
        build(reference_case)
    except (B.ReferenceRefused, parity.ParityRefused):
        refused = True
    assert refused, "reference must refuse changed and deleted HQQ8 protocol hashes"


@pytest.mark.parametrize("fault", ["gold", "inventory"])
def test_reference_refuses_different_labels_or_items(reference_case: dict[str, Any], fault: str) -> None:
    root = reference_case["run"] / "hqq8/scored"
    rows = parity.read_items(root / "score/arc/items.jsonl")
    if fault == "gold":
        rows[0]["gold_choice"] = rows[1]["gold_choice"] = 1
        rows[0]["correct"] = rows[0]["correct_norm"] = False
        rows[1]["correct"] = rows[1]["correct_norm"] = True
    else:
        rows[0]["item_id"] = "other"
    update_items(root, rows)
    refused = False
    try:
        build(reference_case)
    except (B.ReferenceRefused, parity.ParityRefused):
        refused = True
    assert refused, "HQQ8 reference must join Original item inventory and gold labels"


@pytest.mark.parametrize("fault", ["missing", "old-format", "stop", "inexact", "missing-stop", "missing-exact"])
def test_reference_requires_passing_v3_parity(reference_case: dict[str, Any], fault: str) -> None:
    path = reference_case["parity_path"]
    if fault == "missing":
        path.unlink()
    else:
        field = {"old-format": "format", "stop": "stop", "inexact": "exact",
                 "missing-stop": "stop", "missing-exact": "exact"}[fault]
        edit_json(path, field, {"format": "cloudrun-parity-v2", "stop": True, "exact": False}[field],
                  remove=fault.startswith("missing-"))
    refused = False
    try:
        build(reference_case)
    except parity.ParityRefused:
        refused = True
    assert refused, "a defective or stopped parity report cannot admit an HQQ8 reference"


def test_reference_contains_scores_predictions_digests_and_runtime(reference_case: dict[str, Any]) -> None:
    record = build(reference_case)
    assert record["state_sha256"] == reference_case["source"].state_anchor
    assert set(record["tensor_digests"]) == set(reference_case["profile"].tensor_specs())
    assert record["ppl"] == BASE_PPL and record["ppl_hex"] == BASE_PPL.hex()
    assert record["correct_count"] == record["correct_norm_count"] == 4
    assert len(record["per_item_predictions"]) == 8
    assert record["plausibility"]["plausible"]
    assert record["runtime"] == {"device": "synthetic", "driver": "test", "torch": "test",
                                  "hqq8_golden_sha256": parity.sha256(reference_case["golden"])}
    assert json.loads(reference_case["out"].read_bytes()) == record


def test_statistics_cover_every_profile_target(reference_case: dict[str, Any]) -> None:
    record = build(reference_case)
    stats = record["target_statistics"]
    assert stats["n_targets"] == 2 and set(stats["per_tensor"]) == {"a.weight", "b.weight"}, "statistics must cover every profile target"
    assert stats["largest_group_range"] == 3.0, "largest group range must include the last target"
    assert stats["smallest_scale"] == 0.125, "smallest scale must include the last target"
    assert stats["per_tensor"]["a.weight"]["largest_group_range"] == 1.0


@pytest.mark.parametrize("which", ["package", "missing", "source", "duplicate"])
def test_statistics_refuse_incomplete_target_coverage(reference_case: dict[str, Any], which: str) -> None:
    case = reference_case
    manifest, source = case["manifest"], case["source"]
    if which == "package":
        manifest = dataclasses.replace(manifest, tensors=(dataclasses.replace(manifest.tensors[0], name="other.weight"), *manifest.tensors[1:]))
    elif which == "missing":
        manifest = dataclasses.replace(manifest, tensors=manifest.tensors[1:])
    elif which == "source":
        source = dataclasses.replace(source, tensors=source.tensors[1:])
    else:
        manifest = dataclasses.replace(manifest, tensors=(*manifest.tensors, manifest.tensors[0]))
    refused = False
    try:
        B.target_statistics(manifest, source, case["package"], case["profile"])
    except (B.ReferenceRefused, KeyError) as error:
        refused = isinstance(error, B.ReferenceRefused) and "every profile target" in str(error)
    assert refused, "an HQQ8 reference requires every profile target exactly once"


@pytest.mark.parametrize("field", ["format", "profile", "state_sha256", "tensor_digests", "ppl", "ppl_hex",
                                  "correct_count", "correct_norm_count", "n_items", "per_item_predictions",
                                  "plausibility", "runtime", "target_statistics",
                                  "runtime.device", "runtime.driver", "runtime.torch", "runtime.hqq8_golden_sha256",
                                  "target_statistics.n_targets", "target_statistics.largest_group_range",
                                  "target_statistics.smallest_scale", "target_statistics.per_tensor"])
def test_reference_refuses_every_missing_required_field(reference_case: dict[str, Any], field: str) -> None:
    record = copy.deepcopy(build(reference_case))
    parent, _, key = field.rpartition(".")
    del (record[parent] if parent else record)[key]
    refused = False
    try:
        B.validate_reference(record, reference_case["profile"])
    except (B.ReferenceRefused, KeyError) as error:
        refused = isinstance(error, B.ReferenceRefused) and "required reference fields" in str(error)
    assert refused, "reference without a required field must be refused"


def test_runtime_facts_are_read_from_runtime_and_golden(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    golden = tmp_path / "golden.json"
    golden.write_bytes(b"actual test file bytes")
    # Restore the real helper: this test has no device dependency.
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: "runtime GPU")
    monkeypatch.setattr(runtime, "_driver_version", lambda: "runtime driver")
    monkeypatch.setattr(torch, "__version__", "runtime torch")
    facts = B.runtime_facts(golden)
    assert facts == {"device": "runtime GPU", "driver": "runtime driver", "torch": "runtime torch",
                     "hqq8_golden_sha256": hashlib.sha256(golden.read_bytes()).hexdigest()}, "runtime provenance must be read, not restated"


def test_reference_output_is_exclusive(reference_case: dict[str, Any]) -> None:
    build(reference_case)
    before = reference_case["out"].read_bytes()
    refused = False
    try:
        build(reference_case)
    except FileExistsError:
        refused = True
    assert refused and reference_case["out"].read_bytes() == before, "HQQ8 reference must never be overwritten"


def test_reference_payload_and_source_are_bound(reference_case: dict[str, Any]) -> None:
    case = reference_case
    source = dataclasses.replace(case["source"], state_anchor="0" * 64)
    refused = False
    try:
        B.target_statistics(case["manifest"], source, case["package"], case["profile"])
    except B.ReferenceRefused as error:
        refused = "source anchor" in str(error)
    assert refused, "statistics must use the HQQ8 package's own source"


@pytest.mark.parametrize("fault", ["arm", "source_digest", "source_shape", "payload_hash", "groups", "zero_scale", "nan_scale"])
def test_statistics_refuse_wrong_inputs(reference_case: dict[str, Any], fault: str) -> None:
    case = reference_case
    manifest, source = case["manifest"], case["source"]
    expected = {"arm": "source anchor", "source_digest": "target source", "source_shape": "target source",
                "payload_hash": "payload hash", "groups": "group count", "zero_scale": "group count", "nan_scale": "group count"}[fault]
    if fault == "arm":
        manifest = dataclasses.replace(manifest, arm=C.Arm.HQQ4)
    elif fault.startswith("source_"):
        tensor = (dataclasses.replace(source.tensors[0], sha256="0" * 64) if fault == "source_digest"
                  else dataclasses.replace(source.tensors[0], shape=(4, 64)))
        source = dataclasses.replace(source, tensors=(tensor, *source.tensors[1:]))
    elif fault == "groups":
        entry = dataclasses.replace(manifest.tensors[0], group_count=1)
        manifest = dataclasses.replace(manifest, tensors=(entry, *manifest.tensors[1:]))
    else:
        path = case["package"] / manifest.tensors[0].payloads[0]
        with safe_open(path, framework="np") as handle:  # type: ignore[no-untyped-call]  # Safetensors extension has no stubs.
            metadata = handle.metadata()
        arrays = load_file(path)
        arrays["scale"][0, 0] = np.nan if fault == "nan_scale" else 0
        save_file(arrays, str(path), metadata=metadata)
        if fault != "payload_hash":
            files = tuple(dataclasses.replace(row, sha256=parity.sha256(path), nbytes=path.stat().st_size)
                          if row.path == path.name else row for row in manifest.files)
            manifest = dataclasses.replace(manifest, files=files)
    refused = False
    try:
        B.target_statistics(manifest, source, case["package"], case["profile"])
    except (B.ReferenceRefused, C.HF32Error) as error:
        refused = isinstance(error, B.ReferenceRefused) and expected in str(error)
    assert refused, "statistics must refuse a wrong arm, source, payload, group count or scale"


@pytest.mark.parametrize("field", ["device", "driver", "torch", "hqq8_golden_sha256"])
def test_empty_runtime_fields_are_refused(reference_case: dict[str, Any], field: str) -> None:
    record = build(reference_case)
    record["runtime"][field] = ""
    refused = False
    try:
        B.validate_reference(record, reference_case["profile"])
    except B.ReferenceRefused as error:
        refused = "required reference fields" in str(error)
    assert refused, "empty runtime provenance must be refused"


@pytest.mark.parametrize("field", ["device", "driver", "torch"])
def test_builder_runtime_must_match_l1(reference_case: dict[str, Any], monkeypatch: pytest.MonkeyPatch, field: str) -> None:
    facts = B.runtime_facts(reference_case["golden"])
    facts[field] = "another runtime"
    monkeypatch.setattr(B, "runtime_facts", lambda path: facts)
    refused = False
    try:
        build(reference_case)
    except B.ReferenceRefused as error:
        refused = "runtime differs" in str(error)
    assert refused, "reference runtime must match the L1 score"


@pytest.mark.parametrize("field", ["profile", "tensor_digests", "n_targets", "target_names", "ppl_hex", "predictions"])
def test_reference_values_and_coverage_are_checked(reference_case: dict[str, Any], field: str) -> None:
    record = build(reference_case)
    if field == "profile":
        record[field] = "other"
    elif field == "tensor_digests":
        del record[field]["b.weight"]
    elif field == "n_targets":
        record["target_statistics"][field] = 1
    elif field == "target_names":
        del record["target_statistics"]["per_tensor"]["b.weight"]
    elif field == "ppl_hex":
        record[field] = "wrong"
    else:
        record["per_item_predictions"].pop()
    refused = False
    try:
        B.validate_reference(record, reference_case["profile"])
    except B.ReferenceRefused as error:
        refused = "reference values" in str(error)
    assert refused, "reference values and profile coverage must be checked"


@pytest.mark.parametrize("field", ["n_items", "n_targets"])
def test_hqq8_reference_joins_the_original_protocol(reference_case: dict[str, Any], field: str) -> None:
    root = reference_case["run"] / "hqq8/scored"
    path = root / "score/score-summary.json"
    summary = json.loads(path.read_bytes())
    if field == "n_items":
        items_path = root / "score/arc/items.jsonl"
        items = parity.read_items(items_path)[:7]
        items_path.write_bytes(b"".join(C.canonical_json(item) for item in items))
        summary["n_items"] = summary["items"]["count"] = summary["arc"]["n"] = 7
        summary["items"]["sha256"] = summary["arc"]["items_sha256"] = parity.sha256(items_path)
        summary["arc"]["item_order_sha256"] = hashlib.sha256(C.canonical_json([row["item_id"] for row in items])).hexdigest()
    else:
        nll_path = root / "score/wikitext/nll.npy"
        np.save(nll_path, np.load(nll_path)[:7])
        summary["n_targets"] = summary["nll"]["count"] = summary["wikitext"]["target_count"] = 7
        summary["nll"]["sha256"] = summary["wikitext"]["nll_sha256"] = parity.sha256(nll_path)
    write_json(path, summary)
    refused = False
    try:
        build(reference_case)
    except (B.ReferenceRefused, parity.ParityRefused):
        refused = True
    assert refused, "HQQ8 reference must join its own Original protocol"


@pytest.mark.parametrize("plausible", [False, True])
def test_reference_cli_returns_plausibility_stop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, plausible: bool) -> None:
    monkeypatch.setattr(B, "build_reference", lambda **kwargs: {"plausibility": {"plausible": plausible},
                                                               "target_statistics": {"n_targets": 2}})
    args = ["--run-folder", str(tmp_path), "--model", str(tmp_path), "--golden", str(tmp_path / "golden"),
            "--parity", str(tmp_path / "parity.json"),
            "--out", str(tmp_path / "reference.json"), "--profile", "qwen3-0.6b"]
    assert B.main(args) == int(not plausible), "reference CLI must return a plausibility stop"


def test_reference_records_hqq8_plausibility_breach(reference_case: dict[str, Any]) -> None:
    change_ppl(reference_case, 1100.0, "hqq8")
    refused = False
    try:
        build(reference_case)
    except parity.ParityRefused:
        refused = True
    assert refused, "changed implausible L1 evidence must not produce a reference"


@pytest.mark.parametrize("stop", [False, True])
def test_cli_comparison_exit_status(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stop: bool) -> None:
    from cloudrun import cli

    case = make_case(tmp_path)
    monkeypatch.setattr(C, "profile_named", lambda name: case["profile"])
    real_compare = parity.compare_run
    monkeypatch.setattr(parity, "compare_run", lambda **kwargs: real_compare(
        **kwargs, expected_oracle_sha256=checksum(case["oracle"])))
    if stop:
        change_ppl(case, 1000.00000000001)
    vector = ["oracle-compare", "--run-folder", str(case["run"]), "--oracle", str(case["oracle"]),
              "--artifacts-root", str(case["artifacts_root"]), "--model", str(case["model"]),
              "--hqq4-repeat", str(case["hqq4_repeat"]), "--ppl-relative-tolerance", "0.001",
              "--arc-disagreements-max", "4", "--out", str(case["out"])]
    assert cli.main(vector) == int(stop), "oracle-compare must return the comparison stop status"


FAKE_PYTHON = r'''#!/usr/bin/env bash
set -euo pipefail
printf '%q ' "$@" >> "$FAKE_CALLS"
printf '\n' >> "$FAKE_CALLS"
if [[ "$1" == - ]]; then
  body=$(cat)
  if [[ "$body" == *bootstrap.command* ]]; then
    mkdir -p "$4/venv/bin" "$4/code"
    cp "$0" "$4/venv/bin/python"
    chmod +x "$4/venv/bin/python"
  elif [[ "$body" == *tensor_specs* ]]; then
    printf 'a.weight\nb.weight\nc.weight\nd.weight\n'
  elif [[ "$body" == *failed-probe.json* ]]; then
    if [[ ! -f "$2/failed-probe.json" ]]; then exit "$3"; fi
    exit 0
  else
    exit 98
  fi
  exit 0
fi
command= out= publish= previous=
for value in "$@"; do
  if [[ "$previous" == --out ]]; then out=$value; fi
  if [[ "$previous" == --publish-to ]]; then publish=$value; fi
  if [[ -z "$command" ]]; then
    case "$value" in encode|decode|probe|oracle-compare) command=$value ;; esac
  fi
  previous=$value
done
if [[ "$command" == "${FAKE_FAIL_STAGE:-never}" ]]; then exit 9; fi
if [[ "$command" == probe && "${FAKE_PROBE:-ok}" == no-agreement ]]; then
  mkdir -p "$publish"
  printf '{"configurations":[],"comparison":{"agreement":false}}\n' > "$publish/failed-probe.json"
  exit 7
fi
if [[ "$command" == probe && "${FAKE_PROBE:-ok}" == fatal ]]; then exit 8; fi
if [[ "$command" == oracle-compare && "${FAKE_COMPARE_STOP:-0}" == 1 ]]; then exit 1; fi
'''


def run_script(tmp_path: Path, *, extra: list[str] | None = None,
               env_extra: dict[str, str] | None = None, missing: str | None = None) -> tuple[subprocess.CompletedProcess[str], list[list[str]], Path]:
    root = Path(__file__).resolve().parents[2]
    script = root / "scripts/run_parity_l1.sh"
    assert script.is_file(), "L1 run script must exist"
    bash = shutil.which("bash")
    assert bash is not None and "system32" not in bash.lower(), "tests need native Bash, not the WSL launcher"
    fake = tmp_path / "fake-python.sh"
    fake.write_text(FAKE_PYTHON, encoding="utf-8", newline="\n")
    fake.chmod(0o755)
    paths = {name: tmp_path / name for name in ("artifacts", "model", "wiki", "arc", "reference", "archive")}
    for path in paths.values():
        path.mkdir()
    (paths["artifacts"] / "runs").mkdir()
    calls = tmp_path / "calls.txt"
    vector = ["--python", fake.as_posix(), "--repo-root", root.as_posix(),
              "--artifacts-root", paths["artifacts"].as_posix(), "--model", paths["model"].as_posix(),
              "--wikitext", paths["wiki"].as_posix(), "--arc", paths["arc"].as_posix(),
              "--reference-root", paths["reference"].as_posix(), "--oracle", (tmp_path / "oracle.json").as_posix(),
              "--upload-archive", paths["archive"].as_posix(), "--bootstrap-work", (tmp_path / "bootstrap").as_posix(),
              "--uv", "uv", "--archive-sha256", "a" * 64, "--source-sha", "b" * 40,
              "--probe-seconds", "11", "--abort-after-projected-seconds", "123",
              "--decode-timeout-seconds", "45", "--stamp", "20261031T230000Z"]
    if missing is not None:
        index = vector.index(missing)
        del vector[index:index + 2]
    environment = {**os.environ, "FAKE_CALLS": calls.as_posix(), **(env_extra or {})}
    if missing is not None:
        environment.pop({"--abort-after-projected-seconds": "ABORT_AFTER_PROJECTED_SECONDS",
                         "--decode-timeout-seconds": "DECODE_TIMEOUT_SECONDS"}[missing], None)
    result = subprocess.run([bash, script.as_posix(), *vector, *(extra or [])],
                            capture_output=True, text=True, timeout=30,
                            env=environment)
    records = [shlex.split(line) for line in calls.read_text().splitlines()] if calls.exists() else []
    return result, records, paths["artifacts"] / "runs/parity-l1-20261031T230000Z"


def test_l1_script_runs_all_arms_repeat_bootstrap_probe_and_comparison(tmp_path: Path) -> None:
    result, records, run = run_script(tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    encodes = [args for args in records if "encode" in args]
    assert sorted(args[args.index("--arm") + 1] for args in encodes) == ["hqq4", "hqq4", "hqq8", "magnitude", "original"], "all four arms and the HQQ4 repeat must encode"
    assert all("validate" in args for args in encodes)
    decodes = [args for args in records if "decode" in args]
    assert len(decodes) == 4 and all("score" in args for args in decodes)
    assert all("--mode" in args and args[args.index("--mode") + 1] == "final" and "--allow-test" in args for args in [*encodes, *decodes])
    assert all("--abort-after-projected-seconds" in args and "--decode-timeout-seconds" in args for args in [*encodes, *decodes])
    assert all("--cgroup-root" not in args for args in records), "cgroup root is passed only when supplied"
    probe = next(args for args in records if "probe" in args)
    assert [probe[i + 1] for i, value in enumerate(probe) if value == "--configuration"] == ["thread:1:11", "thread:4:11", "thread:16:11", "process:1:11", "process:4:11", "process:16:11"]
    assert records[0][0] == "-" and "original" in records[0], "Original rehearses the local archive bootstrap"
    assert "oracle-compare" in records[-1]
    assert records[-1][records[-1].index("--out") + 1] == (run / "parity.json").as_posix(), "L1 must specify the exclusive report path"
    assert (run / "full.log").is_file(), "L1 must retain its full log"
    target = probe[probe.index("--publish-to") + 1]
    assert Path(target) == run / "probe-results" and Path(target).is_dir(), \
        "the probe's publish target must exist: publish refuses a missing folder"


@pytest.mark.parametrize("flag", ["--abort-after-projected-seconds", "--decode-timeout-seconds"])
def test_l1_script_requires_both_stage_bounds(tmp_path: Path, flag: str) -> None:
    result, records, _ = run_script(tmp_path, missing=flag)
    assert result.returncode != 0 and not records, "both L1 stage bounds must be explicit inputs"


@pytest.mark.parametrize("failure", ["encode", "decode", "oracle-compare"])
def test_l1_script_stops_on_the_first_stage_or_comparison_failure(tmp_path: Path, failure: str) -> None:
    result, records, _ = run_script(tmp_path, env_extra={"FAKE_FAIL_STAGE": failure})
    assert result.returncode != 0, "a stage or parity stop must be nonzero"
    if failure != "oracle-compare":
        assert not any("oracle-compare" in args for args in records), "failed stages must stop before comparison"


def test_l1_script_continues_after_a_failed_probe_without_agreement(tmp_path: Path) -> None:
    result, records, run = run_script(tmp_path, env_extra={"FAKE_PROBE": "no-agreement"})
    assert result.returncode == 0 and "oracle-compare" in records[-1], "failed probe without agreement must not stop parity"
    assert (run / "probe-results/failed-probe.json").is_file()
    assert len([args for args in records if "probe" in args]) == 1, "a failed probe is never rerun"


def test_l1_script_refuses_a_probe_failure_without_its_receipt(tmp_path: Path) -> None:
    result, records, _ = run_script(tmp_path, env_extra={"FAKE_PROBE": "fatal"})
    assert result.returncode != 0 and not any("oracle-compare" in args for args in records), "a failed probe needs its failure receipt"


def test_l1_script_threads_optional_cgroup_root(tmp_path: Path) -> None:
    result, records, _ = run_script(tmp_path, extra=["--cgroup-root", (tmp_path / "controller").as_posix()])
    assert result.returncode == 0, result.stderr
    stages = [args for args in records if any(name in args for name in ("encode", "decode", "probe"))]
    assert stages and all("--cgroup-root" in args for args in stages), "the supplied controller must reach every stage and probe"


def test_l1_script_is_lf_and_fail_fast() -> None:
    path = Path(__file__).resolve().parents[2] / "scripts/run_parity_l1.sh"
    assert path.is_file(), "L1 run script must exist"
    raw = path.read_bytes()
    assert b"\r" not in raw and b"set -euo pipefail" in raw


@pytest.mark.parametrize("agreement", [False, True, None])
def test_l1_probe_receipt_helper_checks_actual_agreement(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, agreement: bool | None) -> None:
    import sys

    script = (Path(__file__).resolve().parents[2] / "scripts/run_parity_l1.sh").read_text()
    body = script.split('<<\'PY\'\n')[-1].split('\nPY\n')[0]
    write_json(tmp_path / "failed-probe.json", {"comparison": {"agreement": agreement}})
    monkeypatch.setattr(sys, "argv", ["-", str(tmp_path), "8"])
    status = 0
    try:
        exec(compile(body, "run_parity_l1.sh:probe-receipt", "exec"), {})
    except SystemExit as error:
        assert isinstance(error.code, int)
        status = error.code
    assert status == (0 if agreement is False else 8), "only an explicit no-agreement receipt may continue"


def test_l1_probe_receipt_helper_requires_a_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    script = (Path(__file__).resolve().parents[2] / "scripts/run_parity_l1.sh").read_text()
    body = script.split('<<\'PY\'\n')[-1].split('\nPY\n')[0]
    monkeypatch.setattr(sys, "argv", ["-", str(tmp_path), "8"])
    status = 0
    try:
        exec(compile(body, "run_parity_l1.sh:probe-receipt", "exec"), {})
    except SystemExit as error:
        assert isinstance(error.code, int)
        status = error.code
    except FileNotFoundError:
        status = -1
    assert status == 8, "missing probe receipt must retain the probe failure"


def test_l1_script_refuses_existing_run_folder(tmp_path: Path) -> None:
    first, records, run = run_script(tmp_path)
    assert first.returncode == 0
    before = (run / "full.log").read_bytes()
    calls = tmp_path / "calls.txt"
    args = list(first.args)
    args[args.index("--bootstrap-work") + 1] = (tmp_path / "another-bootstrap").as_posix()
    second = subprocess.run(args, capture_output=True, text=True, timeout=30,
                             env={**os.environ, "FAKE_CALLS": calls.as_posix()})
    after = [shlex.split(line) for line in calls.read_text().splitlines()]
    assert second.returncode != 0 and after == records and (run / "full.log").read_bytes() == before, "an existing L1 run folder must never be reused"
