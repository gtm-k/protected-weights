"""Tests for scripts/build_parity_oracle.py (cloud32-v2 plan phase P4).

Every test except the two real-archive tests at the end builds a small synthetic archive in
``tmp_path``. The real-archive tests skip only when the artifacts root is absent.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import textwrap
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pytest

from scripts import build_parity_oracle as B

BUILDER = Path(B.__file__).resolve()
REPO = BUILDER.parents[1]

N = 2376
TARGET_ROLES = (
    "mlp.down_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "self_attn.k_proj",
    "self_attn.o_proj",
    "self_attn.q_proj",
    "self_attn.v_proj",
)
NORMS = ("input_layernorm", "post_attention_layernorm", "self_attn.k_norm", "self_attn.q_norm")
TARGET_SHAPE = (1, 256)
NORM_SHAPE = (4,)
EMBED_SHAPE = (2, 4)
PROTECTED = 5
SOURCE_STATE = "f721eb58" + "0" * 56


@dataclass(frozen=True)
class ArmValues:
    ppl: float
    norm: int
    correct: int
    state: str


TRUE_VALUES = {
    "original": ArmValues(18.176556402153462, 1323, 1441, SOURCE_STATE),
    "hqq4": ArmValues(24.22705146056321, 1125, 1227, "7a887170" + "1" * 56),
    "magnitude": ArmValues(19.228288743536336, 1387, 1462, "cd03351e" + "2" * 56),
}


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def tensor_names() -> list[tuple[str, tuple[int, ...], bool]]:
    rows: list[tuple[str, tuple[int, ...], bool]] = [
        ("lm_head.weight", EMBED_SHAPE, False),
        ("model.embed_tokens.weight", EMBED_SHAPE, False),
        ("model.norm.weight", NORM_SHAPE, False),
    ]
    for layer in range(28):
        rows += [(f"model.layers.{layer}.{role}.weight", TARGET_SHAPE, True) for role in TARGET_ROLES]
        rows += [(f"model.layers.{layer}.{name}.weight", NORM_SHAPE, False) for name in NORMS]
    return sorted(rows, key=lambda row: row[0].encode("utf-8"))


def source_digest(name: str) -> str:
    key = "model.embed_tokens.weight" if name == "lm_head.weight" else name
    return sha(b"source:" + key.encode())


@dataclass
class Fixture:
    artifacts: Path
    report: Path
    closeout: Path

    def build(self) -> dict[str, Any]:
        return B.build_oracle(self.artifacts, self.report, self.closeout)


Edit = Callable[[str, Any], Any]
RawEdit = Callable[[str, str], str]


class Writer:
    def __init__(self, root: Path, edit: Edit | None, raw_edit: RawEdit | None) -> None:
        self.root = root
        self.edit = edit
        self.raw_edit = raw_edit
        self.hashes: dict[str, str] = {}
        self.sizes: dict[str, int] = {}

    def json(self, relative: str, doc: Any) -> str:
        if self.edit is not None:
            doc = self.edit(relative, copy.deepcopy(doc))
        text = json.dumps(doc, indent=1)
        if self.raw_edit is not None:
            text = self.raw_edit(relative, text)
        return self.raw(relative, text.encode("utf-8"))

    def raw(self, relative: str, data: bytes) -> str:
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        self.hashes[relative] = sha(data)
        self.sizes[relative] = len(data)
        return self.hashes[relative]


def score_records(
    writer: Writer, run: str, folder: str, values: ArmValues, seed: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    nll = writer.raw(f"{run}/{folder}/wikitext/nll.npy", f"nll-{seed}".encode())
    items = writer.raw(f"{run}/{folder}/arc/items.jsonl", f"items-{seed}".encode())
    wikitext = {
        "alignment_check": None,
        "joined_text_sha256": sha(b"joined"),
        "max_targets": None,
        "mean_nll": math.log(values.ppl),
        "nll_file": f"{folder}/wikitext/nll.npy",
        "nll_sha256": nll,
        "ppl": values.ppl,
        "row_count": 4358,
        "row_order_sha256": sha(b"row-order"),
        "schema_version": 1,
        "target_count": 299077,
        "token_count": 299078,
        "token_sha256": sha(b"tokens"),
        "total_nll": math.log(values.ppl) * 299077,
    }
    arc = {
        "acc": values.correct / N,
        "acc_norm": values.norm / N,
        "alignment_check": None,
        "choice_counts": [4] * 3,
        "choices_total": 9501,
        "correct_count": values.correct,
        "correct_norm_count": values.norm,
        "item_order_sha256": sha(b"item-order"),
        "items_file": f"{folder}/arc/items.jsonl",
        "items_sha256": items,
        "merge_events": 0,
        "n": N,
        "schema_version": 1,
        "smoke_evidence_file": None,
        "smoke_evidence_sha256": None,
        "tokenization_sha256": sha(b"tokenization"),
    }
    return wikitext, arc


NONPAYLOAD = {"config.json": 726, "tokenizer.json": 1000}


def make_archive(
    tmp_path: Path,
    values: dict[str, ArmValues] | None = None,
    *,
    edit: Edit | None = None,
    raw_edit: RawEdit | None = None,
    report_values: dict[str, ArmValues] | None = None,
) -> Fixture:
    values = TRUE_VALUES if values is None else values
    report_values = TRUE_VALUES if report_values is None else report_values
    root = tmp_path / "artifacts"
    (root / "runs").mkdir(parents=True)
    w = Writer(root, edit, raw_edit)
    mag, cmp_ = B.MAGNITUDE_RUN, B.COMPARISON_RUN
    names = tensor_names()

    # Magnitude package, scores and workers.
    mag_tensors: dict[str, Any] = {}
    target_streams = untouched_words = 0
    index = 0
    for name, shape, target in names:
        numel = math.prod(shape)
        row: dict[str, Any] = {"shape": list(shape), "target": target,
                               "source_sha256": source_digest(name)}
        if target:
            row.update(decoded_sha256=sha(b"mag:" + name.encode()), prefix=f"t{index:04d}",
                       protected_elements=PROTECTED)
            index += 1
            target_streams += ((3 * (numel - PROTECTED) + 7) // 8 + (numel + 7) // 8
                               + 2 * PROTECTED + 4 * (numel // 128))
        else:
            row["decoded_sha256"] = row["source_sha256"]
            untouched_words += 2 * numel
        mag_tensors[name] = row
    mag_files: dict[str, dict[str, Any]] = {
        **{name: {"bytes": size, "sha256": sha(name.encode())} for name, size in NONPAYLOAD.items()},
        "targets.safetensors": {"bytes": target_streams + 56 + 900, "sha256": sha(b"t")},
        "untouched.safetensors": {"bytes": untouched_words + 300, "sha256": sha(b"u")},
    }
    target_elements = sum(math.prod(s) for _, s, t in names if t)
    untouched_elements = sum(math.prod(s) for _, s, t in names if not t)
    mag_manifest_path = f"{mag}/{B.MAGNITUDE_PACKAGE}/manifest.json"
    w.json(mag_manifest_path, {
        "arm": B.MAGNITUDE_LABEL, "codebook_hex": ["0x0.0p+0"] * 7, "files": mag_files,
        "format": "codebook-fit10-v1", "group_size": 128, "mask_mode": "magnitude",
        "protected_elements": PROTECTED * 196, "source_sha256": SOURCE_STATE,
        "state_sha256": values["magnitude"].state, "target_elements": target_elements,
        "tensors": mag_tensors, "untouched_elements": untouched_elements, "updates": 10,
    })
    mag_complete = sum(row["bytes"] for row in mag_files.values()) + w.sizes[mag_manifest_path]
    w.json(f"{mag}/workers/{B.MAGNITUDE_LABEL}-decode/result.json", {
        "dense_sha256": sha(b"dense"),
        "package_inventory": {"manifest.json": {"bytes": w.sizes[mag_manifest_path],
                                                "sha256": w.hashes[mag_manifest_path]}},
        "package_unchanged": True, "state_sha256": values["magnitude"].state,
    })
    mag_wiki, mag_arc = score_records(w, mag, f"scores/{B.MAGNITUDE_LABEL}", values["magnitude"], "m")
    w.json(f"{mag}/scores/{B.MAGNITUDE_LABEL}/wikitext-score.json", mag_wiki)
    w.json(f"{mag}/scores/{B.MAGNITUDE_LABEL}/arc-score.json", mag_arc)
    w.json(f"{mag}/scores/{B.MAGNITUDE_LABEL}/load.json", {
        "state_sha256_after": values["magnitude"].state,
        "state_sha256_before": values["magnitude"].state,
    })
    w.json(f"{mag}/workers/{B.MAGNITUDE_LABEL}-score/result.json", {
        "anchor": values["magnitude"].state, "scores": {"arc": mag_arc, "wikitext": mag_wiki},
    })

    # Source inventory and freeze.
    inventory_path = f"{mag}/{B.MAGNITUDE_PACKAGE}/source_inventory.json"
    words = sum(2 * math.prod(s) for _, s, _ in names)
    checkpoint_bytes = words + 500
    w.json(inventory_path, {
        "model_id": "Qwen/Qwen3-0.6B", "revision": "c" * 40, "schema_version": 1,
        "source_bytes": checkpoint_bytes, "source_file": "model.safetensors",
        "source_sha256": sha(b"model.safetensors"),
        "tensors": [{"dtype": "BF16", "name": name, "nbytes": 2 * math.prod(shape),
                     "numel": math.prod(shape), "sha256": source_digest(name), "shape": list(shape),
                     "target": target} for name, shape, target in names],
    })
    w.json(f"{mag}/freeze.json", {
        "inventory_sha256": w.hashes[inventory_path],
        "observed_runtime": {
            "cuda": "12.8", "cudnn": "91002", "driver_version": "596.52",
            "gpu_name": "NVIDIA RTX A4500 Laptop GPU", "gpu_total_memory_bytes": 17179344896,
            "os_family": "nt", "packages": {"numpy": "2.2.6", "torch": "2.8.0+cu128"},
            "python": "3.11.5", "torch": "2.8.0+cu128",
        },
    })

    # HQQ4 package, scores and workers.
    hqq_tensors: dict[str, Any] = {}
    hqq_files: dict[str, Any] = {name: {"bytes": size, "sha256": sha(name.encode())}
                                 for name, size in NONPAYLOAD.items()}
    hqq_target_bytes = hqq_untouched_bytes = 0
    for position, (name, shape, target) in enumerate(names):
        numel = math.prod(shape)
        payload = f"tensor-{position:04d}.safetensors"
        row = {"decoded_sha256": sha(b"hqq:" + name.encode()) if target else source_digest(name),
               "file": payload, "metadata": {}, "shape": list(shape),
               "source_sha256": source_digest(name), "target": target}
        if target:
            row["metadata"] = {"axis": 1, "compute_dtype": "float32", "group_size": 128,
                               "nbits": 4, "packing": "4bit_u8", "scale": "float16",
                               "shape": list(shape), "unpack_view_dtype": "uint8",
                               "view_as_float": False, "zero": "float16"}
            size = numel // 2 + 4 * (numel // 128) + 120
            hqq_target_bytes += size
        else:
            size = 2 * numel + 88
            hqq_untouched_bytes += size
        hqq_files[payload] = {"bytes": size, "sha256": sha(payload.encode())}
        hqq_tensors[name] = row
    hqq_manifest_path = f"{cmp_}/{B.HQQ4_PACKAGE}/manifest.json"
    w.json(hqq_manifest_path, {
        "arm": "hqq4", "files": hqq_files, "format": "comparison-v1", "protected_elements": 0,
        "source_sha256": SOURCE_STATE, "state_sha256": values["hqq4"].state,
        "target_elements": target_elements, "tensors": hqq_tensors,
        "untouched_elements": untouched_elements, "vendor": {"files": {}},
    })
    hqq_complete = sum(row["bytes"] for row in hqq_files.values()) + w.sizes[hqq_manifest_path]
    w.json(f"{cmp_}/workers/hqq4-decode/result.json", {"state_sha256": values["hqq4"].state})
    hqq_wiki, hqq_arc = score_records(w, cmp_, "scores/hqq4", values["hqq4"], "h")
    w.json(f"{cmp_}/scores/hqq4/wikitext-score.json", hqq_wiki)
    w.json(f"{cmp_}/scores/hqq4/arc-score.json", hqq_arc)
    w.json(f"{cmp_}/scores/hqq4/load.json", {"state_sha256_after": values["hqq4"].state,
                                             "state_sha256_before": values["hqq4"].state})
    w.json(f"{cmp_}/workers/hqq4-score/result.json", {
        "anchor": values["hqq4"].state, "scores": {"arc": hqq_arc, "wikitext": hqq_wiki},
    })
    hqq_payload = hqq_target_bytes + hqq_untouched_bytes
    w.json(f"{cmp_}/summary.json", {"descriptive_results": {"rows": {"hqq4": {"sizes": {
        "complete_bytes": hqq_complete, "payload_bytes": hqq_payload,
        "target_payload_bytes": hqq_target_bytes, "untouched_payload_bytes": hqq_untouched_bytes,
    }}}}})

    # Original evidence and the Magnitude run summary.
    orig_wiki, orig_arc = score_records(w, mag, B.ORIGINAL_EVIDENCE, values["original"], "o")
    verified: list[dict[str, Any]] = [{"nbytes": size, "path": name, "sha256": sha(name.encode())}
                                      for name, size in NONPAYLOAD.items()]
    verified.append({"nbytes": checkpoint_bytes, "path": "model.safetensors",
                     "sha256": sha(b"model.safetensors")})
    orig_complete = sum(row["nbytes"] for row in verified)
    mag_payload = mag_files["targets.safetensors"]["bytes"] + mag_files["untouched.safetensors"][
        "bytes"]
    evidence_keys = {
        "packages/hqq4/manifest.json": hqq_manifest_path,
        "scores/hqq4/wikitext-score.json": f"{cmp_}/scores/hqq4/wikitext-score.json",
        "scores/hqq4/arc-score.json": f"{cmp_}/scores/hqq4/arc-score.json",
        "scores/hqq4/load.json": f"{cmp_}/scores/hqq4/load.json",
        "scores/hqq4/wikitext/nll.npy": f"{cmp_}/scores/hqq4/wikitext/nll.npy",
        "scores/hqq4/arc/items.jsonl": f"{cmp_}/scores/hqq4/arc/items.jsonl",
        "workers/hqq4-score/result.json": f"{cmp_}/workers/hqq4-score/result.json",
    }
    w.json(f"{mag}/summary.json", {
        "baselines": {
            "hqq4": {"provenance": {"evidence_hashes": {key: w.hashes[path]
                                                        for key, path in evidence_keys.items()}},
                     "sizes": {"complete_bytes": hqq_complete}},
            "original": {"arc": orig_arc, "sizes": {
                "checkpoint_bytes": checkpoint_bytes, "complete_bytes": orig_complete,
                "nonpayload_bytes": orig_complete - checkpoint_bytes,
                "payload_bytes": checkpoint_bytes, "verified_files": verified,
            }, "wikitext": orig_wiki},
        },
        "descriptive_results": {"rows": {B.MAGNITUDE_LABEL: {
            "scores": {"arc": mag_arc, "wikitext": mag_wiki},
            "sizes": {
                "complete_bytes": mag_complete, "nonpayload_bytes": mag_complete - mag_payload,
                "packed_mask_stream_bytes": 196 * ((math.prod(TARGET_SHAPE) + 7) // 8),
                "payload_bytes": mag_payload,
                "target_payload_bytes": mag_files["targets.safetensors"]["bytes"],
                "untouched_payload_bytes": mag_files["untouched.safetensors"]["bytes"],
            },
        }}},
    })

    complete = {"original": orig_complete, "hqq4": hqq_complete, "magnitude": mag_complete}
    labels = B.REPORT_ROWS
    rows = "\n".join(
        f"| Study | {labels[arm]} | {report_values[arm].ppl!r} | "
        f"{report_values[arm].norm / N * 100!r} | {complete[arm]} |"
        for arm in ("original", "hqq4", "magnitude")
    )
    report = tmp_path / "FINAL-STUDY-REPORT.md"
    report.write_text(
        "# Report\n\n| Study | Version | Perplexity | ARC | Bytes |\n|---|---|---:|---:|---:|\n"
        + rows
        + "\n| Golden spacing | Prime + Uniform3 fit10 | 30.3 | 44.6 | 1083119942 |\n",
        encoding="utf-8",
    )
    m = report_values["magnitude"]
    closeout = tmp_path / "CLOSEOUT.md"
    closeout.write_text(
        f"# Close\n\nMagnitude PPL{m.ppl!r}, ARC{m.norm}/{N} ({m.norm / N * 100!r}%), "
        f"package{complete['magnitude']}B. Versus Prime: ...\n",
        encoding="utf-8",
    )
    return Fixture(root, report, closeout)


@pytest.fixture
def archive(tmp_path: Path) -> Fixture:
    return make_archive(tmp_path)


@pytest.fixture
def oracle(archive: Fixture) -> dict[str, Any]:
    return archive.build()


# --------------------------------------------------------------------------- contents


def test_oracle_contents_from_fixture(oracle: dict[str, Any]) -> None:
    assert oracle["arm_order"] == ["original", "hqq4", "magnitude", "hqq8"]
    assert oracle["arms"]["hqq8"] == {"reference": "none (new arm)"}
    assert (oracle["n_targets"], oracle["n_items"]) == (299077, 2376)
    for arm, values in TRUE_VALUES.items():
        block = oracle["arms"][arm]
        assert block["reference"] == "archived"
        assert block["ppl"] == values.ppl and block["ppl_hex"] == values.ppl.hex()
        assert (block["correct_norm_count"], block["correct_count"]) == (values.norm,
                                                                        values.correct)
        assert block["state_sha256"] == values.state
        assert block["source_state_sha256"] == SOURCE_STATE
        assert (block["n_tensors"], block["n_target_tensors"], block["n_untouched_tensors"]) == (
            311, 196, 115)
        assert (block["n_targets"], block["n_items"]) == (299077, 2376)
        for key in ("items_jsonl", "nll_npy"):
            evidence = block["evidence_files"][key]
            assert not Path(evidence["path"]).is_absolute()
        assert block["evidence_files"]["nll_npy"]["sha256"] == block["nll_sha256"]
        assert block["archived_runtime"]["driver_version"] == "596.52"
        assert block["archived_runtime"]["source"].startswith(B.MAGNITUDE_RUN + "/freeze.json")
    original = oracle["arms"]["original"]
    assert original["digest_field"] == "source_sha256"
    assert all(set(row) == {"shape", "target", "source_sha256", "stream_bytes"}
               for row in original["tensors"].values())
    assert original["run_folder"] == f"{B.MAGNITUDE_RUN}/{B.ORIGINAL_EVIDENCE}"
    for arm in ("hqq4", "magnitude"):
        block = oracle["arms"][arm]
        assert block["digest_field"] == "decoded_sha256"
        assert block["digest_origin"]["manifest"]["entries"] == 311
        assert block["digest_origin"]["payload"]["payload_binaries_local"] is False
        assert all(row["decoded_sha256"] for row in block["tensors"].values())
    assert "tied alias" in oracle["state_framing"]["test_vectors"][0]["description"]


def test_package_bytes_are_derived_with_overhead(oracle: dict[str, Any]) -> None:
    numel = math.prod(TARGET_SHAPE)
    magnitude = oracle["arms"]["magnitude"]["package_bytes"]
    assert magnitude["streams_total"]["codes"] == 196 * ((3 * (numel - PROTECTED) + 7) // 8)
    assert magnitude["streams_total"]["mask"] == 196 * (numel // 8)
    assert magnitude["streams_total"]["protected"] == 196 * 2 * PROTECTED
    assert magnitude["streams_total"]["scales"] == 196 * 4 * (numel // 128)
    assert magnitude["streams_total"]["codebook"] == 56
    assert magnitude["container_overhead_by_file"] == {"targets.safetensors": 900,
                                                       "untouched.safetensors": 300}
    assert magnitude["container_overhead_bytes"] == 1200
    hqq4 = oracle["arms"]["hqq4"]["package_bytes"]
    assert hqq4["streams_total"]["packed"] == 196 * numel // 2
    assert hqq4["streams_total"]["scale"] == hqq4["streams_total"]["zero"] == 196 * 2 * 2
    assert hqq4["container_overhead_bytes"] == 196 * 120 + 115 * 88
    original = oracle["arms"]["original"]["package_bytes"]
    assert original["container_overhead_bytes"] == 500
    for arm in ("original", "hqq4", "magnitude"):
        package = oracle["arms"][arm]["package_bytes"]
        assert "payload binaries were not read" in package["derivation"]
        assert package["payload_bytes"] == (package["streams_total_bytes"]
                                            + package["container_overhead_bytes"])


def test_oracle_holds_no_absolute_path(oracle: dict[str, Any], archive: Fixture) -> None:
    text = B.oracle_bytes(oracle).decode("utf-8")
    assert str(archive.artifacts) not in text
    assert json.dumps(str(archive.artifacts))[1:-1] not in text
    assert not re.search(r"[A-Za-z]:[\\/]|/Users/|/home/|/mnt/", text)


# --------------------------------------------------------------------------- writing


def test_write_creates_new_folder_and_refuses_reuse(oracle: dict[str, Any],
                                                    archive: Fixture) -> None:
    folder = B.write_oracle(oracle, archive.artifacts, "20261022T120000Z")
    assert folder == archive.artifacts / "runs" / "parity-oracle-20261022T120000Z"
    assert sorted(path.name for path in folder.iterdir()) == ["SHA256SUMS", "oracle.json"]
    sums = B.verify_sums(folder)
    assert sums == {"oracle.json": sha((folder / "oracle.json").read_bytes())}
    assert B.load_oracle(folder / "oracle.json") == json.loads(B.oracle_bytes(oracle))
    with pytest.raises(B.OracleError, match=r"output folder already exists: "
                       r"runs/parity-oracle-20261022T120000Z"):
        B.write_oracle(oracle, archive.artifacts, "20261022T120000Z")
    with pytest.raises(B.OracleError, match="stamp must look like"):
        B.write_oracle(oracle, archive.artifacts, "../x")


def test_sums_detect_tampered_and_extra_files(oracle: dict[str, Any], archive: Fixture) -> None:
    folder = B.write_oracle(oracle, archive.artifacts, "20261022T120001Z")
    data = (folder / "oracle.json").read_bytes()
    (folder / "oracle.json").write_bytes(data.replace(b'"kind"', b'"kinD"', 1))
    with pytest.raises(B.OracleError, match="SHA-256 mismatch for oracle.json"):
        B.verify_sums(folder)
    (folder / "oracle.json").write_bytes(data)
    (folder / "extra.json").write_bytes(b"{}")
    with pytest.raises(B.OracleError, match="listed files differ from the folder"):
        B.verify_sums(folder)


def test_main_writes_oracle_folder(archive: Fixture, capsys: pytest.CaptureFixture[str]) -> None:
    assert B.main([
        "--artifacts-root", str(archive.artifacts), "--final-report", str(archive.report),
        "--closeout", str(archive.closeout), "--stamp", "20261022T120002Z",
    ]) == 0
    folder = archive.artifacts / "runs" / "parity-oracle-20261022T120002Z"
    loaded = B.load_oracle(folder / "oracle.json")
    assert loaded["provenance"]["generated_utc"] == "20261022T120002Z"
    out = capsys.readouterr().out
    assert "oracle folder: runs/parity-oracle-20261022T120002Z" in out
    assert "hqq8: reference none (new arm)" in out


# --------------------------------------------------------------------------- must-fail fixtures


def test_swapped_arm_values_fail_close_out(tmp_path: Path) -> None:
    swapped = {**TRUE_VALUES,
               "hqq4": replace(TRUE_VALUES["magnitude"], state=TRUE_VALUES["hqq4"].state),
               "magnitude": replace(TRUE_VALUES["hqq4"], state=TRUE_VALUES["magnitude"].state)}
    fixture = make_archive(tmp_path, swapped)
    with pytest.raises(B.OracleError, match=r"close-out mismatch: hqq4 PPL 19\.228288743536336"):
        fixture.build()


def test_swapped_arm_blocks_fail_pins(oracle: dict[str, Any]) -> None:
    arms = oracle["arms"]
    arms["hqq4"], arms["magnitude"] = arms["magnitude"], arms["hqq4"]
    with pytest.raises(B.OracleError, match=r"pinned value mismatch: hqq4 PPL"):
        B.check_pinned(oracle)


def test_pins_reject_state_prefix_and_count(oracle: dict[str, Any]) -> None:
    oracle["arms"]["magnitude"]["state_sha256"] = "0" * 64
    with pytest.raises(B.OracleError, match="pinned value mismatch: magnitude state digest"):
        B.check_pinned(oracle)
    oracle["arms"]["original"]["correct_norm_count"] = 1324
    with pytest.raises(B.OracleError, match="pinned value mismatch: original ARC norm count"):
        B.check_pinned(oracle)


def test_duplicate_arm_key_in_oracle_fails(oracle: dict[str, Any], tmp_path: Path) -> None:
    text = B.oracle_bytes(oracle).decode("utf-8")
    duplicated = text.replace('"arms": {', '"arms": {\n  "magnitude": {"reference": "none"},', 1)
    path = tmp_path / "oracle.json"
    path.write_text(duplicated, encoding="utf-8")
    with pytest.raises(B.OracleError, match="duplicate key 'magnitude' in oracle.json"):
        B.load_oracle(path)


def test_duplicate_arm_key_in_archived_input_fails(tmp_path: Path) -> None:
    def duplicate(relative: str, text: str) -> str:
        if relative == f"{B.MAGNITUDE_RUN}/summary.json":
            return text.replace('"baselines": {', '"baselines": {\n "original": {},', 1)
        return text

    fixture = make_archive(tmp_path, raw_edit=duplicate)
    with pytest.raises(B.OracleError, match=r"duplicate key 'original' in "
                       r"runs/magnitude-20261015-01/summary.json"):
        fixture.build()


@pytest.mark.parametrize("empty", [None, "", [], {}])
def test_present_but_empty_key_fails(tmp_path: Path, empty: object) -> None:
    def blank(relative: str, doc: Any) -> Any:
        if relative.endswith(f"{B.MAGNITUDE_LABEL}/wikitext-score.json"):
            doc["ppl"] = empty
        return doc

    fixture = make_archive(tmp_path, edit=blank)
    with pytest.raises(B.OracleError, match=r"empty key 'ppl' in runs/magnitude-20261015-01/"
                       r"scores/magnitude-uniform3-fit10/wikitext-score.json"):
        fixture.build()


def test_missing_key_fails(tmp_path: Path) -> None:
    def drop(relative: str, doc: Any) -> Any:
        if relative == f"{B.MAGNITUDE_RUN}/summary.json":
            del doc["baselines"]["original"]["arc"]["correct_norm_count"]
        return doc

    fixture = make_archive(tmp_path, edit=drop)
    with pytest.raises(B.OracleError, match=r"missing key 'correct_norm_count' in "
                       r"runs/magnitude-20261015-01/summary.json.baselines.original.arc"):
        fixture.build()


def test_oracle_schema_rejects_missing_and_empty_keys(oracle: dict[str, Any]) -> None:
    broken = json.loads(B.oracle_bytes(oracle))
    del broken["arms"]["magnitude"]["nll_sha256"]
    with pytest.raises(B.OracleError, match=r"oracle.arms.magnitude: keys missing \['nll_sha256'\]"):
        B.validate_oracle(broken)
    empty = json.loads(B.oracle_bytes(oracle))
    empty["arms"]["hqq4"]["tokenization_sha256"] = ""
    with pytest.raises(B.OracleError, match="empty value at oracle.arms.hqq4.tokenization_sha256"):
        B.validate_oracle(empty)
    unmarked = json.loads(B.oracle_bytes(oracle))
    unmarked["arms"]["hqq8"] = {"reference": "archived"}
    with pytest.raises(B.OracleError, match="hqq8 must be marked reference: none"):
        B.validate_oracle(unmarked)


def test_close_out_report_value_must_match(tmp_path: Path) -> None:
    one_ulp = math.nextafter(TRUE_VALUES["original"].ppl, math.inf)
    off = {**TRUE_VALUES, "original": replace(TRUE_VALUES["original"], ppl=one_ulp)}
    fixture = make_archive(tmp_path, report_values=off)
    with pytest.raises(B.OracleError, match="close-out mismatch: original PPL"):
        fixture.build()


def test_evidence_file_bytes_bound_by_hash(archive: Fixture) -> None:
    nll = archive.artifacts / B.MAGNITUDE_RUN / B.ORIGINAL_EVIDENCE / "wikitext" / "nll.npy"
    nll.write_bytes(b"changed")
    with pytest.raises(B.OracleError, match="nll.npy SHA-256 differs from the record"):
        archive.build()


def test_decode_worker_must_have_checked_the_manifest(tmp_path: Path) -> None:
    def tamper(relative: str, doc: Any) -> Any:
        if relative.endswith(f"{B.MAGNITUDE_LABEL}-decode/result.json"):
            doc["package_inventory"]["manifest.json"]["sha256"] = "0" * 64
        return doc

    fixture = make_archive(tmp_path, edit=tamper)
    with pytest.raises(B.OracleError, match="decode worker did not check this manifest"):
        fixture.build()


def test_reused_hqq4_evidence_hashes_bind_the_comparison_folder(tmp_path: Path) -> None:
    def tamper(relative: str, doc: Any) -> Any:
        if relative == f"{B.MAGNITUDE_RUN}/summary.json":
            doc["baselines"]["hqq4"]["provenance"]["evidence_hashes"][
                "packages/hqq4/manifest.json"] = "0" * 64
        return doc

    fixture = make_archive(tmp_path, edit=tamper)
    with pytest.raises(B.OracleError, match="recorded hash of packages/hqq4/manifest.json"):
        fixture.build()


def test_magnitude_mask_stream_must_match_archived_record(tmp_path: Path) -> None:
    def tamper(relative: str, doc: Any) -> Any:
        if relative == f"{B.MAGNITUDE_RUN}/summary.json":
            doc["descriptive_results"]["rows"][B.MAGNITUDE_LABEL]["sizes"][
                "packed_mask_stream_bytes"] += 1
        return doc

    fixture = make_archive(tmp_path, edit=tamper)
    with pytest.raises(B.OracleError, match="derived mask stream differs"):
        fixture.build()


def test_manifests_must_agree_on_source_digests(tmp_path: Path) -> None:
    def tamper(relative: str, doc: Any) -> Any:
        if relative.endswith(f"{B.HQQ4_PACKAGE}/manifest.json"):
            doc["tensors"]["model.norm.weight"]["source_sha256"] = "0" * 64
            doc["tensors"]["model.norm.weight"]["decoded_sha256"] = "0" * 64
        return doc

    fixture = make_archive(tmp_path, edit=tamper)
    with pytest.raises(B.OracleError, match=r"model.norm.weight: source tensor differs"):
        fixture.build()


def test_non_finite_json_constant_fails() -> None:
    with pytest.raises(B.OracleError, match="non-finite JSON constant NaN in x.json"):
        B.loads_strict('{"ppl": NaN}', "x.json")


def test_unsafe_archive_paths_are_refused(archive: Fixture) -> None:
    view = B.Archive(archive.artifacts)
    for bad in ("../x.json", "/abs.json", "C:/x.json", "runs\\x.json", "runs//x.json", "./x.json",
                "runs/"):
        with pytest.raises(B.OracleError, match="unsafe archive path"):
            view.path(bad)


# --------------------------------------------------------------------------- state framing


def torch_state(tensors: tuple[tuple[str, tuple[int, ...], tuple[int, ...]], ...]) -> Any:
    import torch

    state: dict[str, Any] = {}
    for name, shape, words in tensors:
        signed = [word - 0x10000 if word >= 0x8000 else word for word in words]
        state[name] = torch.tensor(signed, dtype=torch.int16).view(torch.bfloat16).reshape(shape)
    return state


def test_framing_equals_archived_implementations(oracle: dict[str, Any]) -> None:
    from quantlab import state_digest
    from quantlab.codebook_decoder import state_hash

    for description, tensors in B.FRAMING_VECTORS:
        own = B.state_sha256({name: (shape, B.bf16_bytes(words)) for name, shape, words in tensors})
        state = torch_state(tensors)
        assert own == state_digest(state) == state_hash(state), description
    recorded = [vector["sha256"] for vector in oracle["state_framing"]["test_vectors"]]
    assert recorded == [
        B.state_sha256({n: (s, B.bf16_bytes(w)) for n, s, w in tensors})
        for _, tensors in B.FRAMING_VECTORS
    ]


def _state(*rows: tuple[str, tuple[int, ...], tuple[int, ...]]) -> dict[str, Any]:
    return {name: (shape, B.bf16_bytes(words)) for name, shape, words in rows}


def test_framing_alias_hashed_twice_differs_from_once() -> None:
    tied = (0x3F80, 0x4000, 0xBF80, 0x0000)
    twice = _state(("lm_head.weight", (2, 2), tied), ("model.embed_tokens.weight", (2, 2), tied))
    once = _state(("model.embed_tokens.weight", (2, 2), tied))
    assert B.state_sha256(twice) != B.state_sha256(once)


def test_framing_name_order_matters() -> None:
    rows = [("a.weight", (2,), b"\x80\x3f\x00\x40"), ("b.weight", (2,), b"\x00\x00\x80\x3f")]
    assert B.framed_state_digest(rows) != B.framed_state_digest(list(reversed(rows)))
    forward = {name: (shape, raw) for name, shape, raw in rows}
    backward = {name: (shape, raw) for name, shape, raw in reversed(rows)}
    assert B.state_sha256(forward) == B.state_sha256(backward) == B.framed_state_digest(rows)


def test_framing_dimension_change_differs() -> None:
    words = (0x3F80, 0x4000, 0xBF80, 0x0000)
    assert B.state_sha256(_state(("w", (2, 2), words))) != B.state_sha256(
        _state(("w", (4, 1), words)))


def test_framing_bf16_signed_zero_differs() -> None:
    negative = B.state_sha256(_state(("w", (2,), (0x8000, 0x3F80))))
    positive = B.state_sha256(_state(("w", (2,), (0x0000, 0x3F80))))
    assert negative != positive


def test_framing_refuses_non_finite_and_bad_length() -> None:
    with pytest.raises(B.OracleError, match="non-finite BF16 word in w"):
        B.state_sha256(_state(("w", (1,), (0x7F80,))))
    with pytest.raises(B.OracleError, match="byte length does not match shape for w"):
        B.framed_state_digest([("w", (2,), b"\x00\x00")])


# --------------------------------------------------------------------------- independence


FORBIDDEN = re.compile(r"^(quantlab\.hf32_|cloudrun(\.|$))")


def forbidden_imports(source: str) -> list[str]:
    found: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            names = [base] + [f"{base}.{alias.name}" for alias in node.names]
        else:
            continue
        found += [name for name in names if FORBIDDEN.match(name)]
    return found


def test_builder_imports_only_the_standard_library() -> None:
    tree = ast.parse(BUILDER.read_text(encoding="utf-8"))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            modules.add((node.module or "").split(".")[0])
    assert modules <= set(sys.stdlib_module_names) | {"__future__"}, modules
    assert forbidden_imports(BUILDER.read_text(encoding="utf-8")) == []
    # The scanner is not vacuous: planted imports are found.
    planted = (
        "from quantlab import hf32_codec\nimport cloudrun.score\nfrom quantlab.hf32_load import x"
    )
    assert forbidden_imports(planted) == ["quantlab.hf32_codec", "cloudrun.score",
                                          "quantlab.hf32_load", "quantlab.hf32_load.x"]


def test_builder_run_loads_no_hf32_or_cloudrun_module(archive: Fixture) -> None:
    program = textwrap.dedent(
        """
        import importlib.util, json, sys
        from pathlib import Path
        builder, artifacts, report, closeout = sys.argv[1:5]
        spec = importlib.util.spec_from_file_location("build_parity_oracle", builder)
        module = importlib.util.module_from_spec(spec)
        sys.modules["build_parity_oracle"] = module
        spec.loader.exec_module(module)
        module.build_oracle(Path(artifacts), Path(report), Path(closeout))
        print(json.dumps(sorted(sys.modules)))
        """
    )
    result = subprocess.run(
        [sys.executable, "-I", "-c", program, str(BUILDER), str(archive.artifacts),
         str(archive.report), str(archive.closeout)],
        capture_output=True, text=True, check=True, timeout=300,
    )
    loaded = json.loads(result.stdout.strip().splitlines()[-1])
    assert "build_parity_oracle" in loaded
    assert [name for name in loaded if FORBIDDEN.match(name)] == []
    assert [name for name in loaded if name == "quantlab" or name.startswith("quantlab.")] == []


def test_builder_holds_no_absolute_path_constant() -> None:
    absolute = re.compile(r"^([A-Za-z]:|/Users/|/home/|/mnt/|\\\\)")
    constants = [
        node.value for node in ast.walk(ast.parse(BUILDER.read_text(encoding="utf-8")))
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    ]
    assert [value for value in constants if absolute.match(value)] == []
    assert "gowth" not in BUILDER.read_text(encoding="utf-8")


# --------------------------------------------------------------------------- real archive

REAL_ARTIFACTS = Path(os.environ.get("QUANTLAB_ARTIFACTS_ROOT", REPO / "artifacts"))
REAL_PRD = Path(os.environ.get("QUANTLAB_PRD_ROOT", REPO.parent / "prd" / "quantization"))
real_archive = pytest.mark.skipif(
    not (REAL_ARTIFACTS / "runs" / "magnitude-20261015-01").is_dir(),
    reason="artifacts root absent (set QUANTLAB_ARTIFACTS_ROOT)",
)

# PLAN.md P4 "Pinned expected values", written here independently of the builder.
PLAN_PINS = {
    "original": (18.176556402153462, 1323, None),
    "hqq4": (24.22705146056321, 1125, "7a887170"),
    "magnitude": (19.228288743536336, 1387, "cd03351e"),
}


def assert_plan_pins(oracle: dict[str, Any]) -> None:
    for arm, (ppl, norm, prefix) in PLAN_PINS.items():
        block = oracle["arms"][arm]
        assert block["ppl"] == ppl, arm
        assert block["correct_norm_count"] == norm, arm
        if prefix is not None:
            assert block["state_sha256"].startswith(prefix), arm
        assert (block["n_targets"], block["n_items"]) == (299077, 2376)
        assert block["n_tensors"] == 311 and block["n_target_tensors"] == 196
        assert block["digest_origin"]
    assert oracle["arms"]["hqq8"] == {"reference": "none (new arm)"}


@real_archive
def test_real_archive_builds_pinned_oracle() -> None:
    report = REAL_PRD / "FINAL-STUDY-REPORT.md"
    closeout = REAL_PRD / "magnitude-study" / "CLOSEOUT.md"
    if not (report.is_file() and closeout.is_file()):
        pytest.fail("artifacts root present but PRD close-out reports not found "
                    "(set QUANTLAB_PRD_ROOT)")
    oracle = B.build_oracle(REAL_ARTIFACTS, report, closeout)
    assert_plan_pins(oracle)
    for arm in ("hqq4", "magnitude"):
        assert oracle["arms"][arm]["digest_origin"]["payload"]["payload_binaries_local"] is False
    original = oracle["arms"]["original"]
    assert original["package_bytes"]["complete_bytes"] == 1519182365
    assert oracle["arms"]["hqq4"]["package_bytes"]["complete_bytes"] == 873034928
    assert oracle["arms"]["magnitude"]["package_bytes"]["complete_bytes"] == 1083120227
    assert oracle["arms"]["magnitude"]["package_bytes"]["streams_total"]["mask"] == 55050240


@real_archive
def test_real_oracle_folders_verify() -> None:
    # Evidence folders are never deleted. Every folder must keep its SHA-256 manifest; the newest
    # (UTC stamps sort in time order) is the current oracle and must pass schema and pins.
    folders = sorted((REAL_ARTIFACTS / "runs").glob("parity-oracle-*"))
    assert folders, "no runs/parity-oracle-* folder under the artifacts root"
    for folder in folders:
        B.verify_sums(folder)
    assert_plan_pins(B.load_oracle(folders[-1] / "oracle.json"))
