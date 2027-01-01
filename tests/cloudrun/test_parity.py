"""Small on-disk parity fixtures; no existing artifact is ever changed."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from safetensors.numpy import save_file

from cloudrun import arms, parity, stages
from quantlab import hf32_contract as C
from scripts import check_cross_device
from tests.hf32.support import synthetic_profile

BASE_PPL = math.exp(math.log(1000.0))
PROVENANCE = {"source_sha": "1" * 40, "archive_sha256": "2" * 64,
              "lock_sha256": "3" * 64, "image_digest": "sha256:" + "4" * 64,
              "model_revision": "5" * 40}


def test_parity_report_names_all_evidence(case: dict[str, Any]) -> None:
    report = compare(case)
    assert report["format"] == "cloudrun-parity-v3", "bound receipts require parity v3"
    expected = {}
    for arm in arms.ARMS:
        root = case["run"] / arm
        paths = ["validation-summary.json", "package/manifest.json",
                 "scored/score/score-summary.json", "scored/score/wikitext/nll.npy",
                 "scored/score/arc/items.jsonl"]
        expected[arm] = {name: checksum(root / name) for name in paths}
    assert report.get("evidence", {}).get("arms") == expected, "every consumed arm file needs its own SHA256"
    repeat = report["evidence"]["hqq4_repeat"]
    assert repeat.get("root") == Path(os.path.relpath(case["hqq4_repeat"], case["run"])).as_posix(), "the repeat location must be named relative to L1"
    assert repeat.get("files") == {name: checksum(case["hqq4_repeat"] / name)
                               for name in ("validation-summary.json", "package/manifest.json")}, "both repeat files need hashes"
    assert report["profile"] == case["profile"].name
    assert report["oracle_sha256"] == checksum(case["oracle"])


def test_admit_l1_returns_report_digest(case: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    compare(case)
    monkeypatch.setattr(parity, "ORACLE_SHA256", checksum(case["oracle"]))
    admit = getattr(parity, "admit_l1", None)
    assert callable(admit), "both consumers need one L1 admission check"
    assert admit(case["run"], case["out"], case["profile"]) == checksum(case["out"]), "admission must return the consumed report SHA256"


def test_admission_survives_relocated_run(case: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    report_path = tmp_path / "external-parity.json"
    compare(case, out=report_path)
    monkeypatch.setattr(parity, "ORACLE_SHA256", checksum(case["oracle"]))
    destination = tmp_path / "moved"
    shutil.copytree(case["run"], destination / "run")
    shutil.copytree(case["hqq4_repeat"], destination / "repeat")
    old_validation = case["hqq4_repeat"] / arms.VALIDATION_SUMMARY
    old_validation.rename(old_validation.with_suffix(".old"))
    admitted = ""
    try:
        admitted = parity.admit_l1(destination / "run", report_path, case["profile"])
    except (parity.ParityRefused, FileNotFoundError, C.HF32Error):
        pass
    assert admitted == checksum(report_path), "receipt locations must survive copying the L1 evidence tree"


L1_FAULTS = ["stale", "stale-swapped-nll", "foreign", "v2", "rejected-swapped-nll", "null-input-run-id",
             "wrong-manifest-binding", "wrong-validation-manifest", "mixed-provenance", "repeat-provenance", "oracle",
             "profile", "stop", "inexact", "stop-type", "exact-type"]


def refresh_report_hashes(run: Path, report_path: Path) -> None:
    """Keep receipt hashes current to isolate identity checks from stale-file checks."""
    report = parity.read_json(report_path)
    for arm, files in report["evidence"]["arms"].items():
        for name in files:
            files[name] = checksum(run / arm / name)
    repeat = report["evidence"]["hqq4_repeat"]
    for name in repeat["files"]:
        repeat["files"][name] = checksum(run / repeat["root"] / name)
    write_json(report_path, report)


def damage_l1(case: dict[str, Any], report_path: Path, fault: str) -> None:
    value: object
    root = case["run"] / "original"
    score_path = root / "scored" / arms.SCORE_SUMMARY
    if fault == "stale":
        path = root / arms.VALIDATION_SUMMARY
        path.write_bytes(path.read_bytes() + b"\n")
    elif fault == "foreign":
        foreign = case["run"].parent / "foreign-run"
        shutil.copytree(case["run"], foreign)
        edit_json(foreign / "original" / arms.VALIDATION_SUMMARY, "run_id", "foreign-encode")
        edit_json(foreign / "original/scored" / arms.SCORE_SUMMARY, "input_run_id", "foreign-encode")
        report = compare(case, run=foreign, out=report_path.parent / "foreign-parity.json")
        assert not report["stop"], "the foreign receipt must pass for its own files"
        write_json(report_path, report)
    elif fault in ("rejected-swapped-nll", "stale-swapped-nll"):
        path = root / "scored/score/wikitext/nll.npy"
        values = np.load(path)
        values[0], values[1] = values[1], values[0]
        np.save(path, values)
        for field in ("nll.sha256", "wikitext.nll_sha256"):
            edit_json(score_path, field, checksum(path))
        report = compare(case, out=report_path.parent / "rejected-parity.json")
        assert report["stop"] and not report["exact"], "swapped NLL values must produce a rejected L1 receipt"
        if fault == "rejected-swapped-nll":
            write_json(report_path, report)
    elif fault == "wrong-validation-manifest":
        edit_json(root / arms.VALIDATION_SUMMARY, "manifest_sha256", "0" * 64)
        edit_json(score_path, "input_manifest_sha256", "0" * 64)
        refresh_report_hashes(case["run"], report_path)
    elif fault in ("null-input-run-id", "wrong-manifest-binding", "mixed-provenance", "repeat-provenance"):
        path, field, value = {
            "null-input-run-id": (score_path, "input_run_id", None),
            "wrong-manifest-binding": (score_path, "input_manifest_sha256", "0" * 64),
            "mixed-provenance": (score_path, "provenance.source_sha", "0" * 40),
            "repeat-provenance": (case["hqq4_repeat"] / arms.VALIDATION_SUMMARY, "provenance.source_sha", "0" * 40),
        }[fault]
        edit_json(path, field, value)
        refresh_report_hashes(case["run"], report_path)
    else:
        field, value = {"v2": ("format", "cloudrun-parity-v2"), "oracle": ("oracle_sha256", "0" * 64),
                        "profile": ("profile", "other"), "stop": ("stop", True), "inexact": ("exact", False),
                        "stop-type": ("stop", 0), "exact-type": ("exact", 1)}[fault]
        edit_json(report_path, field, value)


@pytest.mark.parametrize("fault", L1_FAULTS)
def test_admit_l1_refuses_unadmitted_evidence(case: dict[str, Any], monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    compare(case)
    monkeypatch.setattr(parity, "ORACLE_SHA256", checksum(case["oracle"]))
    damage_l1(case, case["out"], fault)
    refused = False
    try:
        parity.admit_l1(case["run"], case["out"], case["profile"])
    except parity.ParityRefused:
        refused = True
    assert refused, "L1 admission must refuse " + fault


EVIDENCE_FILES = [(arm, name) for arm in arms.ARMS for name in (
    "validation-summary.json", "package/manifest.json", "scored/score/score-summary.json",
    "scored/score/wikitext/nll.npy", "scored/score/arc/items.jsonl")] + [
    ("hqq4_repeat", name) for name in ("validation-summary.json", "package/manifest.json")]


@pytest.mark.parametrize(("arm", "name"), EVIDENCE_FILES)
@pytest.mark.parametrize("fault", ["wrong", "missing"])
def test_admission_recomputes_every_evidence_hash(case: dict[str, Any], monkeypatch: pytest.MonkeyPatch,
                                                arm: str, name: str, fault: str) -> None:
    report = compare(case)
    monkeypatch.setattr(parity, "ORACLE_SHA256", checksum(case["oracle"]))
    files = report["evidence"]["hqq4_repeat"]["files"] if arm == "hqq4_repeat" else report["evidence"]["arms"][arm]
    if fault == "missing":
        del files[name]
    else:
        files[name] = "0" * 64
    write_json(case["out"], report)
    refused = False
    try:
        parity.admit_l1(case["run"], case["out"], case["profile"])
    except parity.ParityRefused:
        refused = True
    assert refused, "admission must recompute each required hash: " + arm + "/" + name


@pytest.mark.parametrize("fault", L1_FAULTS)
def test_cross_device_refuses_unadmitted_l1(cross_case: dict[str, Any], case: dict[str, Any], fault: str) -> None:
    damage_l1(case, cross_case["l1_parity"], fault)
    refused = False
    try:
        parity.compare_cross_device(**cross_case)
    except parity.ParityRefused:
        refused = True
    assert refused, "cross-device must refuse unadmitted L1: " + fault
    assert not cross_case["out"].exists(), "refused L1 must not emit a cross-device report"


def test_cross_device_records_admitted_report_hash(cross_case: dict[str, Any]) -> None:
    report = parity.compare_cross_device(**cross_case)
    assert report.get("l1_parity_sha256") == checksum(cross_case["l1_parity"]), "cross-device must name its admitted L1 receipt"


def test_the_d10_rule_reads_the_report_the_comparer_really_writes(
    cross_case: dict[str, Any], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Writer meets reader: a field the comparer renames must turn this red, not pass by default."""
    report = parity.compare_cross_device(**cross_case)
    written = json.loads(cross_case["out"].read_bytes())
    assert written == json.loads(json.dumps(report))
    monkeypatch.setattr(check_cross_device, "PROFILE", written["profile"])  # the fixture's own profile
    l1 = check_cross_device.read_l1_parity(cross_case["l1_parity"].read_bytes(), written)
    result = check_cross_device.evaluate(written, l1)
    assert result["stop"] is report["stop"] is False
    assert all(row["class_equal"] for row in result["deltas"].values())
    assert set(result["arms"]) == set(arms.ARMS)
    assert result["registered_rule"]["arc_disagreements_max"] == parity.ARC_DISAGREEMENTS_MAX
    assert result["environment_differences"] == {}


def test_cross_device_admits_l1_before_reading_l2(cross_case: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    def refuse(*args: Any) -> str:
        calls.append(args)
        raise parity.ParityRefused("admission sentinel")
    monkeypatch.setattr(parity, "admit_l1", refuse)
    cross_case["encodes"] = {}
    refused = False
    try:
        parity.compare_cross_device(**cross_case)
    except parity.ParityRefused as error:
        refused = str(error) == "admission sentinel"
    assert refused and calls == [(cross_case["l1_run"], cross_case["l1_parity"], cross_case["profile"])], "admission must run before any L2 read or validation"


@pytest.mark.parametrize("bucket", ["encodes", "scores", "repeats"])
def test_cross_device_refuses_l2_folders_inside_l1(cross_case: dict[str, Any], bucket: str) -> None:
    # Valid distinct L2 receipts under L1 isolate containment from the run-id guard.
    arm = "hqq4"
    root = cross_case["l1_run"] / "nested-l2"
    shutil.copytree(cross_case[bucket][arm], root)
    cross_case[bucket][arm] = root / ".." / root.name
    refused = False
    try:
        parity.compare_cross_device(**cross_case)
    except parity.ParityRefused:
        refused = True
    assert refused, "every L2 folder must resolve outside L1: " + bucket


def test_cross_device_refuses_l1_folders_as_l2(cross_case: dict[str, Any]) -> None:
    for arm in arms.ARMS:
        cross_case["encodes"][arm] = cross_case["l1_run"] / arm
        cross_case["scores"][arm] = cross_case["l1_run"] / arm / "scored"
    refused = False
    try:
        parity.compare_cross_device(**cross_case)
    except parity.ParityRefused:
        refused = True
    assert refused, "the L1 run folders cannot serve as L2 evidence"


@pytest.mark.parametrize(("l1_kind", "l1_arm"), [(kind, arm) for kind in ("encode", "score") for arm in arms.ARMS] + [("repeat", "hqq4")])
@pytest.mark.parametrize(("l2_kind", "l2_arm"), [(kind, arm) for kind in ("encodes", "scores") for arm in arms.ARMS] + [("repeats", arm) for arm in ("hqq4", "hqq8")])
def test_cross_device_refuses_every_l1_run_id(cross_case: dict[str, Any], case: dict[str, Any],
                                             l1_kind: str, l1_arm: str, l2_kind: str, l2_arm: str) -> None:
    if l1_kind == "repeat":
        path = case["hqq4_repeat"] / arms.VALIDATION_SUMMARY
    else:
        path = case["run"] / l1_arm / (arms.VALIDATION_SUMMARY if l1_kind == "encode" else "scored/" + arms.SCORE_SUMMARY)
    run_id = parity.read_json(path)["run_id"]
    name = arms.SCORE_SUMMARY if l2_kind == "scores" else arms.VALIDATION_SUMMARY
    edit_json(cross_case[l2_kind][l2_arm] / name, "run_id", run_id)
    if l2_kind == "encodes":
        edit_json(cross_case["scores"][l2_arm] / arms.SCORE_SUMMARY, "input_run_id", run_id)
    refused = False
    try:
        parity.compare_cross_device(**cross_case)
    except parity.ParityRefused:
        refused = True
    assert refused, "no L2 encode, score or repeat run id may equal any L1 run id"


def test_cross_device_help_names_environment_and_pull_files(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as error:
        parity.main(["cross-device", "--help"])
    assert error.value.code == 0
    help_text = " ".join(capsys.readouterr().out.split())
    for phrase in ("job environment", "floats exactly", "Linux", "score/score-summary.json",
                   "validation-summary.json", "score/arc/items.jsonl", "score/wikitext/nll.npy"):
        assert phrase in help_text, "cross-device help must name " + phrase


def test_cross_device_cli_requires_l1_parity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(parity, "compare_cross_device", lambda **kwargs: {"stop": False})
    args = ["cross-device", "--l1-run", str(tmp_path), "--out", str(tmp_path / "out")]
    for arm in arms.ARMS:
        args += ["--" + arm + "-encode", str(tmp_path), "--" + arm + "-score", str(tmp_path)]
    code: object = 0
    try:
        parity.main(args)
    except SystemExit as error:
        code = error.code
    assert code == 2, "cross-device requires an explicit --l1-parity FILE"


def test_cross_device_cli_forwards_explicit_parity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    def compare_spy(**kwargs: Any) -> dict[str, Any]:
        calls.append(kwargs)
        return {"stop": False}
    monkeypatch.setattr(parity, "compare_cross_device", compare_spy)
    path = tmp_path / "external-parity.json"
    args = ["cross-device", "--l1-run", str(tmp_path), "--l1-parity", str(path), "--out", str(tmp_path / "out")]
    for arm in arms.ARMS:
        args += ["--" + arm + "-encode", str(tmp_path), "--" + arm + "-score", str(tmp_path)]
    assert parity.main(args) == 0
    assert len(calls) == 1 and calls[0].get("l1_parity") == path, "cross-device CLI must forward the explicit L1 report path"


def test_load_score_recomputes_ppl_for_hqq8(case: dict[str, Any]) -> None:
    path = case["run"] / "hqq8/scored/score/score-summary.json"
    summary = json.loads(path.read_bytes())
    summary["ppl"] = summary["wikitext"]["ppl"] = 1001.0
    write_json(path, summary)
    refused = False
    try:
        parity.load_score(path.parents[1], arm="hqq8", profile="test-parity", anchor="a" * 64)
    except parity.ParityRefused:
        refused = True
    assert refused, "every score loader must recompute PPL from NLL, including HQQ8"


def test_mask_difference_stops_overall(case: dict[str, Any]) -> None:
    oracle = json.loads(case["oracle"].read_bytes())
    oracle["arms"]["magnitude"]["package_bytes"]["streams_total"]["mask"] += 1
    write_json(case["oracle"], oracle)
    assert compare(case)["stop"], "a one-byte mask difference must stop the whole comparison"


def edit_json(path: Path, field: str, value: Any = None, *, remove: bool = False) -> None:
    record = json.loads(path.read_bytes())
    parts = field.split(".")
    row = record
    for key in parts[:-1]:
        row = row[key]
    if remove:
        del row[parts[-1]]
    else:
        row[parts[-1]] = value
    write_json(path, record)


def test_equal_ppl_different_nll_is_inexact(case: dict[str, Any]) -> None:
    root = case["run"] / "magnitude/scored"
    path = root / "score/wikitext/nll.npy"
    values = np.load(path)
    values[0], values[1] = values[1], values[0]
    np.save(path, values)
    edit_json(root / "score/score-summary.json", "nll.sha256", checksum(path))
    edit_json(root / "score/score-summary.json", "wikitext.nll_sha256", checksum(path))
    report = compare(case)
    assert not report["arms"]["magnitude"]["nll_equal"], "NLL file equality is required separately from PPL"
    assert not report["exact"] and report["stop"], "equal means cannot hide different NLL files"


def test_score_comparison_requires_full_ppl_equality(case: dict[str, Any]) -> None:
    root = case["run"] / "magnitude/scored"
    summary = parity.read_json(root / arms.SCORE_SUMMARY)
    # Exercise the comparator clause independently of load_score's NLL binding.
    summary["ppl"] = math.nextafter(summary["ppl"], math.inf)
    archived = parity.read_json(case["oracle"])["arms"]["magnitude"]
    row = parity.score_comparison(summary, root, archived, case["artifacts_root"])
    assert not row["exact"], "PPL equality must use the full binary64 value"


def test_identical_items_with_different_bytes_are_inexact(case: dict[str, Any]) -> None:
    root = case["run"] / "magnitude/scored"
    path = root / "score/arc/items.jsonl"
    path.write_bytes(b" " + path.read_bytes())
    edit_json(root / "score/score-summary.json", "items.sha256", checksum(path))
    edit_json(root / "score/score-summary.json", "arc.items_sha256", checksum(path))
    report = compare(case)
    assert not report["arms"]["magnitude"]["items_equal"], "ARC file equality is required separately from parsed predictions"
    assert not report["exact"] and report["stop"]


def test_swapped_gold_labels_with_preserved_counts_stop(case: dict[str, Any]) -> None:
    old_root = case["artifacts_root"] / "magnitude"
    items = predictions()
    for index in (0, 1):
        items[index].update(predicted=2, predicted_norm=2, gold_choice=index,
                            correct=False, correct_norm=False)
    update_items(old_root, items)
    oracle = json.loads(case["oracle"].read_bytes())
    old_summary = json.loads((old_root / "score/score-summary.json").read_bytes())
    row = oracle["arms"]["magnitude"]
    row["items_sha256"] = row["evidence_files"]["items_jsonl"]["sha256"] = old_summary["items"]["sha256"]
    row["correct_count"] = row["correct_norm_count"] = old_summary["correct_count"]
    write_json(case["oracle"], oracle)
    items[0]["gold_choice"], items[1]["gold_choice"] = items[1]["gold_choice"], items[0]["gold_choice"]
    update_items(case["run"] / "magnitude/scored", items)
    report = compare(case)
    assert report["arms"]["magnitude"]["arc_count_diff"] == 0
    assert not report["arms"]["magnitude"]["gold_equal"], "gold labels must be compared by item id"
    assert not report["arms"]["magnitude"]["inputs_equal"], "gold labels are score inputs"
    assert report["stop"]


@pytest.mark.parametrize("field", ["wikitext.token_sha256", "arc.tokenization_sha256", "arc.item_order_sha256"])
@pytest.mark.parametrize("remove", [False, True])
def test_hqq8_protocol_hashes_are_required(case: dict[str, Any], field: str, remove: bool) -> None:
    path = case["run"] / "hqq8/scored/score/score-summary.json"
    edit_json(path, field, "0" * 64, remove=remove)
    stopped = False
    try:
        stopped = compare(case)["stop"]
    except parity.ParityRefused:
        stopped = True
    assert stopped, "HQQ8 changed or deleted protocol hashes must stop"


@pytest.mark.parametrize("field", ["input_run_id", "input_manifest_sha256", "fingerprint",
                                  *("provenance." + key for key in PROVENANCE)])
@pytest.mark.parametrize("fault", ["missing", "type", "changed"])
def test_score_binding_and_identity_fields_are_required(case: dict[str, Any], field: str, fault: str) -> None:
    path = case["run"] / "magnitude/scored/score/score-summary.json"
    value: Any = 7 if fault == "type" else ({"device": "other"} if field == "fingerprint" else "other")
    edit_json(path, field, value, remove=fault == "missing")
    refused = False
    try:
        compare(case)
    except parity.ParityRefused:
        refused = True
    assert refused, "every score binding, fingerprint and provenance field must be required and equal"


@pytest.mark.parametrize("repeat", [False, True])
@pytest.mark.parametrize("field", ["run_id", "manifest_sha256", *("provenance." + key for key in PROVENANCE)])
@pytest.mark.parametrize("fault", ["missing", "type", "changed"])
def test_validation_identity_includes_repeat(case: dict[str, Any], repeat: bool, field: str, fault: str) -> None:
    root = case["hqq4_repeat"] if repeat else case["run"] / "magnitude"
    # A distinct repeat run id is intentionally unconstrained beyond type and inequality.
    if repeat and field == "run_id" and fault == "changed":
        value: Any = "hqq4-encode"
    else:
        value = 7 if fault == "type" else "other"
    edit_json(root / "validation-summary.json", field, value, remove=fault == "missing")
    stopped = False
    try:
        stopped = compare(case)["stop"]
    except parity.ParityRefused:
        stopped = True
    assert stopped, "encode and repeat identity fields must refuse or stop"


def test_validation_needs_no_score_fingerprint(case: dict[str, Any]) -> None:
    for arm in arms.ARMS:
        edit_json(case["run"] / arm / "validation-summary.json", "encode_environment", {"source": arm})
        edit_json(case["run"] / arm / "validation-summary.json", "provenance.device", arm)
        edit_json(case["run"] / arm / "validation-summary.json", "provenance.flavor", arm)
    assert not compare(case)["stop"], "validation encode environment, device and flavor are not scoring runtime identity"


@pytest.mark.parametrize("arm", ["original", "magnitude", "hqq4"])
def test_unknown_storage_stream_stops(case: dict[str, Any], arm: str) -> None:
    edit_json(case["oracle"], f"arms.{arm}.package_bytes.streams_total.unknown", 1)
    assert compare(case)["stop"], "unknown storage streams must stop"


@pytest.mark.parametrize("arm", ["original", "hqq4"])
def test_codebook_exception_is_only_for_magnitude(case: dict[str, Any], monkeypatch: pytest.MonkeyPatch, arm: str) -> None:
    edit_json(case["oracle"], f"arms.{arm}.package_bytes.streams_total", {"codebook": 56, "words": 256})
    real = stages.stream_bytes
    def measured(manifest: C.PackageManifest, root: Path) -> dict[str, object]:
        result = real(manifest, root)
        if manifest.arm.value == arm:
            result["target_stream_bytes"] = {"coefficients": 112}
        return result
    monkeypatch.setattr(stages, "stream_bytes", measured)
    assert compare(case)["stop"], "the Magnitude exception cannot excuse another arm"


def test_magnitude_coefficients_one_byte_stops(case: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    real = stages.stream_bytes
    def measured(manifest: C.PackageManifest, root: Path) -> dict[str, object]:
        result = real(manifest, root)
        if manifest.arm is C.Arm.MAGNITUDE:
            result["target_stream_bytes"]["coefficients"] += 1  # type: ignore[index]
        return result
    monkeypatch.setattr(stages, "stream_bytes", measured)
    assert compare(case)["stop"], "one unexplained coefficients byte must stop"


def test_magnitude_named_exception_records_both_values(case: dict[str, Any]) -> None:
    row = compare(case)["arms"]["magnitude"]["storage"]["magnitude_codebook_exception"]
    assert row["applies"] and row["equal"] and row["archived_codebook"] == 56 and row["new_coefficients"] == 112
    assert row["n_target_tensors"] == 2, "shared codebook must expand exactly once per target"


def test_new_unknown_storage_stream_stops(case: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    real = stages.stream_bytes
    def measured(manifest: C.PackageManifest, root: Path) -> dict[str, object]:
        result = real(manifest, root)
        if manifest.arm is C.Arm.HQQ4:
            result["target_stream_bytes"]["unknown"] = 1  # type: ignore[index]
        return result
    monkeypatch.setattr(stages, "stream_bytes", measured)
    assert compare(case)["stop"], "an unknown new stream must stop"


def test_container_overhead_is_diagnostic(case: dict[str, Any]) -> None:
    oracle = json.loads(case["oracle"].read_bytes())
    oracle["arms"]["magnitude"]["package_bytes"]["container_overhead_bytes"] += 1
    write_json(case["oracle"], oracle)
    assert not compare(case)["stop"], "container layout overhead remains diagnostic"


@pytest.mark.parametrize("fault", ["extra-arm", "extra-tensor", "missing-tensor", "missing-field", "wrong-hash"])
def test_oracle_closed_and_pinned(case: dict[str, Any], fault: str) -> None:
    if fault == "extra-arm":
        oracle = json.loads(case["oracle"].read_bytes())
        oracle["arms"]["extra"] = copy.deepcopy(oracle["arms"]["original"])
        write_json(case["oracle"], oracle)
    elif fault in ("extra-tensor", "missing-tensor"):
        oracle = json.loads(case["oracle"].read_bytes())
        tensors = oracle["arms"]["hqq4"]["tensors"]
        if fault == "extra-tensor":
            tensors["extra.weight"] = copy.deepcopy(tensors["a.weight"])
        else:
            del tensors["a.weight"]
        write_json(case["oracle"], oracle)
    elif fault == "missing-field":
        edit_json(case["oracle"], "arms.hqq4.token_sha256", remove=True)
    refused = False
    try:
        compare(case, **({"expected_oracle_sha256": "0" * 64} if fault == "wrong-hash" else {}))
    except parity.ParityRefused:
        refused = True
    assert refused, "oracle inventory, required fields and pinned bytes must be closed"


@pytest.mark.parametrize("field", ["arms", "profile", "n_items", "n_targets", "schema_version", "kind", "model",
    "arm_order", "state_framing", "archived_runtime_packages", "close_out", "inputs", "provenance",
    "arms.original.model",
    *("arms.hqq4." + key for key in ("reference", "digest_field", "tensors", "state_sha256", "nll_sha256",
        "items_sha256", "token_sha256", "tokenization_sha256", "item_order_sha256", "n_items", "n_targets",
        "correct_count", "correct_norm_count", "n_target_tensors", "ppl", "ppl_hex", "run_folder",
        "archived_arm", "source_state_sha256", "n_tensors", "n_untouched_tensors", "digest_origin",
        "scores", "score_origin", "archived_runtime",
        "evidence_files", "evidence_files.items_jsonl", "evidence_files.items_jsonl.path",
        "evidence_files.items_jsonl.sha256", "evidence_files.nll_npy", "evidence_files.nll_npy.path",
        "evidence_files.nll_npy.sha256", "package_bytes", "package_bytes.streams_total",
        "package_bytes.container_overhead_bytes", "tensors.a.weight"))])
def test_oracle_required_fields_refuse(case: dict[str, Any], field: str) -> None:
    # Tensor names contain dots, so inventory removal is covered separately.
    if field.endswith("tensors.a.weight"):
        record = json.loads(case["oracle"].read_bytes())
        del record["arms"]["hqq4"]["tensors"]["a.weight"]["decoded_sha256"]
        write_json(case["oracle"], record)
    else:
        edit_json(case["oracle"], field, remove=True)
    refused = False
    try:
        compare(case)
    except (parity.ParityRefused, KeyError, TypeError, C.HF32Error) as error:
        refused = isinstance(error, parity.ParityRefused)
    assert refused, "every required oracle field must refuse when missing"


def test_oracle_default_is_the_registered_pin(case: dict[str, Any]) -> None:
    refused = False
    try:
        parity.compare_run(**case)
    except parity.ParityRefused:
        refused = True
    assert refused, "a caller that omits an override must enforce the production pin"
    assert parity.ORACLE_SHA256 == "21d8f13140434dc0263d87413f917c8f1e9393f693e21e7484bf29ebaea74104"


@pytest.fixture
def cross_case(case: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    compare(case, out=tmp_path / "l1-parity.json")
    monkeypatch.setattr(parity, "ORACLE_SHA256", checksum(case["oracle"]))
    l2 = tmp_path / "l2"
    shutil.copytree(case["run"], l2)
    for arm in arms.ARMS:
        edit_json(l2 / arm / arms.VALIDATION_SUMMARY, "run_id", arm + "-l2-encode")
        edit_json(l2 / arm / "scored" / arms.SCORE_SUMMARY, "input_run_id", arm + "-l2-encode")
        edit_json(l2 / arm / "scored" / arms.SCORE_SUMMARY, "run_id", arm + "-l2-score")
    repeats = {}
    for arm in ("hqq4", "hqq8"):
        repeat = tmp_path / (arm + "-l2-repeat")
        shutil.copytree(l2 / arm, repeat)
        edit_json(repeat / "validation-summary.json", "run_id", arm + "-second")
        repeats[arm] = repeat
    return {"l1_run": case["run"], "l1_parity": tmp_path / "l1-parity.json",
            "encodes": {arm: l2 / arm for arm in arms.ARMS},
            "scores": {arm: l2 / arm / "scored" for arm in arms.ARMS},
            "repeats": repeats, "out": tmp_path / "cross.json", "profile": case["profile"]}


def test_cross_device_equal_and_floor_tolerances(cross_case: dict[str, Any]) -> None:
    report = parity.compare_cross_device(**cross_case)
    assert not report["stop"], "equal evidence must pass cross-device checks"
    for row in report["arms"].values():
        assert row["later_tolerances"] == {"ppl_relative": 0.0001, "arc_disagreements": 1}
    assert "accepted" not in report, "a comparator never grants science acceptance"


@pytest.mark.parametrize("bucket", ["encodes", "scores"])
def test_cross_device_requires_all_arm_folders(cross_case: dict[str, Any], bucket: str) -> None:
    del cross_case[bucket]["hqq8"]
    refused = False
    try:
        parity.compare_cross_device(**cross_case)
    except (parity.ParityRefused, KeyError) as error:
        refused = isinstance(error, parity.ParityRefused)
    assert refused, "cross-device comparison needs exactly four encode and score folders"


@pytest.mark.parametrize("field", ["profile", "arm", "mode", "run_id", "manifest_sha256", "validated_anchor"])
def test_pulled_validation_requires_identity(cross_case: dict[str, Any], field: str) -> None:
    root = cross_case["encodes"]["magnitude"]
    edit_json(root / arms.VALIDATION_SUMMARY, field, 7)
    refused = False
    try:
        parity.load_validation(root, "magnitude", cross_case["profile"].name)
    except parity.ParityRefused:
        refused = True
    assert refused, "pulled validation identity fields require their declared types and values"


def test_cross_device_joins_all_l2_arms_to_original(cross_case: dict[str, Any]) -> None:
    edit_json(cross_case["scores"]["original"] / arms.SCORE_SUMMARY, "wikitext.token_sha256", "0" * 64)
    report = parity.compare_cross_device(**cross_case)
    assert report["arms"]["hqq8"]["protocol"]["equal"], "the fixture isolates the within-L2 join"
    assert report["stop"], "all L2 arms must also join their own Original protocol"


@pytest.mark.parametrize("arm", ["original", "magnitude", "hqq4", "hqq8"])
def test_cross_device_anchor_policy(cross_case: dict[str, Any], arm: str) -> None:
    edit_json(cross_case["encodes"][arm] / "validation-summary.json", "validated_anchor", "b" * 64)
    edit_json(cross_case["scores"][arm] / "score/score-summary.json", "loaded_state_anchor", "b" * 64)
    if arm in cross_case["repeats"]:
        edit_json(cross_case["repeats"][arm] / "validation-summary.json", "validated_anchor", "b" * 64)
    report = parity.compare_cross_device(**cross_case)
    assert report["stop"] is (arm in ("original", "magnitude")), "only Original and Magnitude L1 anchors gate"
    assert not report["arms"][arm]["anchor_equal"]


@pytest.mark.parametrize("arm", ["hqq4", "hqq8"])
@pytest.mark.parametrize("fault", ["missing", "anchor", "manifest", "run-id", "arm", "provenance"])
def test_cross_device_hqq_own_device_determinism(cross_case: dict[str, Any], arm: str, fault: str) -> None:
    if fault == "missing":
        del cross_case["repeats"][arm]
    else:
        field, value = {"anchor": ("validated_anchor", "b" * 64), "manifest": ("manifest_sha256", "b" * 64),
                        "run-id": ("run_id", arm + "-l2-encode"), "arm": ("arm", "magnitude"),
                        "provenance": ("provenance.lock_sha256", "b" * 64)}[fault]
        edit_json(cross_case["repeats"][arm] / "validation-summary.json", field, value)
    stopped = False
    try:
        stopped = parity.compare_cross_device(**cross_case)["stop"]
    except parity.ParityRefused:
        stopped = True
    assert stopped, "both HQQ arms require a distinct own-device equal second encode"


@pytest.mark.parametrize(("ppl", "items", "stop"), [(1001.0, 4, False), (1001.01, 4, True), (1001.0, 5, True)])
def test_cross_device_inclusive_boundaries(cross_case: dict[str, Any], case: dict[str, Any],
                                          monkeypatch: pytest.MonkeyPatch, ppl: float, items: int, stop: bool) -> None:
    # Construct an exact binary64 0.001 ratio after the real NLL recompute.
    # Search fixture means rather than assuming a platform's exp/log last bit.
    means = exact_boundary_means()
    if ppl != 1001.0:
        means = means[0], math.nextafter(means[1], math.inf)
    roots = cross_case["l1_run"] / "magnitude/scored", cross_case["scores"]["magnitude"]
    for root, mean in zip(roots, means, strict=True):
        path = root / "score/wikitext/nll.npy"
        np.save(path, np.full(8, mean, dtype="<f8"))
        for field in ("nll.sha256", "wikitext.nll_sha256"):
            edit_json(root / arms.SCORE_SUMMARY, field, checksum(path))
        for field in ("ppl", "wikitext.ppl"):
            edit_json(root / arms.SCORE_SUMMARY, field, math.exp(mean))
    # Re-register this synthetic archive's L1 value, then write a fresh exact receipt.
    oracle = parity.read_json(case["oracle"])
    archived = oracle["arms"]["magnitude"]
    archived["ppl"] = math.exp(means[0])
    archived["ppl_hex"] = archived["ppl"].hex()
    archived["nll_sha256"] = checksum(roots[0] / "score/wikitext/nll.npy")
    archived["evidence_files"]["nll_npy"]["sha256"] = archived["nll_sha256"]
    write_json(case["oracle"], oracle)
    cross_case["l1_parity"] = case["out"].parent / "boundary-parity.json"
    assert not compare(case, out=cross_case["l1_parity"])["stop"]
    monkeypatch.setattr(parity, "ORACLE_SHA256", checksum(case["oracle"]))
    rows = predictions()
    for item in rows[:items]:
        item["predicted"] = item["predicted_norm"] = 1 - item["predicted"]
        item["correct"] = item["correct_norm"] = not item["correct"]
    update_items(cross_case["scores"]["magnitude"], rows)
    report = parity.compare_cross_device(**cross_case)
    assert report["stop"] is stop, "0.1 percent and four are inclusive cross-device limits"
    row = report["arms"]["magnitude"]
    assert row["ppl_rel_diff"] == 0.001 if ppl == 1001.0 else row["ppl_rel_diff"] > 0.001
    assert len(row["arc_disagreements"]) == items and row["arc_count_diff"] == (0 if items == 4 else -1)
    assert row["later_tolerances"]["ppl_relative"] == max(2 * row["ppl_rel_diff"], 0.0001)
    assert row["later_tolerances"]["arc_disagreements"] == 2 * items


def exact_boundary_means() -> tuple[float, float]:
    for index in range(1_000_000):
        first = 5 + index * 0.00001
        old = math.exp(first)
        target = math.log(old * 1.001)
        for second in (target, math.nextafter(target, -math.inf), math.nextafter(target, math.inf)):
            if (math.exp(second) - old) / old == 0.001:
                return first, second
    raise AssertionError("could not construct the exact binary64 boundary fixture")


@pytest.mark.parametrize("field", ["input_run_id", "input_manifest_sha256", "fingerprint",
                                  *("provenance." + key for key in PROVENANCE)])
def test_cross_device_uses_identity_join(cross_case: dict[str, Any], field: str) -> None:
    edit_json(cross_case["scores"]["magnitude"] / "score/score-summary.json", field, remove=True)
    refused = False
    try:
        parity.compare_cross_device(**cross_case)
    except parity.ParityRefused:
        refused = True
    assert refused, "L2 must apply the same binding and identity rules as L1"


@pytest.mark.parametrize("field", ["wikitext.token_sha256", "arc.tokenization_sha256", "arc.item_order_sha256"])
def test_cross_device_protocol_hash_drift_stops(cross_case: dict[str, Any], field: str) -> None:
    edit_json(cross_case["scores"]["hqq8"] / "score/score-summary.json", field, "0" * 64)
    stopped = False
    try:
        stopped = parity.compare_cross_device(**cross_case)["stop"]
    except parity.ParityRefused:
        stopped = True
    assert stopped, "cross-device score inputs must match"


def test_cross_device_fingerprints_are_reported_between_devices(cross_case: dict[str, Any]) -> None:
    for arm in arms.ARMS:
        edit_json(cross_case["scores"][arm] / "score/score-summary.json", "fingerprint.device", "L2 GPU")
        edit_json(cross_case["encodes"][arm] / "validation-summary.json", "provenance.source_sha", "6" * 40)
        edit_json(cross_case["scores"][arm] / "score/score-summary.json", "provenance.source_sha", "6" * 40)
    for root in cross_case["repeats"].values():
        edit_json(root / "validation-summary.json", "provenance.source_sha", "6" * 40)
    report = parity.compare_cross_device(**cross_case)
    assert not report["stop"], "L1 and L2 may use different trees and devices"
    assert report["fingerprints"]["l1"]["original"]["device"] == "synthetic"
    assert report["fingerprints"]["l2"]["original"]["device"] == "L2 GPU"


def test_cross_device_hqq8_plausibility_stops(cross_case: dict[str, Any], case: dict[str, Any]) -> None:
    # L1 is plausible; L2 crosses 1.02 within the 0.1 percent cross-device limit.
    change_ppl(case, 1019.5, "hqq8")
    cross_case["l1_parity"] = case["out"].parent / "plausible-parity.json"
    assert not compare(case, out=cross_case["l1_parity"])["stop"]
    change_ppl({"run": cross_case["encodes"]["hqq8"].parent}, 1020.2, "hqq8")
    report = parity.compare_cross_device(**cross_case)
    assert report["stop"] and not report["hqq8_plausibility"]["plausible"], "HQQ8 must be plausible against L2 Original"


def test_cross_device_hqq8_arc_plausibility_stops(cross_case: dict[str, Any]) -> None:
    rows = predictions()
    rows[0].update(predicted=1, predicted_norm=1, correct=False, correct_norm=False)
    update_items(cross_case["scores"]["hqq8"], rows)
    report = parity.compare_cross_device(**cross_case)
    assert report["stop"] and not report["hqq8_plausibility"]["arc_within"], "the HQQ8 ARC plausibility bound also gates L2"


def test_l1_hqq8_arc_plausibility_stops(case: dict[str, Any]) -> None:
    rows = predictions()
    rows[0].update(predicted=1, predicted_norm=1, correct=False, correct_norm=False)
    update_items(case["run"] / "hqq8/scored", rows)
    report = compare(case)
    assert report["stop"] and not report["arms"]["hqq8"]["plausibility"]["arc_within"], "the HQQ8 ARC plausibility bound also gates L1"


def test_cross_device_output_is_exclusive(cross_case: dict[str, Any]) -> None:
    parity.compare_cross_device(**cross_case)
    before = cross_case["out"].read_bytes()
    refused = False
    try:
        parity.compare_cross_device(**cross_case)
    except FileExistsError:
        refused = True
    assert refused and cross_case["out"].read_bytes() == before, "cross-device reports are exclusive"


@pytest.mark.parametrize("fault", ["gold", "inventory", "n_items", "n_targets"])
def test_cross_device_input_inventory_labels_and_counts(cross_case: dict[str, Any], fault: str) -> None:
    root = cross_case["scores"]["magnitude"]
    rows = predictions()
    if fault == "gold":
        rows[0]["gold_choice"] = rows[1]["gold_choice"] = 1
        rows[0]["correct"] = rows[0]["correct_norm"] = False
        rows[1]["correct"] = rows[1]["correct_norm"] = True
    elif fault == "inventory":
        rows[0]["item_id"] = "other"
    elif fault == "n_items":
        rows.pop()
    else:
        path = root / "score/wikitext/nll.npy"
        values = np.load(path)[:7]
        np.save(path, values)
        for field in ("n_targets", "nll.count", "wikitext.target_count"):
            edit_json(root / "score/score-summary.json", field, 7)
        for field in ("nll.sha256", "wikitext.nll_sha256"):
            edit_json(root / "score/score-summary.json", field, checksum(path))
        for field in ("ppl", "wikitext.ppl"):
            edit_json(root / "score/score-summary.json", field, math.exp(math.fsum(values.tolist()) / 7))
    if fault != "n_targets":
        update_items(root, rows)
    report = parity.compare_cross_device(**cross_case)
    row = report["arms"]["magnitude"]["protocol"]
    key = {"gold": "gold_equal", "inventory": "inventory_equal", "n_items": "counts_equal", "n_targets": "counts_equal"}[fault]
    assert not row[key], "cross-device input joins must report each missing equality"
    assert report["stop"], "different score inputs must stop the comparison"


def test_cross_device_main_passes_paths_and_returns_stop(cross_case: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(C, "profile_named", lambda name: cross_case["profile"])
    vector = ["cross-device", "--l1-run", str(cross_case["l1_run"]),
              "--l1-parity", str(cross_case["l1_parity"]), "--out", str(cross_case["out"])]
    for arm in arms.ARMS:
        vector.extend(["--" + arm + "-encode", str(cross_case["encodes"][arm]),
                       "--" + arm + "-score", str(cross_case["scores"][arm])])
    # Missing repeats produce a stopped report and nonzero CLI status.
    assert parity.main(vector) == 1, "cross-device CLI must return stop when repeats are absent"
    report = json.loads(cross_case["out"].read_bytes())
    assert report["stop"] and not report["hqq_self_determinism"]["hqq8"]["present"]


@pytest.mark.parametrize("field", ["predicted", "predicted_norm"])
def test_cross_device_compares_each_prediction(cross_case: dict[str, Any], field: str) -> None:
    rows = predictions()
    rows[0][field] = 1
    correctness = "correct_norm" if field == "predicted_norm" else "correct"
    rows[0][correctness] = False
    update_items(cross_case["scores"]["magnitude"], rows)
    row = parity.compare_cross_device(**cross_case)["arms"]["magnitude"]
    assert row["arc_disagreements"] == ["0"], "raw and normalized cross-device predictions each count"
    key = "arc_count_diff" if field == "predicted_norm" else "arc_raw_count_diff"
    assert row[key] == -1, "raw and normalized count differences must each be reported"


def test_oracle_explicit_out_preserves_existing_report(case: dict[str, Any], tmp_path: Path) -> None:
    original = case["run"] / "parity.json"
    original.write_bytes(b"first report must stay unchanged")
    out = tmp_path / "fixed-parity.json"
    report = compare(case, out=out)
    assert not report["stop"] and json.loads(out.read_bytes()) == report
    assert original.read_bytes() == b"first report must stay unchanged", "--out must leave the first report untouched"


@pytest.mark.parametrize("field", ["wikitext.token_sha256", "arc.tokenization_sha256", "arc.item_order_sha256",
                                  "n_items", "n_targets"])
def test_shared_protocol_compares_each_input(case: dict[str, Any], field: str) -> None:
    left_root, right_root = (case["run"] / arm / "scored" for arm in ("hqq8", "original"))
    left = parity.read_json(left_root / arms.SCORE_SUMMARY)
    right = parity.read_json(right_root / arms.SCORE_SUMMARY)
    bucket, _, key = field.rpartition(".")
    (left[bucket] if bucket else left)[key] = "0" * 64 if bucket else 9
    row = parity.protocol_comparison(left, left_root, right, right_root)
    assert not row["equal"], "each protocol hash and count must participate in the shared join"


@pytest.mark.parametrize("field", ["fingerprint", *("provenance." + key for key in PROVENANCE)])
@pytest.mark.parametrize("fault", ["type", "empty"])
def test_uniform_invalid_identity_fields_refuse(case: dict[str, Any], field: str, fault: str) -> None:
    value: Any = 7 if fault == "type" else ({} if field == "fingerprint" else "")
    for arm in arms.ARMS:
        edit_json(case["run"] / arm / "scored/score/score-summary.json", field, value)
    if field.startswith("provenance."):
        for root in [*(case["run"] / arm for arm in arms.ARMS), case["hqq4_repeat"]]:
            edit_json(root / arms.VALIDATION_SUMMARY, field, value)
    refused = False
    try:
        compare(case)
    except parity.ParityRefused:
        refused = True
    assert refused, "uniform equality cannot replace identity field type and nonempty checks"


@pytest.mark.parametrize("field", ["input_run_id", "input_manifest_sha256"])
@pytest.mark.parametrize("value", [7, ""])
def test_identity_helper_requires_binding_types(case: dict[str, Any], field: str, value: Any) -> None:
    score = parity.read_json(case["run"] / "magnitude/scored" / arms.SCORE_SUMMARY)
    validation = parity.read_json(case["run"] / "magnitude" / arms.VALIDATION_SUMMARY)
    score[field] = validation["run_id" if field == "input_run_id" else "manifest_sha256"] = value
    refused = False
    try:
        parity.check_identity({"magnitude": score}, {"magnitude": validation})
    except parity.ParityRefused:
        refused = True
    assert refused, "matched binding values still require nonempty strings"


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(C.canonical_json(value))


def checksum(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def order_hash(items: list[dict[str, Any]]) -> str:
    return hashlib.sha256(C.canonical_json([item["item_id"] for item in items])).hexdigest()


def predictions() -> list[dict[str, Any]]:
    return [{"item_id": str(i), "predicted": i % 2, "predicted_norm": i % 2,
             "gold_choice": 0, "correct": i % 2 == 0, "correct_norm": i % 2 == 0}
            for i in range(8)]


def update_items(root: Path, items: list[dict[str, Any]]) -> None:
    summary_path = root / "score/score-summary.json"
    summary = json.loads(summary_path.read_bytes())
    path = root / "score/arc/items.jsonl"
    path.write_bytes(b"".join(C.canonical_json(item) for item in items))
    summary["items"].update(sha256=checksum(path), count=len(items))
    summary["n_items"] = summary["arc"]["n"] = len(items)
    summary["arc"].update(items_sha256=checksum(path), item_order_sha256=order_hash(items))
    for key in ("correct_count", "correct_norm_count"):
        value = sum(item["correct_norm" if key == "correct_norm_count" else "correct"]
                    for item in items)
        summary[key] = value
        summary["arc"][key] = value
    write_json(summary_path, summary)


def make_score(root: Path, arm: str, anchor: str) -> dict[str, Any]:
    (root / "score/wikitext").mkdir(parents=True)
    (root / "score/arc").mkdir()
    values = np.full(8, np.log(1000.0), dtype="<f8")
    values[0] -= 0.5
    values[1] += 0.5
    np.save(root / "score/wikitext/nll.npy", values)
    items = predictions()
    (root / "score/arc/items.jsonl").write_bytes(b"".join(C.canonical_json(i) for i in items))
    nll_hash, items_hash = (checksum(root / p) for p in
                           ("score/wikitext/nll.npy", "score/arc/items.jsonl"))
    wiki = {"ppl": BASE_PPL, "target_count": 8, "token_sha256": "d" * 64,
            "nll_sha256": nll_hash, "nll_file": "score/wikitext/nll.npy"}
    arc = {"n": 8, "correct_count": 4, "correct_norm_count": 4,
           "items_sha256": items_hash, "item_order_sha256": order_hash(items),
           "tokenization_sha256": "e" * 64, "items_file": "score/arc/items.jsonl"}
    summary = {"profile": "test-parity", "arm": arm, "mode": "final", "split": "test",
               "ppl": BASE_PPL, "correct_count": 4, "correct_norm_count": 4,
               "n_targets": 8, "n_items": 8, "loaded_state_anchor": anchor,
               "fingerprint": {"device": "synthetic", "torch": "test", "driver": "test"},
               "load": {"buffer_hashes": {"buffer": "f" * 64}},
               "run_id": arm + "-score", "input_run_id": arm + "-encode", "input_manifest_sha256": "a" * 64,
               "provenance": dict(PROVENANCE),
               "nll": {"path": wiki["nll_file"], "sha256": nll_hash, "dtype": "<f8", "count": 8},
               "items": {"path": arc["items_file"], "sha256": items_hash, "count": 8},
               "wikitext": wiki, "arc": arc}
    write_json(root / "score/score-summary.json", summary)
    write_json(root / "score/wikitext-score.json", wiki)
    write_json(root / "score/arc-score.json", arc)
    return summary


def make_case(tmp_path: Path, profile: C.Profile | None = None) -> dict[str, Any]:
    profile = profile or synthetic_profile({"a.weight": C.TensorSpec((1, 128), "mlp.up_proj"),
                                 "b.weight": C.TensorSpec((1, 128), "mlp.up_proj"),
                                 "norm.weight": C.TensorSpec((128,), None)},
                                name="test-parity", aliases=())
    model, run, archive = (tmp_path / name for name in ("model", "run", "archive"))
    model.mkdir(parents=True)
    run.mkdir()
    old: dict[str, Any] = {}
    for arm in ("original", "magnitude", "hqq4", "hqq8"):
        root = run / arm
        package = root / "package"
        package.mkdir(parents=True)
        entries: list[dict[str, Any]] = []
        files: list[dict[str, Any]] = []
        streams: dict[str, int] = {}
        for index, (name, spec) in enumerate(profile.tensor_specs().items()):
            target = spec.role is not None
            size = spec.numel
            if arm == "original" or not target:
                arrays = {name if arm == "original" else "words": np.zeros(size, dtype="<u2")}
                lengths, meta = {"words": size}, None
            elif arm == "magnitude":
                arrays = {"codes": np.zeros(size * 3 // 8, dtype="u1"), "mask": np.zeros(size // 8, dtype="u1"),
                          "protected": np.zeros(0, dtype="<u2"), "scales": np.ones(size // 128, dtype="<f4"),
                          "coefficients": np.arange(7, dtype="<f8")}
                lengths, meta = {"codes": size, "mask": size, "protected": 0, "scales": size // 128}, None
            else:
                arrays = {"packed": np.zeros(size if arm == "hqq8" else size // 2, dtype="u1"),
                          "scale": np.ones(size // 128, dtype="<f2"), "zero": np.zeros(size // 128, dtype="<f2")}
                lengths = {key: int(value.size) for key, value in arrays.items()}
                meta = "c" * 64
            relative = f"tensor-{index}.safetensors"
            payload = (model if arm == "original" else package) / relative
            if not payload.exists():
                save_file(arrays, str(payload))
            files.append({"path": relative, "nbytes": payload.stat().st_size,
                          "sha256": checksum(payload)})
            for key, value in arrays.items():
                label = "words" if arm == "original" else key
                streams[label] = streams.get(label, 0) + value.nbytes
            entries.append({"name": name, "shape": list(spec.shape), "role": spec.role,
                            "dtype": "BF16", "source_sha256": "a" * 64,
                            "decoded_sha256": "a" * 64, "payloads": [relative],
                            "group_count": size // 128 if target and arm != "original" else 0,
                            "protected_count": 0, "stream_lengths": lengths,
                            "hqq_meta_sha256": meta,
                            **({"nbits": 8 if arm == "hqq8" else 4} if meta else {})})
        manifest = {"schema_version": 1, "format": f"cloud32-{arm}-v1", "arm": arm,
                    "source_pin": profile.revision,
                    "contract_sha256": checksum(Path(C.__file__)),
                    "source_anchor": "a" * 64, "decoded_anchor": "a" * 64,
                    "files": files, "tensors": entries}
        write_json(package / "manifest.json", manifest)
        validation = {"profile": profile.name, "arm": arm, "mode": "final",
                      "run_id": arm + "-encode", "provenance": dict(PROVENANCE),
                      "validated_anchor": "a" * 64,
                      "manifest_sha256": checksum(package / "manifest.json"),
                      "encode_environment": {"source": "host"}}
        write_json(root / "validation-summary.json", validation)
        score = make_score(root / "scored", arm, "a" * 64)
        score["profile"] = profile.name
        score["input_manifest_sha256"] = validation["manifest_sha256"]
        write_json(root / "scored/score/score-summary.json", score)
        if arm == "hqq8":
            continue
        archived_root = archive / arm
        shutil.copytree(root / "scored", archived_root)
        field = "source_sha256" if arm == "original" else "decoded_sha256"
        if arm == "magnitude":
            streams.pop("coefficients")
            streams["codebook"] = 56
        old[arm] = {"reference": "archived", "run_folder": arm, "digest_field": field,
                    "n_target_tensors": 2,
                    "archived_arm": arm, "source_state_sha256": "a" * 64,
                    "n_tensors": len(entries), "n_untouched_tensors": 1,
                    "digest_origin": {"synthetic": True}, "scores": {"synthetic": True},
                    "score_origin": {"synthetic": True}, "archived_runtime": {"synthetic": True},
                    "state_sha256": "a" * 64,
                    "tensors": {row["name"]: {field: row[field], "shape": row["shape"]}
                                for row in entries},
                    "ppl": score["ppl"], "ppl_hex": score["ppl"].hex(),
                    "correct_count": 4, "correct_norm_count": 4,
                    "n_targets": 8, "n_items": 8,
                    **{key: score["arc"][key] for key in
                       ("items_sha256", "item_order_sha256", "tokenization_sha256")},
                    "nll_sha256": score["nll"]["sha256"], "token_sha256": "d" * 64,
                    "evidence_files": {"items_jsonl": {"path": f"{arm}/score/arc/items.jsonl",
                                                       "sha256": score["items"]["sha256"]},
                                       "nll_npy": {"path": f"{arm}/score/wikitext/nll.npy",
                                                   "sha256": score["nll"]["sha256"]}},
                    "package_bytes": {"streams_total": streams,
                                      "container_overhead_bytes": sum(f["nbytes"] for f in files)
                                      - sum(streams.values())}}
    old["hqq8"] = {"reference": "none (new arm)"}
    old["original"]["model"] = {"synthetic": True}
    oracle = {"profile": profile.name, "arms": old, "n_items": 8, "n_targets": 8,
              "schema_version": 1, "kind": "cloud32-v2-parity-oracle",
              "model": {"synthetic": True}, "arm_order": ["original", "hqq4", "magnitude", "hqq8"],
              "state_framing": {"synthetic": True}, "archived_runtime_packages": {"synthetic": True},
              "close_out": {"synthetic": True}, "inputs": [{"synthetic": True}],
              "provenance": dict(PROVENANCE)}
    oracle_path = tmp_path / "oracle/oracle.json"
    write_json(oracle_path, oracle)
    repeat = tmp_path / "repeat"
    shutil.copytree(run / "hqq4", repeat)
    receipt = json.loads((repeat / "validation-summary.json").read_bytes())
    receipt["run_id"] = "hqq4-repeat"
    write_json(repeat / "validation-summary.json", receipt)
    return {"run": run, "oracle": oracle_path, "artifacts_root": archive, "model": model,
            "hqq4_repeat": repeat, "profile": profile,
            "out": run / "parity.json",
            "ppl_relative_tolerance": 0.001, "arc_disagreements_max": 4}


@pytest.fixture
def case(tmp_path: Path) -> dict[str, Any]:
    return make_case(tmp_path)


def compare(case: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
    return parity.compare_run(**(case | {"expected_oracle_sha256": checksum(case["oracle"])} | kwargs))


def change_ppl(case: dict[str, Any], value: float, arm: str = "magnitude") -> None:
    path = case["run"] / arm / "scored/score/score-summary.json"
    summary = json.loads(path.read_bytes())
    if type(value) is float and value > 0:
        mean = math.log(value)
        # Keep the inclusive 0.1% fixture inside the binary64 boundary.
        if value == 1001.0:
            mean = math.nextafter(mean, -math.inf)
        nll = path.parent / "wikitext/nll.npy"
        np.save(nll, np.full(8, mean, dtype="<f8"))
        value = math.exp(mean)
        summary["nll"]["sha256"] = summary["wikitext"]["nll_sha256"] = checksum(nll)
    summary["ppl"] = summary["wikitext"]["ppl"] = value
    write_json(path, summary)
    write_json(path.parent / "wikitext-score.json", summary["wikitext"])


def change_manifest(case: dict[str, Any], arm: str, edit: Any, *, repeat: bool = False) -> None:
    root = case["hqq4_repeat"] if repeat else case["run"] / arm
    path = root / "package/manifest.json"
    manifest = json.loads(path.read_bytes())
    edit(manifest)
    write_json(path, manifest)
    summary_path = root / "validation-summary.json"
    summary = json.loads(summary_path.read_bytes())
    summary["manifest_sha256"] = checksum(path)
    write_json(summary_path, summary)
    if not repeat:
        score_path = root / "scored/score/score-summary.json"
        score = json.loads(score_path.read_bytes())
        score["input_manifest_sha256"] = summary["manifest_sha256"]
        write_json(score_path, score)


def test_exact_four_arm_comparison(case: dict[str, Any]) -> None:
    report = compare(case)
    assert report["exact"] and not report["stop"], "exact four-arm parity must pass"
    assert report["arms"]["original"]["digest_matches"] == ["a.weight", "b.weight", "norm.weight"]
    assert report["arms"]["hqq8"]["reference"] == "none (new arm)"
    assert set(report["arms"]["hqq8"].get("tensor_sha256_new", {})) == set(case["profile"].tensor_specs()), "HQQ8 must record every new tensor digest without inventing a reference"
    assert report["arms"]["hqq8"]["digest_matches"] is None
    assert report["arms"]["hqq8"]["plausibility"]["plausible"]
    assert report["arms"]["magnitude"]["memory_source"] == "host"
    assert json.loads((case["run"] / "parity.json").read_bytes()) == report


@pytest.mark.parametrize("arm", ["original", "magnitude", "hqq4", "hqq8"])
def test_missing_arm_is_refused(case: dict[str, Any], arm: str) -> None:
    shutil.rmtree(case["run"] / arm)
    refused = False
    try:
        compare(case)
    except (parity.ParityRefused, FileNotFoundError) as error:
        refused = isinstance(error, parity.ParityRefused) and "missing arm" in str(error)
    assert refused, "missing arm must be refused"


@pytest.mark.parametrize("kind", ["missing", "extra", "duplicate"])
def test_tensor_inventory_is_closed(case: dict[str, Any], kind: str) -> None:
    def edit(manifest: dict[str, Any]) -> None:
        if kind == "missing":
            manifest["tensors"].pop()
        else:
            row = copy.deepcopy(manifest["tensors"][-1])
            if kind == "extra":
                row["name"] = "unexpected.weight"
            manifest["tensors"].append(row)
    change_manifest(case, "magnitude", edit)
    refused = False
    try:
        compare(case)
    except (parity.ParityRefused, C.HF32Error) as error:
        refused = isinstance(error, parity.ParityRefused) and "tensor inventory" in str(error)
    assert refused, "extra, missing or duplicate tensors must be refused"


@pytest.mark.parametrize("source", ["oracle", "original", "magnitude", "hqq4"])
def test_oracle_source_cannot_be_the_comparison_run(case: dict[str, Any], source: str) -> None:
    root = case["oracle"].parent if source == "oracle" else case["artifacts_root"] / source
    refused = False
    try:
        compare(case, run=root)
    except parity.ParityRefused as error:
        refused = "oracle source" in str(error)
    assert refused, "self-comparison with an oracle source must be refused"


@pytest.mark.parametrize("arm", ["original", "magnitude"])
@pytest.mark.parametrize("kind", ["tensor", "state", "shape"])
def test_reconstruction_digest_is_a_hard_gate(case: dict[str, Any], arm: str, kind: str) -> None:
    path = case["oracle"]
    oracle = json.loads(path.read_bytes())
    block = oracle["arms"][arm]
    if kind == "state":
        block["state_sha256"] = "b" * 64
    elif kind == "shape":
        block["tensors"]["a.weight"]["shape"] = [2, 64]
    else:
        block["tensors"]["a.weight"][block["digest_field"]] = "b" * 64
    write_json(path, oracle)
    report = compare(case)
    assert report["stop"], "Original and Magnitude reconstruction mismatches must stop"
    assert not report["arms"][arm]["digests_equal"], "digest difference must be reported"


def test_hqq4_archive_digest_is_reported_and_needs_review(case: dict[str, Any]) -> None:
    oracle = json.loads(case["oracle"].read_bytes())
    oracle["arms"]["hqq4"]["tensors"]["a.weight"]["decoded_sha256"] = "b" * 64
    write_json(case["oracle"], oracle)
    report = compare(case)
    assert report["arms"]["hqq4"]["digest_mismatches"] == ["a.weight"], "HQQ drift must be reported"
    assert report["stop"] and report["needs_science_review"], "HQQ archive drift needs science review"


def test_hqq4_repeat_must_be_independent(case: dict[str, Any]) -> None:
    refused = False
    try:
        compare(case, hqq4_repeat=case["run"] / "hqq4")
    except parity.ParityRefused as error:
        refused = "independent" in str(error)
    assert refused, "HQQ self-determinism requires an independent encode"


@pytest.mark.parametrize("kind", ["tensor", "state"])
def test_hqq4_self_determinism_is_a_hard_gate(case: dict[str, Any], kind: str) -> None:
    def edit(manifest: dict[str, Any]) -> None:
        if kind == "tensor":
            manifest["tensors"][0]["decoded_sha256"] = "b" * 64
        else:
            manifest["decoded_anchor"] = "b" * 64
    change_manifest(case, "hqq4", edit, repeat=True)
    if kind == "state":
        path = case["hqq4_repeat"] / "validation-summary.json"
        summary = json.loads(path.read_bytes())
        summary["validated_anchor"] = "b" * 64
        write_json(path, summary)
    report = compare(case)
    assert report["stop"] and not report["hqq4_self_determinism"]["equal"], "HQQ repeat drift must stop"


def test_fifteenth_digit_ppl_is_not_exact(case: dict[str, Any]) -> None:
    change_ppl(case, 1000.00000000001)
    report = compare(case)
    assert not report["exact"], "15th-digit PPL differences must remain inexact"
    assert report["arms"]["magnitude"]["ppl_new_hex"] == math.exp(math.log(1000.00000000001)).hex()
    assert report["stop"] and not report["waiver"]["a"], "inexact scores need old/new WSL evidence"


def test_equal_counts_with_swapped_predictions_are_not_exact(case: dict[str, Any]) -> None:
    items = predictions()
    for i in (0, 1):
        items[i]["predicted"] = items[i]["predicted_norm"] = 1 - items[i]["predicted"]
        items[i]["correct"] = items[i]["correct_norm"] = not items[i]["correct"]
    update_items(case["run"] / "magnitude/scored", items)
    report = compare(case)
    arm = report["arms"]["magnitude"]
    assert arm["arc_count_diff"] == 0
    assert arm["arc_disagreements"] == ["0", "1"], "equal counts must not hide swapped predictions"
    assert not report["exact"] and report["stop"]


def test_swapped_item_rows_keep_id_comparison_and_fail_input_order(case: dict[str, Any]) -> None:
    items = predictions()
    items[0], items[1] = items[1], items[0]
    update_items(case["run"] / "magnitude/scored", items)
    report = compare(case)
    row = report["arms"]["magnitude"]
    assert row["arc_count_diff"] == 0 and row["arc_disagreements"] == [], "ARC predictions must be compared by item id"
    assert not report["exact"] and report["stop"], "swapped item rows must fail the oracle input-order check"


def test_payload_difference_is_reported(case: dict[str, Any]) -> None:
    oracle = json.loads(case["oracle"].read_bytes())
    oracle["arms"]["magnitude"]["package_bytes"]["streams_total"]["mask"] += 1
    write_json(case["oracle"], oracle)
    report = compare(case)
    storage = report["arms"]["magnitude"]["storage"]
    assert not storage["payload_equal"], "a one-byte payload difference must fail storage parity"
    assert storage["streams"]["mask"]["diff"] == -1


@pytest.mark.parametrize(("relative", "disagreements", "expected"),
                         [(0.001, 4, True), (0.0011, 4, False), (0.001, 5, False)])
def test_waiver_tolerance_boundaries(relative: float, disagreements: int, expected: bool) -> None:
    assert parity.within_tolerance(relative, disagreements, 0.001, 4) is expected, "waiver bounds are inclusive and closed"


def test_both_waiver_boundaries_pass_in_the_comparison(case: dict[str, Any]) -> None:
    change_ppl(case, 1001.0)
    items = predictions()
    for item in items[:4]:
        item["predicted"] = item["predicted_norm"] = 1 - item["predicted"]
        item["correct"] = item["correct_norm"] = not item["correct"]
    update_items(case["run"] / "magnitude/scored", items)
    report = compare(case)
    assert report["waiver"]["b"], "0.1 percent PPL and four disagreements must pass the tolerance check"
    assert not report["exact"] and report["stop"], "tolerance alone never approves a waiver"


def test_waiver_is_never_science_acceptance(case: dict[str, Any], tmp_path: Path) -> None:
    change_ppl(case, 1000.00000000001)
    evidence = waiver_evidence(case, tmp_path)
    report = compare(case, waiver_evidence=evidence)
    assert report["waiver"]["a"] and report["waiver"]["b"], "complete WSL evidence should make waiver eligible"
    assert not report["exact"] and report["stop"] and report["needs_science_review"], "code must never approve a science waiver"
    assert "c" not in report["waiver"], "code must not set science acceptance"


def waiver_evidence(case: dict[str, Any], tmp_path: Path) -> Path:
    rows = {}
    for arm in ("original", "magnitude", "hqq4"):
        current = case["run"] / arm / "scored"
        old = tmp_path / "waiver" / arm
        shutil.copytree(current, old)
        summary = json.loads((current / "score/score-summary.json").read_bytes())
        facts = {"platform": "WSL", "fingerprint": summary["fingerprint"],
                 "loaded_state_anchor": summary["loaded_state_anchor"],
                 "buffer_hashes": summary["load"]["buffer_hashes"]}
        rows[arm] = {"old_root": str(old), "old_runtime": facts, "new_runtime": facts}
    windows = tmp_path / "windows"
    shutil.copytree(case["artifacts_root"] / "original", windows)
    control = json.loads((windows / "score/score-summary.json").read_bytes())
    evidence = tmp_path / "waiver/evidence.json"
    write_json(evidence, {"arms": rows, "windows_original": str(windows),
                          "windows_runtime": {"platform": "Windows", "fingerprint": control["fingerprint"]}})
    return evidence


@pytest.mark.parametrize("fault", ["outputs", "runtime", "platform", "new-platform", "both-runtime",
                                  "buffers", "new-buffers", "anchor", "new-anchor", "windows"])
def test_each_waiver_evidence_branch_is_required(case: dict[str, Any], tmp_path: Path, fault: str) -> None:
    change_ppl(case, 1000.00000000001)
    evidence = waiver_evidence(case, tmp_path)
    record = json.loads(evidence.read_bytes())
    arm = record["arms"]["magnitude"]
    if fault == "outputs":
        (Path(arm["old_root"]) / "score/wikitext-score.json").write_text("{}")
    elif fault == "windows":
        path = Path(record["windows_original"]) / "score/score-summary.json"
        summary = json.loads(path.read_bytes())
        summary["ppl"] += 1
        write_json(path, summary)
    else:
        key, value = {"runtime": ("fingerprint", {"torch": "other"}),
                      "both-runtime": ("fingerprint", {"torch": "other"}),
                      "platform": ("platform", "Windows"),
                      "new-platform": ("platform", "Windows"),
                      "buffers": ("buffer_hashes", {"buffer": "0" * 64}),
                      "new-buffers": ("buffer_hashes", {"buffer": "0" * 64}),
                      "anchor": ("loaded_state_anchor", "0" * 64),
                      "new-anchor": ("loaded_state_anchor", "0" * 64)}[fault]
        arm["new_runtime" if fault.startswith("new-") else "old_runtime"][key] = value
        if fault in ("buffers", "anchor", "both-runtime"):
            arm["new_runtime"][key] = value
    write_json(evidence, record)
    report = compare(case, waiver_evidence=evidence)
    assert not report["waiver"]["a"], "each A4 evidence clause must hold"
    assert report["stop"]


@pytest.mark.parametrize("fault", ["ppl", "arc"])
def test_outside_waiver_stops_even_with_identical_old_path(case: dict[str, Any], tmp_path: Path, fault: str) -> None:
    if fault == "ppl":
        change_ppl(case, 1001.1)
    else:
        items = predictions()
        for item in items[:5]:
            item["predicted"] = item["predicted_norm"] = 1 - item["predicted"]
            item["correct"] = item["correct_norm"] = not item["correct"]
        update_items(case["run"] / "magnitude/scored", items)
    report = compare(case, waiver_evidence=waiver_evidence(case, tmp_path))
    assert not report["waiver"]["b"] and report["stop"], "0.11 percent or five disagreements must stop"


def test_hqq8_plausibility_breach_stops(case: dict[str, Any]) -> None:
    change_ppl(case, 1100.0, "hqq8")
    report = compare(case)
    assert not report["arms"]["hqq8"]["plausibility"]["plausible"] and report["stop"], "HQQ8 plausibility breach must stop"
    assert report["needs_science_review"], "HQQ8 plausibility breach needs science review"


def test_parity_output_is_exclusive(case: dict[str, Any]) -> None:
    compare(case)
    before = (case["run"] / "parity.json").read_bytes()
    refused = False
    try:
        compare(case)
    except FileExistsError:
        refused = True
    assert refused, "parity evidence must use exclusive creation"
    assert (case["run"] / "parity.json").read_bytes() == before, "parity evidence must never be overwritten"


@pytest.mark.parametrize("field", ["n_targets", "n_items", "token_sha256", "tokenization_sha256", "item_order_sha256"])
def test_input_drift_cannot_receive_a_waiver(case: dict[str, Any], tmp_path: Path, field: str) -> None:
    oracle = json.loads(case["oracle"].read_bytes())
    old = oracle["arms"]["magnitude"]
    old[field] = 9 if field.startswith("n_") else "0" * 64
    write_json(case["oracle"], oracle)
    report = compare(case, waiver_evidence=waiver_evidence(case, tmp_path))
    assert not report["arms"]["magnitude"]["inputs_equal"], "input drift must be reported"
    assert not report["exact"], "input drift must remain inexact"
    assert not report["waiver"]["a"] and not report["waiver"]["eligible_for_review"] and report["stop"], "input drift cannot receive a waiver"


@pytest.mark.parametrize("field", ["correct_count", "correct_norm_count"])
def test_each_arc_count_is_compared(case: dict[str, Any], field: str) -> None:
    oracle = json.loads(case["oracle"].read_bytes())
    oracle["arms"]["magnitude"][field] += 1
    write_json(case["oracle"], oracle)
    report = compare(case)
    assert not report["exact"] and report["stop"], "both ARC counts must be compared"


@pytest.mark.parametrize("field", ["predicted", "predicted_norm"])
def test_each_prediction_is_compared(case: dict[str, Any], field: str) -> None:
    items = predictions()
    for i in (0, 1):
        items[i][field] = 1 - items[i][field]
        items[i]["correct_norm" if field == "predicted_norm" else "correct"] = items[i][field] == 0
    update_items(case["run"] / "magnitude/scored", items)
    report = compare(case)
    assert report["arms"]["magnitude"]["arc_disagreements"] == ["0", "1"], "raw and normalized predictions must each be compared"


@pytest.mark.parametrize("fault", ["empty", "duplicate", "id_type", "prediction_type", "gold_type", "correct_type", "correct_value",
                                   "norm_prediction_type", "norm_correct_type", "norm_correct_value"])
def test_invalid_item_records_are_refused(tmp_path: Path, fault: str) -> None:
    items = predictions()
    if fault == "empty":
        items = []
    elif fault == "duplicate":
        items[1]["item_id"] = items[0]["item_id"]
    elif fault == "id_type":
        items[0]["item_id"] = 0
    else:
        key, value = {"prediction_type": ("predicted", False), "gold_type": ("gold_choice", False),
                      "correct_type": ("correct", 1), "correct_value": ("correct", False),
                      "norm_prediction_type": ("predicted_norm", False),
                      "norm_correct_type": ("correct_norm", 1), "norm_correct_value": ("correct_norm", False)}[fault]
        items[0][key] = value
    path = tmp_path / "items.jsonl"
    path.write_bytes(b"".join(C.canonical_json(item) for item in items))
    refused = False
    try:
        parity.read_items(path)
    except parity.ParityRefused:
        refused = True
    assert refused, "invalid per-item evidence must be refused"


@pytest.mark.parametrize("field", ["arm", "profile", "mode", "split", "loaded_state_anchor"])
def test_score_identity_is_bound(case: dict[str, Any], field: str) -> None:
    path = case["run"] / "magnitude/scored/score/score-summary.json"
    summary = json.loads(path.read_bytes())
    summary[field] = "wrong"
    write_json(path, summary)
    refused = False
    try:
        compare(case)
    except parity.ParityRefused as error:
        refused = "score identity" in str(error)
    assert refused, "score identity, final mode and loaded anchor must be bound"


@pytest.mark.parametrize("value", [0.0, -1.0, 1000, True])
def test_invalid_ppl_is_refused(case: dict[str, Any], value: Any) -> None:
    change_ppl(case, value)
    refused = False
    try:
        compare(case)
    except (parity.ParityRefused, AttributeError) as error:
        refused = isinstance(error, parity.ParityRefused) and "PPL must" in str(error)
    assert refused, "nonpositive or non-float PPL must be refused"


@pytest.mark.parametrize("field", ["manifest_sha256", "profile", "mode", "arm", "validated_anchor"])
def test_validation_is_bound_to_manifest(case: dict[str, Any], field: str) -> None:
    path = case["run"] / "magnitude/validation-summary.json"
    summary = json.loads(path.read_bytes())
    summary[field] = "wrong"
    write_json(path, summary)
    refused = False
    try:
        compare(case)
    except parity.ParityRefused as error:
        refused = "validation identity" in str(error)
    assert refused, "validation identity, manifest hash and anchor must be bound"


@pytest.mark.parametrize("file", ["nll", "items"])
def test_score_file_hashes_are_checked(case: dict[str, Any], file: str) -> None:
    path = case["run"] / "magnitude/scored/score/score-summary.json"
    summary = json.loads(path.read_bytes())
    summary[file]["sha256"] = "0" * 64
    write_json(path, summary)
    refused = False
    try:
        compare(case)
    except parity.ParityRefused as error:
        refused = "score evidence hash" in str(error)
    assert refused, "both score files must be hash bound"


@pytest.mark.parametrize("field", ["n_targets", "n_items", "nll.count", "nll.dtype", "items.count",
                                  "wikitext.target_count", "wikitext.ppl", "wikitext.nll_sha256",
                                  "arc.items_sha256", "arc.item_order_sha256", "arc.n",
                                  "correct_count", "correct_norm_count", "arc.correct_count", "arc.correct_norm_count"])
def test_score_records_are_consistent(case: dict[str, Any], field: str) -> None:
    path = case["run"] / "magnitude/scored/score/score-summary.json"
    summary = json.loads(path.read_bytes())
    parent, _, key = field.rpartition(".")
    row = summary[parent] if parent else summary
    row[key] = row[key] + 1 if type(row[key]) in (int, float) else "wrong"
    if field in ("correct_count", "correct_norm_count"):
        summary["arc"][field] = summary[field]
    write_json(path, summary)
    refused = False
    try:
        compare(case)
    except parity.ParityRefused as error:
        refused = "score evidence counts" in str(error)
    assert refused, "score counts, dtype, order and records must be consistent"


@pytest.mark.parametrize("fault", ["dtype", "shape", "nonfinite"])
def test_nll_array_is_float64_finite_and_complete(case: dict[str, Any], fault: str) -> None:
    root = case["run"] / "magnitude/scored"
    path = root / "score/wikitext/nll.npy"
    values = np.load(path)
    if fault == "dtype":
        values = values.astype("<f4")
    elif fault == "shape":
        values = values.reshape(2, 4)
    else:
        values[0] = np.nan
    np.save(path, values)
    summary = json.loads((root / "score/score-summary.json").read_bytes())
    summary["nll"]["sha256"] = summary["wikitext"]["nll_sha256"] = checksum(path)
    write_json(root / "score/score-summary.json", summary)
    refused = False
    try:
        compare(case)
    except parity.ParityRefused as error:
        refused = "score evidence counts" in str(error)
    assert refused, "NLL must be a complete finite float64 vector"


@pytest.mark.parametrize("fault", ["file", "oracle"])
def test_archived_items_are_hash_bound(case: dict[str, Any], fault: str) -> None:
    if fault == "file":
        path = case["artifacts_root"] / "magnitude/score/arc/items.jsonl"
        path.write_bytes(b" " + path.read_bytes())
    else:
        oracle = json.loads(case["oracle"].read_bytes())
        oracle["arms"]["magnitude"]["items_sha256"] = "0" * 64
        write_json(case["oracle"], oracle)
    refused = False
    try:
        compare(case)
    except parity.ParityRefused as error:
        refused = "archived ARC evidence" in str(error)
    assert refused, "archived predictions must be hash bound to the oracle"


def test_changed_item_id_inventory_is_refused(case: dict[str, Any]) -> None:
    items = predictions()
    items[0]["item_id"] = "other"
    update_items(case["run"] / "magnitude/scored", items)
    refused = False
    try:
        compare(case)
    except (parity.ParityRefused, KeyError) as error:
        refused = isinstance(error, parity.ParityRefused) and "ARC item inventory" in str(error)
    assert refused, "ARC item ids must match the archive"


def test_arm_directory_is_bound_to_manifest(case: dict[str, Any]) -> None:
    shutil.rmtree(case["run"] / "original")
    shutil.copytree(case["run"] / "magnitude", case["run"] / "original")
    refused = False
    try:
        compare(case)
    except parity.ParityRefused as error:
        refused = "arm folder" in str(error)
    assert refused, "arm directory must agree with its manifest"


@pytest.mark.parametrize(("ppl", "arc"), [(0.002, 4), (0.001, 5)])
def test_registered_tolerance_cannot_be_changed(case: dict[str, Any], ppl: float, arc: int) -> None:
    refused = False
    try:
        compare(case, ppl_relative_tolerance=ppl, arc_disagreements_max=arc)
    except parity.ParityRefused as error:
        refused = "registered A4" in str(error)
    assert refused, "registered parity tolerances cannot be changed"


def test_a4_archive_items_hash_is_required(case: dict[str, Any], tmp_path: Path) -> None:
    items = predictions()
    for item in items[:2]:
        item["predicted"] = item["predicted_norm"] = 1 - item["predicted"]
        item["correct"] = item["correct_norm"] = not item["correct"]
    update_items(case["run"] / "magnitude/scored", items)
    report = compare(case, waiver_evidence=waiver_evidence(case, tmp_path))
    assert report["waiver"]["b"]
    assert not report["waiver"]["a"], "A4 runtime attribution requires the archive items hash"


@pytest.mark.parametrize("name", ["score/wikitext/nll.npy", "score/arc/items.jsonl",
                                 "score/wikitext-score.json", "score/arc-score.json"])
def test_waiver_compares_each_output_file(case: dict[str, Any], tmp_path: Path, name: str) -> None:
    change_ppl(case, 1000.00000000001)
    evidence = waiver_evidence(case, tmp_path)
    record = json.loads(evidence.read_bytes())
    old = Path(record["arms"]["magnitude"]["old_root"]) / name
    old.write_bytes(old.read_bytes() + b" ")
    report = compare(case, waiver_evidence=evidence)
    assert not report["waiver"]["a"], "all four old/new score outputs must be byte identical"


def test_missing_arm_waiver_receipt_is_ineligible(case: dict[str, Any], tmp_path: Path) -> None:
    change_ppl(case, 1000.00000000001)
    evidence = waiver_evidence(case, tmp_path)
    record = json.loads(evidence.read_bytes())
    del record["arms"]["magnitude"]
    write_json(evidence, record)
    report = compare(case, waiver_evidence=evidence)
    assert not report["waiver"]["a"], "every affected arm needs its own waiver receipt"


def test_storage_uses_the_one_f7_function(case: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    real = stages.stream_bytes

    def spy(manifest: C.PackageManifest, root: Path) -> dict[str, object]:
        calls.append((manifest.arm.value, root))
        return real(manifest, root)

    monkeypatch.setattr(stages, "stream_bytes", spy)
    report = compare(case)
    assert sorted(arm for arm, _ in calls) == ["hqq4", "hqq8", "magnitude", "original"], "each arm must use the production F7 accounting"
    magnitude = report["arms"]["magnitude"]["storage"]
    assert magnitude["streams"]["codes"]["new"] == 96, "codes are payload bytes, not logical lengths"
    assert magnitude["streams"]["words"]["new"] == 256, "untouched bytes belong in stream totals"
    assert magnitude["streams"]["coefficients"]["new"] == 112, "per-target coefficients must be reported"
    assert magnitude["container_overhead_new"] > 0, "container headers must be reported separately"


def test_missing_repeat_is_refused(case: dict[str, Any]) -> None:
    shutil.rmtree(case["hqq4_repeat"])
    with pytest.raises(FileNotFoundError):
        compare(case)


def test_hqq4_repeat_must_be_hqq4(case: dict[str, Any]) -> None:
    report = compare(case, hqq4_repeat=case["run"] / "magnitude")
    assert report["stop"] and not report["hqq4_self_determinism"]["equal"], "HQQ repeat must be the HQQ4 arm"


@pytest.mark.parametrize("field", ["n_items", "n_targets"])
def test_hqq8_must_use_the_same_protocol_counts(case: dict[str, Any], field: str) -> None:
    oracle = json.loads(case["oracle"].read_bytes())
    # Other arms still match their archived arm blocks; this isolates the run protocol join.
    oracle[field] = 9
    write_json(case["oracle"], oracle)
    refused = False
    try:
        compare(case)
    except parity.ParityRefused as error:
        refused = "oracle protocol" in str(error)
    assert refused, "all arms must use the oracle protocol counts"


@pytest.mark.parametrize("field", ["ppl", "raw", "norm", "nll", "items"])
def test_each_windows_control_field_is_required(case: dict[str, Any], tmp_path: Path, field: str) -> None:
    change_ppl(case, 1000.00000000001)
    evidence = waiver_evidence(case, tmp_path)
    record = json.loads(evidence.read_bytes())
    root = Path(record["windows_original"])
    path = root / "score/score-summary.json"
    summary = json.loads(path.read_bytes())
    if field in ("nll", "items"):
        file = root / summary[field]["path"]
        file.write_bytes(file.read_bytes() + b" ")
    else:
        key = {"ppl": "ppl", "raw": "correct_count", "norm": "correct_norm_count"}[field]
        summary[key] += 1
        write_json(path, summary)
    report = compare(case, waiver_evidence=evidence)
    assert not report["waiver"]["a"], "native Windows control must reproduce every archived output"


def test_nonfinite_ppl_is_refused(case: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    root = case["run"] / "magnitude/scored"
    summary = json.loads((root / "score/score-summary.json").read_bytes())
    summary["ppl"] = float("nan")
    monkeypatch.setattr(parity, "read_json", lambda path: summary)
    refused = False
    try:
        parity.load_score(root, arm="magnitude", profile=case["profile"].name, anchor="a" * 64)
    except parity.ParityRefused as error:
        refused = "PPL must" in str(error)
    assert refused, "nonfinite PPL must be refused"


def test_ppl_relative_difference_uses_absolute_float64(case: dict[str, Any]) -> None:
    change_ppl(case, 999.0)
    report = compare(case)
    row = report["arms"]["magnitude"]
    expected = abs(math.exp(math.log(999.0)) - BASE_PPL) / BASE_PPL
    assert row["ppl_rel_diff"] == expected, "PPL relative difference must be absolute binary64"
    assert row["ppl_rel_diff_hex"] == expected.hex()


def test_every_affected_arm_needs_port_evidence(case: dict[str, Any], tmp_path: Path) -> None:
    change_ppl(case, 1000.00000000001, "original")
    change_ppl(case, 1000.00000000001, "magnitude")
    evidence = waiver_evidence(case, tmp_path)
    record = json.loads(evidence.read_bytes())
    del record["arms"]["original"]
    write_json(evidence, record)
    report = compare(case, waiver_evidence=evidence)
    assert not report["waiver"]["a"], "all affected arms need port evidence, not just one"


def test_waiver_cannot_compare_new_outputs_with_themselves(case: dict[str, Any], tmp_path: Path) -> None:
    change_ppl(case, 1000.00000000001)
    evidence = waiver_evidence(case, tmp_path)
    record = json.loads(evidence.read_bytes())
    record["arms"]["magnitude"]["old_root"] = str(case["run"] / "magnitude/scored")
    write_json(evidence, record)
    report = compare(case, waiver_evidence=evidence)
    assert not report["waiver"]["a"], "old-path evidence must be independent of the new outputs"


@pytest.mark.parametrize("gate", ["original", "magnitude", "repeat"])
def test_waiver_eligibility_keeps_digest_and_determinism_gates(case: dict[str, Any], tmp_path: Path, gate: str) -> None:
    change_ppl(case, 1000.00000000001)
    if gate == "repeat":
        change_manifest(case, "hqq4", lambda m: m["tensors"][0].update(decoded_sha256="b" * 64), repeat=True)
    else:
        oracle = json.loads(case["oracle"].read_bytes())
        oracle["arms"][gate]["state_sha256"] = "b" * 64
        write_json(case["oracle"], oracle)
    report = compare(case, waiver_evidence=waiver_evidence(case, tmp_path))
    assert not report["waiver"]["eligible_for_review"], "waiver eligibility keeps hard digest and self-determinism gates"


def test_hqq8_arc_plausibility_uses_normalized_counts(case: dict[str, Any]) -> None:
    items = predictions()
    for i in (0, 2):
        items[i]["predicted_norm"] = 1
        items[i]["correct_norm"] = False
    update_items(case["run"] / "hqq8/scored", items)
    report = compare(case)
    assert not report["arms"]["hqq8"]["plausibility"]["arc_within"] and report["stop"], "HQQ8 ARC bound uses normalized counts"


@pytest.mark.requires_real
def test_real_oracle_and_archived_predictions_are_usable() -> None:
    root = Path(os.environ["QUANTLAB_ARTIFACTS_ROOT"])
    from scripts.build_parity_oracle import load_oracle

    oracle = load_oracle(root / "runs/parity-oracle-20261023T013036Z/oracle.json")
    profile = C.profile_named(oracle["profile"])
    for arm in ("original", "hqq4", "magnitude"):
        archived = oracle["arms"][arm]
        evidence = archived["evidence_files"]["items_jsonl"]
        path = parity.contained(root, evidence["path"])
        rows = parity.read_items(path)
        assert parity.sha256(path) == evidence["sha256"] == archived["items_sha256"]
        assert len(rows) == archived["n_items"]
        assert sum(row["correct"] for row in rows) == archived["correct_count"]
        assert sum(row["correct_norm"] for row in rows) == archived["correct_norm_count"]
        assert set(archived["tensors"]) == set(profile.tensor_specs())


@pytest.mark.parametrize("fault", ["platform", "fingerprint"])
def test_windows_control_needs_runtime_evidence(case: dict[str, Any], tmp_path: Path, fault: str) -> None:
    change_ppl(case, 1000.00000000001)
    evidence = waiver_evidence(case, tmp_path)
    record = json.loads(evidence.read_bytes())
    record["windows_runtime"][fault] = "Linux" if fault == "platform" else {"torch": "other"}
    write_json(evidence, record)
    report = compare(case, waiver_evidence=evidence)
    assert not report["waiver"]["a"], "native Windows control needs matching Windows runtime evidence"
