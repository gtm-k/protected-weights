"""L1 oracle comparison and the A4 waiver evidence, registered before the run.

Layout under the run folder: ``ARM/package`` and ``ARM/validation-summary.json``
are P6's encode/validate output; ``ARM/scored/score`` is a separate decode/score
process. A second HQQ4 encode/validate folder enters explicitly. Nothing produced
by an earlier process is changed. ``parity.json`` is created exclusively.

Original and Magnitude digests are hard gates. HQQ4 needs an independent equal
encode. Archive HQQ4 drift and inexact scores need science review; code never
grants it. Storage is a hard gate with one named Magnitude codebook expansion;
container overhead remains diagnostic because the file layout changed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

import numpy as np

from cloudrun import arms, limits, stages
from quantlab import hf32_contract as C
from quantlab.hf32_source import file_digests

Record = dict[str, Any]
ORACLE_SHA256 = "21d8f13140434dc0263d87413f917c8f1e9393f693e21e7484bf29ebaea74104"
PPL_RELATIVE_TOLERANCE = 0.001
ARC_DISAGREEMENTS_MAX = 4
PROVENANCE_FIELDS = ("source_sha", "archive_sha256", "lock_sha256", "image_digest", "model_revision")


class ParityRefused(ValueError):
    """The comparison is incomplete or would compare an archive with itself."""


def read_json(path: Path) -> Record:
    return C.object_fields(C.read_json(path.read_bytes()))


def contained(root: Path, relative: str) -> Path:
    return root / C.relative_path(relative)


def sha256(path: Path) -> str:
    return file_digests(path)[1]


def required(record: Mapping[str, Any], key: str, kind: type) -> Any:
    value = record.get(key)
    if type(value) is not kind or (kind in (str, dict) and not value):
        raise ParityRefused(f"required field {key} must be a nonempty {kind.__name__}")
    return value


def check_identity(scores: Mapping[str, Record], validations: Mapping[str, Record],
                   repeats: Sequence[Record] = ()) -> Record:
    """Bind scores to encodes, and join one scoring runtime and one code tree."""
    for arm, score in scores.items():
        validation = validations[arm]
        for score_key, validation_key in (("input_run_id", "run_id"),
                                          ("input_manifest_sha256", "manifest_sha256")):
            if required(score, score_key, str) != required(validation, validation_key, str):
                raise ParityRefused(f"score binding differs: {arm} {score_key}")
    fingerprints = [required(score, "fingerprint", dict) for score in scores.values()]
    if any(value != fingerprints[0] for value in fingerprints):
        raise ParityRefused("score fingerprints differ")
    receipts = [*scores.values(), *validations.values(), *repeats]
    provenance = [{key: required(required(row, "provenance", dict), key, str)
                   for key in PROVENANCE_FIELDS} for row in receipts]
    if any(value != provenance[0] for value in provenance):
        raise ParityRefused("score and validation provenance differ")
    return {"fingerprint": fingerprints[0], "provenance": provenance[0]}


def protocol_comparison(left: Record, left_root: Path, right: Record, right_root: Path) -> Record:
    """Join score inputs, including labels, without requiring equal predictions."""
    hashes_equal = all(required(left[bucket], key, str) == required(right[bucket], key, str)
                       for bucket, key in (("wikitext", "token_sha256"),
                                           ("arc", "tokenization_sha256"),
                                           ("arc", "item_order_sha256")))
    counts_equal = all(required(left, key, int) == required(right, key, int)
                       for key in ("n_targets", "n_items"))
    labels = [{row["item_id"]: row["gold_choice"]
               for row in read_items(contained(root, score["items"]["path"]))}
              for score, root in ((left, left_root), (right, right_root))]
    inventory_equal = set(labels[0]) == set(labels[1])
    gold_equal = labels[0] == labels[1]
    return {"hashes_equal": hashes_equal, "counts_equal": counts_equal,
            "inventory_equal": inventory_equal, "gold_equal": gold_equal,
            "equal": hashes_equal and counts_equal and inventory_equal and gold_equal}


def validate_oracle(reference: Record, profile: C.Profile) -> None:
    """Validate the comparator's closed reference domain, independently of scripts."""
    top_fields = {"schema_version": int, "kind": str, "profile": str, "model": dict,
                  "arm_order": list, "arms": dict, "n_targets": int, "n_items": int,
                  "state_framing": dict, "archived_runtime_packages": dict,
                  "close_out": dict, "inputs": list, "provenance": dict}
    if set(reference) != set(top_fields):
        raise ParityRefused("oracle header has missing or unexpected required fields")
    for key, kind in top_fields.items():
        required(reference, key, kind)
    if (reference["schema_version"] != 1 or reference["kind"] != "cloud32-v2-parity-oracle"
            or reference["arm_order"] != ["original", "hqq4", "magnitude", "hqq8"]
            or not reference["inputs"]):
        raise ParityRefused("oracle header values differ")
    archive = required(reference, "arms", dict)
    if set(archive) != set(arms.ARMS):
        raise ParityRefused("oracle arm inventory differs")
    if reference.get("profile") != profile.name:
        raise ParityRefused("oracle profile differs")
    for key in ("n_targets", "n_items"):
        if required(reference, key, int) <= 0:
            raise ParityRefused("oracle protocol counts must be positive")
    if archive["hqq8"] != {"reference": "none (new arm)"}:
        raise ParityRefused("oracle HQQ8 must have no archived reference")
    specs = profile.tensor_specs()
    arm_fields = {"reference": str, "archived_arm": str, "run_folder": str, "digest_field": str,
                  "state_sha256": str, "source_state_sha256": str, "tensors": dict,
                  "n_tensors": int, "n_target_tensors": int, "n_untouched_tensors": int,
                  "digest_origin": dict, "ppl": float, "ppl_hex": str,
                  "correct_norm_count": int, "correct_count": int, "items_sha256": str,
                  "item_order_sha256": str, "nll_sha256": str, "tokenization_sha256": str,
                  "token_sha256": str, "n_targets": int, "n_items": int, "evidence_files": dict,
                  "scores": dict, "score_origin": dict, "package_bytes": dict, "archived_runtime": dict}
    for arm in ("original", "magnitude", "hqq4"):
        row = required(archive, arm, dict)
        fields = arm_fields | ({"model": dict} if arm == "original" else {})
        if set(row) != set(fields):
            raise ParityRefused("oracle arm has missing or unexpected required fields")
        for key, kind in fields.items():
            required(row, key, kind)
        if row.get("reference") != "archived":
            raise ParityRefused("oracle arm reference differs")
        field = "source_sha256" if arm == "original" else "decoded_sha256"
        if required(row, "digest_field", str) != field:
            raise ParityRefused("oracle digest field differs")
        tensors = required(row, "tensors", dict)
        if set(tensors) != set(specs):
            raise ParityRefused("oracle tensor inventory differs from profile")
        for name in tensors:
            tensor = required(tensors, name, dict)
            C.digest(required(tensor, field, str))
            shape = required(tensor, "shape", list)
            if not shape or any(type(size) is not int or size <= 0 for size in shape):
                raise ParityRefused("oracle tensor shape is invalid")
        for key in ("state_sha256", "source_state_sha256", "nll_sha256", "items_sha256", "token_sha256",
                    "tokenization_sha256", "item_order_sha256"):
            C.digest(required(row, key, str))
        for key in ("n_items", "n_targets", "correct_count", "correct_norm_count", "n_target_tensors"):
            if required(row, key, int) < 0:
                raise ParityRefused("oracle count is negative")
        if row["n_target_tensors"] != sum(spec.role is not None for spec in specs.values()):
            raise ParityRefused("oracle target tensor count differs from profile")
        if (row["n_tensors"] != len(specs)
                or row["n_untouched_tensors"] != sum(spec.role is None for spec in specs.values())):
            raise ParityRefused("oracle tensor counts differ from profile")
        ppl = required(row, "ppl", float)
        if not math.isfinite(ppl) or ppl <= 0 or required(row, "ppl_hex", str) != ppl.hex():
            raise ParityRefused("oracle PPL is invalid")
        C.relative_path(required(row, "run_folder", str))
        for key in ("items_jsonl", "nll_npy"):
            evidence = required(required(row, "evidence_files", dict), key, dict)
            C.relative_path(required(evidence, "path", str))
            C.digest(required(evidence, "sha256", str))
        package = required(row, "package_bytes", dict)
        streams = required(package, "streams_total", dict)
        if any(type(size) is not int or size < 0 for size in streams.values()):
            raise ParityRefused("oracle stream bytes are invalid")
        if required(package, "container_overhead_bytes", int) < 0:
            raise ParityRefused("oracle container overhead is invalid")


def read_items(path: Path) -> list[Record]:
    rows = [C.object_fields(C.read_json(line)) for line in path.read_bytes().splitlines()]
    ids = [row["item_id"] for row in rows]
    if not rows or any(type(item) is not str for item in ids) or len(set(ids)) != len(ids):
        raise ParityRefused("ARC item ids must be nonempty and unique")
    for row in rows:
        for prediction, correct in (("predicted", "correct"), ("predicted_norm", "correct_norm")):
            if (type(row[prediction]) is not int or type(row["gold_choice"]) is not int
                    or type(row[correct]) is not bool
                    or row[correct] != (row[prediction] == row["gold_choice"])):
                raise ParityRefused("ARC prediction and correctness disagree")
    return rows


def load_score(root: Path, *, arm: str, profile: str, anchor: str) -> Record:
    summary = read_json(root / arms.SCORE_SUMMARY)
    if (summary["arm"] != arm or summary["profile"] != profile
            or summary["mode"] != "final" or summary["split"] != "test"
            or summary["loaded_state_anchor"] != anchor):
        raise ParityRefused("score identity, final mode or loaded anchor differs")
    ppl = summary["ppl"]
    if type(ppl) is not float or not math.isfinite(ppl) or ppl <= 0:
        raise ParityRefused("PPL must be a finite positive float64")
    for bucket, key in (("wikitext", "token_sha256"), ("arc", "tokenization_sha256"),
                        ("arc", "item_order_sha256")):
        required(required(summary, bucket, dict), key, str)
    nll = contained(root, summary["nll"]["path"])
    items_path = contained(root, summary["items"]["path"])
    if (sha256(nll) != summary["nll"]["sha256"]
            or sha256(items_path) != summary["items"]["sha256"]):
        raise ParityRefused("score evidence hash differs")
    values = np.load(nll, allow_pickle=False)
    items = read_items(items_path)
    order = hashlib.sha256(C.canonical_json([row["item_id"] for row in items])).hexdigest()
    if (values.dtype.str != "<f8" or values.shape != (summary["n_targets"],)
            or not np.isfinite(values).all() or summary["nll"]["count"] != len(values)
            or summary["nll"]["dtype"] != "<f8"
            or summary["n_items"] != len(items) or summary["items"]["count"] != len(items)
            or summary["wikitext"]["target_count"] != len(values)
            or summary["wikitext"]["ppl"] != ppl
            or summary["wikitext"]["nll_sha256"] != summary["nll"]["sha256"]
            or summary["arc"]["items_sha256"] != summary["items"]["sha256"]
            or summary["arc"]["item_order_sha256"] != order or summary["arc"]["n"] != len(items)
            or any(summary[key] != sum(row[field] for row in items)
                   or summary["arc"][key] != summary[key]
                   for key, field in (("correct_count", "correct"), ("correct_norm_count", "correct_norm")))):
        raise ParityRefused("score evidence counts, order, dtype or records differ")
    # evaluate.py uses math.fsum over Python binary64 values, then math.exp.
    recomputed = math.exp(math.fsum(values.tolist()) / len(values))
    if recomputed != ppl:
        raise ParityRefused(f"PPL differs from NLL recompute: {ppl!r} != {recomputed!r}")
    return summary


def load_manifest(root: Path, profile: C.Profile, expected_names: set[str]) -> tuple[C.PackageManifest, Record]:
    summary = read_json(root / arms.VALIDATION_SUMMARY)
    raw = (root / arms.PACKAGE_DIR / stages.MANIFEST).read_bytes()
    wire = C.object_fields(C.read_json(raw))
    names = [row["name"] for row in cast(list[Record], wire["tensors"])]
    if set(names) != expected_names or len(names) != len(expected_names):
        raise ParityRefused("tensor inventory differs from the oracle")
    if (hashlib.sha256(raw).hexdigest() != summary.get("manifest_sha256")
            or summary.get("profile") != profile.name or summary.get("mode") != "final"
            or summary.get("arm") != wire["arm"]
            or summary.get("validated_anchor") != wire["decoded_anchor"]):
        raise ParityRefused("validation identity, manifest hash or anchor differs")
    manifest = C.parse_package_manifest(raw, expected_contract_sha256=stages._contract_sha256(),
                                       expected_source_pin=profile.revision, profile=profile)
    return manifest, summary


def digest_comparison(manifest: C.PackageManifest, archived: Mapping[str, Any]) -> Record:
    field = archived["digest_field"]
    matches: list[str] = []
    mismatches: list[str] = []
    for row in manifest.tensors:
        previous = archived["tensors"][row.name]
        equal = (row.decoded_sha256 == previous[field] and list(row.shape) == previous["shape"])
        (matches if equal else mismatches).append(row.name)
    state_matches = manifest.decoded_anchor == archived["state_sha256"]
    return {"digest_matches": matches, "digest_mismatches": mismatches,
            "state_sha256_archived": archived["state_sha256"],
            "state_sha256_new": manifest.decoded_anchor, "state_digest_matches": state_matches,
            "digests_equal": not mismatches and state_matches}


def storage_comparison(manifest: C.PackageManifest, root: Path, archived: Mapping[str, Any] | None) -> Record:
    # The only payload accounting implementation is P6's F7 function.
    measured = stages.stream_bytes(manifest, root)
    new = dict(cast(Mapping[str, int], measured["target_stream_bytes"]))
    untouched = sum(cast(Mapping[str, int], measured["untouched_stream_bytes"]).values())
    if untouched:
        new["words"] = new.get("words", 0) + untouched
    previous = {} if archived is None else archived["package_bytes"]["streams_total"]
    exception = (archived is not None and manifest.arm is C.Arm.MAGNITUDE
                 and "codebook" in previous and "codebook" not in new
                 and "coefficients" in new and "coefficients" not in previous)
    targets = sum(row.role is not None for row in manifest.tensors)
    coefficients_equal = exception and new["coefficients"] == previous["codebook"] * targets
    differences = {name for name in set(previous) | set(new) if previous.get(name) != new.get(name)}
    explained = {"codebook", "coefficients"} if coefficients_equal else set()
    rows = {name: {"archived": previous.get(name), "new": new.get(name),
                   "diff": new.get(name, 0) - previous.get(name, 0)}
            for name in sorted(set(previous) | set(new))}
    overhead = cast(int, measured["payload_header_bytes"])
    old_overhead = None if archived is None else archived["package_bytes"]["container_overhead_bytes"]
    return {"streams": rows, "payload_equal": None if archived is None else not (differences - explained),
            "magnitude_codebook_exception": {"applies": exception, "equal": coefficients_equal,
                "archived_codebook": previous.get("codebook"), "new_coefficients": new.get("coefficients"),
                "n_target_tensors": targets},
            "container_overhead_archived": old_overhead, "container_overhead_new": overhead,
            "container_overhead_diff": None if old_overhead is None else overhead - old_overhead,
            "measured": measured}


def score_comparison(summary: Record, root: Path, archived: Record, artifacts_root: Path) -> Record:
    evidence = archived["evidence_files"]["items_jsonl"]
    old_path = contained(artifacts_root, evidence["path"])
    if sha256(old_path) != evidence["sha256"] or evidence["sha256"] != archived["items_sha256"]:
        raise ParityRefused("archived ARC evidence hash differs from oracle")
    old, new = read_items(old_path), read_items(contained(root, summary["items"]["path"]))
    old_by_id, new_by_id = ({row["item_id"]: row for row in items} for items in (old, new))
    if set(old_by_id) != set(new_by_id):
        raise ParityRefused("ARC item inventory differs from oracle")
    disagreements = [name for name, row in old_by_id.items()
                     if any(row[key] != new_by_id[name][key] for key in ("predicted", "predicted_norm"))]
    count_diff = summary["correct_norm_count"] - archived["correct_norm_count"]
    raw_count_diff = summary["correct_count"] - archived["correct_count"]
    old_ppl, new_ppl = float(archived["ppl"]), float(summary["ppl"])
    relative = abs(new_ppl - old_ppl) / old_ppl  # Python float: IEEE 754 binary64.
    inputs_equal = (summary["n_targets"] == archived["n_targets"]
                    and summary["n_items"] == archived["n_items"]
                    and summary["wikitext"]["token_sha256"] == archived["token_sha256"]
                    and summary["arc"]["tokenization_sha256"] == archived["tokenization_sha256"]
                    and summary["arc"]["item_order_sha256"] == archived["item_order_sha256"])
    gold_equal = all(row["gold_choice"] == new_by_id[name]["gold_choice"] for name, row in old_by_id.items())
    inputs_equal = inputs_equal and gold_equal
    nll_equal = summary["nll"]["sha256"] == archived["nll_sha256"]
    items_equal = summary["items"]["sha256"] == archived["items_sha256"]
    exact = (new_ppl == old_ppl and not disagreements and count_diff == 0 and raw_count_diff == 0
             and inputs_equal and nll_equal and items_equal)
    return {"ppl_archived": old_ppl, "ppl_new": new_ppl, "ppl_rel_diff": relative,
            "ppl_archived_hex": old_ppl.hex(), "ppl_new_hex": new_ppl.hex(),
            "ppl_rel_diff_hex": relative.hex(), "arc_count_diff": count_diff,
            "arc_raw_count_diff": raw_count_diff, "arc_disagreements": disagreements,
            "inputs_equal": inputs_equal, "gold_equal": gold_equal,
            "nll_equal": nll_equal, "items_equal": items_equal, "exact": exact,
            "nll_sha256_archived": archived["nll_sha256"], "nll_sha256_new": summary["nll"]["sha256"],
            "items_sha256_archived": archived["items_sha256"], "items_sha256_new": summary["items"]["sha256"]}


def within_tolerance(relative: float, disagreements: int, maximum_relative: float, maximum_items: int) -> bool:
    return relative <= maximum_relative and disagreements <= maximum_items


def _same_outputs(old: Path, new: Path) -> bool:
    if old.resolve() == new.resolve():
        return False
    names = ("score/wikitext/nll.npy", "score/arc/items.jsonl",
             "score/wikitext-score.json", "score/arc-score.json")
    return all((old / name).is_file() and (old / name).read_bytes() == (new / name).read_bytes()
               for name in names)


def _windows_original(root: Path, oracle: Record, runtime_evidence: Record) -> bool:
    path = root / arms.SCORE_SUMMARY
    if not path.is_file():
        return False
    summary = read_json(path)
    archived = oracle["arms"]["original"]
    return bool(runtime_evidence.get("platform") == "Windows"
            and runtime_evidence.get("fingerprint") == summary["fingerprint"]
            and summary["ppl"] == archived["ppl"]
            and summary["correct_count"] == archived["correct_count"]
            and summary["correct_norm_count"] == archived["correct_norm_count"]
            and sha256(contained(root, summary["nll"]["path"])) == archived["nll_sha256"]
            and sha256(contained(root, summary["items"]["path"])) == archived["items_sha256"])


def waiver_port_evidence(path: Path | None, run: Path, affected: list[str], summaries: Record, oracle: Record) -> Record:
    """Check supplied old-path output and runtime receipts; never infer science acceptance.

    Each arm names ``old_root`` and old/new runtime receipts, each containing
    platform=WSL, fingerprint, loaded_state_anchor and buffer_hashes from the
    old loader. ``windows_original`` names the native Windows new-score control.
    ``windows_runtime`` records platform=Windows and the control's fingerprint.
    Paths in this receipt are relative to the receipt, or explicitly absolute.
    Receipts are evidence for review, not an attestation of a process's origin.
    """
    if path is None:
        return {"holds": False, "arms": {}, "windows_original": False}
    record = read_json(path)
    checks: Record = {}
    for arm in affected:
        row = record.get("arms", {}).get(arm)
        if row is None:
            checks[arm] = {"holds": False}
            continue
        summary = summaries[arm]
        old_runtime, new_runtime = row["old_runtime"], row["new_runtime"]
        runtime_equal = (old_runtime["fingerprint"] == new_runtime["fingerprint"]
                         and old_runtime["platform"] == "WSL" and new_runtime["platform"] == "WSL"
                         and new_runtime["fingerprint"] == summary["fingerprint"])
        anchors_equal = (old_runtime["loaded_state_anchor"] == new_runtime["loaded_state_anchor"]
                         == summary["loaded_state_anchor"])
        buffers_equal = (old_runtime["buffer_hashes"] == new_runtime["buffer_hashes"]
                         == summary["load"]["buffer_hashes"])
        outputs_equal = _same_outputs(path.parent / row["old_root"], run / arm / "scored")
        archive_items_equal = summary["items"]["sha256"] == oracle["arms"][arm]["items_sha256"]
        checks[arm] = {"runtime_equal": runtime_equal, "anchors_equal": anchors_equal,
                       "buffers_equal": buffers_equal, "outputs_equal": outputs_equal,
                       "archive_items_equal": archive_items_equal,
                       "holds": runtime_equal and anchors_equal and buffers_equal and outputs_equal and archive_items_equal}
    windows = _windows_original(path.parent / record["windows_original"], oracle,
                                record.get("windows_runtime", {}))
    return {"holds": windows and all(row["holds"] for row in checks.values()),
            "arms": checks, "windows_original": windows}


def l1_evidence(run: Path, hqq4_repeat: Path, summaries: Mapping[str, Record]) -> Record:
    """Name the complete file inventory consumed by L1 and its consumers."""
    files: Record = {}
    for arm in arms.ARMS:
        score = summaries[arm]
        paths = [arms.VALIDATION_SUMMARY, f"{arms.PACKAGE_DIR}/{stages.MANIFEST}",
                 f"scored/{arms.SCORE_SUMMARY}",
                 f"scored/{C.relative_path(score['nll']['path'])}",
                 f"scored/{C.relative_path(score['items']['path'])}"]
        files[arm] = {name: sha256(run / arm / name) for name in paths}
    repeat_files = [arms.VALIDATION_SUMMARY, f"{arms.PACKAGE_DIR}/{stages.MANIFEST}"]
    repeat_root = Path(os.path.relpath(hqq4_repeat.resolve(), run.resolve())).as_posix()
    return {"arms": files, "hqq4_repeat": {"root": repeat_root,
            "files": {name: sha256(hqq4_repeat / name) for name in repeat_files}}}


def admit_l1(run: Path, report_path: Path, profile: C.Profile) -> str:
    """Admit only an exact pinned L1 receipt bound to the current input bytes."""
    if not report_path.is_file():
        raise ParityRefused("L1 admission requires a passing v3 parity report")
    raw = report_path.read_bytes()
    report = C.object_fields(C.read_json(raw))
    if report.get("format") != "cloudrun-parity-v3":
        raise ParityRefused("L1 admission requires parity format v3")
    if report.get("stop") is not False or report.get("exact") is not True:
        raise ParityRefused("L1 admission requires stop false and exact true")
    if report.get("oracle_sha256") != ORACLE_SHA256:
        raise ParityRefused("L1 admission oracle SHA256 differs from the pinned oracle")
    if report.get("profile") != profile.name:
        raise ParityRefused("L1 admission profile differs")
    evidence = required(report, "evidence", dict)
    repeat = run / required(required(evidence, "hqq4_repeat", dict), "root", str)
    summaries = {arm: read_json(run / arm / "scored" / arms.SCORE_SUMMARY) for arm in arms.ARMS}
    current = l1_evidence(run, repeat, summaries)
    if current != evidence:
        raise ParityRefused("L1 admission evidence hashes differ")
    names = set(profile.tensor_specs())
    validations: Record = {}
    for arm in arms.ARMS:
        manifest, validation = load_manifest(run / arm, profile, names)
        if manifest.arm.value != arm:
            raise ParityRefused("L1 admission arm folder and manifest disagree")
        validations[arm] = validation
        summaries[arm] = load_score(run / arm / "scored", arm=arm, profile=profile.name,
                                    anchor=manifest.decoded_anchor)
    _, repeat_validation = load_manifest(repeat, profile, names)
    check_identity(summaries, validations, (repeat_validation,))
    return hashlib.sha256(raw).hexdigest()


def compare_run(*, run: Path, oracle: Path, artifacts_root: Path, model: Path, hqq4_repeat: Path,
                out: Path, ppl_relative_tolerance: float, arc_disagreements_max: int,
                waiver_evidence: Path | None = None, profile: C.Profile | None = None,
                expected_oracle_sha256: str = ORACLE_SHA256) -> Record:
    """Compare once. Return the written record; a stop always requires a nonzero CLI exit.

    Settings enter as arguments and must equal the registered A4 policy. There
    is no parameter that can set the science review's acceptance.
    """
    if ppl_relative_tolerance != PPL_RELATIVE_TOLERANCE or arc_disagreements_max != ARC_DISAGREEMENTS_MAX:
        raise ParityRefused("tolerances differ from registered A4 policy")
    if sha256(oracle) != expected_oracle_sha256:
        raise ParityRefused("oracle SHA256 differs from the pinned oracle")
    reference = read_json(oracle)
    selected = C.profile_named(required(reference, "profile", str)) if profile is None else profile
    validate_oracle(reference, selected)
    archive_arms = reference["arms"]
    sources = [oracle.parent, *(contained(artifacts_root, row["run_folder"])
                               for row in archive_arms.values() if row["reference"] == "archived")]
    if any(run.resolve() == source.resolve() for source in sources):
        raise ParityRefused("run folder is an oracle source")
    if hqq4_repeat.resolve() == (run / "hqq4").resolve():
        raise ParityRefused("HQQ self-determinism needs an independent encode")
    if any(not (run / name).is_dir() for name in arms.ARMS):
        raise ParityRefused("missing arm in run folder")
    names = set(selected.tensor_specs())
    results: Record = {}
    manifests: dict[str, C.PackageManifest] = {}
    summaries: Record = {}
    validations: Record = {}
    for arm in arms.ARMS:
        root = run / arm
        manifest, validation = load_manifest(root, selected, names)
        if manifest.arm.value != arm:
            raise ParityRefused("arm folder and manifest disagree")
        manifests[arm] = manifest
        validations[arm] = validation
        summary = load_score(root / "scored", arm=arm, profile=selected.name, anchor=manifest.decoded_anchor)
        if summary["n_items"] != reference["n_items"] or summary["n_targets"] != reference["n_targets"]:
            raise ParityRefused("score counts differ from oracle protocol")
        summaries[arm] = summary
        archived = archive_arms[arm] if archive_arms[arm]["reference"] == "archived" else None
        row: Record = {"reference": archive_arms[arm]["reference"],
                       "state_sha256_new": manifest.decoded_anchor,
                       "tensor_sha256_new": {entry.name: entry.decoded_sha256 for entry in manifest.tensors},
                       "digest_matches": None, "digest_mismatches": None,
                       "state_sha256_archived": None, "state_digest_matches": None,
                       "ppl_archived": None, "ppl_archived_hex": None,
                       "ppl_rel_diff": None, "ppl_rel_diff_hex": None,
                       "arc_count_diff": None, "arc_raw_count_diff": None, "arc_disagreements": None,
                       "ppl_new": summary["ppl"], "ppl_new_hex": summary["ppl"].hex(),
                       "correct_count": summary["correct_count"], "correct_norm_count": summary["correct_norm_count"],
                       "memory_source": (validation.get("encode_environment") or {}).get("source"),
                       "storage": storage_comparison(manifest, model if arm == "original" else root / arms.PACKAGE_DIR, archived)}
        if archived is not None:
            row.update(digest_comparison(manifest, archived))
            row.update(score_comparison(summary, root / "scored", archived, artifacts_root))
        results[arm] = row
    repeat, repeat_validation = load_manifest(hqq4_repeat, selected, names)
    identity = check_identity(summaries, validations, (repeat_validation,))
    distinct = required(repeat_validation, "run_id", str) != required(validations["hqq4"], "run_id", str)
    first = manifests["hqq4"]
    deterministic = (distinct and repeat.arm is C.Arm.HQQ4 and first.decoded_anchor == repeat.decoded_anchor
                     and {row.name: row.decoded_sha256 for row in first.tensors}
                     == {row.name: row.decoded_sha256 for row in repeat.tensors})
    plausibility = limits.hqq8_plausibility(summaries["hqq8"]["ppl"], summaries["original"]["ppl"],
        summaries["hqq8"]["correct_norm_count"], summaries["original"]["correct_norm_count"],
        summaries["original"]["n_items"])
    results["hqq8"]["plausibility"] = asdict(plausibility)
    protocol = protocol_comparison(summaries["hqq8"], run / "hqq8/scored",
                                   summaries["original"], run / "original/scored")
    results["hqq8"]["protocol"] = protocol
    referenced = [arm for arm in arms.ARMS if archive_arms[arm]["reference"] == "archived"]
    affected = [arm for arm in referenced if not results[arm]["exact"]]
    exact = not affected
    hard_digests = all(results[arm]["digests_equal"] for arm in ("original", "magnitude"))
    inputs_equal = all(results[arm]["inputs_equal"] for arm in referenced) and protocol["equal"]
    storage_equal = all(results[arm]["storage"]["payload_equal"] for arm in referenced)
    tolerance = all(within_tolerance(results[arm]["ppl_rel_diff"], len(results[arm]["arc_disagreements"]),
                                    ppl_relative_tolerance, arc_disagreements_max) for arm in referenced)
    hqq_drift = not results["hqq4"]["digests_equal"]
    needs_review = not exact or hqq_drift or not plausibility.plausible
    evidence = waiver_port_evidence(waiver_evidence, run, affected, summaries, reference) if affected else None
    a = evidence is not None and evidence["holds"] and inputs_equal
    eligible = hard_digests and deterministic and inputs_equal and storage_equal and tolerance and (exact or a)
    report: Record = {"format": "cloudrun-parity-v3", "profile": selected.name,
                      "evidence": l1_evidence(run, hqq4_repeat, summaries),
                      "identity": identity, "storage_equal": storage_equal,
                      "oracle_sha256": sha256(oracle), "exact": exact,
                      "arms": results, "hqq4_self_determinism": {"equal": deterministic, "distinct_run_ids": distinct},
                      "waiver": {"affected_arms": affected, "a": a, "b": tolerance,
                                 "evidence": evidence, "eligible_for_review": eligible,
                                 "evidence_sha256": None if waiver_evidence is None else sha256(waiver_evidence),
                                 "ppl_relative_tolerance": ppl_relative_tolerance,
                                 "arc_disagreements_max": arc_disagreements_max},
                      "needs_science_review": needs_review,
                      "stop": not (hard_digests and deterministic and inputs_equal and storage_equal and exact
                                    and not hqq_drift and plausibility.plausible)}
    with out.open("xb") as handle:
        handle.write(C.canonical_json(report))
    return report


def run_command(args: argparse.Namespace) -> int:
    report = compare_run(run=args.run_folder, oracle=args.oracle, artifacts_root=args.artifacts_root,
                         model=args.model, hqq4_repeat=args.hqq4_repeat, out=args.out,
                         ppl_relative_tolerance=args.ppl_relative_tolerance,
                         arc_disagreements_max=args.arc_disagreements_max,
                         waiver_evidence=args.waiver_evidence)
    print(json.dumps({"exact": report["exact"], "stop": report["stop"],
                      "needs_science_review": report["needs_science_review"]}, sort_keys=True))
    return int(report["stop"])


def load_validation(root: Path, arm: str, profile: str) -> Record:
    """Read a pulled encode receipt; L2 pull need not contain package payloads."""
    row = read_json(root / arms.VALIDATION_SUMMARY)
    if row.get("arm") != arm or row.get("profile") != profile or row.get("mode") != "final":
        raise ParityRefused("validation identity differs")
    for key in ("run_id", "manifest_sha256", "validated_anchor"):
        required(row, key, str)
    return row


def cross_score_comparison(old: Record, old_root: Path, new: Record, new_root: Path) -> Record:
    protocol = protocol_comparison(old, old_root, new, new_root)
    rows = [{row["item_id"]: row for row in read_items(contained(root, score["items"]["path"]))}
            for score, root in ((old, old_root), (new, new_root))]
    disagreements = [name for name in sorted(set(rows[0]) & set(rows[1]))
                     if any(rows[0][name][key] != rows[1][name][key]
                            for key in ("predicted", "predicted_norm"))]
    relative = abs(new["ppl"] - old["ppl"]) / old["ppl"]
    return {"protocol": protocol, "ppl_l1": old["ppl"], "ppl_l2": new["ppl"],
            "ppl_rel_diff": relative, "ppl_rel_diff_hex": relative.hex(),
            "arc_count_diff": new["correct_norm_count"] - old["correct_norm_count"],
            "arc_raw_count_diff": new["correct_count"] - old["correct_count"],
            "arc_disagreements": disagreements,
            "within_tolerance": within_tolerance(relative, len(disagreements),
                                                   PPL_RELATIVE_TOLERANCE, ARC_DISAGREEMENTS_MAX),
            "later_tolerances": {"ppl_relative": max(2 * relative, 0.0001),
                                  "arc_disagreements": max(2 * len(disagreements), 1)}}


def compare_cross_device(*, l1_run: Path, l1_parity: Path, encodes: Mapping[str, Path], scores: Mapping[str, Path],
                         repeats: Mapping[str, Path], out: Path,
                         profile: C.Profile | None = None) -> Record:
    """P8b step 8. A passing check records evidence, never science acceptance."""
    selected = C.profile_named(required(read_json(l1_parity), "profile", str)) if profile is None else profile
    l1_parity_sha256 = admit_l1(l1_run, l1_parity, selected)
    if any(root.resolve().is_relative_to(l1_run.resolve())
           for root in (*encodes.values(), *scores.values(), *repeats.values())):
        raise ParityRefused("L2 folders must resolve outside the L1 run folder")
    if set(encodes) != set(arms.ARMS) or set(scores) != set(arms.ARMS):
        raise ParityRefused("cross-device requires all four L2 encode and score folders")
    validations = {arm: load_validation(encodes[arm], arm, selected.name) for arm in arms.ARMS}
    summaries = {arm: load_score(scores[arm], arm=arm, profile=selected.name,
                                 anchor=validations[arm]["validated_anchor"]) for arm in arms.ARMS}
    second = {arm: load_validation(root, arm, selected.name) for arm, root in repeats.items()
              if arm in ("hqq4", "hqq8")}
    identity = check_identity(summaries, validations, tuple(second.values()))
    l1_repeat = l1_run / read_json(l1_parity)["evidence"]["hqq4_repeat"]["root"]
    l1_receipts = [read_json(l1_run / arm / name) for arm in arms.ARMS
                   for name in (arms.VALIDATION_SUMMARY, f"scored/{arms.SCORE_SUMMARY}")]
    l1_receipts.append(read_json(l1_repeat / arms.VALIDATION_SUMMARY))
    l1_run_ids = {required(row, "run_id", str) for row in l1_receipts}
    if any(required(row, "run_id", str) in l1_run_ids
           for row in (*validations.values(), *summaries.values(), *second.values())):
        raise ParityRefused("L2 run ids must differ from every L1 run id")
    results: Record = {}
    l1_fingerprints: Record = {}
    for arm in arms.ARMS:
        l1 = l1_run / arm
        validation = load_validation(l1, arm, selected.name)
        old = load_score(l1 / "scored", arm=arm, profile=selected.name,
                         anchor=validation["validated_anchor"])
        l1_fingerprints[arm] = required(old, "fingerprint", dict)
        row = cross_score_comparison(old, l1 / "scored", summaries[arm], scores[arm])
        row["anchor_l1"] = validation["validated_anchor"]
        row["anchor_l2"] = validations[arm]["validated_anchor"]
        row["anchor_equal"] = row["anchor_l1"] == row["anchor_l2"]
        row["l2_original_protocol"] = protocol_comparison(summaries[arm], scores[arm],
                                                           summaries["original"], scores["original"])
        results[arm] = row
    determinism: Record = {}
    for arm in ("hqq4", "hqq8"):
        first, repeat = validations[arm], second.get(arm)
        checks = {"present": repeat is not None,
                  "anchor_equal": repeat is not None and repeat["validated_anchor"] == first["validated_anchor"],
                  "manifest_equal": repeat is not None and repeat["manifest_sha256"] == first["manifest_sha256"],
                  "distinct_run_ids": repeat is not None and repeat["run_id"] != first["run_id"]}
        determinism[arm] = {**checks, "equal": all(checks.values())}
    plausibility = limits.hqq8_plausibility(summaries["hqq8"]["ppl"], summaries["original"]["ppl"],
        summaries["hqq8"]["correct_norm_count"], summaries["original"]["correct_norm_count"],
        summaries["original"]["n_items"])
    hard_anchors = all(results[arm]["anchor_equal"] for arm in ("original", "magnitude"))
    inputs_equal = all(row["protocol"]["equal"] and row["l2_original_protocol"]["equal"]
                       for row in results.values())
    tolerance = all(row["within_tolerance"] for row in results.values())
    deterministic = all(row["equal"] for row in determinism.values())
    report: Record = {"format": "cloudrun-cross-device-v1", "profile": selected.name,
                      "l1_parity_sha256": l1_parity_sha256,
                      "arms": results, "hqq_self_determinism": determinism,
                      "identity": identity, "hqq8_plausibility": asdict(plausibility),
                      "fingerprints": {"l1": l1_fingerprints,
                                       "l2": {arm: row["fingerprint"] for arm, row in summaries.items()}},
                      "ppl_relative_tolerance": PPL_RELATIVE_TOLERANCE,
                      "arc_disagreements_max": ARC_DISAGREEMENTS_MAX,
                      "stop": not (hard_anchors and deterministic and inputs_equal and tolerance
                                    and plausibility.plausible)}
    with out.open("xb") as handle:
        handle.write(C.canonical_json(report))
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    cross = commands.add_parser("cross-device", formatter_class=argparse.RawDescriptionHelpFormatter,
        description=("Run in the job environment: the PPL recompute compares floats exactly.\n"
                     "The scores were written on Linux. Pull these files:\n"
                     "  score/score-summary.json\n"
                     "  validation-summary.json\n"
                     "  score/arc/items.jsonl\n"
                     "  score/wikitext/nll.npy"))
    cross.add_argument("--l1-run", type=Path, required=True)
    cross.add_argument("--l1-parity", type=Path, required=True, metavar="FILE")
    for arm in arms.ARMS:
        cross.add_argument(f"--{arm}-encode", type=Path, required=True)
        cross.add_argument(f"--{arm}-score", type=Path, required=True)
    for arm in ("hqq4", "hqq8"):
        # Optional at parsing so a missing second encode produces a stopped report.
        cross.add_argument(f"--{arm}-repeat", type=Path)
    cross.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    report = compare_cross_device(l1_run=args.l1_run, l1_parity=args.l1_parity, out=args.out,
        encodes={arm: getattr(args, arm + "_encode") for arm in arms.ARMS},
        scores={arm: getattr(args, arm + "_score") for arm in arms.ARMS},
        repeats={arm: getattr(args, arm + "_repeat") for arm in ("hqq4", "hqq8")
                 if getattr(args, arm + "_repeat") is not None})
    print(json.dumps({"stop": report["stop"]}, sort_keys=True))
    return int(report["stop"])


if __name__ == "__main__":
    raise SystemExit(main())
