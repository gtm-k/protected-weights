"""Aggregate final, read-only run prefixes. Run in the scoring job environment.

PPL equality is exact, including the platform's exp implementation. The body is
content-addressed; run and job identities belong only to unhashed provenance.
The CLI and module import use the standard library so the launcher can check argv.
Scoring dependencies are imported only by the functions that need the job lock.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import platform
import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from cloudrun import arms, limits

Record = dict[str, Any]
FORMAT = "cloudrun-aggregate-v1"
ALLOWED_MODEL_DIFFERENCES = ("arm", "model_id", "model_revision")
ASSET_NAMES = frozenset({"config.json", "generation_config.json", "tokenizer.json",
                         "tokenizer_config.json", "vocab.json", "merges.txt"})
SOURCE_ANCHORS = {
    "qwen3-0.6b": "f721eb5889dbc0af8be196a5129a7c33920c1cfb3f95441f35b4219f915af7eb",
    "qwen3-32b": "c7a84f512f1ecc91632a60d5f59c78088397488357365c010de23adcc3d13966",
}
CROSS_SCALE_FIELDS = (
    "attention_implementation", "cuda", "cudnn", "cuda_matmul_allow_tf32",
    "cudnn_allow_tf32", "deterministic_flags", "model_dtype", "reference_hashes", "torch",
)
MATCHED_BITS_MAX = 0.5
INTERPRETATION_LIMITS = (
    "The test tasks were already exposed in the 0.6B study.",
    "Magnitude was selected after local outcomes.",
    "Bootstrap intervals describe fixed-text sensitivity, not population uncertainty.",
    "The result shows same-family scale transfer only.",
    "There is no general quantizer ranking and no independent-holdout claim.",
)


class AggregateRefused(ValueError):
    """An input cannot support the frozen comparison."""


@dataclass(frozen=True)
class Score:
    root: Path
    summary: Record


def canonical_json(value: object) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":"),
                       ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _same_json(left: object, right: object) -> bool:
    """Fingerprint equality preserves JSON types (False is different from 0)."""
    return canonical_json(left) == canonical_json(right)


def read_json(path: Path) -> Record:
    value = json.loads(path.read_bytes())
    if not isinstance(value, dict):
        raise AggregateRefused("expected a JSON object")
    return value


def fingerprint_fields() -> tuple[str, ...]:
    from cloudrun.score import FINGERPRINT_FIELDS

    return FINGERPRINT_FIELDS


def protocol_pins() -> Record:
    from quantlab.hf32_contract import QWEN3_32B
    from quantlab.hf32_source import load_input_pins

    audits = load_input_pins(QWEN3_32B)["protocol"]["audits"]  # type: ignore[index]
    # The ARC audit also has preparation-only counters that are not score fields.
    # Bind every protocol field carried by the saved scores, rather than requiring
    # an audit-only key to appear in the summary writer's different schema.
    keys = {
        "wikitext": ("schema_version", "row_count", "row_order_sha256", "joined_text_sha256",
                     "token_count", "target_count", "token_sha256", "max_targets"),
        "arc": ("schema_version", "n", "item_order_sha256", "choices_total", "tokenization_sha256", "merge_events"),
    }
    return {name: {k: audits[f"{name}-audit.json"]["fields"][k] for k in fields}
            for name, fields in keys.items()}


def _hash(value: object, length: int = 64) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{" + str(length) + "}", value) is None:
        raise AggregateRefused("identity hash is missing or invalid")
    return value


def _uint(value: object) -> int:
    if type(value) is not int or value < 0:
        raise AggregateRefused("inventory count must be a non-negative integer")
    return value


def _path(root: Path, value: object) -> Path:
    if (not isinstance(value, str) or not value or "\\" in value or ":" in value
            or value.startswith("/") or any(p in ("", ".", "..") for p in value.split("/"))):
        raise AggregateRefused("evidence path must be relative and contained")
    result = (root / value).resolve()
    if not result.is_relative_to(root.resolve()):
        raise AggregateRefused("evidence path escapes its input run")
    return result


def own_revision(code: Path | None = None) -> Record:
    root = Path(__file__).resolve().parents[1] if code is None else code
    archive = read_json(root / "ARCHIVE.json") if (root / "ARCHIVE.json").is_file() else {}
    source = os.environ.get("CLOUDRUN_SOURCE_SHA", archive.get("source_sha"))
    archive_hash = os.environ.get("CLOUDRUN_ARCHIVE_SHA256", archive.get("archive_sha256"))
    if source is None:
        raise AggregateRefused("aggregate revision needs CLOUDRUN_SOURCE_SHA or ARCHIVE.json")
    _hash(source, 40)
    if archive_hash is not None:
        _hash(archive_hash)
    if archive and (source != archive.get("source_sha") or archive_hash != archive.get("archive_sha256")):
        raise AggregateRefused("aggregate revision differs from ARCHIVE.json")
    return {"source_sha": source, "aggregate_revision": archive_hash}


def check_score_metadata(row: Record) -> None:
    from cloudrun import inputs
    from cloudrun.score import EXPECTED_FLAGS, FINAL_ITEMS, FINAL_TARGETS, SUMMARY_FORMAT
    from quantlab.evaluate import REFERENCE_HASHES
    from quantlab.hf32_contract import PROFILES
    from quantlab.hf32_source import load_input_pins

    if row.get("format") != SUMMARY_FORMAT or row.get("mode") != "final" or row.get("split") != "test" or row.get("max_targets") is not None:
        raise AggregateRefused("only final test summaries are accepted")
    if (type(row.get("n_targets")) is not int or type(row.get("n_items")) is not int
            or (row["n_targets"], row["n_items"]) != (FINAL_TARGETS, FINAL_ITEMS)):
        raise AggregateRefused("final counts differ")
    if row.get("profile") not in PROFILES or row.get("arm") not in arms.ARMS:
        raise AggregateRefused("model pin or arm is unknown")
    profile = PROFILES[row["profile"]]
    pins: Record = load_input_pins(profile)
    for name, expected in (("model_id", profile.model_id), ("model_revision", profile.revision),
                           ("model_pins_sha256", profile.pins_sha256), ("config_sha256", pins["config_sha256"]),
                           ("dataset_pins_sha256", inputs.DATASET_PINS_SHA256)):
        if row.get(name) != expected:
            raise AggregateRefused(f"input pin differs: {name}")
    dataset_pins: Record = inputs.load_dataset_pins()
    expected_datasets = {name: {"split": "test", **{key: dataset_pins["datasets"][name]["splits"]["test"][key]
                          for key in ("sha256", "nbytes")}} for name in inputs.DATASETS}
    if row.get("datasets") != expected_datasets:
        raise AggregateRefused("dataset pins differ")
    for bucket, expected in protocol_pins().items():
        if any(row.get(bucket, {}).get(key) != value for key, value in expected.items()):
            raise AggregateRefused(f"final protocol pin differs: {bucket}")
    fingerprint = row.get("fingerprint", {})
    if set(fingerprint) != set(fingerprint_fields()) or fingerprint.get("reference_hashes") != REFERENCE_HASHES:
        raise AggregateRefused("fingerprint fields or reference hashes differ")
    expected_runtime = {"deterministic_flags": dict(EXPECTED_FLAGS),
                        "cuda_matmul_allow_tf32": False, "cudnn_allow_tf32": False,
                        "attention_implementation": "eager", "model_dtype": "torch.bfloat16"}
    if any(not _same_json(fingerprint.get(k), v) for k, v in expected_runtime.items()):
        raise AggregateRefused("fingerprint protocol values differ from the frozen scorer")
    groups = row.get("load", {}).get("tied_storage_groups")
    if not isinstance(groups, list) or sorted(sorted(g) for g in groups) != sorted(sorted(g) for g in profile.tied_groups()):
        raise AggregateRefused("tied alias inventory differs or counts an alias twice")
    _hash(row.get("loaded_state_anchor"))
    provenance = row.get("provenance", {})
    for name, length in (("source_sha", 40), ("archive_sha256", 64), ("lock_sha256", 64)):
        _hash(provenance.get(name), length)
    image = provenance.get("image_digest")
    if not isinstance(image, str) or not image.startswith("sha256:"):
        raise AggregateRefused("score identity needs an image digest")
    _hash(image[7:])


def cpu_model() -> str:
    cpuinfo = Path(Path.cwd().anchor) / "proc" / "cpuinfo"
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.partition(":")[2].strip()
    return platform.processor() or os.environ.get("PROCESSOR_IDENTIFIER", "not reported")


def recompute_score(score: Score) -> None:
    """Authenticate bytes, then rederive NLL and every ARC prediction and count."""
    import numpy as np

    from quantlab.evaluate import _arc_records, _validated_nll

    row, root = score.summary, score.root
    for key, bucket, path_field, hash_field, dtype, count_key in (
        ("nll", "wikitext", "nll_file", "nll_sha256", "<f8", "n_targets"),
        ("items", "arc", "items_file", "items_sha256", "jsonl", "n_items"),
    ):
        descriptor = row[key]
        path = _path(root, descriptor["path"])
        if (descriptor.get("dtype") != dtype or descriptor.get("count") != row[count_key]
                or path.stat().st_size != descriptor.get("nbytes")
                or sha256(path.read_bytes()) != descriptor.get("sha256")
                or row[bucket].get(path_field) != descriptor["path"]
                or row[bucket].get(hash_field) != descriptor["sha256"]):
            raise AggregateRefused("score evidence hash, count, dtype or path differs")
    values = np.load(_path(root, row["nll"]["path"]), allow_pickle=False)
    if values.dtype.str != "<f8" or values.shape != (row["n_targets"],) or not np.isfinite(values).all():
        raise AggregateRefused("NLL evidence is not one finite float64 per target")
    recomputed = math.exp(math.fsum(values.tolist()) / len(values))
    if recomputed != row["ppl"]:
        distance = abs(row["ppl"] - recomputed) / math.ulp(recomputed)
        raise AggregateRefused(f"PPL differs from NLL recompute: summary {row['ppl']!r}, recomputed {recomputed!r}; "
                               f"ULP distance={distance!r}; libc={platform.libc_ver()!r}; CPU={cpu_model()}")
    if row["wikitext"].get("ppl") != row["ppl"]:
        raise AggregateRefused("PPL summary differs from nested score")
    _validated_nll(row["wikitext"], root)
    _arc_records(row["arc"], root)
    for field in ("correct_count", "correct_norm_count", "acc", "acc_norm"):
        if row.get(field) != row["arc"].get(field):
            raise AggregateRefused("ARC recompute differs from summary counts")


def check_identity(scores: Sequence[Score]) -> tuple[dict[tuple[str, str], Score], set[str]]:
    """Global score identity, cardinality and the content-bound driver exception."""
    # PLAN.md "Three identities": comparison code revision is the archive hash.
    # A commit outside the job closure can change source SHA with identical job bytes.
    identity = ("archive_sha256", "lock_sha256", "image_digest")
    first = scores[0].summary["provenance"]
    seen_ids: set[str] = set()
    groups: dict[tuple[str, str], list[Score]] = defaultdict(list)
    for entry in scores:
        row = entry.summary
        run = row.get("run_id")
        if not isinstance(run, str) or arms.RUN_ID_PATTERN.fullmatch(run) is None or run in seen_ids:
            raise AggregateRefused("duplicate or invalid score run id")
        seen_ids.add(run)
        if any(row["provenance"].get(key) != first.get(key) for key in identity):
            raise AggregateRefused("mixed score revision, lock or image identity")
        groups[row["profile"], row["arm"]].append(entry)
    selected: dict[tuple[str, str], Score] = {}
    drivers: set[str] = set()
    for key, entries in groups.items():
        if len(entries) != 1:
            if key != ("qwen3-32b", "original") or len(entries) != 2:
                raise AggregateRefused("expected exactly one final score per scale and arm")
            left, right = (e.summary for e in entries)
            lf, rf = left["fingerprint"], right["fingerprint"]
            if (not all(isinstance(f.get("driver"), str) for f in (lf, rf))
                    or lf["driver"] == rf["driver"]
                    or any(not _same_json(lf[field], rf[field]) for field in fingerprint_fields() if field != "driver")
                    or left["loaded_state_anchor"] != right["loaded_state_anchor"]
                    or any(left[name]["sha256"] != right[name]["sha256"] for name in ("nll", "items"))):
                raise AggregateRefused("expected exactly one score; driver drift needs bit-identical Original outputs")
            drivers = {lf["driver"], rf["driver"]}
        selected[key] = sorted(entries, key=lambda e: str(e.summary["fingerprint"]["driver"]))[0]
    for profile in arms.PROFILES:
        rows = [entry.summary for key, entry in selected.items() if key[0] == profile]
        if not rows:
            continue
        baseline = rows[0]["fingerprint"]
        for row in rows:
            for field in fingerprint_fields():
                if field == "driver" and profile == "qwen3-32b" and drivers:
                    if row["fingerprint"][field] not in drivers:
                        raise AggregateRefused("fingerprint driver has no Original proof")
                    continue
                if not _same_json(row["fingerprint"][field], baseline[field]):
                    raise AggregateRefused(f"scoring fingerprint differs within scale: {field}")
    baseline = scores[0].summary["fingerprint"]
    for entry in scores:
        for field in CROSS_SCALE_FIELDS:
            if not _same_json(entry.summary["fingerprint"][field], baseline[field]):
                raise AggregateRefused(f"scoring protocol differs across scales: {field}")
    return selected, drivers


def inventory(validation: Record | None, profile_name: str, arm: str) -> Record:
    from quantlab.hf32_contract import PROFILES
    from quantlab.hf32_source import load_input_pins

    profile = PROFILES[profile_name]
    specs = profile.tensor_specs()
    physical = sum(t.numel for t in specs.values())
    unique = physical - sum(sum(specs[name].numel for name in group[1:]) for group in profile.tied_groups())
    targets = sum(t.numel for t in specs.values() if t.role is not None)
    if arm == "original":
        pins: Record = load_input_pins(profile)
        files = [{key: f[key] for key in ("path", "nbytes", "sha256")}
                 for f in pins["files"] if f["path"].endswith(".safetensors") or f["path"] in ASSET_NAMES]
        payload = 2 * targets
    else:
        if validation is None:
            raise AggregateRefused("compressed storage needs a joined inventory")
        files = validation["files"]
        stream = validation["stream_bytes"]
        if stream.get("target_elements") != targets:
            raise AggregateRefused("inventory target denominator differs from the model pin")
        payload = _uint(stream.get("target_payload_bytes"))
    paths: set[str] = set()
    for file in files:
        path = file["path"]
        _path(Path.cwd(), path)
        if path in paths:
            raise AggregateRefused("inventory counts a file alias twice")
        paths.add(path)
        _uint(file["nbytes"])
        if file["sha256"] is None and (path.endswith(".py") or path.startswith("vendor/")):
            raise AggregateRefused("inventory code file needs a non-null hash")
        if file["sha256"] is not None:
            _hash(file["sha256"])
    complete_bytes = sum(f["nbytes"] for f in files)
    if validation is not None:
        actual = validation["files"]
        actual_paths = [f["path"] for f in actual]
        if len(actual_paths) != len(set(actual_paths)) or validation.get("package_bytes") != sum(_uint(f["nbytes"]) for f in actual):
            raise AggregateRefused("validation inventory bytes or aliases differ")
        if arm == "original":
            counted = {f["path"]: f for f in files}
            actual_by_path = {f["path"]: f for f in actual}
            indexes = {f["path"] for f in pins["files"] if f["path"].endswith(".index.json")}
            if (set(actual_by_path) - (set(counted) | indexes) or set(counted) - set(actual_by_path)
                    or any(actual_by_path[name].get("nbytes") != pin["nbytes"]
                           or pin["sha256"] is not None and actual_by_path[name].get("sha256") != pin["sha256"]
                           for name, pin in counted.items())):
                raise AggregateRefused("Original inventory differs from the pinned source storage set")
            files = [{**pin, "sha256": pin["sha256"] if pin["sha256"] is not None else actual_by_path[name].get("sha256")}
                     for name, pin in counted.items()]
            for file in files:
                if file["sha256"] is not None:
                    _hash(file["sha256"])
    decoders = [{"path": f["path"], "sha256": f["sha256"]} for f in files
                if f["path"].endswith(".py") or f["path"].startswith("vendor/")]
    return {"package_bytes": complete_bytes, "target_payload_bytes": payload,
            "target_elements": targets, "unique_parameters": unique,
            "bits_per_target_weight": 8 * payload / targets,
            "package_bits_per_parameter": 8 * complete_bytes / unique,
            "file_inventory": sorted(files, key=lambda f: f["path"]),
            "decoder_file_hashes": sorted(decoders, key=lambda f: f["path"])}


def join(score: Score, validations: dict[str, Record]) -> tuple[Record | None, str]:
    row = score.summary
    run, manifest = row.get("input_run_id"), row.get("input_manifest_sha256")
    if run is None or manifest is None:
        if run is not None or manifest is not None or (row["profile"], row["arm"]) != ("qwen3-32b", "original"):
            raise AggregateRefused("null binding is allowed only for score-only 32B Original")
        if row["loaded_state_anchor"] != SOURCE_ANCHORS[row["profile"]]:
            raise AggregateRefused(f"unbound Original source anchor: loaded_state_anchor={row['loaded_state_anchor']} "
                                   f"differs from pinned source_anchor={SOURCE_ANCHORS[row['profile']]}")
        if row["loaded_state_anchor"] != row.get("load", {}).get("state_sha256_before"):
            raise AggregateRefused(f"unbound Original source anchor: loaded_state_anchor={row['loaded_state_anchor']} "
                                   f"differs from load.state_sha256_before={row.get('load', {}).get('state_sha256_before')}")
        anchors = {v.get("source_anchor") for v in validations.values() if v.get("profile") == row["profile"]}
        if anchors and anchors != {row["loaded_state_anchor"]}:
            raise AggregateRefused("unbound Original differs from the validation source anchor")
        return None, "unbound by design"
    validation = validations.get(run)
    if validation is None:
        return None, "missing validation"
    required = ("source_anchor", "validated_anchor", "manifest_sha256", "manifest_nbytes",
                "files", "stream_bytes", "package_bytes", "provenance")
    missing = [key for key in required if key not in validation]
    if missing:
        raise AggregateRefused("validation summary missing required fields: " + ", ".join(missing))
    if (not isinstance(validation["files"], list) or not isinstance(validation["provenance"], dict)
            or not isinstance(validation["stream_bytes"], dict)):
        raise AggregateRefused("validation required files/provenance/stream fields have invalid types")
    if any(not isinstance(f, dict) or not {"path", "nbytes", "sha256"} <= f.keys() for f in validation["files"]):
        raise AggregateRefused("validation required file fields are missing")
    manifest_files = [f for f in validation["files"] if f["path"] == "manifest.json"]
    manifest_bound = (row["arm"] == "original" or len(manifest_files) == 1
                      and manifest_files[0]["sha256"] == validation["manifest_sha256"]
                      and manifest_files[0]["nbytes"] == validation["manifest_nbytes"])
    if (validation.get("format") != "cloudrun-validation-summary-v1"
            or validation.get("mode") != "final"
            or any(validation.get(k) != row[k] for k in ("profile", "arm", "model_revision"))
            or row["loaded_state_anchor"] != validation.get("validated_anchor")
            or manifest != validation.get("manifest_sha256")
            or validation["source_anchor"] != SOURCE_ANCHORS[row["profile"]]
            or not manifest_bound
            or any(validation["provenance"].get(k) != row["provenance"].get(k)
                   for k in ("archive_sha256", "lock_sha256", "image_digest"))):
        return None, "binding mismatch"
    return validation, "bound"


def classification(arm: limits.ArmResult, original: limits.ArmResult, n: int) -> Record:
    from dataclasses import asdict

    result = limits.classify(arm, original, n)
    record = asdict(result)
    record["classification"] = record.pop("label")
    if result.ppl_ratio is not None:
        delta = int(arm.correct_norm) - int(original.correct_norm)  # type: ignore[arg-type]
        record.update(arc_delta_count=delta, arc_delta_pp=100 * delta / n,
                      ppl_margin=limits.PPL_RATIO_MAX - result.ppl_ratio,
                      arc_margin_numerator=delta * 100 - limits.ARC_CHANGE_MIN_PP * n,
                      arc_margin_pp=(delta * 100 - limits.ARC_CHANGE_MIN_PP * n) / n,
                      reduction_bytes=int(original.package_bytes) - int(arm.package_bytes))  # type: ignore[arg-type]
    return record


def matched_storage(recipe_bits: float, hqq8_bits: float) -> Record:
    difference = abs(recipe_bits - hqq8_bits)
    return {"bits_difference": difference, "storage_matched": difference <= MATCHED_BITS_MAX}


def comparison_float(value: float) -> float:
    # Frozen scipy/numpy comparison floats differed in the last bit across platforms
    # (quantlab/evaluate.py:519-525,553-557). They gate nothing; integration requires
    # byte-identical files. Do not use this helper on PPL, classes, margins or limits.
    return float(format(value, ".12g"))


def compare_joined(original: Score, custom: Score, original_storage: Record, storage: Record) -> Record:
    from quantlab.evaluate import compare_scores

    root = Path(os.path.commonpath([original.root.resolve(), custom.root.resolve()]))
    adjusted = []
    for entry in (original, custom):
        row = copy.deepcopy(entry.summary)
        for bucket, key in (("wikitext", "nll_file"), ("arc", "items_file")):
            row[bucket][key] = _path(entry.root, row[bucket][key]).relative_to(root).as_posix()
        adjusted.append(row)
    sizes: dict[str, object] = {"verification_state": "verified", "original": original_storage, "custom": storage}
    result = cast(Record, compare_scores(adjusted[0], adjusted[1], sizes, root))
    # Names and aggregate values only: no per-item prediction or NLL array can leave the job.
    return {"ppl_ratio": comparison_float(result["ppl_ratio"]),
            "ppl_interval": [comparison_float(v) for v in result["ppl_interval"]],
            "arc_delta_pp": comparison_float(result["arc_delta_pp"]),
            "arc_interval": [comparison_float(v) for v in result["arc_bounds_pp"]],
            "g": result["g"], "l": result["l"], "n_items": result["n"]}


def assemble(scores: Sequence[Score], validations: dict[str, Record], revision: Record,
             run_id: str | None = None) -> Record:
    """Build from authenticated scores; separated from recompute for platform diagnosis.

    ``run_id`` accepts the launcher's argv. Its own job identity stays in the runs
    ledger so a fresh aggregate job can reproduce this entire file byte for byte.
    The input runs, which define the evidence, are in the unhashed provenance.
    """
    from dataclasses import asdict

    if any(not {"profile", "arm", "run_id"} <= v.keys() for v in validations.values()):
        raise AggregateRefused("validation summary missing required provenance identity fields")
    if run_id is not None and revision.get("aggregate_revision") is None:
        raise AggregateRefused("--run-id requires non-null aggregate_revision")
    selected, drivers = check_identity(scores)
    # Both Original measurements authorize the driver exception. The probe that
    # is not selected for the table still needs its own valid source binding.
    if drivers:
        for probe in scores:
            if (probe.summary["profile"], probe.summary["arm"]) == ("qwen3-32b", "original"):
                _, binding = join(probe, validations)
                if binding not in ("bound", "unbound by design"):
                    raise AggregateRefused("driver proof Original has an incomplete source binding")
    scales: Record = {}
    for profile in arms.PROFILES:
        rows: Record = {}
        joined: dict[str, tuple[Score, Record]] = {}
        for arm in arms.ARMS:
            entry = selected.get((profile, arm))
            if entry is None:
                rows[arm] = {"classification": limits.INCOMPLETE, "binding_state": "missing score"}
                continue
            validation, binding = join(entry, validations)
            if binding not in ("bound", "unbound by design"):
                rows[arm] = {"classification": limits.INCOMPLETE, "binding_state": binding}
                continue
            storage = inventory(validation, profile, arm)
            joined[arm] = (entry, storage)
            summary = entry.summary
            rows[arm] = {**storage, "binding_state": binding, "loaded_state_anchor": summary["loaded_state_anchor"],
                         "manifest_sha256": summary["input_manifest_sha256"],
                         "ppl": summary["ppl"], "correct_norm_count": summary["correct_norm_count"],
                         "acc_norm": summary["acc_norm"], "n_items": summary["n_items"],
                         "n_targets": summary["n_targets"], "model_id": summary["model_id"],
                         "model_revision": summary["model_revision"],
                         "fingerprint_sha256": sha256(canonical_json(summary["fingerprint"])),
                         "device": summary["fingerprint"]["device"], "driver": summary["fingerprint"]["driver"]}
        original = rows["original"]
        for arm, (entry, storage) in joined.items():
            row = rows[arm]
            result = classification(limits.ArmResult(row["ppl"], row["correct_norm_count"], row["package_bytes"]),
                limits.ArmResult(original.get("ppl"), original.get("correct_norm_count"), original.get("package_bytes")), row["n_items"])
            row.update(result)
            if "original" in joined:
                row["reduction_percent"] = 100 * (original["package_bytes"] - row["package_bytes"]) / original["package_bytes"]
                if arm != "original":
                    row["comparisons"] = compare_joined(joined["original"][0], entry, joined["original"][1], storage)
                if arm == "hqq8":
                    plausible = limits.hqq8_plausibility(row["ppl"], original["ppl"], row["correct_norm_count"], original["correct_norm_count"], row["n_items"])
                    if not plausible.plausible:
                        print(f"HQQ8 plausibility breach at {profile}: ratio={plausible.ppl_ratio!r}, "
                              f"delta_count={row['correct_norm_count'] - original['correct_norm_count']}, n={row['n_items']}")
                    row["plausibility"] = asdict(plausible)
        matched = (matched_storage(rows["magnitude"]["bits_per_target_weight"], rows["hqq8"]["bits_per_target_weight"])
                   if "magnitude" in joined and "hqq8" in joined else {"storage_matched": None, "bits_difference": None})
        scales[profile] = {"arms": rows, **matched, "driver_drift": bool(drivers) if profile == "qwen3-32b" else False,
                           "drivers": [{"driver": driver} for driver in sorted(drivers)] if profile == "qwen3-32b" else []}
    first = scores[0].summary["provenance"]
    sources = sorted({entry.summary["provenance"]["source_sha"] for entry in scores})
    body: Record = {**revision, "score_revision": first["archive_sha256"],
                    "score": {**{k: first[k] for k in ("archive_sha256", "lock_sha256", "image_digest")},
                              "source_sha": sources[0] if len(sources) == 1 else None},
                    "scales": scales, "interpretation_limits": list(INTERPRETATION_LIMITS)}
    provenance = [{"profile": s.summary["profile"], "arm": s.summary["arm"],
                   "run_id": s.summary["run_id"],
                   **({"hf_job_id": s.summary["hf_job_id"]} if s.summary.get("hf_job_id") is not None else {}),
                   "source_sha": s.summary["provenance"]["source_sha"],
                   "sha256": sha256((s.root / arms.SCORE_SUMMARY).read_bytes())} for s in scores]
    provenance += [{"profile": v["profile"], "arm": v["arm"], "run_id": v["run_id"],
                    **({"hf_job_id": v["hf_job_id"]} if v.get("hf_job_id") is not None else {}),
                    "source_sha": v.get("provenance", {}).get("source_sha"), "sha256": v.get("_summary_sha256")}
                   for v in validations.values()]
    return {"format": FORMAT, "sha256": sha256(canonical_json(body)), "body": body,
            "provenance": {"provenance_runs": sorted(provenance, key=canonical_json)}}


def aggregate(roots: Sequence[Path], *, run_id: str | None = None) -> Record:
    scores: list[Score] = []
    validations: dict[str, Record] = {}
    for root in roots:
        if not root.is_dir():
            raise AggregateRefused("input run is not a directory")
        if not any((root / name).is_file() for name in (arms.SCORE_SUMMARY, arms.VALIDATION_SUMMARY)):
            raise AggregateRefused("input run holds neither score nor validation summary")
        if (root / arms.SCORE_SUMMARY).is_file():
            row = read_json(root / arms.SCORE_SUMMARY)
            check_score_metadata(row)
            scores.append(Score(root.resolve(), row))
        if (root / arms.VALIDATION_SUMMARY).is_file():
            validation = read_json(root / arms.VALIDATION_SUMMARY)
            validation["_summary_sha256"] = sha256((root / arms.VALIDATION_SUMMARY).read_bytes())
            run = validation.get("run_id")
            if not isinstance(run, str) or run in validations:
                raise AggregateRefused("duplicate or missing validation run id")
            validations[run] = validation
    if not scores:
        raise AggregateRefused("no final score summary in input runs")
    check_identity(scores)
    for entry in scores:
        recompute_score(entry)
    return assemble(scores, validations, own_revision(), run_id)


def write_aggregate(out: Path, record: Record) -> None:
    raw = canonical_json(record)
    with out.open("xb") as handle:
        handle.write(raw)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--run-id", type=arms.run_id)
    parser.add_argument("--input-run", type=Path, action="append", default=[])
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    record = aggregate(args.input_run, run_id=args.run_id)
    write_aggregate(args.out, record)
    for profile, scale in record["body"]["scales"].items():
        for arm, row in scale["arms"].items():
            print(json.dumps({"profile": profile, "arm": arm, **{k: row.get(k) for k in (
                "classification", "ppl_margin", "arc_margin_numerator", "arc_margin_pp", "reduction_bytes")}}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
