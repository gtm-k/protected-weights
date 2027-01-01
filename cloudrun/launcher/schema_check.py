"""Typed, bounded summary schemas and the P8b L2 join/recompute dry-run.

This module imports no scoring stack. P10a extends the aggregate schema when its writer exists.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from cloudrun import arms, status

STRING_CAP = 512
HASH = re.compile(r"[0-9a-f]{64}")
HEX40 = re.compile(r"[0-9a-f]{40}")
SAFE = re.compile(r"[A-Za-z0-9._: +()@=,-]{1,512}")
# ARC item ids: the dataset holds forms such as AKDE&ED_2008_4_3.
ITEM_ID = re.compile(r"[A-Za-z0-9._:+&-]{1,128}")
WATCHDOG_REASON = re.compile(
    r"(?:rss|cgroup) [0-9]+ bytes passed 85% of RAM \([0-9]+ bytes\)"
    r"|elapsed [0-9]+\.[0-9] s passed abort_after_projected_seconds [0-9]+(?:\.[0-9]+)?"
    r"|projected finish [0-9]+\.[0-9] s passed abort_after_projected_seconds "
    r"[0-9]+(?:\.[0-9]+)? after [0-9]+ of [0-9]+ units"
    r"|sampler [A-Za-z_][A-Za-z0-9_]{0,127}"
)


class SchemaRefused(ValueError):
    """A pulled value is outside its named schema; no value enters the error text."""


def fields(names: str, kind: str) -> dict[str, object]:
    return dict.fromkeys(names.split(), kind)


PROVENANCE: dict[str, object] = {
    **fields("source_sha hub_commit_sha model_revision", "hex40?"),
    **fields("archive_sha256 lock_sha256", "hash?"),
    "image_digest": "image?", **fields("device flavor", "safe?"),
}
FILE = {"path": "relative", "nbytes": "int", "sha256": "hash"}
DESCRIPTOR = {**FILE, "dtype": "text", "count": "int"}
FLAGS = {**fields("seed", "int"), **fields("CUBLAS_WORKSPACE_CONFIG", "safe"),
         **fields("deterministic_algorithms warn_only cudnn_benchmark cudnn_deterministic "
                  "cuda_matmul_allow_tf32 cudnn_allow_tf32", "bool")}
FINGERPRINT: dict[str, object] = {
    **fields("device flavor driver torch cuda attention_implementation model_dtype", "text?"),
    "cudnn": "int?", "deterministic_flags": FLAGS,
    **fields("cuda_matmul_allow_tf32 cudnn_allow_tf32", "bool"),
    "reference_hashes": {"*": "hash"},
    "placement": {"device": "safe", "single_device": "bool", "device_map": "null"},
}
ALIGNMENT = {"passed": "bool", **fields("max_abs_diff max_rel_diff atol rtol", "number")}
WIKI: dict[str, object] = {
    **fields("schema_version row_count token_count target_count", "int"),
    **fields("row_order_sha256 joined_text_sha256 token_sha256 nll_sha256", "hash"),
    "max_targets": "int?", "nll_file": "relative",
    **fields("total_nll mean_nll ppl", "number"), "alignment_check": {"?": True, **ALIGNMENT},
}
ARC: dict[str, object] = {
    **fields("schema_version n choices_total correct_count correct_norm_count merge_events "
             "prefix_mismatch_events", "int"),
    **fields("item_order_sha256 tokenization_sha256 items_sha256 reference_script_sha256", "hash"),
    "reference_hashes": {"*": "hash"}, "choice_counts": ["int"], "items_file": "relative",
    **fields("acc acc_norm", "number"), "smoke_evidence_file": "relative?",
    "smoke_evidence_sha256": "hash?", "alignment_check": {"?": True, **ALIGNMENT},
}
AUDIT_KEYS = {
    **WIKI, **ARC, "passed": "bool", "equal_to_before": "bool",
    "reference_hashes": {"*": "hash"}, "tokenization_sha256": "hash",
    "character_lengths_sha256": "hash", "empty_context_events": "int",
    "empty_continuation_events": "int", "max_choices": "int", "min_choices": "int",
    **fields("prefix_mismatch_count empty_context_count empty_continuation_count overlength_count", "int"),
}
MEMORY: dict[str, object] = {
    **fields("raw_usage_bytes compared_memory_bytes clean_file_bytes dirty_writeback_bytes", "int?"),
    "memory_stat": {"?": True, "*": "int"},
}
ENVIRONMENT: dict[str, object] = {
    **fields("python python_implementation platform driver source torch cuda", "text?"),
    **fields("cpu_count cpu_affinity_count ram_bytes host_ram_bytes effective_ram_bytes "
             "workdir_free_bytes workdir_total_bytes cudnn", "int?"),
    "cuda_available": "bool", **MEMORY,
    "workdir_filesystem": {"mountpoint": "text?", "fstype": "text?"},
    "gpu": {"?": True, **fields("count total_memory_bytes", "int"), **fields("name capability", "text")},
}
SCORE: dict[str, object] = {
    **fields("format profile arm mode split", "safe"), "model_id": "text", "model_revision": "hex40",
    "max_targets": "int?", **fields("n_targets n_items correct_count correct_norm_count", "int"),
    **fields("ppl acc acc_norm", "number"), "nll": DESCRIPTOR, "items": DESCRIPTOR,
    "loaded_state_anchor": "hash", "input_run_id": "safe?", "input_manifest_sha256": "hash?",
    "fingerprint": FINGERPRINT,
    "audits": {name: AUDIT_KEYS for name in (
        "audit_wikitext_tokens", "audit_arc_tokenization", "reference_arc_audit",
        "runtime_before_scoring", "runtime_after_scoring")},
    "datasets": {name: {"split": "safe", "sha256": "hash", "nbytes": "int"}
                 for name in ("wikitext", "arc")},
    **fields("dataset_pins_sha256 model_pins_sha256 config_sha256", "hash"),
    "load": {"tied_storage_groups": [["safe"]], "buffer_hashes": {"*": "hash"},
             "state_sha256_before": "hash"},
    "run_id": "safe?", "hf_job_id": "safe?", "provenance": PROVENANCE,
    "wikitext": WIKI, "arc": ARC,
}
VALIDATION: dict[str, object] = {
    **fields("format profile arm mode run_id", "safe"), "hf_job_id": "safe?",
    "model_revision": "hex40",
    **fields("validated_anchor source_anchor manifest_sha256", "hash"),
    **fields("manifest_nbytes package_bytes workers", "int"), "files_root": "safe",
    "files": [FILE], "executor": "safe?", "encode_environment": ENVIRONMENT,
    "provenance": PROVENANCE,
    "stream_bytes": {"target_stream_bytes": {"*": "int"},
                     "untouched_stream_bytes": {"*": "int"},
                     **fields("target_payload_bytes target_elements coefficients_bytes "
                              "untouched_payload_bytes payload_header_bytes payload_files", "int")},
    "validator": {"original_manifest_rederived": "bool", "targets": "int", "untouched": "int",
        "per_tensor_validated": "bool", "diagnostics": {
            **fields("groups target_elements protected_elements eligible_elements no_eligible_groups "
                     "all_zero_eligible_groups invalid_repeat_groups", "int"),
            "first_best_step_histogram": ["int"],
            **fields("eligible_sse preserved_sse eligible_mse all_target_mse", "number?")}},
}
STATUS: dict[str, object] = {
    **fields("stage arm profile mode run_id hf_job_id utc_start utc_end "
             "error_type error_code error_check error_tensor refusal_id", "safe?"),
    "ok": "bool?", **fields(" ".join(status.RESOURCE_FIELDS), "int?"),
    "scratch_disk_bytes": "signed-int?", **PROVENANCE,
}
PROGRESS: dict[str, object] = {
    **fields("kind phase tensor utc source refusal_id", "safe?"), "reason": "watchdog-reason?",
    **fields("done total completed_units total_units peak_rss_bytes "
             "host_ram_bytes effective_ram_bytes", "int?"),
    "scratch_bytes": "signed-int?",  # A change from the start level: it can fall below zero.
    "elapsed_seconds": "number", "projected_finish_seconds": "number-or-unknown",
    "killed_children": "int", **MEMORY,
}
ERROR = fields("error_type error_code error_check error_tensor refusal_id", "safe?")
CONFIGURATION: dict[str, object] = {
    "label": "safe", "configuration": {"executor": "safe", "workers": "int", "timeout_seconds": "number"},
    "status": "safe", "shared_hashes": {"*": {"payload_sha256": "hash", "decoded_sha256": "hash"}},
    "tensors": [{"name": "safe", "seconds": "number", "numel": "int",
                 "payload_sha256": "hash", "decoded_sha256": "hash"}],
    "untouched_copy": [{"name": "safe", "seconds": "number", "numel": "int"}],
    "worker_seconds_per_million": {"*": {"*": "number?"}},
    "wall_seconds_per_million": {"*": "number?"},
    "warmup": [{"phase": "safe", "pool_to_first_task_seconds": "number",
                "per_worker_seconds": {"*": "number"}}],
    "error_fields": ERROR, "exit_code": "signed-int?",
    **fields("elapsed_seconds", "number"),
    **fields("peak_rss_bytes peak_compared_memory_bytes effective_ram_bytes", "int?"),
    "scratch_bytes": "signed-int?",
    "memory_source": "safe",
}
PROBE: dict[str, object] = {
    **fields("format profile run_id", "safe?"), "model_revision": "hex40",
    "configurations": [CONFIGURATION],
    "comparison": {"shared": ["safe"], "compared": ["safe"], "excluded": ["safe"],
                   "cost_candidates": ["safe"], "agreement": "bool"},
}
RECEIPT: dict[str, object] = {
    "format": "safe", "run_id": "safe?", "files": [FILE],
    "file_count": "int", "total_bytes": "int", "rehashed_from_mount": "bool",
}
OUTPUT_BINDING: dict[str, object] = {
    "format": "safe", "run_id": "safe", **fields("source_sha hub_commit_sha", "hex40"),
    **fields("archive_sha256 summary_sha256 manifest_sha256 validated_anchor", "hash"),
    "manifest_nbytes": "int",
}
ITEM = {"item_id": "item-id", **fields("gold_choice predicted predicted_norm", "int"),
        "choice_labels": ["safe"], "raw_scores": ["number"], "norm_scores": ["number"],
        "correct": "bool", "correct_norm": "bool", "tied_indices": ["int"],
        "tied_norm_indices": ["int"]}
PLAUSIBILITY = {**fields("plausible ppl_within arc_within", "bool"), "ppl_ratio": "number"}
PARITY_ARM: dict[str, object] = {
    **fields("reference memory_source ppl_new_hex ppl_archived_hex ppl_rel_diff_hex", "safe?"),
    **fields("state_sha256_archived state_sha256_new nll_sha256_archived nll_sha256_new "
             "items_sha256_archived items_sha256_new", "hash"),
    "digest_matches": ["safe"], "digest_mismatches": ["safe"],
    **fields("state_digest_matches digests_equal inputs_equal exact", "bool"),
    **fields("ppl_archived ppl_new ppl_rel_diff", "number"),
    **fields("arc_count_diff arc_raw_count_diff", "signed-int"),
    "arc_disagreements": ["safe"], **fields("correct_count correct_norm_count", "int"),
    "plausibility": PLAUSIBILITY,
    "storage": {"streams": {"*": {**fields("archived new", "int?"), "diff": "signed-int"}},
        "payload_equal": "bool?", **fields("container_overhead_archived container_overhead_new", "int?"),
        "container_overhead_diff": "signed-int?", "measured": VALIDATION["stream_bytes"]},
}
PARITY: dict[str, object] = {
    "format": "safe", "profile": "safe", "oracle_sha256": "hash", "exact": "bool",
    "arms": {arm: PARITY_ARM for arm in arms.ARMS}, "hqq4_self_determinism": {"equal": "bool"},
    "waiver": {"affected_arms": ["safe"], **fields("a b eligible_for_review", "bool"),
        "ppl_relative_tolerance": "number", "arc_disagreements_max": "int",
        "evidence": {"?": True, "holds": "bool", "windows_original": "bool", "arms": {
            arm: fields("holds runtime_equal anchors_equal buffers_equal outputs_equal archive_items_equal", "bool")
            for arm in arms.ARMS}}},
    **fields("needs_science_review stop", "bool"),
}
HQQ8_REFERENCE: dict[str, object] = {
    **fields("format profile ppl_hex", "safe"), "state_sha256": "hash",
    "tensor_digests": {"*": "hash"}, "ppl": "number",
    **fields("correct_count correct_norm_count n_items", "int"), "per_item_predictions": [ITEM],
    "plausibility": PLAUSIBILITY, "score_fingerprint": FINGERPRINT,
    "runtime": {**fields("device driver torch", "text"), "hqq8_golden_sha256": "hash"},
    "target_statistics": {"n_targets": "int", **fields("largest_group_range smallest_scale", "number"),
        "per_tensor": {"*": {"groups": "int", **fields("largest_group_range smallest_scale", "number"),
                              **fields("source_sha256 payload_sha256", "hash")}}},
}

BOOTSTRAP_RECORD: dict[str, object] = {
    **fields("format source repo_id entry python image image_digest bootstrap_prefix", "text?"),
    "uv": ["text"],
    "private": "bool?", **fields("hub_commit_sha source_sha", "hex40?"),
    **fields("archive_sha256 lock_sha256", "hash"), "files": "int", "unlisted": ["relative"],
}
WRITE_REPORT = {"?": True, "outcome": "safe", "errno": "signed-int?", "oserror": "bool",
                "type": "safe"}
PLUMBING: dict[str, object] = {
    **fields("format check run_id", "safe"), "complete": "bool", "ok": "bool?",
    "checks": {
        "bootstrap": {"ok": "bool", "mismatched": ["safe"],
            "code_tree": fields("archive_hash archive_source_sha files_match_archive job_lock", "bool"),
            "record": BOOTSTRAP_RECORD},
        "own_prefix": {"ok": "bool", "file": "relative", **fields("nbytes_written nbytes_read", "int"),
                       **fields("sha256_written sha256_read", "hash")},
        "negative_writes": {"ok": "bool", "attempts": {"*": {"ok": "bool", "negative_write": "safe",
            "returncode": "signed-int", "report": WRITE_REPORT, "error": "text?",
            "removed": "bool?", "exists_after": "bool"}}},
        "mounts": {"ok": "bool", "listings": {"*": {"ok": "bool", "revision": "hex40?",
            "is_dir": "bool", "files": "int", "total_bytes": "int", "truncated": "bool",
            "entries": [{"path": "relative", "nbytes": "int", "symlink": "bool"}]}}},
        "inputs": {"ok": "bool", "config_sha256": "hash?", "datasets": {"*": {
            "validation_sha256": "hash", "test_stat_bytes": "int"}}},
        "environment": {"ok": "bool", "facts": ENVIRONMENT},
        "reference_hashes": {"ok": "bool", "reference_hashes": {"*": "hash"}},
        "gpu": {**fields("ok cuda_available kernel_exact", "bool"),
            **fields("device_count total_memory_bytes", "int"), **fields("name capability torch cuda", "text")},
        "large_object": {**fields("ok sha256_match deleted read_cache_dropped", "bool"),
            **fields("nbytes files", "int"),
            **fields("write_seconds read_seconds write_bytes_per_second read_bytes_per_second", "number?")},
    },
}

# Aggregate's writer is added by P10a. This vocabulary is its laptop boundary: every scalar has
# a type, every container has named keys, and no dataset rows or per-item arrays are allowed.
COMPARISON_KEYS = frozenset("format profile arm mode run_id model_revision source_sha archive_sha256 "
    "hub_commit_sha lock_sha256 image_digest exact passed ok within outside incomplete arms scales "
    "original magnitude hqq4 hqq8 comparisons digest score ppl acc_norm n_items n_targets "
    "correct_norm_count loaded_state_anchor validated_anchor manifest_sha256 provenance "
    "ppl_ratio arc_delta_pp disagreements tolerance relative_ppl measured floor device driver "
    "torch cuda cudnn hqq8_golden_sha256 decoder_hashes package_bytes target_payload_bytes "
    "bits_per_target_weight package_bits_per_parameter reduction_bytes revision score_revision "
    "interpretation_limits results classification storage sha256 count nbytes shared agreement "
    "body aggregate_revision provenance_runs decoder_file_hashes file_inventory path "
    "qwen3-0.6b qwen3-32b 0.6b 32b ppl_interval arc_interval acc reduction_within "
    "ppl_within arc_within bits_difference storage_matched plausible hf_job_id utc model_id "
    "binding_state target_elements unique_parameters fingerprint_sha256 driver_drift drivers "
    "plausibility reduction_percent ppl_margin arc_margin_numerator arc_margin_pp arc_delta_count g l".split())
AGGREGATE_SCALARS: dict[str, str] = {
    **dict.fromkeys("format profile arm mode run_id hf_job_id utc model_id device driver torch cuda classification path".split(), "text?"),
    **dict.fromkeys("model_revision source_sha hub_commit_sha".split(), "hex40?"),
    **dict.fromkeys("archive_sha256 lock_sha256 loaded_state_anchor validated_anchor manifest_sha256 "
                   "sha256 revision score_revision aggregate_revision fingerprint_sha256".split(), "hash?"),
    "image_digest": "image?",
    **dict.fromkeys("ppl acc acc_norm ppl_ratio arc_delta_pp relative_ppl measured floor "
                   "bits_per_target_weight package_bits_per_parameter bits_difference".split(), "number?"),
    **dict.fromkeys("n_items n_targets correct_norm_count package_bytes target_payload_bytes "
                   "count nbytes cudnn disagreements".split(), "int?"),
    "reduction_bytes": "signed-int?",
    **dict.fromkeys("exact passed ok within outside incomplete agreement reduction_within ppl_within "
                   "arc_within storage_matched plausible".split(), "bool?"),
    **dict.fromkeys("binding_state".split(), "text?"),
    **dict.fromkeys("target_elements unique_parameters g l".split(), "int?"),
    **dict.fromkeys("arc_margin_numerator arc_delta_count".split(), "signed-int?"),
    **dict.fromkeys("reduction_percent ppl_margin arc_margin_pp".split(), "number?"),
    "driver_drift": "bool?",
}


def validate(value: object, schema: object, where: str = "record") -> None:
    if value is None and (isinstance(schema, str) and schema.endswith("?")):
        return
    if value is None and schema is ENVIRONMENT:
        return
    if value is None and isinstance(schema, dict) and schema.get("?") is True:
        return
    if isinstance(schema, dict):
        if not isinstance(value, dict) or any(not isinstance(k, str) for k in value):
            raise SchemaRefused(f"{where}: expected object")
        unknown = set(value) - set(schema)
        if unknown and "*" not in schema:
            raise SchemaRefused(f"{where}: unknown keys")
        for key, cell in value.items():
            if not isinstance(key, str) or len(key) > STRING_CAP or not key:
                raise SchemaRefused(f"{where}: key length")
            label = key if key in schema else "entry"
            validate(cell, schema.get(key, schema.get("*")), f"{where}.{label}")
        return
    if isinstance(schema, list):
        if not isinstance(value, list) or len(value) > 300_000:
            raise SchemaRefused(f"{where}: expected bounded list")
        for cell in value:
            validate(cell, schema[0], where)
        return
    if not isinstance(schema, str):
        raise SchemaRefused(f"{where}: unknown schema")
    kind = schema.removesuffix("?")
    valid = False
    if kind == "null":
        valid = value is None
    elif kind == "bool":
        valid = type(value) is bool
    elif kind in ("int", "signed-int"):
        valid = type(value) is int and abs(value) <= 2**63 - 1 and (kind == "signed-int" or value >= 0)
    elif kind in ("number", "number-or-unknown"):
        valid = (isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)) or (
            kind == "number-or-unknown" and value == "unknown")
    elif kind == "json-scalar":
        valid = value is None or type(value) in (bool, int, float, str)
        if isinstance(value, str):
            validate(value, "text", where)
        if type(value) is float:
            valid = math.isfinite(value)
    elif isinstance(value, str) and 0 < len(value) <= STRING_CAP and not any(ord(c) < 32 for c in value):
        if kind == "hash":
            valid = HASH.fullmatch(value) is not None
        elif kind == "hex40":
            valid = HEX40.fullmatch(value) is not None
        elif kind == "image":
            valid = value.startswith("sha256:") and HASH.fullmatch(value[7:]) is not None
        elif kind == "safe":
            valid = SAFE.fullmatch(value) is not None
        elif kind == "item-id":
            valid = ITEM_ID.fullmatch(value) is not None
        elif kind == "watchdog-reason":
            valid = WATCHDOG_REASON.fullmatch(value) is not None
        elif kind == "relative":
            valid = not (value.startswith("/") or "\\" in value or ":" in value
                         or any(p in ("", ".", "..") for p in value.split("/")))
        elif kind == "text":
            valid = True
    if not valid:
        raise SchemaRefused(f"{where}: invalid {kind} value or string")


def require(record: dict[str, Any], names: Sequence[str], where: str) -> None:
    missing = [name for name in dict.fromkeys(names) if name not in record]
    if missing:
        raise SchemaRefused(f"{where}: missing fields: {', '.join(missing)}")


def check_score(record: dict[str, Any]) -> None:
    require(record, ("loaded_state_anchor", *SCORE), "score-summary")
    validate(record, SCORE, "score-summary")
    for name in ("nll", "items"):
        require(record[name], tuple(DESCRIPTOR), name)
    require(record["fingerprint"], tuple(FINGERPRINT), "fingerprint")
    require(record["fingerprint"]["deterministic_flags"], tuple(FLAGS), "deterministic flags")
    require(record["fingerprint"]["placement"], ("device", "single_device", "device_map"), "placement")
    require(record["provenance"], tuple(PROVENANCE), "provenance")
    require(record["load"], ("tied_storage_groups", "buffer_hashes", "state_sha256_before"), "load")
    require(record["wikitext"], ("total_nll", "target_count", "ppl"), "wikitext")
    require(record["arc"], ("n", "correct_count", "correct_norm_count"), "arc")
    if record["profile"] not in arms.PROFILES or record["arm"] not in arms.ARMS:
        raise SchemaRefused("score-summary: unknown profile or arm")
    if record["nll"]["dtype"] != "<f8" or record["items"]["dtype"] != "jsonl":
        raise SchemaRefused("score-summary: recompute dtypes differ")
    for key, count_key, path in (("nll", "n_targets", "score/wikitext/nll.npy"),
                                  ("items", "n_items", "score/arc/items.jsonl")):
        if record[key]["path"] != path or record[key]["count"] != record[count_key]:
            raise SchemaRefused("score-summary: recompute paths or counts differ")


def comparison_tree(value: object, key: str = "") -> None:
    if key in AGGREGATE_SCALARS:
        validate(value, AGGREGATE_SCALARS[key], "aggregate." + key)
        return
    if isinstance(value, dict):
        if set(value) - COMPARISON_KEYS:
            raise SchemaRefused("comparison: unknown keys")
        for name, cell in value.items():
            comparison_tree(cell, name)
    elif isinstance(value, list):
        if len(value) > 10_000 or key in ("ppl_interval", "arc_interval") and len(value) != 2:
            raise SchemaRefused("aggregate: list length")
        for cell in value:
            if key == "interpretation_limits":
                validate(cell, "text")
            elif key in ("ppl_interval", "arc_interval"):
                validate(cell, "number")
            else:
                comparison_tree(cell, key)
    else:
        raise SchemaRefused("aggregate: expected named container")


def check_l2(roots: Sequence[Path]) -> int:
    scores = [json.loads(path.read_bytes()) for root in roots
              for path in root.rglob(Path(arms.SCORE_SUMMARY).name)]
    validations = [json.loads(path.read_bytes()) for root in roots
                   for path in root.rglob(arms.VALIDATION_SUMMARY)]
    if len(scores) != len(arms.ARMS) or {r.get("arm") for r in scores} != set(arms.ARMS):
        raise SchemaRefused("L2 needs exactly one score summary per arm")
    for record in scores:
        check_score(record)
        for key in ("archive_sha256", "source_sha", "hub_commit_sha", "lock_sha256", "image_digest"):
            validate(record["provenance"][key], str(PROVENANCE[key]).removesuffix("?"), key)
        if (record["profile"], record["mode"], record["split"]) != ("qwen3-0.6b", "final", "test"):
            raise SchemaRefused("L2 needs final 0.6B test summaries")
        if (record["n_targets"], record["n_items"]) != (299_077, 2_376):
            raise SchemaRefused("L2 final recompute counts differ")
        matches = [r for r in validations if r.get("run_id") == record["input_run_id"]]
        if len(matches) != 1:
            raise SchemaRefused("L2 score needs one validation summary")
        validation = matches[0]
        require(validation, tuple(VALIDATION), "validation-summary")
        validate(validation, VALIDATION)
        if (record["loaded_state_anchor"] != validation["validated_anchor"] or
                record["input_manifest_sha256"] != validation["manifest_sha256"]):
            raise SchemaRefused("L2 join differs")
    return len(scores)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check pulled L2 join and recompute fields")
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args(argv)
    count = check_l2(args.roots)
    print(f"L2 schema check: {count} arms passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
