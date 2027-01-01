"""Independent file sizes, raw-value decisions, and saved-JSON report rendering."""

from __future__ import annotations

import html
import json
import math
import re
from pathlib import Path
from typing import cast

from quantlab import ErrorCode, ErrorSection, PilotError
from quantlab.evaluate import _linked, canonical_json, contained_path, file_sha256

Record = dict[str, object]
ARMS = ("original", "prime", "fibonacci", "union")
ASSETS = {
    "config.json",
    "generation_config.json",
    "merges.txt",
    "tokenizer_config.json",
    "tokenizer.json",
    "vocab.json",
}
CUSTOM_CHECKPOINT = {
    "payload.bin",
    "untouched.safetensors",
    "manifest.json",
    "source-inventory.json",
}
SIZE_KEYS = {
    "schema_version",
    "verification_state",
    "reason",
    "verified_files",
    "complete_bytes",
    "checkpoint_bytes",
    "reduction_bytes",
    "reduction_pct",
    "payload_bytes",
    "target_record_json_bytes",
    "target_numel",
    "source_numel",
    "effective_target_bits",
    "package_bits",
}
COMPARISON_KEYS = {
    "ppl_ratio",
    "ppl_interval",
    "arc_delta_pp",
    "arc_bounds_pp",
    "g",
    "l",
    "n",
    "bootstrap_blocks",
    "bootstrap_seed",
}
WIKI_KEYS = {
    "schema_version",
    "row_count",
    "row_order_sha256",
    "joined_text_sha256",
    "token_count",
    "target_count",
    "token_sha256",
    "max_targets",
    "nll_file",
    "nll_sha256",
    "total_nll",
    "mean_nll",
    "ppl",
    "alignment_check",
}
ARC_KEYS = {
    "schema_version",
    "n",
    "item_order_sha256",
    "choices_total",
    "choice_counts",
    "tokenization_sha256",
    "items_file",
    "items_sha256",
    "acc",
    "acc_norm",
    "correct_count",
    "correct_norm_count",
    "merge_events",
    "smoke_evidence_file",
    "smoke_evidence_sha256",
    "alignment_check",
}
ARM_KEYS = {
    "name",
    "state",
    "error_code",
    "error_summary",
    "log_path",
    "sizes",
    "diagnostics",
    "wikitext",
    "arc",
    "comparison",
    "outcome",
    "reasons",
    "exposed_rerun",
    "partial_evidence",
}
HASH_KEYS = {
    "freeze_sha256",
    "exposure_sha256",
    "confirmation_inputs_sha256",
    "confirmation_audit_seal_sha256",
}
TOP_KEYS = {
    "schema_version",
    "run_id",
    *HASH_KEYS,
    "failed_audit",
    "provenance",
    "caveats",
    "development",
    "confirmation",
}
CAVEAT_IDS = {
    "storage_only",
    "custom_arc_definition",
    "pipeline_not_causal",
    "pilot_not_novelty",
    "intervals_not_joint_coverage",
    "ppl_bootstrap_sensitivity_interval",
    "arc_cp_union_bound_independence",
    "custom_ppl_definition",
    "development_descriptive",
}
PROVENANCE_KEYS = {
    "hash_reasons",
    "code_commit",
    "code_file_hashes",
    "prd_commit",
    "protocol_hash",
    "environment_lock_hash",
    "observed_runtime",
    "settings",
    "settings_sha256",
    "input_file_hashes",
    "package_file_hashes",
    "validation_evidence_hashes",
    "decoded_state_sha256_by_arm",
    "development",
    "evidence_paths",
    "elapsed_s",
    "peak_rss_bytes",
    "peak_gpu_allocated_bytes",
    "peak_gpu_reserved_bytes",
    "model_id",
    "revision",
    "development_provenance_sha256",
    "development_code_differs",
}
OUTCOME_SYMBOL = {
    "baseline": "—",
    "not run": "○",
    "running": "…",
    "development only": "○",
    "outside limits": "!",
    "inconclusive": "?",
    "useful pilot": "✓",
    "descriptive rerun": "○",
    "invalid": "!",
}
STATE_WORDS = {
    "not_run": "○ not run",
    "running": "… running",
    "complete": "✓ complete",
    "invalid": "! invalid",
}


def _fail() -> None:
    raise PilotError(ErrorCode.INTEGRITY, ErrorSection.REPORT)


def _record(value: object, keys: set[str] | None = None) -> Record:
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        _fail()
    result = cast(Record, value)
    if keys is not None and set(result) != keys:
        _fail()
    return result


def _list(value: object) -> list[object]:
    if not isinstance(value, list):
        _fail()
    return cast(list[object], value)


def _number(value: object) -> float:
    if type(value) not in (int, float):
        _fail()
    try:
        number = float(cast(float, value))
    except OverflowError:
        _fail()
        return 0.0
    if not math.isfinite(number):
        _fail()
    return number


def _int(value: object, *, minimum: int = 0) -> int:
    if type(value) is not int or not minimum <= value <= 0xFFFFFFFFFFFFFFFF:
        _fail()
    return value if isinstance(value, int) else 0


def _hash(value: object) -> None:
    if not isinstance(value, str) or re.fullmatch("[0-9a-f]{64}", value) is None:
        _fail()


def _relative(value: object) -> None:
    if (
        not isinstance(value, str)
        or not value
        or "\\" in value
        or ":" in value
        or value.startswith("/")
        or ".." in Path(value).parts
    ):
        _fail()


def _numeric_tree(value: object) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        _fail()
    if isinstance(value, dict):
        for child in value.values():
            _numeric_tree(child)
    if isinstance(value, list):
        for child in value:
            _numeric_tree(child)


def _same_diagnostics(left: object, right: object) -> None:
    if type(left) is not type(right):
        _fail()
    if isinstance(left, dict):
        other = _record(right)
        if set(left) != set(other):
            _fail()
        for key, value in left.items():
            _same_diagnostics(value, other[key])
    elif isinstance(left, list):
        other_list = _list(right)
        if len(left) != len(other_list):
            _fail()
        for a, b in zip(left, other_list, strict=True):
            _same_diagnostics(a, b)
    elif isinstance(left, float):
        if not math.isclose(_number(left), _number(right), abs_tol=1e-12, rel_tol=1e-10):
            _fail()
    elif left != right:
        _fail()


def _verified_files(directory: Path, expected: list[Record], required: set[str]) -> list[Record]:
    if not directory.is_dir() or _linked(directory):
        _fail()
    entries = list(directory.iterdir())
    if {entry.name for entry in entries} != required or any(
        not entry.is_file() or _linked(entry) for entry in entries
    ):
        _fail()
    names: set[str] = set()
    verified: list[Record] = []
    for item in expected:
        _record(item, {"path", "nbytes", "sha256"})
        name = item["path"]
        _int(item["nbytes"])
        _hash(item["sha256"])
        if not isinstance(name, str) or name not in required or name in names:
            _fail()
        name = cast(str, name)
        names.add(name)
        path = contained_path(directory, directory / name)
        length, digest = path.stat().st_size, file_sha256(path)
        if length != item["nbytes"] or digest != item["sha256"]:
            _fail()
        verified.append({"path": name, "nbytes": length, "sha256": digest})
    if names != required:
        _fail()
    return sorted(verified, key=lambda item: cast(str, item["path"]))


def _blank_size(target: int, source: int, state: str, reason: str) -> Record:
    return {
        "schema_version": 1,
        "verification_state": state,
        "reason": reason,
        "verified_files": [],
        "complete_bytes": None,
        "checkpoint_bytes": None,
        "reduction_bytes": None,
        "reduction_pct": None,
        "payload_bytes": None,
        "target_record_json_bytes": None,
        "target_numel": target,
        "source_numel": source,
        "effective_target_bits": None,
        "package_bits": None,
    }


def build_sizes(
    original_dir: Path,
    package_dirs: dict[str, Path],
    original_files: list[Record],
    custom_inventories: dict[str, Record],
    source_inventory: Record,
) -> dict[str, Record]:
    _record(
        source_inventory,
        {
            "schema_version",
            "model_id",
            "revision",
            "source_file",
            "source_sha256",
            "source_bytes",
            "tensors",
        },
    )
    if (
        type(source_inventory["schema_version"]) is not int
        or source_inventory["schema_version"] != 1
        or source_inventory["source_file"] != "model.safetensors"
    ):
        _fail()
    for key in ("model_id", "revision"):
        if not isinstance(source_inventory[key], str) or not source_inventory[key]:
            _fail()
    _hash(source_inventory["source_sha256"])
    _int(source_inventory["source_bytes"], minimum=1)
    tensors = [
        _record(value, {"name", "shape", "dtype", "numel", "nbytes", "sha256", "target"})
        for value in _list(source_inventory["tensors"])
    ]
    names = [entry["name"] for entry in tensors]
    if not tensors or any(not isinstance(name, str) or not name for name in names):
        _fail()
    if names != sorted(cast(list[str], names)) or len(set(names)) != len(names):
        _fail()
    for entry in tensors:
        _hash(entry["sha256"])
        if (
            type(entry["target"]) is not bool
            or entry["dtype"] != "BF16"
            or _int(entry["nbytes"]) != 2 * _int(entry["numel"], minimum=1)
            or math.prod(_int(dim, minimum=1) for dim in _list(entry["shape"])) != entry["numel"]
        ):
            _fail()
    source = sum(_int(entry["numel"], minimum=1) for entry in tensors)
    target = sum(_int(entry["numel"], minimum=1) for entry in tensors if entry["target"] is True)
    if not target:
        _fail()
    authorities: dict[str, Record] = {}
    for item in original_files:
        _record(item, {"path", "nbytes", "sha256"})
        name = item["path"]
        if (
            not isinstance(name, str)
            or name not in ASSETS | {"model.safetensors"}
            or name in authorities
        ):
            _fail()
        _int(item["nbytes"])
        _hash(item["sha256"])
        authorities[cast(str, name)] = item
    if set(authorities) != ASSETS | {"model.safetensors"}:
        _fail()
    if (
        authorities["model.safetensors"]["sha256"] != source_inventory["source_sha256"]
        or authorities["model.safetensors"]["nbytes"] != source_inventory["source_bytes"]
    ):
        _fail()
    sizes: dict[str, Record] = {}
    for arm in ARMS:
        directory = original_dir if arm == "original" else package_dirs.get(arm)
        declaration = None if arm == "original" else custom_inventories.get(arm)
        expected = (
            original_files
            if arm == "original"
            else (
                []
                if declaration is None
                else cast(list[Record], declaration.get("package_files", []))
            )
        )
        if directory is None or not directory.exists() or not expected:
            sizes[arm] = _blank_size(target, source, "unavailable", "NOT_RUN")
            continue
        try:
            required = ASSETS | (
                {"model.safetensors"} if arm == "original" else CUSTOM_CHECKPOINT | {"decoder.py"}
            )
            verified = _verified_files(directory, expected, required)
            lengths = {cast(str, item["path"]): _int(item["nbytes"]) for item in verified}
            if arm != "original":
                actual = {cast(str, item["path"]): item for item in verified}
                if any(actual[name] != authorities[name] for name in ASSETS):
                    _fail()
                copied = json.loads(
                    (directory / "source-inventory.json").read_text(encoding="utf-8")
                )
                if copied != source_inventory:
                    _fail()
            complete = sum(lengths.values())
            checkpoint = (
                lengths["model.safetensors"]
                if arm == "original"
                else sum(lengths[name] for name in CUSTOM_CHECKPOINT)
            )
            payload: int | None = None
            record_bytes: int | None = None
            bits: float | None = None
            if arm != "original":
                manifest = _record(
                    json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
                )
                record_bytes = len(canonical_json(_list(manifest.get("tensors")))[:-1])
                payload = lengths["payload.bin"]
                bits = 8 * (payload + record_bytes) / target
                assert declaration is not None
                for key, value in {
                    "complete_bytes": complete,
                    "checkpoint_bytes": checkpoint,
                    "payload_bytes": payload,
                    "target_record_json_bytes": record_bytes,
                    "target_numel": target,
                }.items():
                    if declaration.get(key) != value:
                        _fail()
            sizes[arm] = {
                "schema_version": 1,
                "verification_state": "verified",
                "reason": None,
                "verified_files": verified,
                "complete_bytes": complete,
                "checkpoint_bytes": checkpoint,
                "reduction_bytes": None,
                "reduction_pct": None,
                "payload_bytes": payload,
                "target_record_json_bytes": record_bytes,
                "target_numel": target,
                "source_numel": source,
                "effective_target_bits": bits,
                "package_bits": 8 * complete / source,
            }
        except (PilotError, OSError, ValueError, TypeError, KeyError):
            sizes[arm] = _blank_size(target, source, "invalid", "INTEGRITY")
    baseline = sizes["original"]
    if baseline["verification_state"] == "verified":
        original_bytes = _int(baseline["complete_bytes"], minimum=1)
        for size in sizes.values():
            if size["verification_state"] == "verified":
                reduction = original_bytes - _int(size["complete_bytes"])
                size.update(
                    reduction_bytes=reduction, reduction_pct=100 * reduction / original_bytes
                )
    else:
        for arm, size in sizes.items():
            if arm != "original" and size["verification_state"] == "verified":
                size["reason"] = "BASELINE_UNAVAILABLE"
    return sizes


def decide_outcome(
    stage: str,
    arm: str,
    state: str,
    error_code: str | None,
    exposed_rerun: bool,
    baseline_available: bool,
    sizes: Record,
    comparison: Record | None,
) -> Record:
    if (
        stage not in ("development", "confirmation")
        or arm not in ARMS
        or state not in STATE_WORDS
        or type(exposed_rerun) is not bool
        or type(baseline_available) is not bool
    ):
        _fail()
    if error_code is not None and error_code not in {
        code.value for code in ErrorCode if code != ErrorCode.NOT_RUN
    }:
        _fail()
    reasons: list[Record] = []
    if error_code:
        reasons.append({"code": error_code, "value": None, "operator": None, "threshold": None})
    if comparison is not None:
        _record(comparison, COMPARISON_KEYS)
        interval = _list(comparison["ppl_interval"])
        bounds = _list(comparison["arc_bounds_pp"])
        if (
            len(interval) != 2
            or len(bounds) != 2
            or _number(interval[0]) > _number(interval[1])
            or _number(bounds[0]) > _number(bounds[1])
        ):
            _fail()
        predicates = [
            ("SIZE_NOT_REDUCED", sizes.get("reduction_bytes"), "<=", 0),
            ("PPL_POINT", comparison["ppl_ratio"], ">", 1.05),
            ("ARC_POINT", comparison["arc_delta_pp"], "<", -2),
            ("PPL_UPPER", interval[1], ">", 1.05),
            ("ARC_LOWER", bounds[0], "<", -2),
        ]
        for code, value, operator, threshold in predicates:
            number = _number(value)
            failed = (
                number <= threshold
                if operator == "<="
                else number > threshold
                if operator == ">"
                else number < threshold
            )
            if failed:
                reasons.append(
                    {"code": code, "value": value, "operator": operator, "threshold": threshold}
                )
    if state == "invalid" or error_code not in (None, "BASELINE_UNAVAILABLE"):
        outcome = "invalid"
    elif state == "not_run":
        outcome = "not run"
    elif state == "running":
        outcome = "running"
    elif arm == "original":
        outcome = "baseline"
    elif not baseline_available or error_code == "BASELINE_UNAVAILABLE":
        outcome = "invalid"
        if not any(reason["code"] == "BASELINE_UNAVAILABLE" for reason in reasons):
            reasons.append(
                {"code": "BASELINE_UNAVAILABLE", "value": None, "operator": None, "threshold": None}
            )
    elif stage == "development":
        outcome = "development only"
    elif exposed_rerun:
        outcome = "descriptive rerun"
    elif comparison is None:
        _fail()
    elif any(
        reason["code"] in ("SIZE_NOT_REDUCED", "PPL_POINT", "ARC_POINT") for reason in reasons
    ):
        outcome = "outside limits"
    elif any(reason["code"] in ("PPL_UPPER", "ARC_LOWER") for reason in reasons):
        outcome = "inconclusive"
    else:
        outcome = "useful pilot"
    return {"outcome": outcome, "reasons": reasons}


def _validate_sizes(value: object) -> Record:
    size = _record(value, SIZE_KEYS)
    if (
        type(size["schema_version"]) is not int
        or size["schema_version"] != 1
        or size["verification_state"]
        not in (
            "verified",
            "unavailable",
            "invalid",
        )
    ):
        _fail()
    target = _int(size["target_numel"], minimum=1)
    source = _int(size["source_numel"], minimum=1)
    if target > source:
        _fail()
    _reason(size["reason"])
    state = size["verification_state"]
    if (state == "unavailable" and size["reason"] != "NOT_RUN") or (
        state == "invalid" and size["reason"] != "INTEGRITY"
    ):
        _fail()
    if state == "verified":
        if size["reason"] not in (None, "BASELINE_UNAVAILABLE"):
            _fail()
        files = [
            _record(value, {"path", "nbytes", "sha256"}) for value in _list(size["verified_files"])
        ]
        paths = [value["path"] for value in files]
        original = "model.safetensors" in paths
        required = ASSETS | (
            {"model.safetensors"} if original else CUSTOM_CHECKPOINT | {"decoder.py"}
        )
        if (
            any(not isinstance(path, str) for path in paths)
            or len(paths) != len(set(paths))
            or set(paths) != required
        ):
            _fail()
        lengths = {cast(str, value["path"]): _int(value["nbytes"]) for value in files}
        complete = _int(size["complete_bytes"], minimum=1)
        checkpoint = (
            lengths["model.safetensors"]
            if original
            else sum(lengths[path] for path in CUSTOM_CHECKPOINT)
        )
        if (
            complete != sum(lengths.values())
            or size["checkpoint_bytes"] != checkpoint
            or _number(size["package_bits"]) != 8 * complete / source
        ):
            _fail()
        if original:
            if (
                any(
                    size[key] is not None
                    for key in (
                        "payload_bytes",
                        "target_record_json_bytes",
                        "effective_target_bits",
                    )
                )
                or size["reduction_bytes"] != 0
                or size["reduction_pct"] != 0
            ):
                _fail()
        elif (
            _int(size["payload_bytes"]) != lengths["payload.bin"]
            or _number(size["effective_target_bits"])
            != 8 * (lengths["payload.bin"] + _int(size["target_record_json_bytes"])) / target
        ):
            _fail()
        if size["reason"] == "BASELINE_UNAVAILABLE":
            if size["reduction_bytes"] is not None or size["reduction_pct"] is not None:
                _fail()
        elif type(size["reduction_bytes"]) is not int or size["reduction_pct"] is None:
            _fail()
    for item in _list(size["verified_files"]):
        file = _record(item, {"path", "nbytes", "sha256"})
        _relative(file["path"])
        _int(file["nbytes"])
        _hash(file["sha256"])
    for key in ("complete_bytes", "checkpoint_bytes", "payload_bytes", "target_record_json_bytes"):
        if size[key] is not None:
            _int(size[key])
    for key in ("reduction_bytes", "reduction_pct", "effective_target_bits", "package_bits"):
        if size[key] is not None:
            _number(size[key])
    if size["verification_state"] != "verified" and (
        size["verified_files"]
        or any(
            size[key] is not None
            for key in SIZE_KEYS
            - {
                "schema_version",
                "verification_state",
                "reason",
                "verified_files",
                "target_numel",
                "source_numel",
            }
        )
    ):
        _fail()
    return size


def _reason(value: object, *, not_run: bool = True) -> None:
    allowed = {code.value for code in ErrorCode if not_run or code != ErrorCode.NOT_RUN}
    if value is not None and (not isinstance(value, str) or value not in allowed):
        _fail()


def _alignment_check(value: object) -> None:
    if value is None:
        return
    data = _record(value, {"passed", "max_abs_diff", "max_rel_diff", "atol", "rtol"})
    if data["passed"] is not True or data["atol"] != 1e-5 or data["rtol"] != 1e-5:
        _fail()
    if min(_number(data["max_abs_diff"]), _number(data["max_rel_diff"])) < 0:
        _fail()


def _metric(kind: str, metric: Record) -> None:
    if type(metric["schema_version"]) is not int or metric["schema_version"] != 1:
        _fail()
    _alignment_check(metric["alignment_check"])
    for field, value in metric.items():
        if field.endswith("_sha256") and field != "smoke_evidence_sha256":
            _hash(value)
    _relative(metric["nll_file" if kind == "wikitext" else "items_file"])
    if kind == "wikitext":
        count = _int(metric["target_count"], minimum=1)
        _int(metric["row_count"])
        if _int(metric["token_count"], minimum=2) != count + 1:
            _fail()
        maximum = metric["max_targets"]
        if maximum is not None and count > _int(maximum, minimum=1):
            _fail()
        total, mean, ppl = (_number(metric[key]) for key in ("total_nll", "mean_nll", "ppl"))
        try:
            expected = math.exp(mean)
        except OverflowError:
            _fail()
            return
        if (
            min(total, mean) < 0
            or ppl <= 0
            or not math.isclose(total / count, mean, rel_tol=1e-12, abs_tol=1e-12)
            or ppl != expected
        ):
            _fail()
    else:
        count = _int(metric["n"], minimum=1)
        choices = [_int(value, minimum=1) for value in _list(metric["choice_counts"])]
        if len(choices) != count or sum(choices) != _int(metric["choices_total"], minimum=1):
            _fail()
        _int(metric["merge_events"])
        for accuracy, field in (("acc", "correct_count"), ("acc_norm", "correct_norm_count")):
            correct = _int(metric[field])
            if correct > count or _number(metric[accuracy]) != correct / count:
                _fail()
        smoke = metric["smoke_evidence_file"]
        if (smoke is None) != (metric["smoke_evidence_sha256"] is None):
            _fail()
        if smoke is not None and (count < 10 or metric["alignment_check"] is None):
            _fail()


def _diagnostics(value: object, target: int) -> None:
    keys = {
        "groups",
        "all_zero_groups",
        "all_eligible_zero_groups",
        "no_eligible_groups",
        "max_level_protected_groups",
        "chosen_p_counts",
        "scale_tie_groups",
        "clipped_count",
        "max_clipped_ratio",
        "clipped_max_count",
        "eligible_zero_count",
        "new_zero_count",
        "negative_zero_to_positive_count",
        "by_p",
        "levels",
        "matrices",
    }
    data = _record(value, keys)
    groups = _int(data["groups"], minimum=1)
    for key in keys - {"chosen_p_counts", "by_p", "levels", "matrices", "max_clipped_ratio"}:
        _int(data[key])
    for key in (
        "all_zero_groups",
        "all_eligible_zero_groups",
        "no_eligible_groups",
        "max_level_protected_groups",
        "scale_tie_groups",
    ):
        if _int(data[key]) > groups:
            _fail()
    if data["clipped_count"] == 0:
        if data["max_clipped_ratio"] is not None:
            _fail()
    elif _number(data["max_clipped_ratio"]) < 0:
        _fail()
    counts = _record(data["chosen_p_counts"], {"2", "3", "5", "7"})
    by_p = _record(data["by_p"], {"2", "3", "5", "7"})
    # Level zero is eligible for every declared selector. All-zero and no-eligible
    # groups are disjoint no-search cases; all-eligible-zero can overlap all-zero.
    all_zero = _int(data["all_zero_groups"])
    if sum(_int(value) for value in counts.values()) != (
        groups - _int(data["no_eligible_groups"]) - all_zero
    ):
        _fail()
    for p in counts:
        row = _record(by_p[p], {"groups", "eligible_count", "eligible_zero_count", "clipped_count"})
        for number in row.values():
            _int(number)
        if (
            row["groups"] != counts[p]
            or _int(row["eligible_zero_count"]) > _int(row["eligible_count"])
            or _int(row["clipped_count"]) > _int(row["eligible_count"])
        ):
            _fail()
    levels = [
        _record(
            value,
            {
                "level",
                "source_count",
                "protected_count",
                "eligible_count",
                "sse",
                "counterfactual_avoided_sse",
                "counterfactual_excluded_count",
            },
        )
        for value in _list(data["levels"])
    ]
    if len(levels) != 128 or [row["level"] for row in levels] != list(range(128)):
        _fail()
    for row in levels:
        _int(row["level"])
        if (
            _int(row["source_count"]) != _int(row["protected_count"]) + _int(row["eligible_count"])
            or _number(row["sse"]) < 0
            or row["eligible_count"] == 0
            and row["sse"] != 0
            or _int(row["counterfactual_excluded_count"]) > _int(row["protected_count"])
        ):
            _fail()
        avoided = row["counterfactual_avoided_sse"]
        protected_count = _int(row["protected_count"])
        excluded_count = _int(row["counterfactual_excluded_count"])
        if avoided is None:
            if protected_count == 0 or excluded_count != protected_count:
                _fail()
        elif (
            _number(avoided) < 0
            or (excluded_count > 0 and excluded_count == protected_count)
            or protected_count == 0
            and avoided != 0
        ):
            _fail()
    matrices = [
        _record(
            value,
            {
                "name",
                "source_count",
                "protected_count",
                "eligible_count",
                "sse",
                "relative_frobenius_error",
                "relative_frobenius_reason",
            },
        )
        for value in _list(data["matrices"])
    ]
    names = []
    for row in matrices:
        if (
            not isinstance(row["name"], str)
            or re.fullmatch(r"[A-Za-z0-9_.-]+", row["name"]) is None
        ):
            _fail()
        names.append(row["name"])
        if (
            _int(row["source_count"], minimum=1)
            != _int(row["protected_count"]) + _int(row["eligible_count"])
            or _number(row["sse"]) < 0
        ):
            _fail()
        if row["relative_frobenius_error"] is None:
            if row["relative_frobenius_reason"] != "ZERO_DENOMINATOR":
                _fail()
        elif (
            row["relative_frobenius_reason"] is not None
            or _number(row["relative_frobenius_error"]) < 0
        ):
            _fail()
    if (
        len(names) != len(set(names))
        or sum(_int(row["source_count"]) for row in levels) != target
        or sum(_int(row["source_count"]) for row in matrices) != target
    ):
        _fail()
    for field in ("protected_count", "eligible_count"):
        if sum(_int(row[field]) for row in levels) != sum(_int(row[field]) for row in matrices):
            _fail()
    try:
        level_sse = math.fsum(_number(row["sse"]) for row in levels)
        matrix_sse = math.fsum(_number(row["sse"]) for row in matrices)
    except OverflowError:
        _fail()
        return
    if not math.isclose(level_sse, matrix_sse, abs_tol=1e-12, rel_tol=1e-10):
        _fail()
    if sum(_int(_record(row)["clipped_count"]) for row in by_p.values()) != _int(
        data["clipped_count"]
    ):
        _fail()
    eligible = sum(_int(row["eligible_count"]) for row in levels)
    # Zero no-search groups contribute to global counts but not by-p counts.
    # Their lengths can include row tails, so derive the same omitted zero count
    # independently from eligible and eligible-zero totals, then bound it.
    omitted_eligible = eligible - sum(
        _int(_record(row)["eligible_count"]) for row in by_p.values()
    )
    omitted_zero = _int(data["eligible_zero_count"]) - sum(
        _int(_record(row)["eligible_zero_count"]) for row in by_p.values()
    )
    if (
        omitted_eligible != omitted_zero
        or not all_zero <= omitted_eligible <= min(target, 128 * all_zero)
    ):
        _fail()
    if any(
        _int(data[field]) > eligible
        for field in ("clipped_count", "clipped_max_count", "eligible_zero_count", "new_zero_count")
    ):
        _fail()
    if _int(data["negative_zero_to_positive_count"]) > target:
        _fail()


def _safe_string(value: object) -> None:
    if (
        not isinstance(value, str)
        or not value
        or len(value) > 512
        or any(ord(c) < 32 for c in value)
        or "\\" in value
        or re.search(r"(^|\s)([A-Za-z]:/|/Users/|/home/|//)", value)
    ):
        _fail()


def _provenance(value: object) -> None:
    data = _record(value)
    if set(data) - PROVENANCE_KEYS:
        _fail()
    for key, child in data.items():
        if key == "hash_reasons":
            for reason in _record(child).values():
                _reason(reason)
        elif key in {"code_commit", "prd_commit"}:
            if not isinstance(child, str) or re.fullmatch(r"[0-9a-f]{7,40}", child) is None:
                _fail()
        elif key.endswith("_hash") or key.endswith("_sha256"):
            _hash(child)
        elif key in {"code_file_hashes", "input_file_hashes", "validation_evidence_hashes"}:
            for path, digest in _record(child).items():
                _relative(path)
                _hash(digest)
        elif key == "package_file_hashes":
            for arm, files in _record(child).items():
                if arm not in ARMS:
                    _fail()
                for path, digest in _record(files).items():
                    _relative(path)
                    _hash(digest)
        elif key == "decoded_state_sha256_by_arm":
            for arm, digest in _record(child).items():
                if arm not in ARMS:
                    _fail()
                _hash(digest)
        elif key == "evidence_paths":
            for evidence_path in _record(child).values():
                _relative(evidence_path)
        elif key in {
            "elapsed_s",
            "peak_rss_bytes",
            "peak_gpu_allocated_bytes",
            "peak_gpu_reserved_bytes",
        }:
            if _number(child) < 0:
                _fail()
        elif key == "development_code_differs":
            if type(child) is not bool:
                _fail()
        elif key in {"model_id", "revision"}:
            _safe_string(child)
        elif key == "development":
            _provenance(child)
        elif key == "observed_runtime":
            runtime = _record(child)
            if set(runtime) - {
                "python",
                "packages",
                "torch",
                "cuda",
                "cudnn",
                "gpu_name",
                "gpu_total_memory_bytes",
                "driver_version",
                "os_family",
            }:
                _fail()
            for field, observed in runtime.items():
                if field == "packages":
                    for package, version in _record(observed).items():
                        if re.fullmatch(r"[a-z0-9][a-z0-9_.-]*", package) is None:
                            _fail()
                        _safe_string(version)
                elif field == "gpu_total_memory_bytes":
                    _int(observed)
                elif observed is not None:
                    _safe_string(observed)
        elif key == "settings":
            expected: Record = {
                "group_size": 128,
                "tag_max": 127,
                "p_grid": [2, 3, 5, 7],
                "cast_path": "f64-f32-bf16-rne",
                "f64_sse_order": "sequential_eligible",
                "seed": 2129,
                "dtype": "bfloat16",
                "attention": "eager",
                "batch": 1,
                "max_input": 2048,
                "wikitext_segment": 512,
                "dev_targets": 8192,
                "dev_arc": 100,
                "smoke_arc": 10,
                "arc_prompt": "Question: {question}\nAnswer:",
                "arc_delimiter": " ",
                "normalizer": "raw_python_len",
                "softmax_dtype": "float32",
                "sum_dtype": "float64",
                "bootstrap_block": 4096,
                "bootstrap_replicates": 10000,
                "bootstrap_rng": "PCG64",
                "bootstrap_seed": 2129,
                "quantile": "linear",
                "arc_cp_alpha": 0.05 / 6,
                "ppl_limit": 1.05,
                "arc_margin_pp": -2,
                "size_margin_bytes": 0,
                "rss_cap_bytes": 40 * 2**30,
                "gpu_cap_bytes": 12 * 2**30,
                "worker_timeout_s": 43200,
                "cublas_workspace_config": ":4096:8",
                "deterministic_algorithms": True,
                "warn_only": False,
                "cudnn_benchmark": False,
                "cudnn_deterministic": True,
                "cuda_matmul_allow_tf32": False,
                "cudnn_allow_tf32": False,
            }
            prime = [v for v in range(2, 128) if all(v % f for f in range(2, math.isqrt(v) + 1))]
            fibonacci = [1, 2, 3, 5, 8, 13, 21, 34, 55, 89]
            expected["selector_sets"] = {
                "prime": prime,
                "fibonacci": fibonacci,
                "union": sorted(set(prime + fibonacci)),
            }
            expected["offline_env"] = {
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "HF_DATASETS_OFFLINE": "1",
            }
            settings = _record(child)
            if set(settings) - set(expected) or any(
                type(setting) is not type(expected[field]) or setting != expected[field]
                for field, setting in settings.items()
            ):
                _fail()


def _validate_report(report: Record) -> None:
    _record(report, TOP_KEYS)
    if (
        type(report["schema_version"]) is not int
        or report["schema_version"] != 1
        or not isinstance(report["run_id"], str)
        or re.fullmatch("[A-Za-z0-9_-]{1,64}", report["run_id"]) is None
    ):
        _fail()
    _numeric_tree(report)
    provenance = _record(report["provenance"])
    _provenance(provenance)
    reasons = _record(provenance.get("hash_reasons"))
    null_hashes = {key for key in HASH_KEYS if report[key] is None}
    if set(reasons) != null_hashes or any(
        reason not in {code.value for code in ErrorCode} for reason in reasons.values()
    ):
        _fail()
    for key in HASH_KEYS - null_hashes:
        _hash(report[key])
    if (
        report["exposure_sha256"] is not None
        and report["freeze_sha256"] is None
        or report["confirmation_inputs_sha256"] is not None
        and report["exposure_sha256"] is None
        or report["confirmation_audit_seal_sha256"] is not None
        and report["confirmation_inputs_sha256"] is None
    ):
        _fail()
    failed = report["failed_audit"]
    if failed is not None:
        failure = _record(failed, {"file", "sha256", "error_code"})
        _relative(failure["file"])
        _hash(failure["sha256"])
        if (
            failure["error_code"] != "PROTOCOL_INVALID"
            or report["exposure_sha256"] is None
            or reasons.get("confirmation_inputs_sha256") != "PROTOCOL_INVALID"
            or reasons.get("confirmation_audit_seal_sha256") != "PROTOCOL_INVALID"
        ):
            _fail()
    caveats = [_record(value, {"id", "text"}) for value in _list(report["caveats"])]
    ids = [caveat["id"] for caveat in caveats]
    if (
        any(not isinstance(value, str) for value in ids)
        or len(ids) != len(set(ids))
        or set(ids) - (CAVEAT_IDS | {"exposed_rerun"})
        or not CAVEAT_IDS.issubset(ids)
        or any(not isinstance(caveat["text"], str) for caveat in caveats)
    ):
        _fail()
    for stage_name in ("development", "confirmation"):
        stage = _record(
            report[stage_name], {"arms", "cross_arm_checks", "baseline_available", "reason"}
        )
        _reason(stage["reason"])
        if type(stage["baseline_available"]) is not bool:
            _fail()
        arms = [_record(value, ARM_KEYS) for value in _list(stage["arms"])]
        if [arm["name"] for arm in arms] != list(ARMS):
            _fail()
        baseline = arms[0]
        available = (
            baseline["state"] == "complete"
            and baseline["error_code"] is None
            and baseline["wikitext"] is not None
            and baseline["arc"] is not None
        )
        if stage["baseline_available"] is not available:
            _fail()
        if stage_name == "confirmation":
            if report["exposure_sha256"] is None:
                if (
                    stage["reason"] != "NOT_RUN"
                    or stage["cross_arm_checks"] is not None
                    or any(
                        arm["state"] != "not_run"
                        or arm["error_code"] is not None
                        or arm["partial_evidence"]
                        for arm in arms
                    )
                ):
                    _fail()
            elif failed is not None:
                if any(
                    arm["state"] != "invalid"
                    or arm["error_code"] != "PROTOCOL_INVALID"
                    or arm["wikitext"] is not None
                    or arm["arc"] is not None
                    or arm["comparison"] is not None
                    for arm in arms
                ):
                    _fail()
            elif any(arm["state"] in ("running", "complete") for arm in arms) and any(
                report[key] is None for key in HASH_KEYS
            ):
                _fail()
        original_size = _validate_sizes(baseline["sizes"])
        for arm in arms:
            size = _validate_sizes(arm["sizes"])
            if size["verification_state"] == "verified" and arm["name"] != "original":
                if original_size["verification_state"] == "verified":
                    original_bytes = _int(original_size["complete_bytes"], minimum=1)
                    reduction = original_bytes - _int(size["complete_bytes"], minimum=1)
                    if (
                        type(size["reduction_bytes"]) is not int
                        or size["reduction_bytes"] != reduction
                        or size["reduction_pct"] != 100 * reduction / original_bytes
                        or size["reason"] is not None
                    ):
                        _fail()
                elif size["reason"] != "BASELINE_UNAVAILABLE":
                    _fail()
        if not stage["baseline_available"] and any(arm["comparison"] is not None for arm in arms):
            _fail()
        cross = stage["cross_arm_checks"]
        if cross is not None:
            checks = _record(
                cross,
                {
                    "mask_or_checked",
                    "groups_checked",
                    "sse_checked",
                    "passed",
                    "missing_arms",
                    "reason",
                },
            )
            _reason(checks["reason"])
            if any(
                checks[key] is not None and type(checks[key]) is not bool
                for key in ("mask_or_checked", "groups_checked", "sse_checked", "passed")
            ):
                _fail()
            if any(value not in ARMS[1:] for value in _list(checks["missing_arms"])):
                _fail()
            missing = _list(checks["missing_arms"])
            values = [checks[key] for key in ("mask_or_checked", "groups_checked", "sse_checked")]
            if len(missing) != len(set(missing)):
                _fail()
            if missing:
                if (
                    checks["reason"] is None
                    or checks["passed"] is not None
                    or any(v is not None for v in values)
                ):
                    _fail()
            elif any(type(v) is not bool for v in values) or type(checks["passed"]) is not bool:
                _fail()
            elif checks["passed"] is not all(values) or checks["reason"] != (
                None if all(values) else "INTEGRITY"
            ):
                _fail()
        for arm in arms:
            size = _validate_sizes(arm["sizes"])
            if size["verification_state"] == "verified":
                verified_paths = [
                    entry["path"] for entry in (_record(v) for v in _list(size["verified_files"]))
                ]
                if ("model.safetensors" in verified_paths) != (arm["name"] == "original"):
                    _fail()
            state, error = arm["state"], arm["error_code"]
            if (
                not isinstance(state, str)
                or state not in STATE_WORDS
                or (error is not None and not isinstance(error, str))
            ):
                _fail()
            if arm["log_path"] is not None:
                _relative(arm["log_path"])
            if arm["error_summary"] is not None:
                summary = arm["error_summary"]
                codes = "|".join(code.value for code in ErrorCode if code != ErrorCode.NOT_RUN)
                sections = "|".join(section.value for section in ErrorSection)
                if (
                    not isinstance(summary, str)
                    or len(summary) > 160
                    or re.fullmatch(
                        f"({codes}) (PilotError|ValueError|TypeError|RuntimeError|OSError|FileNotFoundError|TimeoutError|MemoryError|Error) ({sections})( indices=[0-9]+(,[0-9]+)*)?",
                        summary,
                    )
                    is None
                ):
                    _fail()
                if " indices=" in cast(str, summary) and any(
                    int(index) > 0xFFFFFFFFFFFFFFFF
                    for index in cast(str, summary).split(" indices=")[1].split(",")
                ):
                    _fail()
            if state == "complete" and (arm["wikitext"] is None or arm["arc"] is None):
                _fail()
            if state in ("not_run", "running") and arm["comparison"] is not None:
                _fail()
            if state == "not_run" and (arm["wikitext"] is not None or arm["arc"] is not None):
                _fail()
            if (
                state == "complete"
                and arm["name"] != "original"
                and available
                and error is None
                and arm["comparison"] is None
            ):
                _fail()
            diagnostic = arm["diagnostics"]
            if (
                diagnostic is None
                and arm["name"] != "original"
                and state == "complete"
                and error in (None, "BASELINE_UNAVAILABLE")
            ):
                _fail()
            if diagnostic is not None and (arm["name"] == "original" or state == "not_run"):
                _fail()
            if diagnostic is not None:
                data = _record(diagnostic, {"encoder", "verified", "validator_evidence_sha256"})
                _hash(data["validator_evidence_sha256"])
                _diagnostics(data["encoder"], _int(size["target_numel"], minimum=1))
                _diagnostics(data["verified"], _int(size["target_numel"], minimum=1))
                _same_diagnostics(data["encoder"], data["verified"])
            for key, keys, paths in [
                ("wikitext", WIKI_KEYS, ("nll_file",)),
                ("arc", ARC_KEYS, ("items_file", "smoke_evidence_file")),
            ]:
                if arm[key] is not None:
                    metric = _record(arm[key], keys)
                    _metric(key, metric)
                    for path_key in paths:
                        if metric[path_key] is not None:
                            _relative(metric[path_key])
                    for field, value in metric.items():
                        if field.endswith("_sha256") and value is not None:
                            _hash(value)
            comparison = (
                None if arm["comparison"] is None else _record(arm["comparison"], COMPARISON_KEYS)
            )
            if comparison is not None:
                for key in ("g", "l", "n", "bootstrap_blocks", "bootstrap_seed"):
                    _int(comparison[key])
                if (
                    comparison["bootstrap_seed"] != 2129
                    or _int(comparison["n"]) == 0
                    or _int(comparison["g"]) + _int(comparison["l"]) > _int(comparison["n"])
                ):
                    _fail()
                original_wiki, original_arc = (
                    _record(baseline["wikitext"]),
                    _record(baseline["arc"]),
                )
                custom_wiki, custom_arc = _record(arm["wikitext"]), _record(arm["arc"])
                targets = _int(original_wiki["target_count"], minimum=1)
                n = _int(comparison["n"], minimum=1)
                try:
                    expected_ratio = math.exp(
                        _number(custom_wiki["mean_nll"]) - _number(original_wiki["mean_nll"])
                    )
                except OverflowError:
                    _fail()
                    return
                if (
                    not math.isfinite(expected_ratio)
                    or comparison["ppl_ratio"] != expected_ratio
                    or custom_wiki["target_count"] != targets
                    or comparison["bootstrap_blocks"] != (targets + 4095) // 4096
                    or original_arc["n"] != n
                    or custom_arc["n"] != n
                    or comparison["arc_delta_pp"]
                    != 100 * (_int(comparison["g"]) - _int(comparison["l"])) / n
                    or _int(custom_arc["correct_norm_count"])
                    - _int(original_arc["correct_norm_count"])
                    != _int(comparison["g"]) - _int(comparison["l"])
                ):
                    _fail()
            for partial in _list(arm["partial_evidence"]):
                entry = _record(partial, {"section", "file", "sha256", "completed", "expected"})
                if entry["section"] not in ("wikitext", "arc"):
                    _fail()
                _relative(entry["file"])
                _hash(entry["sha256"])
                if _int(entry["completed"]) > _int(entry["expected"]):
                    _fail()
            if arm["name"] == "original" and comparison is not None:
                _fail()
            expected = decide_outcome(
                stage_name,
                cast(str, arm["name"]),
                cast(str, state),
                cast(str | None, error),
                cast(bool, arm["exposed_rerun"]),
                cast(bool, stage["baseline_available"]),
                size,
                comparison,
            )
            if arm["outcome"] != expected["outcome"] or arm["reasons"] != expected["reasons"]:
                _fail()


def _escape(value: object) -> str:
    return html.escape(str(value), quote=True)


def _missing(arm: Record) -> str:
    return (
        "○ not run"
        if arm["state"] == "not_run"
        else f"! {arm['error_code']}"
        if arm["error_code"]
        else "n/a"
    )


def _formatted(value: object, digits: int = 4) -> str:
    return f"{_number(value):.{digits}f}"


def _interval(value: object, digits: int) -> str:
    values = _list(value)
    return "[" + ", ".join(_formatted(number, digits) for number in values) + "]"


def _render_stage(name: str, stage: Record, caveats: list[Record]) -> str:
    references = f"{name}-ppl_bootstrap_sensitivity_interval {name}-arc_cp_union_bound_independence"
    parts = [
        f'<section aria-labelledby="{name}-heading"><h2 id="{name}-heading">{name.title()}</h2>',
        "<p>PPL point and upper limit ≤ 1.05; ARC delta and lower limit ≥ −2 pp; complete-package reduction &gt; 0 bytes. "
        "PPL: 4096-target blocks, unequal tail weighted by target count, 10000 PCG64 resamples, seed 2129, linear quantiles. "
        "ARC: exact Clopper–Pearson, α = 0.05/6 for each pi and theta interval, four-corner bounds across three comparisons. "
        "These intervals provide no joint PPL/ARC population guarantee.</p>",
        f'<div class="scroll" tabindex="0" role="region" aria-labelledby="{name}-caption" aria-describedby="{references}">',
        f'<table aria-describedby="{references}"><caption id="{name}-caption">All four {name} arms</caption><thead><tr>',
    ]
    for heading in (
        "Arm / state",
        "Complete bytes",
        "Reduction bytes / %",
        "Protected fraction",
        "Absolute PPL",
        "PPL ratio / bootstrap sensitivity interval",
        "ARC acc_norm / delta pp / paired bounds",
        "Outcome / all reasons",
    ):
        parts.append(f'<th scope="col">{heading}</th>')
    parts.append("</tr></thead><tbody>")
    arms = [_record(value) for value in _list(stage["arms"])]
    for arm in arms:
        size = _record(arm["sizes"])
        absent = _missing(arm)
        comp = None if arm["comparison"] is None else _record(arm["comparison"])
        wiki = None if arm["wikitext"] is None else _record(arm["wikitext"])
        arc = None if arm["arc"] is None else _record(arm["arc"])
        byte_cell = absent if size["complete_bytes"] is None else str(_int(size["complete_bytes"]))
        reduction = size["reduction_bytes"]
        reduction_cell = (
            absent
            if reduction is None
            else f"{int(_number(reduction)):+d} bytes / {_formatted(size['reduction_pct'])}% {'increase' if _number(reduction) < 0 else 'reduction'}"
        )
        protected = "n/a"
        if arm["diagnostics"] is not None:
            verified = _record(_record(arm["diagnostics"])["verified"])
            levels = [_record(value) for value in _list(verified["levels"])]
            protected = _formatted(
                sum(_int(level["protected_count"]) for level in levels)
                / _int(size["target_numel"], minimum=1)
            )
        ratio = (
            "n/a"
            if arm["name"] == "original"
            else absent
            if comp is None
            else f"{_formatted(comp['ppl_ratio'])} / {_interval(comp['ppl_interval'], 4)}"
        )
        arc_cell = absent if arc is None else _formatted(100 * _number(arc["acc_norm"]), 3) + "%"
        if comp is not None:
            arc_cell += f" / {_formatted(comp['arc_delta_pp'], 3)} pp / {_interval(comp['arc_bounds_pp'], 3)} pp (n={comp['n']})"
        else:
            arc_cell += (
                " / n/a delta / n/a bounds"
                if arm["name"] == "original"
                else " / " + absent + " delta / " + absent + " bounds"
            )
        outcome = cast(str, arm["outcome"])
        reason_text = "; ".join(
            cast(str, reason["code"])
            if reason["value"] is None
            else f"{reason['code']}: {reason['value']!r} {reason['operator']} {reason['threshold']!r}"
            for reason in [_record(value) for value in _list(arm["reasons"])]
        )
        cells = [
            byte_cell,
            reduction_cell,
            protected,
            absent if wiki is None else _formatted(wiki["ppl"]),
            ratio,
            arc_cell,
            f"{OUTCOME_SYMBOL[outcome]} {outcome}" + ("; " + reason_text if reason_text else ""),
        ]
        parts.append(
            f'<tr><th scope="row">{_escape(arm["name"])}<br>{_escape(STATE_WORDS[cast(str, arm["state"])])}</th>'
        )
        parts.extend("<td>" + _escape(cell) + "</td>" for cell in cells)
        parts.append("</tr>")
    parts.append('</tbody></table></div><div class="caveats">')
    for caveat in caveats:
        logical = cast(str, caveat["id"])
        parts.append(
            f'<p id="{name}-{logical}" data-caveat-id="{logical}">{_escape(caveat["text"])}</p>'
        )
    parts.append("</div>")
    parts.append(
        "<details><summary>Native metrics, verified diagnostics, and partial evidence</summary>"
    )
    for arm in arms:
        parts.append(f"<h3>{_escape(arm['name'])}</h3>")
        if arm["arc"] is not None:
            parts.append(
                f"<p>Raw ARC accuracy: {_formatted(100 * _number(_record(arm['arc'])['acc']), 3)}%</p>"
            )
        diagnostics = arm["diagnostics"]
        if diagnostics is not None:
            verified = _record(_record(diagnostics)["verified"])
            levels = [_record(value) for value in _list(verified["levels"])]
            primes = {
                level
                for level in range(2, 128)
                if all(level % factor for factor in range(2, math.isqrt(level) + 1))
            }
            fibonacci = {1, 2, 3, 5, 8, 13, 21, 34, 55, 89}
            chosen = _record(verified["chosen_p_counts"])
            searched = sum(_int(value) for value in chosen.values())
            p7_fraction = (
                "n/a no searched groups"
                if searched == 0
                else _formatted(_int(chosen["7"]) / searched)
            )
            maximum_fraction = _formatted(
                _int(verified["max_level_protected_groups"]) / _int(verified["groups"], minimum=1)
            )
            parts.append(
                "<p>p7 fraction: "
                + p7_fraction
                + "; protected group-max fraction: "
                + maximum_fraction
                + "; zeros by p: "
                + _escape(
                    json.dumps(
                        {
                            p: _record(row)["eligible_zero_count"]
                            for p, row in _record(verified["by_p"]).items()
                        }
                    )
                )
                + "</p>"
            )
            groups: dict[str, list[int]] = {"prime": [], "Fibonacci": [], "both": [], "neither": []}
            for level in levels:
                value = _int(level["level"])
                category = (
                    "both"
                    if value in primes & fibonacci
                    else "prime"
                    if value in primes
                    else "Fibonacci"
                    if value in fibonacci
                    else "neither"
                )
                groups[category].append(value)
            parts.append(
                "<p>Level groups: " + _escape(json.dumps(groups, ensure_ascii=False)) + "</p>"
            )
        details = {
            "sizes": arm["sizes"],
            "diagnostics": diagnostics,
            "partial_evidence": arm["partial_evidence"],
            "comparison_counts": None
            if arm["comparison"] is None
            else {
                key: _record(arm["comparison"])[key]
                for key in ("n", "g", "l", "bootstrap_blocks", "bootstrap_seed")
            },
        }
        parts.append(
            "<pre>"
            + _escape(json.dumps(details, ensure_ascii=False, allow_nan=False, indent=2))
            + "</pre>"
        )
    parts.append(
        "<p>Actual cross-arm checks:</p><pre>"
        + _escape(
            json.dumps(stage["cross_arm_checks"], ensure_ascii=False, allow_nan=False, indent=2)
        )
        + "</pre></details></section>"
    )
    return "".join(parts)


def _render(report: Record) -> str:
    caveats = [_record(value) for value in _list(report["caveats"])]
    parts = [
        '<!doctype html><html lang="en"><head><meta charset="utf-8">\n<title>Local four-version quantization pilot</title><meta name="viewport" content="width=device-width, initial-scale=1">',
        "<style>body{font:16px/1.5 system-ui,sans-serif;margin:0;color:#17242c;background:#f6f4ee}main{max-width:110rem;margin:auto;padding:2rem}h1,h2,h3{line-height:1.2}section{margin:2rem 0}.scroll{overflow:auto;border:1px solid #69777d;border-radius:.4rem}table{border-collapse:collapse;width:100%;min-width:70rem}caption{text-align:left;font-weight:700;padding:1rem}th,td{text-align:left;vertical-align:top;padding:.8rem;border-top:1px solid #a2aeb1;overflow-wrap:anywhere}thead{background:#e2e7e5}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#e9ece5;padding:1rem}details{margin:1rem 0}summary{cursor:pointer;font-weight:700}:focus,:focus-visible{outline:3px solid #175891;outline-offset:4px}.errors{border:2px solid #763b21;padding:1rem}.caveats p{margin:.6rem 0;font-size:.9rem}</style></head><body><main>",
        "<h1>Local four-version quantization pilot</h1><p>Run "
        + _escape(report["run_id"])
        + ". Storage savings use dense BF16 reconstruction for inference.</p>",
    ]
    errors = []
    for stage_name in ("development", "confirmation"):
        for value in _list(_record(report[stage_name])["arms"]):
            arm = _record(value)
            if arm["error_code"] is not None:
                errors.append(
                    f"<li>{_escape(stage_name)} / {_escape(arm['name'])}: ! {_escape(arm['error_code'])}; {_escape(arm['error_summary'] or 'sanitized summary unavailable')}</li>"
                )
    if errors:
        parts.append(
            '<section class="errors" aria-labelledby="errors-heading"><h2 id="errors-heading">Visible errors</h2><ul>'
            + "".join(errors)
            + "</ul></section>"
        )
    for stage_name in ("development", "confirmation"):
        parts.append(_render_stage(stage_name, _record(report[stage_name]), caveats))
    parts.append(
        "<section><h2>Reproducibility and scope</h2><p>Our ARC acc_norm follows the pinned definition with FP32 token scoring; this is not a certified leaderboard run. Static JSON/DOM checks are requirements checks, not browser or assistive-technology certification.</p><pre>"
        + _escape(json.dumps(report["provenance"], ensure_ascii=False, allow_nan=False, indent=2))
        + "</pre></section></main></body></html>"
    )
    return "".join(parts)


def write_report(report: Record, json_path: Path, html_path: Path) -> None:
    _validate_report(report)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_bytes(canonical_json(report))
    # Only deserialize the saved JSON; rendering cannot use in-memory alternate metrics.
    saved = _record(json.loads(json_path.read_text(encoding="utf-8")))
    _validate_report(saved)
    html_path.parent.mkdir(parents=True, exist_ok=True)
    html_path.write_text(_render(saved), encoding="utf-8", newline="\n")
