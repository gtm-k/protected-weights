from __future__ import annotations

import copy
import hashlib
import json
from html.parser import HTMLParser
from pathlib import Path
from typing import cast

import pytest

from quantlab import PilotError
from quantlab.report import build_sizes, decide_outcome, write_report

Record = dict[str, object]
ASSETS = [
    "config.json",
    "generation_config.json",
    "merges.txt",
    "tokenizer_config.json",
    "tokenizer.json",
    "vocab.json",
]


def inventory_files(directory: Path, names: list[str]) -> list[Record]:
    directory.mkdir()
    for name in names:
        (directory / name).write_bytes(b"{}" if name == "manifest.json" else b"asset")
    (directory / "manifest.json").write_text(
        '{"tensors":[]}', encoding="utf-8"
    ) if "manifest.json" in names else None
    return [
        {
            "path": name,
            "nbytes": (directory / name).stat().st_size,
            "sha256": hashlib.sha256((directory / name).read_bytes()).hexdigest(),
        }
        for name in names
    ]


def test_independent_sizes_all_arms_missing_baseline_and_corruption(tmp_path: Path) -> None:
    original, dirs, ofiles, customs, source = size_fixture(tmp_path)
    result = build_sizes(original, dirs, ofiles, customs, source)
    assert list(result) == ["original", "prime", "fibonacci", "union"]
    assert result["original"]["reduction_bytes"] == 0
    assert result["prime"]["effective_target_bits"] == 7.0
    assert cast(int, result["prime"]["reduction_bytes"]) < 0
    (original / "model.safetensors").unlink()
    (dirs["fibonacci"] / "payload.bin").write_bytes(b"damaged")
    result = build_sizes(original, dirs, ofiles, customs, source)
    assert result["original"]["verification_state"] == "invalid"
    assert result["prime"]["complete_bytes"] is not None
    assert result["prime"]["reduction_bytes"] is None
    assert result["prime"]["reason"] == "BASELINE_UNAVAILABLE"
    assert result["fibonacci"]["verification_state"] == "invalid"
    assert result["fibonacci"]["reason"] == "INTEGRITY"
    (dirs["union"] / "extra").write_bytes(b"x")
    assert (
        build_sizes(original, dirs, ofiles, customs, source)["union"]["verification_state"]
        == "invalid"
    )


def comparison() -> Record:
    return {
        "ppl_ratio": 1.05,
        "ppl_interval": [1.0, 1.05],
        "arc_delta_pp": -2.0,
        "arc_bounds_pp": [-2.0, 1.0],
        "g": 1,
        "l": 3,
        "n": 100,
        "bootstrap_blocks": 2,
        "bootstrap_seed": 2129,
    }


def test_decisions_boundaries_precedence_all_reasons() -> None:
    sizes: Record = {"reduction_bytes": 1}
    comp = comparison()
    assert (
        decide_outcome("confirmation", "prime", "complete", None, False, True, sizes, comp)[
            "outcome"
        ]
        == "useful pilot"
    )
    sizes["reduction_bytes"] = 0
    comp.update(
        ppl_ratio=1.05000001,
        arc_delta_pp=-2.00000001,
        ppl_interval=[1.0, 1.06],
        arc_bounds_pp=[-2.01, 0],
    )
    result = decide_outcome("confirmation", "prime", "complete", None, True, True, sizes, comp)
    assert result["outcome"] == "descriptive rerun"
    assert len(cast(list[object], result["reasons"])) == 5
    assert (
        decide_outcome("development", "prime", "complete", None, False, True, sizes, comp)[
            "outcome"
        ]
        == "development only"
    )
    for state, expected in [("not_run", "not run"), ("running", "running"), ("invalid", "invalid")]:
        assert (
            decide_outcome("confirmation", "prime", state, None, False, False, sizes, None)[
                "outcome"
            ]
            == expected
        )
    assert (
        decide_outcome(
            "confirmation", "prime", "complete", "BASELINE_UNAVAILABLE", False, False, sizes, None
        )["outcome"]
        == "invalid"
    )
    assert (
        decide_outcome("confirmation", "original", "complete", None, False, True, sizes, None)[
            "outcome"
        ]
        == "baseline"
    )


class DOM(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.tags: list[tuple[str, dict[str, str | None]]] = []
        self.text: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.tags.append((tag, dict(attrs)))

    def handle_data(self, data: str) -> None:
        self.text.append(data)


def empty_report() -> Record:
    arms: list[Record] = []
    for name in ("original", "prime", "fibonacci", "union"):
        arms.append(
            {
                "name": name,
                "state": "not_run",
                "error_code": None,
                "error_summary": None,
                "log_path": None,
                "sizes": {
                    "schema_version": 1,
                    "verification_state": "unavailable",
                    "reason": "NOT_RUN",
                    "verified_files": [],
                    "complete_bytes": None,
                    "checkpoint_bytes": None,
                    "reduction_bytes": None,
                    "reduction_pct": None,
                    "payload_bytes": None,
                    "target_record_json_bytes": None,
                    "target_numel": 8,
                    "source_numel": 8,
                    "effective_target_bits": None,
                    "package_bits": None,
                },
                "diagnostics": None,
                "wikitext": None,
                "arc": None,
                "comparison": None,
                "outcome": "not run",
                "reasons": [],
                "exposed_rerun": False,
                "partial_evidence": [],
            }
        )
    return {
        "schema_version": 1,
        "run_id": "synthetic-fixture",
        "freeze_sha256": None,
        "exposure_sha256": None,
        "confirmation_inputs_sha256": None,
        "confirmation_audit_seal_sha256": None,
        "failed_audit": None,
        "provenance": {
            "hash_reasons": {
                key: "NOT_RUN"
                for key in (
                    "freeze_sha256",
                    "exposure_sha256",
                    "confirmation_inputs_sha256",
                    "confirmation_audit_seal_sha256",
                )
            }
        },
        "caveats": [
            {"id": name, "text": f"é <script> & {name}"}
            for name in (
                "storage_only",
                "custom_arc_definition",
                "pipeline_not_causal",
                "pilot_not_novelty",
                "intervals_not_joint_coverage",
                "ppl_bootstrap_sensitivity_interval",
                "arc_cp_union_bound_independence",
                "custom_ppl_definition",
                "development_descriptive",
            )
        ],
        "development": {
            "arms": copy.deepcopy(arms),
            "cross_arm_checks": None,
            "baseline_available": False,
            "reason": "NOT_RUN",
        },
        "confirmation": {
            "arms": copy.deepcopy(arms),
            "cross_arm_checks": None,
            "baseline_available": False,
            "reason": "NOT_RUN",
        },
    }


def test_saved_json_html_parity_semantics_caveats_and_escape(tmp_path: Path) -> None:
    report = empty_report()
    write_report(report, tmp_path / "report.json", tmp_path / "report.html")
    saved = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert saved == report
    html = (tmp_path / "report.html").read_text(encoding="utf-8")
    dom = DOM()
    dom.feed(html)
    ids = [attrs["id"] for _, attrs in dom.tags if "id" in attrs]
    assert len(ids) == len(set(ids))
    assert sum(tag == "h1" for tag, _ in dom.tags) == 1
    assert sum(tag == "table" for tag, _ in dom.tags) == 2
    assert not any(tag == "script" for tag, _ in dom.tags)
    assert '<meta charset="utf-8">' == html.split("<head>")[1].split("\n")[0]
    for tag, attrs in dom.tags:
        for key in ("aria-labelledby", "aria-describedby"):
            if key in attrs:
                assert all(reference in ids for reference in cast(str, attrs[key]).split())
        if tag == "table":
            assert attrs["aria-describedby"]
    for stage in ("development", "confirmation"):
        for caveat in ("ppl_bootstrap_sensitivity_interval", "arc_cp_union_bound_independence"):
            assert f"{stage}-{caveat}" in ids
    assert "é &lt;script&gt; &amp;" in html
    assert "○ not run" in html and ":focus-visible" in html


def test_report_rejects_schema_outcome_diagnostics_and_raw_errors(tmp_path: Path) -> None:
    for change in ("unknown", "outcome", "raw", "diagnostics"):
        report = empty_report()
        arm = cast(list[Record], cast(Record, report["confirmation"])["arms"])[1]
        if change == "unknown":
            report["invented"] = 1
        elif change == "outcome":
            arm["outcome"] = "useful pilot"
        elif change == "raw":
            arm["error_summary"] = "C:/Users/é Private/password <script> dataset"
        else:
            arm["diagnostics"] = {
                "encoder": {"groups": 1},
                "verified": {"groups": 2},
                "validator_evidence_sha256": "a" * 64,
            }
        with pytest.raises(PilotError):
            write_report(report, tmp_path / f"{change}.json", tmp_path / f"{change}.html")


@pytest.mark.parametrize(
    "change",
    [
        "stage_reason",
        "runtime_path",
        "settings_secret",
        "cross_boolean",
        "wiki_counts",
        "arc_counts",
        "diagnostic_schema",
        "partial_section",
        "log_path",
        "size_verified",
        "size_reason",
    ],
)
def test_report_rejects_semantic_corruption(change: str, tmp_path: Path) -> None:
    report = empty_report()
    stage = cast(Record, report["development"])
    arm = cast(list[Record], stage["arms"])[1]
    if change == "size_verified":
        cast(Record, arm["sizes"])["verification_state"] = "verified"
    elif change == "size_reason":
        cast(Record, arm["sizes"])["reason"] = "C:/Users/private"
    elif change == "log_path":
        arm["log_path"] = "C:/Users/private/raw.log"
    elif change == "stage_reason":
        stage["reason"] = "C:/Users/private"
    elif change == "runtime_path":
        cast(Record, report["provenance"])["observed_runtime"] = {"home": "C:/Users/private"}
    elif change == "settings_secret":
        cast(Record, report["provenance"])["settings"] = {"api_key": "synthetic-secret"}
    elif change == "cross_boolean":
        stage["cross_arm_checks"] = {
            "mask_or_checked": "true",
            "groups_checked": True,
            "sse_checked": True,
            "passed": True,
            "missing_arms": [],
            "reason": None,
        }
    elif change == "wiki_counts":
        arm["wikitext"] = {
            "schema_version": 1,
            "row_count": 2,
            "row_order_sha256": "a" * 64,
            "joined_text_sha256": "b" * 64,
            "token_count": 4,
            "target_count": 99,
            "token_sha256": "c" * 64,
            "max_targets": None,
            "nll_file": "wiki/nll.npy",
            "nll_sha256": "d" * 64,
            "total_nll": 3.0,
            "mean_nll": 1.0,
            "ppl": 2.718281828459045,
            "alignment_check": None,
        }
    elif change == "arc_counts":
        arm["arc"] = {
            "schema_version": 1,
            "n": 1,
            "item_order_sha256": "a" * 64,
            "choices_total": 3,
            "choice_counts": [3],
            "tokenization_sha256": "b" * 64,
            "items_file": "arc/items.jsonl",
            "items_sha256": "c" * 64,
            "acc": 1.0,
            "acc_norm": 1.0,
            "correct_count": 5,
            "correct_norm_count": 1,
            "merge_events": 0,
            "smoke_evidence_file": None,
            "smoke_evidence_sha256": None,
            "alignment_check": None,
        }
    elif change == "diagnostic_schema":
        arm["diagnostics"] = {
            "encoder": {"levels": []},
            "verified": {"levels": []},
            "validator_evidence_sha256": "a" * 64,
        }
    else:
        arm["partial_evidence"] = [
            {
                "section": "private dataset text",
                "file": "arc/items.jsonl",
                "sha256": "a" * 64,
                "completed": 1,
                "expected": 2,
            }
        ]
    with pytest.raises(PilotError):
        write_report(report, tmp_path / "invalid.json", tmp_path / "invalid.html")


def size_fixture(
    tmp_path: Path,
) -> tuple[Path, dict[str, Path], list[Record], dict[str, Record], Record]:
    original = tmp_path / "original"
    ofiles = inventory_files(original, ["model.safetensors", *ASSETS])
    source: Record = {
        "schema_version": 1,
        "model_id": "synthetic/model",
        "revision": "toy",
        "source_file": "model.safetensors",
        "source_sha256": hashlib.sha256(b"asset").hexdigest(),
        "source_bytes": 5,
        "tensors": [
            {
                "name": "one",
                "numel": 8,
                "target": True,
                "nbytes": 16,
                "dtype": "BF16",
                "shape": [2, 4],
                "sha256": "a" * 64,
            }
        ],
    }
    dirs: dict[str, Path] = {}
    declarations: dict[str, Record] = {}
    for name in ("prime", "fibonacci", "union"):
        directory = tmp_path / name
        dirs[name] = directory
        files = inventory_files(
            directory,
            [
                "payload.bin",
                "untouched.safetensors",
                "manifest.json",
                "source-inventory.json",
                "decoder.py",
                *ASSETS,
            ],
        )
        (directory / "source-inventory.json").write_text(json.dumps(source), encoding="utf-8")
        for file in files:
            path = directory / cast(str, file["path"])
            file.update(
                nbytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest()
            )
        declarations[name] = {
            "package_files": files,
            "complete_bytes": sum(cast(int, f["nbytes"]) for f in files),
            "checkpoint_bytes": sum(
                (directory / f).stat().st_size
                for f in [
                    "payload.bin",
                    "untouched.safetensors",
                    "manifest.json",
                    "source-inventory.json",
                ]
            ),
            "payload_bytes": 5,
            "target_record_json_bytes": 2,
            "target_numel": 8,
        }
    return original, dirs, ofiles, declarations, source


@pytest.mark.parametrize("change", ["asset", "inventory"])
def test_sizes_reject_redeclared_asset_or_authority_drift(change: str, tmp_path: Path) -> None:
    original, dirs, ofiles, declarations, source = size_fixture(tmp_path)
    assert (
        build_sizes(original, dirs, ofiles, declarations, source)["prime"]["verification_state"]
        == "verified"
    )
    path = dirs["prime"] / ("config.json" if change == "asset" else "source-inventory.json")
    if change == "asset":
        path.write_bytes(b"evil!")
    else:
        changed = copy.deepcopy(source)
        changed["revision"] = "other"
        path.write_text(json.dumps(changed), encoding="utf-8")
    files = cast(list[Record], declarations["prime"]["package_files"])
    for file in files:
        if file["path"] == path.name:
            file.update(
                nbytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest()
            )
    declarations["prime"]["complete_bytes"] = sum(cast(int, f["nbytes"]) for f in files)
    declarations["prime"]["checkpoint_bytes"] = sum(
        (dirs["prime"] / f).stat().st_size
        for f in ["payload.bin", "untouched.safetensors", "manifest.json", "source-inventory.json"]
    )
    (original / "model.safetensors").unlink()
    result = build_sizes(original, dirs, ofiles, declarations, source)
    assert result["prime"]["verification_state"] == "invalid"
    assert result["prime"]["complete_bytes"] is None
    assert result["fibonacci"]["verification_state"] == "verified"


@pytest.mark.parametrize("exposed", [False, True])
def test_completed_report_actual_scores_sizes_and_arm_local_failure(
    exposed: bool, tmp_path: Path
) -> None:
    from types import SimpleNamespace

    import torch

    class CharacterTokenizer:
        def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
            assert not add_special_tokens
            return [ord(character) % 16 for character in text]

    class PositionModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.anchor = torch.nn.Parameter(torch.zeros(1, dtype=torch.bfloat16))

        def forward(self, input_ids: torch.Tensor) -> SimpleNamespace:
            return SimpleNamespace(logits=torch.zeros((1, input_ids.shape[1], 16)))

    def arc_item(index: int) -> Record:
        return {
            "id": str(index),
            "question": "Why?",
            "choices": {"text": ["a", "b", "c", "d", "e"], "label": ["1", "2", "3", "4", "5"]},
            "answerKey": "1",
        }

    from quantlab.evaluate import compare_scores, score_arc, score_wikitext

    report = empty_report()
    original, dirs, ofiles, declarations, source = size_fixture(tmp_path)
    sizes = build_sizes(original, dirs, ofiles, declarations, source)
    scores: dict[str, Record] = {}
    stage = cast(Record, report["development"])
    stage.update(baseline_available=True, reason=None)
    for arm in cast(list[Record], stage["arms"]):
        name = cast(str, arm["name"])
        wiki = score_wikitext(
            PositionModel(),
            CharacterTokenizer(),
            ["abcde"],
            None,
            tmp_path / (name + "-wiki"),
            tmp_path,
        )
        arc = score_arc(
            PositionModel(),
            CharacterTokenizer(),
            [arc_item(i) for i in range(10)],
            tmp_path / (name + "-arc"),
            tmp_path,
        )
        scores[name] = {"wikitext": wiki, "arc": arc}
        comp = (
            None
            if name == "original"
            else compare_scores(scores["original"], scores[name], sizes[name], tmp_path)
        )
        arm.update(
            state="complete",
            diagnostics=None if name == "original" else diagnostic_evidence(),
            sizes=sizes[name],
            wikitext=wiki,
            arc=arc,
            comparison=comp,
            exposed_rerun=exposed,
        )
        arm.update(
            decide_outcome("development", name, "complete", None, exposed, True, sizes[name], comp)
        )
    report["confirmation"] = copy.deepcopy(stage)
    confirmed = cast(Record, report["confirmation"])
    for arm in cast(list[Record], confirmed["arms"]):
        name = cast(str, arm["name"])
        if name == "union":
            arm.update(
                state="invalid",
                error_code="INTEGRITY",
                error_summary="INTEGRITY PilotError state",
                comparison=None,
            )
        arm.update(
            decide_outcome(
                "confirmation",
                name,
                cast(str, arm["state"]),
                cast(str | None, arm["error_code"]),
                exposed,
                True,
                cast(Record, arm["sizes"]),
                cast(Record | None, arm["comparison"]),
            )
        )
    report["freeze_sha256"] = "a" * 64
    report["exposure_sha256"] = "b" * 64
    report["confirmation_inputs_sha256"] = "c" * 64
    report["confirmation_audit_seal_sha256"] = "d" * 64
    cast(Record, report["provenance"])["hash_reasons"] = {}
    if exposed:
        cast(list[Record], report["caveats"]).append(
            {"id": "exposed_rerun", "text": "Descriptive rerun only."}
        )
    write_report(report, tmp_path / "complete.json", tmp_path / "complete.html")
    raw = (tmp_path / "complete.html").read_text(encoding="utf-8")
    assert raw.index("Visible errors") < raw.index("<table")
    assert "! invalid" in raw and "INTEGRITY PilotError state" in raw
    assert "10000 PCG64" in raw and "seed 2129" in raw and "n=10" in raw
    assert "increase" in raw and "Raw ARC accuracy" in raw
    if exposed:
        assert "descriptive rerun" in raw and "useful pilot" not in raw


def test_saved_report_post_exposure_failed_audit_and_preexposure_invalid(tmp_path: Path) -> None:
    report = empty_report()
    dev = cast(Record, report["development"])
    dev["reason"] = "PROTOCOL_INVALID"
    for arm in cast(list[Record], dev["arms"]):
        arm.update(
            state="invalid",
            error_code="PROTOCOL_INVALID",
            error_summary="PROTOCOL_INVALID PilotError audit",
        )
        arm.update(
            decide_outcome(
                "development",
                cast(str, arm["name"]),
                "invalid",
                "PROTOCOL_INVALID",
                False,
                False,
                cast(Record, arm["sizes"]),
                None,
            )
        )
    write_report(report, tmp_path / "pre.json", tmp_path / "pre.html")
    assert report["failed_audit"] is None and report["exposure_sha256"] is None
    report["freeze_sha256"] = "a" * 64
    report["exposure_sha256"] = "b" * 64
    report["failed_audit"] = {
        "file": "failed-audit.json",
        "sha256": "c" * 64,
        "error_code": "PROTOCOL_INVALID",
    }
    cast(Record, report["provenance"])["hash_reasons"] = {
        "confirmation_inputs_sha256": "PROTOCOL_INVALID",
        "confirmation_audit_seal_sha256": "PROTOCOL_INVALID",
    }
    report["confirmation"] = copy.deepcopy(dev)
    write_report(report, tmp_path / "failed.json", tmp_path / "failed.html")
    assert "PROTOCOL_INVALID" in (tmp_path / "failed.html").read_text(encoding="utf-8")


def diagnostic_fixture() -> Record:
    data: Record = {
        "groups": 1,
        "all_zero_groups": 0,
        "all_eligible_zero_groups": 0,
        "no_eligible_groups": 0,
        "max_level_protected_groups": 0,
        "scale_tie_groups": 0,
        "clipped_count": 0,
        "max_clipped_ratio": None,
        "clipped_max_count": 0,
        "eligible_zero_count": 0,
        "new_zero_count": 0,
        "negative_zero_to_positive_count": 0,
        "chosen_p_counts": {"2": 1, "3": 0, "5": 0, "7": 0},
        "by_p": {
            str(p): {
                "groups": int(p == 2),
                "eligible_count": 8 if p == 2 else 0,
                "eligible_zero_count": 0,
                "clipped_count": 0,
            }
            for p in (2, 3, 5, 7)
        },
        "levels": [
            {
                "level": level,
                "source_count": 8 if level == 0 else 0,
                "protected_count": 0,
                "eligible_count": 8 if level == 0 else 0,
                "sse": 0.0,
                "counterfactual_avoided_sse": 0.0,
                "counterfactual_excluded_count": 0,
            }
            for level in range(128)
        ],
        "matrices": [
            {
                "name": "one.weight",
                "source_count": 8,
                "protected_count": 0,
                "eligible_count": 8,
                "sse": 0.0,
                "relative_frobenius_error": 0.0,
                "relative_frobenius_reason": None,
            }
        ],
    }
    return data


def test_full_diagnostics_static_dom_parity_and_running_state(tmp_path: Path) -> None:
    report = empty_report()
    original, dirs, ofiles, declarations, source = size_fixture(tmp_path)
    sizes = build_sizes(original, dirs, ofiles, declarations, source)
    stage = cast(Record, report["development"])
    for item in cast(list[Record], stage["arms"]):
        item["sizes"] = sizes[cast(str, item["name"])]
    arm = cast(list[Record], stage["arms"])[1]
    arm.update(
        state="running",
        outcome="running",
        sizes=sizes["prime"],
        diagnostics={
            "encoder": diagnostic_fixture(),
            "verified": diagnostic_fixture(),
            "validator_evidence_sha256": "a" * 64,
        },
    )
    cast(Record, report["provenance"])["observed_runtime"] = {
        "python": "3.11.5",
        "packages": {"numpy": "2.1.0"},
        "torch": "2.5.1+cu124",
        "cuda": "12.4",
        "cudnn": "90100",
        "gpu_name": "Synthetic GPU + Model",
        "gpu_total_memory_bytes": 1,
        "driver_version": "560.35",
        "os_family": "Windows",
    }
    write_report(report, tmp_path / "full.json", tmp_path / "full.html")
    raw = (tmp_path / "full.html").read_text(encoding="utf-8")
    dom = DOM()
    dom.feed(raw)
    assert "&quot;level&quot;: 127" in raw and "Level groups" in raw and "0.0000" in raw
    assert "Synthetic GPU + Model" in raw and "running" in raw
    assert "p7 fraction: 0.0000" in raw and "protected group-max fraction: 0.0000" in raw
    assert sum(tag == "main" for tag, _ in dom.tags) == 1
    assert any(tag == "html" and attrs.get("lang") == "en" for tag, attrs in dom.tags)
    assert any(tag == "title" for tag, _ in dom.tags)
    assert any(tag == "meta" and attrs.get("name") == "viewport" for tag, attrs in dom.tags)
    assert sum(tag == "caption" for tag, _ in dom.tags) == 2
    assert all(attrs.get("scope") in ("row", "col") for tag, attrs in dom.tags if tag == "th")
    assert sum(tag == "summary" for tag, _ in dom.tags) == 2
    assert (
        sum(
            tag == "div" and attrs.get("role") == "region" and attrs.get("tabindex") == "0"
            for tag, attrs in dom.tags
        )
        == 2
    )
    for stage_name in ("development", "confirmation"):
        wrappers = [
            attrs
            for tag, attrs in dom.tags
            if tag == "div" and attrs.get("aria-labelledby") == stage_name + "-caption"
        ]
        assert len(wrappers) == 1
        assert all(
            value.startswith(stage_name + "-")
            for value in cast(str, wrappers[0]["aria-describedby"]).split()
        )
    assert "&quot;level&quot;: 127" in raw  # escaped source renders readable JSON quotes


@pytest.mark.parametrize(
    "change", ["nobytes", "wrongsize", "wronghash", "duplicated", "wrongtotal"]
)
def test_size_byte_inventory_corruption(change: str, tmp_path: Path) -> None:
    original, dirs, ofiles, declarations, source = size_fixture(tmp_path)
    files = cast(list[Record], declarations["prime"]["package_files"])
    if change == "wrongtotal":
        declarations["prime"]["complete_bytes"] = 1
    elif change == "nobytes":
        (dirs["prime"] / "payload.bin").unlink()
    elif change == "wrongsize":
        files[0]["nbytes"] = 999
    elif change == "wronghash":
        files[0]["sha256"] = "f" * 64
    else:
        files.append(copy.deepcopy(files[0]))
    result = build_sizes(original, dirs, ofiles, declarations, source)
    assert result["prime"]["verification_state"] == "invalid"
    assert result["fibonacci"]["verification_state"] == "verified"


def test_unavailable_baseline_absolute_scores_no_comparison(tmp_path: Path) -> None:
    report = empty_report()
    original, dirs, ofiles, declarations, source = size_fixture(tmp_path)
    sizes = build_sizes(original, dirs, ofiles, declarations, source)
    stage = cast(Record, report["development"])
    for item in cast(list[Record], stage["arms"]):
        item["sizes"] = sizes[cast(str, item["name"])]
    arm = cast(list[Record], stage["arms"])[1]
    arm.update(
        state="complete",
        error_code="BASELINE_UNAVAILABLE",
        error_summary="BASELINE_UNAVAILABLE PilotError comparison",
        diagnostics=diagnostic_evidence(),
        sizes=sizes["prime"],
        wikitext=score_fixture()[0],
        arc=score_fixture()[1],
    )
    arm.update(
        decide_outcome(
            "development",
            "prime",
            "complete",
            "BASELINE_UNAVAILABLE",
            False,
            False,
            sizes["prime"],
            None,
        )
    )
    write_report(report, tmp_path / "baseline.json", tmp_path / "baseline.html")
    assert "BASELINE_UNAVAILABLE" in (tmp_path / "baseline.html").read_text(encoding="utf-8")
    arm["comparison"] = comparison()
    arm.update(
        decide_outcome(
            "development",
            "prime",
            "complete",
            "BASELINE_UNAVAILABLE",
            False,
            False,
            sizes["prime"],
            comparison(),
        )
    )
    with pytest.raises(PilotError):
        write_report(report, tmp_path / "invalid.json", tmp_path / "invalid.html")


def test_report_rejects_finite_diagnostic_disagreement(tmp_path: Path) -> None:
    report = empty_report()
    original, dirs, ofiles, declarations, source = size_fixture(tmp_path)
    sizes = build_sizes(original, dirs, ofiles, declarations, source)
    arm = cast(list[Record], cast(Record, report["development"])["arms"])[1]
    left, right = diagnostic_fixture(), diagnostic_fixture()
    for value in (left, right):
        value.update(clipped_count=1, max_clipped_ratio=4.0)
        cast(Record, cast(Record, value["by_p"])["2"])["clipped_count"] = 1
    right["max_clipped_ratio"] = 4.5
    arm.update(
        state="running", outcome="running", sizes=sizes["prime"],
        diagnostics={"encoder": left, "verified": right, "validator_evidence_sha256": "a" * 64},
    )
    with pytest.raises(PilotError):
        write_report(report, tmp_path / "disagreement.json", tmp_path / "disagreement.html")


def score_fixture() -> tuple[Record, Record]:
    # Saved scalar evidence is synthetic; report validation does not execute a model.
    wiki: Record = {
        "schema_version": 1,
        "row_count": 1,
        "row_order_sha256": "a" * 64,
        "joined_text_sha256": "b" * 64,
        "token_count": 4,
        "target_count": 3,
        "token_sha256": "c" * 64,
        "max_targets": None,
        "nll_file": "wiki/nll.npy",
        "nll_sha256": "d" * 64,
        "total_nll": 3.0,
        "mean_nll": 1.0,
        "ppl": 2.718281828459045,
        "alignment_check": None,
    }
    arc: Record = {
        "schema_version": 1,
        "n": 1,
        "item_order_sha256": "a" * 64,
        "choices_total": 3,
        "choice_counts": [3],
        "tokenization_sha256": "b" * 64,
        "items_file": "arc/items.jsonl",
        "items_sha256": "c" * 64,
        "acc": 1.0,
        "acc_norm": 1.0,
        "correct_count": 1,
        "correct_norm_count": 1,
        "merge_events": 0,
        "smoke_evidence_file": None,
        "smoke_evidence_sha256": None,
        "alignment_check": None,
    }
    return wiki, arc


def ready_report(tmp_path: Path) -> Record:
    report = empty_report()
    original, dirs, ofiles, declarations, source = size_fixture(tmp_path)
    sizes = build_sizes(original, dirs, ofiles, declarations, source)
    stage = cast(Record, report["development"])
    stage.update(baseline_available=True, reason=None)
    for index, arm in enumerate(cast(list[Record], stage["arms"])):
        arm["sizes"] = sizes[cast(str, arm["name"])]
        if index == 0:
            wiki, arc = score_fixture()
            arm.update(state="complete", wikitext=wiki, arc=arc, outcome="baseline")
    return report


@pytest.mark.parametrize(
    "change",
    [
        "missing_wiki",
        "missing_arc",
        "baseline_false",
        "baseline_true_empty",
        "running_comparison",
        "not_run_comparison",
        "null_wiki_hash",
        "null_arc_hash",
        "null_wiki_path",
        "null_arc_path",
        "preexposure_running",
        "preexposure_invalid",
        "exposure_without_freeze",
        "seal_without_inputs",
        "reduction_bytes",
        "reduction_pct",
        "schema_bool",
        "count_uint64",
        "index_uint64",
        "diagnostic_original",
        "cross_null_reason",
        "cross_pass_with_false",
        "cross_pass_with_reason",
        "cross_duplicate_missing",
        "cross_missing_reason",
        "failed_audit_with_scores",
    ],
)
def test_report_rejects_lifecycle_evidence_drift(change: str, tmp_path: Path) -> None:
    report = ready_report(tmp_path)
    stage = cast(Record, report["development"])
    arms = cast(list[Record], stage["arms"])
    original, custom = arms[0], arms[1]
    if change in ("missing_wiki", "missing_arc"):
        original["wikitext" if change == "missing_wiki" else "arc"] = None
    elif change == "baseline_false":
        stage["baseline_available"] = False
    elif change == "baseline_true_empty":
        original.update(state="not_run", wikitext=None, arc=None, outcome="not run")
    elif change in ("running_comparison", "not_run_comparison"):
        state = "running" if change.startswith("running") else "not_run"
        custom.update(state=state, comparison=comparison())
        custom.update(
            decide_outcome(
                "development",
                "prime",
                state,
                None,
                False,
                True,
                cast(Record, custom["sizes"]),
                comparison(),
            )
        )
    elif change in ("null_wiki_hash", "null_arc_hash", "null_wiki_path", "null_arc_path"):
        wiki = "wiki" in change
        cast(Record, original["wikitext" if wiki else "arc"])[
            ("nll_sha256" if wiki else "items_sha256")
            if "hash" in change
            else ("nll_file" if wiki else "items_file")
        ] = None
    elif change in ("preexposure_running", "preexposure_invalid"):
        arm = cast(list[Record], cast(Record, report["confirmation"])["arms"])[1]
        if change == "preexposure_running":
            arm.update(state="running", outcome="running")
        else:
            arm.update(
                state="invalid", error_code="INTEGRITY", error_summary="INTEGRITY PilotError state"
            )
            arm.update(
                decide_outcome(
                    "confirmation",
                    "prime",
                    "invalid",
                    "INTEGRITY",
                    False,
                    False,
                    cast(Record, arm["sizes"]),
                    None,
                )
            )
    elif change == "exposure_without_freeze":
        report["exposure_sha256"] = "a" * 64
        del cast(Record, cast(Record, report["provenance"])["hash_reasons"])["exposure_sha256"]
    elif change == "seal_without_inputs":
        for key in ("freeze_sha256", "exposure_sha256", "confirmation_audit_seal_sha256"):
            report[key] = "a" * 64
            del cast(Record, cast(Record, report["provenance"])["hash_reasons"])[key]
    elif change.startswith("reduction_"):
        cast(Record, custom["sizes"])[change] = 1
    elif change == "schema_bool":
        report["schema_version"] = True
    elif change == "count_uint64":
        cast(Record, original["wikitext"])["row_count"] = 2**64
    elif change == "index_uint64":
        custom.update(
            state="invalid",
            error_code="INTEGRITY",
            error_summary="INTEGRITY PilotError state indices=18446744073709551616",
        )
        custom.update(
            decide_outcome(
                "development",
                "prime",
                "invalid",
                "INTEGRITY",
                False,
                True,
                cast(Record, custom["sizes"]),
                None,
            )
        )
    elif change == "diagnostic_original":
        original["diagnostics"] = {
            "encoder": diagnostic_fixture(),
            "verified": diagnostic_fixture(),
            "validator_evidence_sha256": "a" * 64,
        }
    elif change.startswith("cross_"):
        cross: Record = {
            "mask_or_checked": True,
            "groups_checked": True,
            "sse_checked": True,
            "passed": True,
            "missing_arms": [],
            "reason": None,
        }
        if change == "cross_null_reason":
            cross.update(mask_or_checked=None, groups_checked=None, sse_checked=None, passed=None)
        elif change == "cross_pass_with_false":
            cross["sse_checked"] = False
        elif change == "cross_pass_with_reason":
            cross["reason"] = "INTEGRITY"
        elif change in ("cross_duplicate_missing", "cross_missing_reason"):
            cross.update(
                mask_or_checked=None,
                groups_checked=None,
                sse_checked=None,
                passed=None,
                missing_arms=["union", "union"] if "duplicate" in change else ["union"],
            )
            if "duplicate" in change:
                cross["reason"] = "NOT_RUN"
        stage["cross_arm_checks"] = cross
    else:
        for key in ("freeze_sha256", "exposure_sha256"):
            report[key] = "a" * 64
        cast(Record, report["provenance"])["hash_reasons"] = {
            "confirmation_inputs_sha256": "PROTOCOL_INVALID",
            "confirmation_audit_seal_sha256": "PROTOCOL_INVALID",
        }
        report["failed_audit"] = {
            "file": "failed-audit.json",
            "sha256": "a" * 64,
            "error_code": "PROTOCOL_INVALID",
        }
        report["confirmation"] = copy.deepcopy(stage)
    with pytest.raises(PilotError):
        write_report(report, tmp_path / "rejected.json", tmp_path / "rejected.html")
    assert not (tmp_path / "rejected.html").exists()


@pytest.mark.parametrize(
    "change",
    [
        "eligible_partition",
        "sse_sum",
        "p_zero_sum",
        "p_clip_sum",
        "counterfactual_missing",
        "counterfactual_excluded",
    ],
)
def test_report_rejects_matching_but_malformed_diagnostics(change: str, tmp_path: Path) -> None:
    report = ready_report(tmp_path)
    arm = cast(list[Record], cast(Record, report["development"])["arms"])[1]
    diagnostic = diagnostic_fixture()
    levels = cast(list[Record], diagnostic["levels"])
    matrix = cast(list[Record], diagnostic["matrices"])[0]
    if change == "eligible_partition":
        matrix.update(protected_count=1, eligible_count=7)
    elif change == "sse_sum":
        matrix["sse"] = 1.0
    elif change == "p_zero_sum":
        diagnostic["eligible_zero_count"] = 1
    elif change == "p_clip_sum":
        diagnostic["clipped_count"] = 1
    elif change == "counterfactual_missing":
        levels[0]["counterfactual_avoided_sse"] = None
    else:
        levels[0].update(
            protected_count=8,
            eligible_count=0,
            counterfactual_excluded_count=8,
            counterfactual_avoided_sse=1.0,
        )
        matrix.update(protected_count=8, eligible_count=0)
        diagnostic["no_eligible_groups"] = 1
        diagnostic["chosen_p_counts"] = {str(p): 0 for p in (2, 3, 5, 7)}
        diagnostic["by_p"] = {
            str(p): {"groups": 0, "eligible_count": 0, "eligible_zero_count": 0, "clipped_count": 0}
            for p in (2, 3, 5, 7)
        }
    arm.update(
        state="running",
        outcome="running",
        diagnostics={
            "encoder": diagnostic,
            "verified": copy.deepcopy(diagnostic),
            "validator_evidence_sha256": "a" * 64,
        },
    )
    with pytest.raises(PilotError):
        write_report(report, tmp_path / "malformed.json", tmp_path / "malformed.html")


def test_valid_diagnostic_exclusions_sse_and_cross_checks(tmp_path: Path) -> None:
    report = ready_report(tmp_path)
    stage = cast(Record, report["development"])
    diagnostic = diagnostic_fixture()
    levels = cast(list[Record], diagnostic["levels"])
    matrix = cast(list[Record], diagnostic["matrices"])[0]
    # One protected contribution has a defined counterfactual; one is excluded.
    levels[0].update(
        protected_count=2,
        eligible_count=6,
        sse=0.25,
        counterfactual_avoided_sse=0.5,
        counterfactual_excluded_count=1,
    )
    matrix.update(protected_count=2, eligible_count=6, sse=0.25)
    cast(Record, cast(Record, diagnostic["by_p"])["2"])["eligible_count"] = 6
    arm = cast(list[Record], stage["arms"])[1]
    arm.update(
        state="running",
        outcome="running",
        diagnostics={
            "encoder": diagnostic,
            "verified": copy.deepcopy(diagnostic),
            "validator_evidence_sha256": "a" * 64,
        },
    )
    cross: Record = {
        "mask_or_checked": True,
        "groups_checked": True,
        "sse_checked": True,
        "passed": True,
        "missing_arms": [],
        "reason": None,
    }
    stage["cross_arm_checks"] = cross
    write_report(report, tmp_path / "valid.json", tmp_path / "valid.html")
    cross.update(
        mask_or_checked=None,
        groups_checked=None,
        sse_checked=None,
        passed=None,
        missing_arms=["fibonacci", "union"],
        reason="NOT_RUN",
    )
    # All contributions at a protected level are excluded: null, never scale1 credit.
    levels[0].update(
        protected_count=8,
        eligible_count=0,
        sse=0.0,
        counterfactual_avoided_sse=None,
        counterfactual_excluded_count=8,
    )
    matrix.update(protected_count=8, eligible_count=0, sse=0.0)
    diagnostic.update(no_eligible_groups=1, chosen_p_counts={str(p): 0 for p in (2, 3, 5, 7)})
    diagnostic["by_p"] = {
        str(p): {"groups": 0, "eligible_count": 0, "eligible_zero_count": 0, "clipped_count": 0}
        for p in (2, 3, 5, 7)
    }
    cast(Record, arm["diagnostics"])["verified"] = copy.deepcopy(diagnostic)
    write_report(report, tmp_path / "excluded.json", tmp_path / "excluded.html")


def test_static_report_heading_focus_error_order_and_numeric_parity(tmp_path: Path) -> None:
    report = ready_report(tmp_path)
    stage = cast(Record, report["development"])
    original_arc = cast(Record, cast(list[Record], stage["arms"])[0]["arc"])
    original_arc.update(acc=0.0, correct_count=0)
    arm = cast(list[Record], stage["arms"])[1]
    arm.update(
        state="invalid",
        error_code="INTEGRITY",
        error_summary="INTEGRITY PilotError validation indices=18446744073709551615",
    )
    arm.update(
        decide_outcome(
            "development",
            "prime",
            "invalid",
            "INTEGRITY",
            False,
            True,
            cast(Record, arm["sizes"]),
            None,
        )
    )
    write_report(report, tmp_path / "parity.json", tmp_path / "parity.html")
    saved = cast(Record, json.loads((tmp_path / "parity.json").read_text(encoding="utf-8")))
    raw = (tmp_path / "parity.html").read_text(encoding="utf-8")
    dom = DOM()
    dom.feed(raw)
    headings = [int(tag[1]) for tag, _ in dom.tags if tag in ("h1", "h2", "h3", "h4", "h5", "h6")]
    assert headings[0] == 1 and all(
        b <= a + 1 for a, b in zip(headings, headings[1:], strict=False)
    )
    assert raw.index("Visible errors") < raw.index("<table")
    assert ":focus-visible{outline:3px solid" in raw
    assert "overflow-wrap:anywhere" in raw and "overflow:auto" in raw
    assert not any(tag in ("script", "link", "iframe") for tag, _ in dom.tags)
    saved_original = cast(list[Record], cast(Record, saved["development"])["arms"])[0]
    assert "<td>35</td><td>+0 bytes / 0.0000% reduction</td><td>n/a</td><td>2.7183</td>" in raw
    assert "<td>100.000% / n/a delta / n/a bounds</td><td>— baseline</td>" in raw
    assert cast(Record, saved_original["wikitext"])["ppl"] == 2.718281828459045
    assert "Raw ARC accuracy: 0.000%" in raw
    assert all(attrs.get("scope") in ("row", "col") for tag, attrs in dom.tags if tag == "th")
    assert sum(tag == "caption" for tag, _ in dom.tags) == 2
    assert "Absolute PPL" in dom.text and "PPL ratio / bootstrap sensitivity interval" in dom.text
    saved_custom = cast(list[Record], cast(Record, saved["development"])["arms"])[1]
    custom_size = cast(Record, saved_custom["sizes"])
    reduction = cast(int, custom_size["reduction_bytes"])
    percentage = cast(float, custom_size["reduction_pct"])
    assert (
        f"<td>{custom_size['complete_bytes']}</td><td>{reduction:+d} bytes / {percentage:.4f}% increase</td>"
        in raw
    )
    for stage_name in ("development", "confirmation"):
        references = f"{stage_name}-ppl_bootstrap_sensitivity_interval {stage_name}-arc_cp_union_bound_independence"
        assert f'<table aria-describedby="{references}"><caption id="{stage_name}-caption">' in raw
        assert f'aria-labelledby="{stage_name}-caption" aria-describedby="{references}"' in raw
    assert "! invalid" in raw and "○ not run" in raw and "✓ complete" in raw


@pytest.mark.parametrize(
    "change",
    [
        "traversal",
        "absolute",
        "backslash",
        "extra_declaration",
        "extra_disk",
        "authority_dtype",
        "authority_bool",
        "authority_shape",
        "authority_unknown",
        "authority_uint64",
    ],
)
def test_size_paths_and_authority_schema_boundaries(change: str, tmp_path: Path) -> None:
    original, dirs, files, declarations, source = size_fixture(tmp_path)
    if change.startswith("authority_"):
        tensor = cast(list[Record], source["tensors"])[0]
        if change == "authority_dtype":
            tensor["dtype"] = "F32"
        elif change == "authority_bool":
            tensor["target"] = 1
        elif change == "authority_shape":
            tensor["shape"] = [2, 3]
        elif change == "authority_unknown":
            tensor["unknown"] = 0
        else:
            tensor["numel"] = 2**64
        with pytest.raises(PilotError):
            build_sizes(original, dirs, files, declarations, source)
    else:
        inventory = cast(list[Record], declarations["prime"]["package_files"])
        if change == "extra_declaration":
            inventory.append({"path": "extra", "nbytes": 0, "sha256": "a" * 64})
        elif change == "extra_disk":
            (dirs["prime"] / "extra").write_bytes(b"x")
        else:
            inventory[0]["path"] = {
                "traversal": "../payload.bin",
                "absolute": "C:/payload.bin",
                "backslash": "nested\\payload.bin",
            }[change]
        result = build_sizes(original, dirs, files, declarations, source)
        assert result["prime"]["verification_state"] == "invalid"
        assert result["union"]["verification_state"] == "verified"


def test_size_hardlinks_count_physical_files_independently(tmp_path: Path) -> None:
    import os

    original, dirs, files, declarations, source = size_fixture(tmp_path)
    for name in ("prime", "fibonacci", "union"):
        destination = dirs[name] / "decoder.py"
        destination.unlink()
        os.link(original / "config.json", destination)
    result = build_sizes(original, dirs, files, declarations, source)
    # Seven originals each contain five bytes. Each custom separately includes
    # five payload + five untouched + fourteen manifest + copied inventory bytes,
    # five decoder, and six five-byte assets; hardlinks never erase counted bytes.
    inventory_bytes = len((dirs["prime"] / "source-inventory.json").read_bytes())
    expected_checkpoint = 5 + 5 + 14 + inventory_bytes
    for name in ("prime", "fibonacci", "union"):
        size = result[name]
        assert size["complete_bytes"] == expected_checkpoint + 5 + 30
        assert size["checkpoint_bytes"] == expected_checkpoint
        assert size["reduction_bytes"] == 35 - expected_checkpoint - 35
        assert size["reduction_pct"] == -100 * expected_checkpoint / 35
        assert size["effective_target_bits"] == 7.0
        assert size["package_bits"] == expected_checkpoint + 35


@pytest.mark.parametrize("kind", ["symlink", "junction"])
def test_size_symlink_and_junction_rejected_where_supported(kind: str, tmp_path: Path) -> None:
    import os
    import subprocess

    original, dirs, files, declarations, source = size_fixture(tmp_path)
    if kind == "symlink":
        target = dirs["prime"] / "payload.bin"
        target.unlink()
        try:
            target.symlink_to(dirs["union"] / "payload.bin")
        except OSError as error:
            target.write_bytes(b"asset")
            pytest.skip(f"symlink unavailable: {error.winerror}")
    elif os.name == "nt":
        junction = tmp_path / "junction"
        # Create-only cmd builtin, with literal fixture paths; no delete/move crosses shells.
        completed = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(junction), str(dirs["prime"])],
            capture_output=True,
            check=False,
        )
        if completed.returncode:
            pytest.skip("junction unavailable")
        dirs["prime"] = junction
    else:
        pytest.skip("Windows junction fixture")
    result = build_sizes(original, dirs, files, declarations, source)
    assert result["prime"]["verification_state"] == "invalid"


@pytest.mark.parametrize(
    "change",
    [
        "counterfactual_empty",
        "sse_empty",
        "unhashable_caveat",
        "unhashable_path",
        "source_schema_bool",
        "arm_size_kind",
    ],
)
def test_report_strict_scalar_boundaries(change: str, tmp_path: Path) -> None:
    report = ready_report(tmp_path)
    stage = cast(Record, report["development"])
    original, arm = cast(list[Record], stage["arms"])[0:2]
    if change == "source_schema_bool":
        (tmp_path / "second").mkdir()
        path, directories, files, declarations, source = size_fixture(tmp_path / "second")
        source["schema_version"] = True
        with pytest.raises(PilotError):
            build_sizes(path, directories, files, declarations, source)
        return
    if change == "unhashable_caveat":
        cast(list[Record], report["caveats"])[0]["id"] = {}
    elif change == "unhashable_path":
        cast(list[Record], cast(Record, original["sizes"])["verified_files"])[0]["path"] = []
    elif change == "arm_size_kind":
        arm["sizes"] = copy.deepcopy(original["sizes"])
    else:
        diagnostic = diagnostic_fixture()
        level = cast(list[Record], diagnostic["levels"])[127]
        if change == "counterfactual_empty":
            level["counterfactual_avoided_sse"] = 1.0
        else:
            level["sse"] = 1.0
            cast(list[Record], diagnostic["matrices"])[0]["sse"] = 1.0
        arm.update(
            state="running",
            outcome="running",
            diagnostics={
                "encoder": diagnostic,
                "verified": copy.deepcopy(diagnostic),
                "validator_evidence_sha256": "a" * 64,
            },
        )
    with pytest.raises(PilotError):
        write_report(report, tmp_path / "strict.json", tmp_path / "strict.html")


def test_report_rejects_derived_diagnostic_overflow(tmp_path: Path) -> None:
    report = ready_report(tmp_path)
    arm = cast(list[Record], cast(Record, report["development"])["arms"])[1]
    diagnostic = diagnostic_fixture()
    levels = cast(list[Record], diagnostic["levels"])
    for level in levels[:2]:
        level.update(source_count=4, eligible_count=4, sse=1e308)
    cast(list[Record], diagnostic["matrices"])[0]["sse"] = 1e308
    arm.update(
        state="running",
        outcome="running",
        diagnostics={
            "encoder": diagnostic,
            "verified": copy.deepcopy(diagnostic),
            "validator_evidence_sha256": "a" * 64,
        },
    )
    with pytest.raises(PilotError):
        write_report(report, tmp_path / "overflow.json", tmp_path / "overflow.html")


@pytest.mark.parametrize("change", ["n", "gain_delta", "ppl_ratio", "bootstrap_blocks"])
def test_report_rejects_comparison_scalar_contradiction(change: str, tmp_path: Path) -> None:
    report = ready_report(tmp_path)
    stage = cast(Record, report["development"])
    arm = cast(list[Record], stage["arms"])[1]
    comp: Record = {
        "ppl_ratio": 1.0,
        "ppl_interval": [1.0, 1.0],
        "arc_delta_pp": 0.0,
        "arc_bounds_pp": [-1.0, 1.0],
        "g": 0,
        "l": 0,
        "n": 1,
        "bootstrap_blocks": 1,
        "bootstrap_seed": 2129,
    }
    comp[
        {
            "n": "n",
            "gain_delta": "arc_delta_pp",
            "ppl_ratio": "ppl_ratio",
            "bootstrap_blocks": "bootstrap_blocks",
        }[change]
    ] = 2
    wiki, arc = score_fixture()
    arm.update(state="complete", diagnostics=diagnostic_evidence(), wikitext=wiki, arc=arc, comparison=comp)
    arm.update(
        decide_outcome(
            "development", "prime", "complete", None, False, True, cast(Record, arm["sizes"]), comp
        )
    )
    with pytest.raises(PilotError):
        write_report(report, tmp_path / "contradiction.json", tmp_path / "contradiction.html")


@pytest.mark.parametrize("section", ["wikitext", "arc"])
def test_complete_custom_requires_metrics_without_baseline(section: str, tmp_path: Path) -> None:
    report = ready_report(tmp_path)
    stage = cast(Record, report["development"])
    original, custom = cast(list[Record], stage["arms"])[0:2]
    original.update(state="not_run", wikitext=None, arc=None, outcome="not run")
    stage["baseline_available"] = False
    wiki, arc = score_fixture()
    custom.update(
        state="complete",
        error_code="BASELINE_UNAVAILABLE",
        error_summary="BASELINE_UNAVAILABLE PilotError comparison",
        diagnostics=diagnostic_evidence(),
        wikitext=wiki,
        arc=arc,
    )
    custom[section] = None
    custom.update(
        decide_outcome(
            "development",
            "prime",
            "complete",
            "BASELINE_UNAVAILABLE",
            False,
            False,
            cast(Record, custom["sizes"]),
            None,
        )
    )
    with pytest.raises(PilotError):
        write_report(report, tmp_path / "missing.json", tmp_path / "missing.html")


def test_near_limit_report_displays_raw_reason_values(tmp_path: Path) -> None:
    import math

    report = ready_report(tmp_path)
    stage = cast(Record, report["development"])
    original, custom = cast(list[Record], stage["arms"])[0:2]
    original_arc = cast(Record, original["arc"])
    original_arc.update(
        n=100, choices_total=300, choice_counts=[3] * 100, correct_count=100, correct_norm_count=100
    )
    wiki, arc = score_fixture()
    mean = 1.0 + math.log(1.0500000000001)
    ratio = math.exp(mean - 1.0)
    wiki.update(mean_nll=mean, total_nll=3 * mean, ppl=math.exp(mean))
    arc.update(
        n=100,
        choices_total=300,
        choice_counts=[3] * 100,
        correct_count=98,
        correct_norm_count=98,
        acc=0.98,
        acc_norm=0.98,
    )
    # Synthetic saved bounds isolate display behavior, not CP scientific evidence.
    comp: Record = {
        "ppl_ratio": ratio,
        "ppl_interval": [1.0, ratio],
        "arc_delta_pp": -2.0,
        "arc_bounds_pp": [-2.0000000001, 1.0],
        "g": 0,
        "l": 2,
        "n": 100,
        "bootstrap_blocks": 1,
        "bootstrap_seed": 2129,
    }
    custom.update(state="complete", diagnostics=diagnostic_evidence(), wikitext=wiki, arc=arc, comparison=comp)
    custom.update(
        decide_outcome(
            "development",
            "prime",
            "complete",
            None,
            False,
            True,
            cast(Record, custom["sizes"]),
            comp,
        )
    )
    write_report(report, tmp_path / "boundary.json", tmp_path / "boundary.html")
    raw = (tmp_path / "boundary.html").read_text(encoding="utf-8")
    dom = DOM()
    dom.feed(raw)
    visible = " ".join(dom.text)
    assert "1.0500 / [1.0000, 1.0500]" in visible
    assert f"PPL_POINT: {ratio!r} > 1.05" in visible
    assert f"PPL_UPPER: {ratio!r} > 1.05" in visible
    assert "ARC_LOWER: -2.0000000001 < -2" in visible
    assert "SIZE_NOT_REDUCED:" in visible and "development only" in visible


def diagnostic_evidence() -> Record:
    # Complete synthetic saved diagnostics, with a hash of the synthetic evidence bytes.
    verified = diagnostic_fixture()
    evidence = json.dumps(verified, sort_keys=True, allow_nan=False).encode("utf-8")
    return {
        "encoder": copy.deepcopy(verified),
        "verified": verified,
        "validator_evidence_sha256": hashlib.sha256(evidence).hexdigest(),
    }


def completed_custom_report(tmp_path: Path, baseline_available: bool) -> Record:
    report = ready_report(tmp_path)
    stage = cast(Record, report["development"])
    original, custom = cast(list[Record], stage["arms"])[0:2]
    if not baseline_available:
        original.update(
            state="invalid",
            error_code="RESOURCE_CAP",
            error_summary="RESOURCE_CAP PilotError worker",
            wikitext=None,
            arc=None,
        )
        original.update(
            decide_outcome(
                "development", "original", "invalid", "RESOURCE_CAP", False, False,
                cast(Record, original["sizes"]), None,
            )
        )
        stage.update(baseline_available=False, reason="BASELINE_UNAVAILABLE")
    # Synthetic saved bounds exercise report lifecycle validation, not CP evidence.
    comp: Record | None = {
        "ppl_ratio": 1.0,
        "ppl_interval": [1.0, 1.0],
        "arc_delta_pp": 0.0,
        "arc_bounds_pp": [-1.0, 1.0],
        "g": 0,
        "l": 0,
        "n": 1,
        "bootstrap_blocks": 1,
        "bootstrap_seed": 2129,
    } if baseline_available else None
    error = None if baseline_available else "BASELINE_UNAVAILABLE"
    wiki, arc = score_fixture()
    custom.update(
        state="complete", error_code=error,
        error_summary=None if error is None else "BASELINE_UNAVAILABLE PilotError comparison",
        wikitext=wiki, arc=arc, comparison=comp,
    )
    custom.update(
        decide_outcome(
            "development", "prime", "complete", error, False, baseline_available,
            cast(Record, custom["sizes"]), comp,
        )
    )
    return report


def test_no_clipping_diagnostics_survive_saved_json_html(tmp_path: Path) -> None:
    report = ready_report(tmp_path)
    custom = cast(list[Record], cast(Record, report["development"])["arms"])[1]
    custom.update(state="running", outcome="running", diagnostics=diagnostic_evidence())
    write_report(report, tmp_path / "no-clipping.json", tmp_path / "no-clipping.html")
    saved = cast(Record, json.loads((tmp_path / "no-clipping.json").read_text(encoding="utf-8")))
    arm = cast(list[Record], cast(Record, saved["development"])["arms"])[1]
    data = cast(Record, arm["diagnostics"])
    for side in ("encoder", "verified"):
        assert cast(Record, data[side])["clipped_count"] == 0
        assert cast(Record, data[side])["max_clipped_ratio"] is None
    raw = (tmp_path / "no-clipping.html").read_text(encoding="utf-8")
    assert raw.count("&quot;max_clipped_ratio&quot;: null") == 2


@pytest.mark.parametrize(
    ("clipped_count", "ratio"),
    [(0, 0.0), (0, True), (1, None), (1, False), (1, "4.0"),
     (1, -1.0), (1, float("inf")), (1, float("nan"))],
)
def test_clipped_ratio_requires_matching_null_or_finite_number(
    clipped_count: int, ratio: object, tmp_path: Path,
) -> None:
    report = ready_report(tmp_path)
    arm = cast(list[Record], cast(Record, report["development"])["arms"])[1]
    diagnostic = diagnostic_fixture()
    diagnostic.update(clipped_count=clipped_count, max_clipped_ratio=ratio)
    cast(Record, cast(Record, diagnostic["by_p"])["2"])["clipped_count"] = clipped_count
    arm.update(
        state="running", outcome="running",
        diagnostics={"encoder": diagnostic, "verified": copy.deepcopy(diagnostic),
                     "validator_evidence_sha256": "a" * 64},
    )
    with pytest.raises(PilotError):
        write_report(report, tmp_path / "bad-ratio.json", tmp_path / "bad-ratio.html")


@pytest.mark.parametrize("baseline_available", [False, True])
def test_complete_custom_requires_diagnostics(
    baseline_available: bool, tmp_path: Path,
) -> None:
    report = completed_custom_report(tmp_path, baseline_available)
    custom = cast(list[Record], cast(Record, report["development"])["arms"])[1]
    assert custom["diagnostics"] is None
    with pytest.raises(PilotError):
        write_report(report, tmp_path / "omitted.json", tmp_path / "omitted.html")


@pytest.mark.parametrize("baseline_available", [False, True])
def test_complete_custom_retains_valid_diagnostics(
    baseline_available: bool, tmp_path: Path,
) -> None:
    report = completed_custom_report(tmp_path, baseline_available)
    custom = cast(list[Record], cast(Record, report["development"])["arms"])[1]
    custom["diagnostics"] = diagnostic_evidence()
    write_report(report, tmp_path / "validated.json", tmp_path / "validated.html")
    saved = cast(Record, json.loads((tmp_path / "validated.json").read_text(encoding="utf-8")))
    arm = cast(list[Record], cast(Record, saved["development"])["arms"])[1]
    assert arm["state"] == "complete" and arm["diagnostics"] == custom["diagnostics"]
    assert arm["comparison"] is None if not baseline_available else arm["comparison"] is not None


@pytest.mark.parametrize("validated", [False, True])
def test_failed_custom_keeps_diagnostic_validation_status(
    validated: bool, tmp_path: Path,
) -> None:
    report = ready_report(tmp_path)
    custom = cast(list[Record], cast(Record, report["development"])["arms"])[1]
    custom.update(
        state="invalid", error_code="INTEGRITY",
        error_summary="INTEGRITY PilotError wikitext" if validated else "INTEGRITY PilotError validation",
        diagnostics=diagnostic_evidence() if validated else None,
    )
    custom.update(
        decide_outcome(
            "development", "prime", "invalid", "INTEGRITY", False, True,
            cast(Record, custom["sizes"]), None,
        )
    )
    write_report(report, tmp_path / "failed-custom.json", tmp_path / "failed-custom.html")
    saved = cast(Record, json.loads((tmp_path / "failed-custom.json").read_text(encoding="utf-8")))
    arm = cast(list[Record], cast(Record, saved["development"])["arms"])[1]
    assert arm["diagnostics"] == custom["diagnostics"]


@pytest.mark.parametrize("ratio", [4, 4.0])
def test_clipping_diagnostics_survive_saved_json_html(ratio: int | float, tmp_path: Path) -> None:
    report = ready_report(tmp_path)
    custom = cast(list[Record], cast(Record, report["development"])["arms"])[1]
    diagnostic = diagnostic_fixture()
    diagnostic.update(clipped_count=1, max_clipped_ratio=ratio)
    cast(Record, cast(Record, diagnostic["by_p"])["2"])["clipped_count"] = 1
    # Saved synthetic diagnostics test field semantics; no encoder/scorer result is claimed.
    custom.update(
        state="running", outcome="running",
        diagnostics={"encoder": diagnostic, "verified": copy.deepcopy(diagnostic),
                     "validator_evidence_sha256": "a" * 64},
    )
    write_report(report, tmp_path / "clipping.json", tmp_path / "clipping.html")
    saved = cast(Record, json.loads((tmp_path / "clipping.json").read_text(encoding="utf-8")))
    arm = cast(list[Record], cast(Record, saved["development"])["arms"])[1]
    data = cast(Record, arm["diagnostics"])
    assert cast(Record, data["verified"])["max_clipped_ratio"] == 4
    assert "&quot;max_clipped_ratio&quot;: 4" in (tmp_path / "clipping.html").read_text(encoding="utf-8")


# Exact toy encoder/independent-validator snapshots from integration repair I01.
# All 128 level records are retained: only the identical empty rows are expanded.
# Fixed canonical SHA256 values anchor each expansion to the retained producer JSON.
# No Phase1 module is imported by these report compatibility tests.

_PRODUCER_SNAPSHOTS: dict[str, Record] = {'zero_full-prime': {'groups': 1,
                     'all_zero_groups': 1,
                     'all_eligible_zero_groups': 1,
                     'no_eligible_groups': 0,
                     'max_level_protected_groups': 0,
                     'scale_tie_groups': 0,
                     'clipped_count': 0,
                     'clipped_max_count': 0,
                     'eligible_zero_count': 128,
                     'new_zero_count': 0,
                     'negative_zero_to_positive_count': 0,
                     'max_clipped_ratio': None,
                     'chosen_p_counts': {'2': 0, '3': 0, '5': 0, '7': 0},
                     'by_p': {'2': {'groups': 0,
                                    'eligible_count': 0,
                                    'eligible_zero_count': 0,
                                    'clipped_count': 0},
                              '3': {'groups': 0,
                                    'eligible_count': 0,
                                    'eligible_zero_count': 0,
                                    'clipped_count': 0},
                              '5': {'groups': 0,
                                    'eligible_count': 0,
                                    'eligible_zero_count': 0,
                                    'clipped_count': 0},
                              '7': {'groups': 0,
                                    'eligible_count': 0,
                                    'eligible_zero_count': 0,
                                    'clipped_count': 0}},
                     'matrices': [{'name': 'model.layers.0.self_attn.q_proj.weight',
                                   'source_count': 128,
                                   'protected_count': 0,
                                   'eligible_count': 128,
                                   'sse': 0.0,
                                   'relative_frobenius_error': None,
                                   'relative_frobenius_reason': 'ZERO_DENOMINATOR'}],
                     'nonempty_levels': [{'level': 0,
                                          'source_count': 128,
                                          'protected_count': 0,
                                          'eligible_count': 128,
                                          'sse': 0.0,
                                          'counterfactual_avoided_sse': 0.0,
                                          'counterfactual_excluded_count': 0}]},
 'signed_zero_full-prime': {'groups': 1,
                            'all_zero_groups': 1,
                            'all_eligible_zero_groups': 1,
                            'no_eligible_groups': 0,
                            'max_level_protected_groups': 0,
                            'scale_tie_groups': 0,
                            'clipped_count': 0,
                            'clipped_max_count': 0,
                            'eligible_zero_count': 128,
                            'new_zero_count': 0,
                            'negative_zero_to_positive_count': 64,
                            'max_clipped_ratio': None,
                            'chosen_p_counts': {'2': 0, '3': 0, '5': 0, '7': 0},
                            'by_p': {'2': {'groups': 0,
                                           'eligible_count': 0,
                                           'eligible_zero_count': 0,
                                           'clipped_count': 0},
                                     '3': {'groups': 0,
                                           'eligible_count': 0,
                                           'eligible_zero_count': 0,
                                           'clipped_count': 0},
                                     '5': {'groups': 0,
                                           'eligible_count': 0,
                                           'eligible_zero_count': 0,
                                           'clipped_count': 0},
                                     '7': {'groups': 0,
                                           'eligible_count': 0,
                                           'eligible_zero_count': 0,
                                           'clipped_count': 0}},
                            'matrices': [{'name': 'model.layers.0.self_attn.q_proj.weight',
                                          'source_count': 128,
                                          'protected_count': 0,
                                          'eligible_count': 128,
                                          'sse': 0.0,
                                          'relative_frobenius_error': None,
                                          'relative_frobenius_reason': 'ZERO_DENOMINATOR'}],
                            'nonempty_levels': [{'level': 0,
                                                 'source_count': 128,
                                                 'protected_count': 0,
                                                 'eligible_count': 128,
                                                 'sse': 0.0,
                                                 'counterfactual_avoided_sse': 0.0,
                                                 'counterfactual_excluded_count': 0}]},
 'zero_short_tail-prime': {'groups': 1,
                           'all_zero_groups': 1,
                           'all_eligible_zero_groups': 1,
                           'no_eligible_groups': 0,
                           'max_level_protected_groups': 0,
                           'scale_tie_groups': 0,
                           'clipped_count': 0,
                           'clipped_max_count': 0,
                           'eligible_zero_count': 3,
                           'new_zero_count': 0,
                           'negative_zero_to_positive_count': 1,
                           'max_clipped_ratio': None,
                           'chosen_p_counts': {'2': 0, '3': 0, '5': 0, '7': 0},
                           'by_p': {'2': {'groups': 0,
                                          'eligible_count': 0,
                                          'eligible_zero_count': 0,
                                          'clipped_count': 0},
                                    '3': {'groups': 0,
                                          'eligible_count': 0,
                                          'eligible_zero_count': 0,
                                          'clipped_count': 0},
                                    '5': {'groups': 0,
                                          'eligible_count': 0,
                                          'eligible_zero_count': 0,
                                          'clipped_count': 0},
                                    '7': {'groups': 0,
                                          'eligible_count': 0,
                                          'eligible_zero_count': 0,
                                          'clipped_count': 0}},
                           'matrices': [{'name': 'model.layers.0.self_attn.q_proj.weight',
                                         'source_count': 3,
                                         'protected_count': 0,
                                         'eligible_count': 3,
                                         'sse': 0.0,
                                         'relative_frobenius_error': None,
                                         'relative_frobenius_reason': 'ZERO_DENOMINATOR'}],
                           'nonempty_levels': [{'level': 0,
                                                'source_count': 3,
                                                'protected_count': 0,
                                                'eligible_count': 3,
                                                'sse': 0.0,
                                                'counterfactual_avoided_sse': 0.0,
                                                'counterfactual_excluded_count': 0}]},
 'zero_single-prime': {'groups': 1,
                       'all_zero_groups': 1,
                       'all_eligible_zero_groups': 1,
                       'no_eligible_groups': 0,
                       'max_level_protected_groups': 0,
                       'scale_tie_groups': 0,
                       'clipped_count': 0,
                       'clipped_max_count': 0,
                       'eligible_zero_count': 1,
                       'new_zero_count': 0,
                       'negative_zero_to_positive_count': 1,
                       'max_clipped_ratio': None,
                       'chosen_p_counts': {'2': 0, '3': 0, '5': 0, '7': 0},
                       'by_p': {'2': {'groups': 0,
                                      'eligible_count': 0,
                                      'eligible_zero_count': 0,
                                      'clipped_count': 0},
                                '3': {'groups': 0,
                                      'eligible_count': 0,
                                      'eligible_zero_count': 0,
                                      'clipped_count': 0},
                                '5': {'groups': 0,
                                      'eligible_count': 0,
                                      'eligible_zero_count': 0,
                                      'clipped_count': 0},
                                '7': {'groups': 0,
                                      'eligible_count': 0,
                                      'eligible_zero_count': 0,
                                      'clipped_count': 0}},
                       'matrices': [{'name': 'model.layers.0.self_attn.q_proj.weight',
                                     'source_count': 1,
                                     'protected_count': 0,
                                     'eligible_count': 1,
                                     'sse': 0.0,
                                     'relative_frobenius_error': None,
                                     'relative_frobenius_reason': 'ZERO_DENOMINATOR'}],
                       'nonempty_levels': [{'level': 0,
                                            'source_count': 1,
                                            'protected_count': 0,
                                            'eligible_count': 1,
                                            'sse': 0.0,
                                            'counterfactual_avoided_sse': 0.0,
                                            'counterfactual_excluded_count': 0}]},
 'zero_full_and_tail-prime': {'groups': 2,
                              'all_zero_groups': 2,
                              'all_eligible_zero_groups': 2,
                              'no_eligible_groups': 0,
                              'max_level_protected_groups': 0,
                              'scale_tie_groups': 0,
                              'clipped_count': 0,
                              'clipped_max_count': 0,
                              'eligible_zero_count': 131,
                              'new_zero_count': 0,
                              'negative_zero_to_positive_count': 1,
                              'max_clipped_ratio': None,
                              'chosen_p_counts': {'2': 0, '3': 0, '5': 0, '7': 0},
                              'by_p': {'2': {'groups': 0,
                                             'eligible_count': 0,
                                             'eligible_zero_count': 0,
                                             'clipped_count': 0},
                                       '3': {'groups': 0,
                                             'eligible_count': 0,
                                             'eligible_zero_count': 0,
                                             'clipped_count': 0},
                                       '5': {'groups': 0,
                                             'eligible_count': 0,
                                             'eligible_zero_count': 0,
                                             'clipped_count': 0},
                                       '7': {'groups': 0,
                                             'eligible_count': 0,
                                             'eligible_zero_count': 0,
                                             'clipped_count': 0}},
                              'matrices': [{'name': 'model.layers.0.self_attn.q_proj.weight',
                                            'source_count': 131,
                                            'protected_count': 0,
                                            'eligible_count': 131,
                                            'sse': 0.0,
                                            'relative_frobenius_error': None,
                                            'relative_frobenius_reason': 'ZERO_DENOMINATOR'}],
                              'nonempty_levels': [{'level': 0,
                                                   'source_count': 131,
                                                   'protected_count': 0,
                                                   'eligible_count': 131,
                                                   'sse': 0.0,
                                                   'counterfactual_avoided_sse': 0.0,
                                                   'counterfactual_excluded_count': 0}]},
 'mixed_full-prime': {'groups': 2,
                      'all_zero_groups': 1,
                      'all_eligible_zero_groups': 1,
                      'no_eligible_groups': 0,
                      'max_level_protected_groups': 1,
                      'scale_tie_groups': 0,
                      'clipped_count': 0,
                      'clipped_max_count': 0,
                      'eligible_zero_count': 192,
                      'new_zero_count': 0,
                      'negative_zero_to_positive_count': 32,
                      'max_clipped_ratio': None,
                      'chosen_p_counts': {'2': 1, '3': 0, '5': 0, '7': 0},
                      'by_p': {'2': {'groups': 1,
                                     'eligible_count': 96,
                                     'eligible_zero_count': 64,
                                     'clipped_count': 0},
                               '3': {'groups': 0,
                                     'eligible_count': 0,
                                     'eligible_zero_count': 0,
                                     'clipped_count': 0},
                               '5': {'groups': 0,
                                     'eligible_count': 0,
                                     'eligible_zero_count': 0,
                                     'clipped_count': 0},
                               '7': {'groups': 0,
                                     'eligible_count': 0,
                                     'eligible_zero_count': 0,
                                     'clipped_count': 0}},
                      'matrices': [{'name': 'model.layers.0.self_attn.q_proj.weight',
                                    'source_count': 256,
                                    'protected_count': 32,
                                    'eligible_count': 224,
                                    'sse': 0.0,
                                    'relative_frobenius_error': 0.0,
                                    'relative_frobenius_reason': None}],
                      'nonempty_levels': [{'level': 0,
                                           'source_count': 192,
                                           'protected_count': 0,
                                           'eligible_count': 192,
                                           'sse': 0.0,
                                           'counterfactual_avoided_sse': 0.0,
                                           'counterfactual_excluded_count': 0},
                                          {'level': 64,
                                           'source_count': 32,
                                           'protected_count': 0,
                                           'eligible_count': 32,
                                           'sse': 0.0,
                                           'counterfactual_avoided_sse': 0.0,
                                           'counterfactual_excluded_count': 0},
                                          {'level': 127,
                                           'source_count': 32,
                                           'protected_count': 32,
                                           'eligible_count': 0,
                                           'sse': 0.0,
                                           'counterfactual_avoided_sse': 0.0,
                                           'counterfactual_excluded_count': 0}]},
 'mixed_full-fibonacci': {'groups': 2,
                          'all_zero_groups': 1,
                          'all_eligible_zero_groups': 1,
                          'no_eligible_groups': 0,
                          'max_level_protected_groups': 0,
                          'scale_tie_groups': 0,
                          'clipped_count': 0,
                          'clipped_max_count': 0,
                          'eligible_zero_count': 192,
                          'new_zero_count': 0,
                          'negative_zero_to_positive_count': 32,
                          'max_clipped_ratio': None,
                          'chosen_p_counts': {'2': 1, '3': 0, '5': 0, '7': 0},
                          'by_p': {'2': {'groups': 1,
                                         'eligible_count': 128,
                                         'eligible_zero_count': 64,
                                         'clipped_count': 0},
                                   '3': {'groups': 0,
                                         'eligible_count': 0,
                                         'eligible_zero_count': 0,
                                         'clipped_count': 0},
                                   '5': {'groups': 0,
                                         'eligible_count': 0,
                                         'eligible_zero_count': 0,
                                         'clipped_count': 0},
                                   '7': {'groups': 0,
                                         'eligible_count': 0,
                                         'eligible_zero_count': 0,
                                         'clipped_count': 0}},
                          'matrices': [{'name': 'model.layers.0.self_attn.q_proj.weight',
                                        'source_count': 256,
                                        'protected_count': 0,
                                        'eligible_count': 256,
                                        'sse': 0.0,
                                        'relative_frobenius_error': 0.0,
                                        'relative_frobenius_reason': None}],
                          'nonempty_levels': [{'level': 0,
                                               'source_count': 192,
                                               'protected_count': 0,
                                               'eligible_count': 192,
                                               'sse': 0.0,
                                               'counterfactual_avoided_sse': 0.0,
                                               'counterfactual_excluded_count': 0},
                                              {'level': 64,
                                               'source_count': 32,
                                               'protected_count': 0,
                                               'eligible_count': 32,
                                               'sse': 0.0,
                                               'counterfactual_avoided_sse': 0.0,
                                               'counterfactual_excluded_count': 0},
                                              {'level': 127,
                                               'source_count': 32,
                                               'protected_count': 0,
                                               'eligible_count': 32,
                                               'sse': 0.0,
                                               'counterfactual_avoided_sse': 0.0,
                                               'counterfactual_excluded_count': 0}]},
 'mixed_zero_tail-prime': {'groups': 2,
                           'all_zero_groups': 1,
                           'all_eligible_zero_groups': 1,
                           'no_eligible_groups': 0,
                           'max_level_protected_groups': 1,
                           'scale_tie_groups': 0,
                           'clipped_count': 0,
                           'clipped_max_count': 0,
                           'eligible_zero_count': 3,
                           'new_zero_count': 0,
                           'negative_zero_to_positive_count': 1,
                           'max_clipped_ratio': None,
                           'chosen_p_counts': {'2': 1, '3': 0, '5': 0, '7': 0},
                           'by_p': {'2': {'groups': 1,
                                          'eligible_count': 64,
                                          'eligible_zero_count': 0,
                                          'clipped_count': 0},
                                    '3': {'groups': 0,
                                          'eligible_count': 0,
                                          'eligible_zero_count': 0,
                                          'clipped_count': 0},
                                    '5': {'groups': 0,
                                          'eligible_count': 0,
                                          'eligible_zero_count': 0,
                                          'clipped_count': 0},
                                    '7': {'groups': 0,
                                          'eligible_count': 0,
                                          'eligible_zero_count': 0,
                                          'clipped_count': 0}},
                           'matrices': [{'name': 'model.layers.0.self_attn.q_proj.weight',
                                         'source_count': 131,
                                         'protected_count': 64,
                                         'eligible_count': 67,
                                         'sse': 0.0,
                                         'relative_frobenius_error': 0.0,
                                         'relative_frobenius_reason': None}],
                           'nonempty_levels': [{'level': 0,
                                                'source_count': 3,
                                                'protected_count': 0,
                                                'eligible_count': 3,
                                                'sse': 0.0,
                                                'counterfactual_avoided_sse': 0.0,
                                                'counterfactual_excluded_count': 0},
                                               {'level': 64,
                                                'source_count': 64,
                                                'protected_count': 0,
                                                'eligible_count': 64,
                                                'sse': 0.0,
                                                'counterfactual_avoided_sse': 0.0,
                                                'counterfactual_excluded_count': 0},
                                               {'level': 127,
                                                'source_count': 64,
                                                'protected_count': 64,
                                                'eligible_count': 0,
                                                'sse': 0.0,
                                                'counterfactual_avoided_sse': 0.0,
                                                'counterfactual_excluded_count': 0}]},
 'mixed_zero_tail-fibonacci': {'groups': 2,
                               'all_zero_groups': 1,
                               'all_eligible_zero_groups': 1,
                               'no_eligible_groups': 0,
                               'max_level_protected_groups': 0,
                               'scale_tie_groups': 0,
                               'clipped_count': 0,
                               'clipped_max_count': 0,
                               'eligible_zero_count': 3,
                               'new_zero_count': 0,
                               'negative_zero_to_positive_count': 1,
                               'max_clipped_ratio': None,
                               'chosen_p_counts': {'2': 1, '3': 0, '5': 0, '7': 0},
                               'by_p': {'2': {'groups': 1,
                                              'eligible_count': 128,
                                              'eligible_zero_count': 0,
                                              'clipped_count': 0},
                                        '3': {'groups': 0,
                                              'eligible_count': 0,
                                              'eligible_zero_count': 0,
                                              'clipped_count': 0},
                                        '5': {'groups': 0,
                                              'eligible_count': 0,
                                              'eligible_zero_count': 0,
                                              'clipped_count': 0},
                                        '7': {'groups': 0,
                                              'eligible_count': 0,
                                              'eligible_zero_count': 0,
                                              'clipped_count': 0}},
                               'matrices': [{'name': 'model.layers.0.self_attn.q_proj.weight',
                                             'source_count': 131,
                                             'protected_count': 0,
                                             'eligible_count': 131,
                                             'sse': 0.0,
                                             'relative_frobenius_error': 0.0,
                                             'relative_frobenius_reason': None}],
                               'nonempty_levels': [{'level': 0,
                                                    'source_count': 3,
                                                    'protected_count': 0,
                                                    'eligible_count': 3,
                                                    'sse': 0.0,
                                                    'counterfactual_avoided_sse': 0.0,
                                                    'counterfactual_excluded_count': 0},
                                                   {'level': 64,
                                                    'source_count': 64,
                                                    'protected_count': 0,
                                                    'eligible_count': 64,
                                                    'sse': 0.0,
                                                    'counterfactual_avoided_sse': 0.0,
                                                    'counterfactual_excluded_count': 0},
                                                   {'level': 127,
                                                    'source_count': 64,
                                                    'protected_count': 0,
                                                    'eligible_count': 64,
                                                    'sse': 0.0,
                                                    'counterfactual_avoided_sse': 0.0,
                                                    'counterfactual_excluded_count': 0}]},
 'no_eligible_control-prime': {'groups': 1,
                               'all_zero_groups': 0,
                               'all_eligible_zero_groups': 0,
                               'no_eligible_groups': 1,
                               'max_level_protected_groups': 1,
                               'scale_tie_groups': 0,
                               'clipped_count': 0,
                               'clipped_max_count': 0,
                               'eligible_zero_count': 0,
                               'new_zero_count': 0,
                               'negative_zero_to_positive_count': 0,
                               'max_clipped_ratio': None,
                               'chosen_p_counts': {'2': 0, '3': 0, '5': 0, '7': 0},
                               'by_p': {'2': {'groups': 0,
                                              'eligible_count': 0,
                                              'eligible_zero_count': 0,
                                              'clipped_count': 0},
                                        '3': {'groups': 0,
                                              'eligible_count': 0,
                                              'eligible_zero_count': 0,
                                              'clipped_count': 0},
                                        '5': {'groups': 0,
                                              'eligible_count': 0,
                                              'eligible_zero_count': 0,
                                              'clipped_count': 0},
                                        '7': {'groups': 0,
                                              'eligible_count': 0,
                                              'eligible_zero_count': 0,
                                              'clipped_count': 0}},
                               'matrices': [{'name': 'model.layers.0.self_attn.q_proj.weight',
                                             'source_count': 8,
                                             'protected_count': 8,
                                             'eligible_count': 0,
                                             'sse': 0.0,
                                             'relative_frobenius_error': 0.0,
                                             'relative_frobenius_reason': None}],
                               'nonempty_levels': [{'level': 127,
                                                    'source_count': 8,
                                                    'protected_count': 8,
                                                    'eligible_count': 0,
                                                    'sse': 0.0,
                                                    'counterfactual_avoided_sse': None,
                                                    'counterfactual_excluded_count': 8}]},
 'no_eligible_control-fibonacci': {'groups': 1,
                                   'all_zero_groups': 0,
                                   'all_eligible_zero_groups': 0,
                                   'no_eligible_groups': 0,
                                   'max_level_protected_groups': 0,
                                   'scale_tie_groups': 1,
                                   'clipped_count': 0,
                                   'clipped_max_count': 0,
                                   'eligible_zero_count': 0,
                                   'new_zero_count': 0,
                                   'negative_zero_to_positive_count': 0,
                                   'max_clipped_ratio': None,
                                   'chosen_p_counts': {'2': 1, '3': 0, '5': 0, '7': 0},
                                   'by_p': {'2': {'groups': 1,
                                                  'eligible_count': 8,
                                                  'eligible_zero_count': 0,
                                                  'clipped_count': 0},
                                            '3': {'groups': 0,
                                                  'eligible_count': 0,
                                                  'eligible_zero_count': 0,
                                                  'clipped_count': 0},
                                            '5': {'groups': 0,
                                                  'eligible_count': 0,
                                                  'eligible_zero_count': 0,
                                                  'clipped_count': 0},
                                            '7': {'groups': 0,
                                                  'eligible_count': 0,
                                                  'eligible_zero_count': 0,
                                                  'clipped_count': 0}},
                                   'matrices': [{'name': 'model.layers.0.self_attn.q_proj.weight',
                                                 'source_count': 8,
                                                 'protected_count': 0,
                                                 'eligible_count': 8,
                                                 'sse': 0.0,
                                                 'relative_frobenius_error': 0.0,
                                                 'relative_frobenius_reason': None}],
                                   'nonempty_levels': [{'level': 127,
                                                        'source_count': 8,
                                                        'protected_count': 0,
                                                        'eligible_count': 8,
                                                        'sse': 0.0,
                                                        'counterfactual_avoided_sse': 0.0,
                                                        'counterfactual_excluded_count': 0}]},
 'eligible_zero_search_control-prime': {'groups': 1,
                                        'all_zero_groups': 0,
                                        'all_eligible_zero_groups': 1,
                                        'no_eligible_groups': 0,
                                        'max_level_protected_groups': 1,
                                        'scale_tie_groups': 1,
                                        'clipped_count': 0,
                                        'clipped_max_count': 0,
                                        'eligible_zero_count': 2,
                                        'new_zero_count': 0,
                                        'negative_zero_to_positive_count': 1,
                                        'max_clipped_ratio': None,
                                        'chosen_p_counts': {'2': 1, '3': 0, '5': 0, '7': 0},
                                        'by_p': {'2': {'groups': 1,
                                                       'eligible_count': 2,
                                                       'eligible_zero_count': 2,
                                                       'clipped_count': 0},
                                                 '3': {'groups': 0,
                                                       'eligible_count': 0,
                                                       'eligible_zero_count': 0,
                                                       'clipped_count': 0},
                                                 '5': {'groups': 0,
                                                       'eligible_count': 0,
                                                       'eligible_zero_count': 0,
                                                       'clipped_count': 0},
                                                 '7': {'groups': 0,
                                                       'eligible_count': 0,
                                                       'eligible_zero_count': 0,
                                                       'clipped_count': 0}},
                                        'matrices': [{'name': 'model.layers.0.self_attn.q_proj.weight',
                                                      'source_count': 3,
                                                      'protected_count': 1,
                                                      'eligible_count': 2,
                                                      'sse': 0.0,
                                                      'relative_frobenius_error': 0.0,
                                                      'relative_frobenius_reason': None}],
                                        'nonempty_levels': [{'level': 0,
                                                             'source_count': 2,
                                                             'protected_count': 0,
                                                             'eligible_count': 2,
                                                             'sse': 0.0,
                                                             'counterfactual_avoided_sse': 0.0,
                                                             'counterfactual_excluded_count': 0},
                                                            {'level': 127,
                                                             'source_count': 1,
                                                             'protected_count': 1,
                                                             'eligible_count': 0,
                                                             'sse': 0.0,
                                                             'counterfactual_avoided_sse': 0.0,
                                                             'counterfactual_excluded_count': 0}]},
 'eligible_zero_search_control-fibonacci': {'groups': 1,
                                            'all_zero_groups': 0,
                                            'all_eligible_zero_groups': 0,
                                            'no_eligible_groups': 0,
                                            'max_level_protected_groups': 0,
                                            'scale_tie_groups': 1,
                                            'clipped_count': 0,
                                            'clipped_max_count': 0,
                                            'eligible_zero_count': 2,
                                            'new_zero_count': 0,
                                            'negative_zero_to_positive_count': 1,
                                            'max_clipped_ratio': None,
                                            'chosen_p_counts': {'2': 1, '3': 0, '5': 0, '7': 0},
                                            'by_p': {'2': {'groups': 1,
                                                           'eligible_count': 3,
                                                           'eligible_zero_count': 2,
                                                           'clipped_count': 0},
                                                     '3': {'groups': 0,
                                                           'eligible_count': 0,
                                                           'eligible_zero_count': 0,
                                                           'clipped_count': 0},
                                                     '5': {'groups': 0,
                                                           'eligible_count': 0,
                                                           'eligible_zero_count': 0,
                                                           'clipped_count': 0},
                                                     '7': {'groups': 0,
                                                           'eligible_count': 0,
                                                           'eligible_zero_count': 0,
                                                           'clipped_count': 0}},
                                            'matrices': [{'name': 'model.layers.0.self_attn.q_proj.weight',
                                                          'source_count': 3,
                                                          'protected_count': 0,
                                                          'eligible_count': 3,
                                                          'sse': 0.0,
                                                          'relative_frobenius_error': 0.0,
                                                          'relative_frobenius_reason': None}],
                                            'nonempty_levels': [{'level': 0,
                                                                 'source_count': 2,
                                                                 'protected_count': 0,
                                                                 'eligible_count': 2,
                                                                 'sse': 0.0,
                                                                 'counterfactual_avoided_sse': 0.0,
                                                                 'counterfactual_excluded_count': 0},
                                                                {'level': 127,
                                                                 'source_count': 1,
                                                                 'protected_count': 0,
                                                                 'eligible_count': 1,
                                                                 'sse': 0.0,
                                                                 'counterfactual_avoided_sse': 0.0,
                                                                 'counterfactual_excluded_count': 0}]}}
_PRODUCER_KEYS: dict[str, str] = {'zero_full-prime': 'zero_full-prime',
 'zero_full-fibonacci': 'zero_full-prime',
 'zero_full-union': 'zero_full-prime',
 'signed_zero_full-prime': 'signed_zero_full-prime',
 'signed_zero_full-fibonacci': 'signed_zero_full-prime',
 'signed_zero_full-union': 'signed_zero_full-prime',
 'zero_short_tail-prime': 'zero_short_tail-prime',
 'zero_short_tail-fibonacci': 'zero_short_tail-prime',
 'zero_short_tail-union': 'zero_short_tail-prime',
 'zero_single-prime': 'zero_single-prime',
 'zero_single-fibonacci': 'zero_single-prime',
 'zero_single-union': 'zero_single-prime',
 'zero_full_and_tail-prime': 'zero_full_and_tail-prime',
 'zero_full_and_tail-fibonacci': 'zero_full_and_tail-prime',
 'zero_full_and_tail-union': 'zero_full_and_tail-prime',
 'mixed_full-prime': 'mixed_full-prime',
 'mixed_full-fibonacci': 'mixed_full-fibonacci',
 'mixed_full-union': 'mixed_full-prime',
 'mixed_zero_tail-prime': 'mixed_zero_tail-prime',
 'mixed_zero_tail-fibonacci': 'mixed_zero_tail-fibonacci',
 'mixed_zero_tail-union': 'mixed_zero_tail-prime',
 'no_eligible_control-prime': 'no_eligible_control-prime',
 'no_eligible_control-fibonacci': 'no_eligible_control-fibonacci',
 'no_eligible_control-union': 'no_eligible_control-prime',
 'eligible_zero_search_control-prime': 'eligible_zero_search_control-prime',
 'eligible_zero_search_control-fibonacci': 'eligible_zero_search_control-fibonacci',
 'eligible_zero_search_control-union': 'eligible_zero_search_control-prime'}
_PRODUCER_HASHES: dict[str, str] = {'zero_full-prime': '2b396060c2fb7c6ebdea0fe532bc61b00696ae78d5f670cb7d127cd524862be6',
 'signed_zero_full-prime': '7c2d15867eda74777016f2456133c08e8f8f81a55be4bef05d577c65355cdcb7',
 'zero_short_tail-prime': 'c0161bd09f8f40d466ab834201a38a193068bde45c0e63efca8ce108cba6c66a',
 'zero_single-prime': '85bc767ad7667a2e9636c1c0489414158509149649d1adba78cb129ff0ff5464',
 'zero_full_and_tail-prime': 'fb2e2ba6695791143cae1239f453f98568f827d96e234b0038f222728d26b37a',
 'mixed_full-prime': 'ab4bfe0d18fc426dd02e737b50acc984e16db2855086fbe5f0e51654ff3451fb',
 'mixed_full-fibonacci': '41c8349d629b2920b6255f729c2726cbddcefdbf555d7beea77ebd12525b995d',
 'mixed_zero_tail-prime': '61de03484e80677e61fb98782f0711ce55a8ce30c19c2d6fe6689c0ba02e9812',
 'mixed_zero_tail-fibonacci': '6959113f9138aa6a8223a39ea6ba2685b9e94c315fd9e5a992c593576e4904f3',
 'no_eligible_control-prime': 'f11d6c89dcbcdc5ec06cca3fd0533762c531f3461159e2dea6e9da15765a79f3',
 'no_eligible_control-fibonacci': '5e25b9f474660e9cc17183f5af0f8699444fb7773a2f7f733ecf2d3319ba585b',
 'eligible_zero_search_control-prime': 'ec7cc0a7f08fd25578e9f5526405d6b1ffd09194bb62b5da4349b59b8dd937a9',
 'eligible_zero_search_control-fibonacci': '50b1aa2cf1c997c01446945499a452ea3874d162b82fcc95b0698dc7582ec6cc'}
_PRODUCER_EVIDENCE: dict[str, str] = {'eligible_zero_search_control-fibonacci': '77c4b13c9e05c51c4018d68b8e42f4a0ad00065fad0e55a34777a86877ff32fd',
 'eligible_zero_search_control-prime': '4e5fb5e1196a4c6a233871524362d8dbb0b94a6f1657e363f627cc52260e2f2d',
 'eligible_zero_search_control-union': 'ea8ede63e146140dacc888931622ab7998f73a02074dae292938ee2f53079856',
 'mixed_full-fibonacci': '50f9f3649e290e69c85002fe0a65b746dd68acb132bb2b296d1043c52fcb416d',
 'mixed_full-prime': 'e1589df0385b5e7a8e39e968584eeda03751afc16b16d1f01aa61c115db1fdf3',
 'mixed_full-union': '8454721545bfb22a5896c587a9f2103ab128b73b636551bf03c03d9fb265d594',
 'mixed_zero_tail-fibonacci': 'b609d8cc91245fd02362350669db673aa7313642a3a8636af1170250904b4b74',
 'mixed_zero_tail-prime': '595bfe91d46dccf6362c64b137c6d48768bae7806ff51dcdc178f9ed700a084e',
 'mixed_zero_tail-union': 'b1c5d81ddc287ae771514849ffb2a0fc20a9dd8dee3a34c5575de5cae9a5d150',
 'no_eligible_control-fibonacci': '76a3c220f9ac6f37a614b8bee84555d39dc5e8dd06f4a32f3dd8e7b0ba058e8e',
 'no_eligible_control-prime': '1b96b16def69ee7ec30046b8e98f3051631f20f3fde75a2264172d359e68f4de',
 'no_eligible_control-union': '8490c043b82ae04c8304570bc8f2e39a22309815a2a3e13a2ef157543e09d0f6',
 'signed_zero_full-fibonacci': '340d04db09e7657c255cabf869ac4089b8a7a7a26288d31298c5d4729f7a28fd',
 'signed_zero_full-prime': '2d22ac8c225ea80f891ece6f547c06310a5ce25f2594c69c16c6a5987c900a85',
 'signed_zero_full-union': 'af1e4b9367a6e9867dbd9390a3fd889934579136fa727a718c0c391391eec90d',
 'zero_full-fibonacci': '1f94fa39e05142ea215cda16f19076c5b9ef367b700da7a26989536020db0cfa',
 'zero_full-prime': 'b7edb9fc5d1514e6b3213c8ad85a5e9dc179c345b648a740de0bf4acc03af6d5',
 'zero_full-union': '9e150a642888efd541ad5eade68fafaa725c3229f7e2e537b3d6ba73a9e6fd47',
 'zero_full_and_tail-fibonacci': 'f6896d603115793b73a4da58752d680422f974d30af2a9d5ade226529db20dbb',
 'zero_full_and_tail-prime': '75bee4c3c9dc4789d307d434f8f9fc7992e7aa398e3fcb86615831cc6f0b595e',
 'zero_full_and_tail-union': '3318e8da98d89e3f21740160fbadfc6562181a4aa3396a7f225b5afa37c0b741',
 'zero_short_tail-fibonacci': '5b7e8f2c337ae5a50815c4029a8e32d70799bc4caeaedf90d5fcf72a0bd8834b',
 'zero_short_tail-prime': '57e5e34e4b552bbf6c8353b23fefa8ddd8522c0c9bfad5ae58ba4b8143ad2315',
 'zero_short_tail-union': '893e51c48e45b772a5c4c5bb3cd4c3527ca0e4ce8200c5dc835b5715c0e54ddc',
 'zero_single-fibonacci': '69358f2cbb8671cc2bb7fa9641ed4c055498602ef33915ac603662f16385c556',
 'zero_single-prime': '15bb71b0f84902847146a34d286146366cc9c557defb1cc46ee1494fc4ce90da',
 'zero_single-union': '8e942bec4231c1a765ede78f0e98198cb06b535a9d860f6bfba648a5ec407c03'}



def producer_diagnostic(case: str, selector: str) -> Record:
    key = _PRODUCER_KEYS[case + "-" + selector]
    diagnostic = copy.deepcopy(_PRODUCER_SNAPSHOTS[key])
    nonempty = cast(list[Record], diagnostic.pop("nonempty_levels"))
    levels: list[Record] = [
        {"level": level, "source_count": 0, "protected_count": 0, "eligible_count": 0,
         "sse": 0.0, "counterfactual_avoided_sse": 0.0, "counterfactual_excluded_count": 0}
        for level in range(128)
    ]
    for row in nonempty:
        levels[cast(int, row["level"])] = row
    diagnostic["levels"] = levels
    raw = (json.dumps(diagnostic, sort_keys=True, separators=(",", ":"), allow_nan=False)
           + "\n").encode()
    assert hashlib.sha256(raw).hexdigest() == _PRODUCER_HASHES[key]
    return diagnostic


def producer_report(case: str, selector: str) -> tuple[Record, Record]:
    diagnostic = producer_diagnostic(case, selector)
    report = empty_report()
    stage = cast(Record, report["development"])
    arm = next(arm for arm in cast(list[Record], stage["arms"]) if arm["name"] == selector)
    target = sum(cast(int, row["source_count"]) for row in cast(list[Record], diagnostic["matrices"]))
    cast(Record, arm["sizes"]).update(target_numel=target, source_numel=target)
    arm.update(
        state="running", outcome="running",
        diagnostics={"encoder": diagnostic, "verified": copy.deepcopy(diagnostic),
                     "validator_evidence_sha256": _PRODUCER_EVIDENCE[case + "-" + selector]},
    )
    return report, arm


@pytest.mark.parametrize("selector", ["prime", "fibonacci", "union"])
@pytest.mark.parametrize("case", [
    "zero_full", "signed_zero_full", "zero_short_tail", "zero_single",
    "zero_full_and_tail", "mixed_full", "mixed_zero_tail", "no_eligible_control",
    "eligible_zero_search_control",
])
def test_producer_no_search_diagnostics_saved_json_html(
    case: str, selector: str, tmp_path: Path,
) -> None:
    # Break: counting no-search zero groups/positions as searched, including short tails.
    report, arm = producer_report(case, selector)
    expected = copy.deepcopy(arm["diagnostics"])
    write_report(report, tmp_path / "producer.json", tmp_path / "producer.html")
    saved = cast(Record, json.loads((tmp_path / "producer.json").read_text(encoding="utf-8")))
    saved_arm = next(arm for arm in cast(list[Record], cast(Record, saved["development"])["arms"])
                     if arm["name"] == selector)
    assert saved_arm["diagnostics"] == expected
    raw = (tmp_path / "producer.html").read_text(encoding="utf-8")
    assert "&quot;all_zero_groups&quot;" in raw and "&quot;by_p&quot;" in raw
    assert "&quot;level&quot;: 127" in raw


@pytest.mark.parametrize("selector", ["prime", "fibonacci", "union"])
@pytest.mark.parametrize("change", [
    "chosen_over", "chosen_under", "missing_eligible", "missing_zero", "negative_missing",
    "zero_missing", "below_group_bound", "above_group_bound", "clipped", "validator_drift",
])
def test_producer_no_search_corruption_rejected(
    change: str, selector: str, tmp_path: Path,
) -> None:
    # Break: weakened conservation or a skipped zero count outside its existing-field bounds.
    case = "zero_short_tail"
    if change in {"chosen_under", "missing_eligible", "validator_drift"}:
        case = "mixed_zero_tail"
    elif change == "below_group_bound":
        case = "zero_single"
    elif change == "above_group_bound":
        case = "zero_full_and_tail"
    report, arm = producer_report(case, selector)
    evidence = cast(Record, arm["diagnostics"])
    diagnostic = cast(Record, evidence["encoder"])
    counts = cast(Record, diagnostic["chosen_p_counts"])
    by_p = cast(Record, diagnostic["by_p"])
    row = cast(Record, by_p["2"])
    if change == "chosen_over":
        counts["2"] = row["groups"] = 1
    elif change == "chosen_under":
        selected = next(p for p in counts if cast(int, counts[p]) > 0)
        counts[selected] = cast(Record, by_p[selected])["groups"] = 0
    elif change == "missing_eligible":
        selected = next(p for p in counts if cast(int, counts[p]) > 0)
        selected_row = cast(Record, by_p[selected])
        selected_row["eligible_count"] = cast(int, selected_row["eligible_count"]) - 1
    elif change == "missing_zero":
        diagnostic["eligible_zero_count"] = cast(int, diagnostic["eligible_zero_count"]) + 1
    elif change == "validator_drift":
        diagnostic["negative_zero_to_positive_count"] = (
            cast(int, diagnostic["negative_zero_to_positive_count"]) + 1
        )
    elif change == "negative_missing":
        row.update(eligible_count=4, eligible_zero_count=4)
    elif change == "zero_missing":
        row.update(eligible_count=3, eligible_zero_count=3)
    elif change == "below_group_bound":
        diagnostic.update(groups=2, all_zero_groups=2, all_eligible_zero_groups=2)
    elif change == "above_group_bound":
        diagnostic["all_zero_groups"] = 1
        counts["2"] = row["groups"] = 1
    elif change == "clipped":
        diagnostic.update(clipped_count=1, max_clipped_ratio=4.0)
    if change != "validator_drift":
        evidence["verified"] = copy.deepcopy(diagnostic)
    with pytest.raises(PilotError) as caught:
        write_report(report, tmp_path / "corrupt.json", tmp_path / "corrupt.html")
    assert caught.value.code.value == "INTEGRITY" and caught.value.section.value == "report"


@pytest.mark.parametrize("selector", ["prime", "union"])
def test_producer_searched_eligible_zero_omission_rejected(selector: str, tmp_path: Path) -> None:
    # Break: accepting omitted eligible zeros when there are no all-zero groups.
    report, arm = producer_report("eligible_zero_search_control", selector)
    evidence = cast(Record, arm["diagnostics"])
    diagnostic = cast(Record, evidence["encoder"])
    row = cast(Record, cast(Record, diagnostic["by_p"])["2"])
    row.update(eligible_count=1, eligible_zero_count=1)
    evidence["verified"] = copy.deepcopy(diagnostic)
    with pytest.raises(PilotError):
        write_report(report, tmp_path / "corrupt-searched.json", tmp_path / "corrupt-searched.html")
