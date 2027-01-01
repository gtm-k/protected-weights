"""P10a static page and hash-bound device-statement acceptance tests."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import pytest

from cloudrun import aggregate as A
from cloudrun import arms
from cloudrun import report as R
from tests.cloudrun.test_aggregate import make_run
from tests.cloudrun.test_aggregate import runs as runs

Record = dict[str, Any]
EXPECTED_INTERPRETATION_LIMITS = (
    "The test tasks were already exposed in the 0.6B study.",
    "Magnitude was selected after local outcomes.",
    "Bootstrap intervals describe fixed-text sensitivity, not population uncertainty.",
    "The result shows same-family scale transfer only.",
    "There is no general quantizer ranking and no independent-holdout claim.",
)
INCOMPLETE_OPENING = "INCOMPLETE means that the comparison on that row could not be completed."
INCOMPLETE_RESULTS = (
    "An arm is INCOMPLETE when its own score, or its scale's Original score, is absent or fails its package join. "
    "An arm whose own score joins keeps its measured values beside that label."
)


@pytest.fixture
def device_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    # Invented counts distinguish file-derived cells from hard-coded real results.
    comparer: Record = {"format": "cloudrun-cross-device-v1", "stop": True,
        "fingerprints": {device: {arm: {"device": f"Synthetic {device} GPU"} for arm in arms.ARMS}
                         for device in ("l1", "l2")}, "arms": {}}
    result: Record = {"format": "cloudrun-cross-device-d11-v1", "stop": False,
        "rule_source_sha256": R.RULE_SOURCE_SHA256,
        "rule": {"arc_count_max": 24, "arc_delta_move_max": 24,
                 "arc_items_changed_max": 237, "ppl_relative_tolerance": 0.001,
                 "environment_may_differ": ["device", "driver", "flavor"]},
        "later_tolerances": {"arc_count": 24, "arc_delta_move": 46,
                             "arc_items_changed_max": 237, "ppl_relative": 0.0004,
                             "environment_may_differ": ["device", "driver", "flavor"]},
        "arms": {}, "deltas": {}}
    for i, arm in enumerate(arms.ARMS):
        result["arms"][arm] = {"arc_items_changed": 41 + i, "arc_raw_count_diff": -2 - i,
            "arc_count_diff": 5 - i, "ppl_rel_diff": 0.0002,
            "earlier_limits": {"design_text_count_4": i == 1,
                               "registered_items_changed_4": False, "d10_count_12": True},
            "within_rule": True, "within_item_ceiling": True}
        if arm != "original":
            result["deltas"][arm] = {"arc_delta_l1": 9, "arc_delta_l2": -14,
                "arc_delta_move": -23, "arc_raw_delta_move": -7,
                "ppl_ratio_l1": 1.001, "ppl_ratio_l2": 1.0013,
                "ppl_ratio_change": 0.0003, "within_delta_limit": True,
                "class_on_ppl_and_arc_l1": "WITHIN", "class_on_ppl_and_arc_l2": "WITHIN"}
    paths = tmp_path / "comparer.json", tmp_path / "result.json"
    paths[0].write_bytes(A.canonical_json(comparer))
    result["report_sha256"] = hashlib.sha256(paths[0].read_bytes()).hexdigest()
    paths[1].write_bytes(A.canonical_json(result))
    monkeypatch.setattr(R, "COMPARER_SHA256", hashlib.sha256(paths[0].read_bytes()).hexdigest())
    monkeypatch.setattr(R, "D11_RESULT_SHA256", hashlib.sha256(paths[1].read_bytes()).hexdigest())
    return paths


@pytest.fixture
def aggregate_doc(request: pytest.FixtureRequest) -> Record:
    return A.aggregate(request.getfixturevalue("runs"))


def render(doc: Record, device_files: tuple[Path, Path]) -> str:
    return R.render(doc, *R.read_device_inputs(*device_files), {"jobs": [], "outcomes": {}, "outcomes_sha256": A.sha256(b"")})


class Page(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.tags: list[tuple[str, dict[str, str | None]]] = []
        self.text: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.tags.append((tag, dict(attrs)))

    def handle_data(self, data: str) -> None:
        self.text.append(data)


def test_one_static_semantic_page_with_no_external_resources(aggregate_doc: Record, device_files: tuple[Path, Path]) -> None:
    html = render(aggregate_doc, device_files)
    page = Page()
    page.feed(html)
    assert html.startswith("<!doctype html>")
    assert [t for t, _ in page.tags].count("html") == 1
    assert {"table", "caption", "thead", "tbody", "th", "td", "main", "h1"} <= {t for t, _ in page.tags}
    assert not {"script", "iframe", "link", "img"} & {t for t, _ in page.tags}
    assert not any("src" in attrs or "href" in attrs and not str(attrs["href"]).startswith("#")
                   for _, attrs in page.tags)
    assert re.search(r"\b(honest|transparent|candid|clear-eyed)\b", html, re.I) is None
    for section in ("Results", "Margins to the limits", "Storage comparison", "Device agreement",
                    "Rule history", "Noise estimates", "Interpretation limits", "Reproduction"):
        assert section in html
    assert "INCOMPLETE" in html and "32B" in html


def test_every_quality_row_carries_its_storage(aggregate_doc: Record, device_files: tuple[Path, Path]) -> None:
    html = render(aggregate_doc, device_files)
    rows = re.findall(r'<tr data-quality="true">(.*?)</tr>', html, re.S)
    assert len(rows) == 4
    assert all('data-storage="package_bytes"' in row and 'data-storage="bits_per_target_weight"' in row
               and 'data-storage="package_bits_per_parameter"' in row for row in rows)
    bad = copy.deepcopy(aggregate_doc)
    del bad["body"]["scales"]["qwen3-0.6b"]["arms"]["magnitude"]["package_bytes"]
    bad["sha256"] = A.sha256(A.canonical_json(bad["body"]))
    with pytest.raises(R.ReportRefused, match="storage"):
        render(bad, device_files)


def test_every_interpretation_limit_and_exact_method_difference_is_present(aggregate_doc: Record, device_files: tuple[Path, Path]) -> None:
    html = render(aggregate_doc, device_files)
    assert A.INTERPRETATION_LIMITS == EXPECTED_INTERPRETATION_LIMITS
    for text in EXPECTED_INTERPRETATION_LIMITS:
        assert text in html, "interpretation limit present"
    assert "SpQR" in html and "SqueezeLLM" in html
    assert "makes no claim about speed or memory use" in html
    assert "Failed runs and probes" in html


def test_device_and_method_quotes_are_literal_source_text() -> None:
    assert R.DESIGN_QUOTE == "PPL is within 0.1% relative and ARC within 4 items (0.17 pp)"


def test_saved_comparison_intervals_are_printed_with_storage(aggregate_doc: Record, device_files: tuple[Path, Path]) -> None:
    html = render(aggregate_doc, device_files)
    section = html.split('id="comparison-intervals"')[1].split("</section>")[0]
    assert "Fixed-text sensitivity" in section
    for row in aggregate_doc["body"]["scales"]["qwen3-0.6b"]["arms"].values():
        if "comparisons" not in row:
            continue
        comparison = row["comparisons"]
        assert " to ".join(R.number(v) for v in comparison["ppl_interval"]) in section
        assert " to ".join(R.number(v) for v in comparison["arc_interval"]) in section
        assert str(row["package_bytes"]) in section
    assert "Package bits per unique parameter" in section


def test_unmatched_storage_never_claims_a_match(aggregate_doc: Record, device_files: tuple[Path, Path]) -> None:
    doc = copy.deepcopy(aggregate_doc)
    scale = doc["body"]["scales"]["qwen3-0.6b"]
    scale["arms"]["magnitude"]["bits_per_target_weight"] = 12.0
    # A stale positive flag must not make the page claim a match.
    scale["storage_matched"] = True
    doc["sha256"] = A.sha256(A.canonical_json(doc["body"]))
    html = render(doc, device_files)
    storage = html.split('id="storage-comparison"')[1].split("</section>")[0]
    local = next(row for row in re.findall(r"<tr>(.*?)</tr>", storage, re.S)
                 if '<th scope="row">qwen3-0.6b</th>' in row)
    assert "not storage-matched" in local, "unmatched storage label"
    assert "matched storage" not in local, "unmatched row cannot claim a match"
    assert "different storage" in storage


def test_nominal_label_is_quoted_beside_computed_bits(aggregate_doc: Record, device_files: tuple[Path, Path]) -> None:
    html = render(aggregate_doc, device_files)
    matches = list(re.finditer(r"\b(3|three)[- ]?bits?\b", html, re.I))
    assert len(matches) == 1
    assert '<q>3-bit</q> nominal label' in html, 'quoted nominal label'
    assert '8.000000' in html[matches[0].start() - 160:matches[0].end() + 160]


@pytest.mark.parametrize("which", [0, 1])
def test_second_input_hash_is_not_optional(device_files: tuple[Path, Path], which: int) -> None:
    path = device_files[which]
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(R.ReportRefused, match="SHA-256"):
        R.read_device_inputs(*device_files)


@pytest.mark.parametrize("key,value", [("format", "other"), ("stop", True), ("stop", 0),
                                         ("rule_source_sha256", "0" * 64), ("report_sha256", "0" * 64)])
def test_d11_admission_checks_survive_a_rebound_test_hash(device_files: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch, key: str, value: object) -> None:
    row = json.loads(device_files[1].read_bytes())
    row[key] = value
    raw = A.canonical_json(row)
    device_files[1].write_bytes(raw)
    monkeypatch.setattr(R, "D11_RESULT_SHA256", A.sha256(raw))
    with pytest.raises(R.ReportRefused, match="D11|rule|comparer"):
        R.read_device_inputs(*device_files)


def test_aggregate_hash_refuses_a_changed_body(aggregate_doc: Record, device_files: tuple[Path, Path]) -> None:
    aggregate_doc["body"]["source_sha"] = "0" * 40
    with pytest.raises(R.ReportRefused, match="aggregate.*hash"):
        render(aggregate_doc, device_files)


def test_each_device_statement_part_is_present_and_numbers_come_from_inputs(aggregate_doc: Record, device_files: tuple[Path, Path]) -> None:
    html = render(aggregate_doc, device_files)
    page = Page()
    page.feed(html)
    text = " ".join(page.text)
    for required in (
        "Each column comes from one GPU class", "Synthetic l1 GPU", "Synthetic l2 GPU",
        "agreement of aggregate metrics across GPU models", "not agreement item by item",
        "byte-identical", "Original and HQQ4", "Items changed", "Raw count difference",
        "Normalized count difference", "Raw delta move", "PPL ratio change",
        "Class on PPL and ARC", "package-reduction limit is not part of this class",
        R.DESIGN_QUOTE, "registered 4 ARC disagreements", "failed on HQQ4",
        "2026-11-01 17:36 UTC", "2026-11-01 23:18 UTC", "12", "24",
        "Comparer stop: true", "Amended rule stop: false", "22%", "0.05%", "82%", "6%",
        "centered normal approximation", "independence", "uncalibrated sensitivity scenario",
        "randomly signed", "HQQ4-sized noise", "independent arm outcomes",
        "failed its own check", "159", "42", "first percentile", "not measured risks",
        "HQQ4's result was known", "not a test of the rule", "no across-device delta had been seen",
        R.RULE_COMMIT, R.HUB_FREEZE_COMMIT, "2026-11-01T23:48:46", "6ae770e90e0338d1bb7d881b",
        "near-ties", "BF16 spacing, a possible reason, was not tested", "cannot be told apart from GPU numerics",
        "at a limit or at zero", "one Original draw plus three arm draws", "not independent",
        "not an upper bound on noise", "unmeasured at 32B", "0.006", "0.14", "13 of the same items",
        "HQQ8 changed on 37 items, Original on 61", "This count does not test what the weight differences between them do.",
        "scripts/check_cross_device.py", "0.040000%", "46 items", "23 items",
    ):
        assert required in text, required
    # These are deliberately synthetic values from the files, not the real 105/102/etc.
    assert "41" in text and "42" in text and "43" in text and "44" in text
    assert "-23" in text and "-7" in text and "0.000300" in text


def test_limit_margin_inside_device_band_is_marked_without_reclassification(aggregate_doc: Record, device_files: tuple[Path, Path]) -> None:
    doc = copy.deepcopy(aggregate_doc)
    row = doc["body"]["scales"]["qwen3-0.6b"]["arms"]["magnitude"]
    row.update(classification="OUTSIDE", reduction_within=True, arc_within=False, ppl_within=False, arc_margin_numerator=-48,
               arc_margin_pp=-48 / 2376, arc_delta_count=-48, ppl_margin=-0.0001)
    doc["sha256"] = A.sha256(A.canonical_json(doc["body"]))
    html = render(doc, device_files)
    assert "OUTSIDE — not robust to near-tie flips" in html, "near-tie warning"
    assert "ARC margin numerator -48" in html


def test_missing_interpretation_limit_refuses(aggregate_doc: Record, device_files: tuple[Path, Path]) -> None:
    aggregate_doc["body"]["interpretation_limits"].pop()
    aggregate_doc["sha256"] = A.sha256(A.canonical_json(aggregate_doc["body"]))
    with pytest.raises(R.ReportRefused, match="interpretation"):
        render(aggregate_doc, device_files)


def test_cli_writes_one_html_file(aggregate_doc: Record, device_files: tuple[Path, Path], tmp_path: Path) -> None:
    path, out = tmp_path / "aggregate.json", tmp_path / "report.html"
    A.write_aggregate(path, aggregate_doc)
    ledger = tmp_path / "ledger"
    (ledger / "jobs").mkdir(parents=True)
    (ledger / "outcomes.jsonl").write_bytes(b"")
    assert R.main(["--runs-ledger", str(ledger), "--aggregate", str(path), "--comparer", str(device_files[0]),
                   "--d11-result", str(device_files[1]), "--out", str(out)]) == 0
    assert out.read_text(encoding="utf-8").startswith("<!doctype html>")


def test_real_device_pins_and_quoted_sources_when_prd_is_available() -> None:
    value = os.environ.get("QUANTLAB_PRD_ROOT")
    if value is None:
        pytest.skip("needs real P8b records and quoted plan/design under QUANTLAB_PRD_ROOT")
    root = Path(value) / "cloud32-v2"
    if not (root / "PLAN.md").is_file():
        pytest.skip("needs cloud32-v2 PLAN.md and P8b records under QUANTLAB_PRD_ROOT")
    evidence = root / ".evidence/p8b"
    assert A.sha256((evidence / "step8-cross-device.json").read_bytes()) == R.COMPARER_SHA256
    assert A.sha256((evidence / "step8-d11-result.json").read_bytes()) == R.D11_RESULT_SHA256
    freeze = json.loads((evidence / "d11-rule-freeze.json").read_bytes())
    assert freeze["record"]["rule_source_sha256"] == R.RULE_SOURCE_SHA256
    assert freeze["record"]["rule_commit"] == R.RULE_COMMIT
    assert freeze["hub_commit"] == R.HUB_FREEZE_COMMIT
    plan = (root / "PLAN.md").read_text(encoding="utf-8")
    design = (root / "DESIGN.md").read_text(encoding="utf-8")
    assert R.DESIGN_QUOTE in design
    assert "magnitude selection, the Prime-derived per-group count" in design
    assert "no across-device delta had been seen" in plan
    for sentence in A.INTERPRETATION_LIMITS:
        assert sentence in design
    noise = json.loads((evidence / "d10-noise-model.json").read_bytes())
    assert R.RESAMPLING_ANY_TRIP == noise["p_any_of_three_trips_if_independent"]
    assert R.RESAMPLING_PREDICTED_HQQ4 == noise["arms"]["hqq4"]["items_changed"]["median"]
    result = json.loads((evidence / "step8-d11-result.json").read_bytes())
    assert all(result["arms"][arm]["arc_items_changed"] < noise["arms"][arm]["items_changed"]["p01"]
               for arm in arms.ARMS)
    margins = json.loads((evidence / "step8-margins.json").read_bytes())
    assert R.NEAR_TIE_MARGINS == {arm: {key: margins[arm]["predicted_norm"][key] for key in (
        "median_margin_changed", "median_margin_all")} for arm in arms.ARMS}
    assert R.SHARED_HQQ8_ORIGINAL_FLIPS == margins["hqq8_original_shared_norm_flips"]["items"]
    assert R.HQQ8_NORM_FLIPS == margins["hqq8"]["predicted_norm"]["changed"]
    assert R.ORIGINAL_NORM_FLIPS == margins["original"]["predicted_norm"]["changed"]
    for job in R.SCORE_JOBS:
        record = json.loads((root / "runs-ledger/jobs" / (job["run_id"] + ".json")).read_bytes())
        assert job["hf_job_id"] == record["hf_job_id"]
        assert job["utc"] == record["utc_submitted"]


IMPERATIVE_STARTS = ("State", "Report", "Use", "Run", "Keep", "Do", "Add", "Print", "Apply")


@pytest.mark.parametrize("forbidden", ["State the", "Do not claim", "needs the owner", "P10b", "PLAN.md", "D10", "D11", "fresh advisor"])
def test_no_author_or_process_text(aggregate_doc: Record, device_files: tuple[Path, Path], forbidden: str) -> None:
    page = Page()
    page.feed(render(aggregate_doc, device_files))
    text = " ".join(page.text)
    assert forbidden not in text, "author/process text: " + forbidden
    assert re.search(r"(?:^|[.!?]\s+)(?:" + "|".join(IMPERATIVE_STARTS) + r")\b", text) is None, "imperative sentence"


def test_prior_work_facts_in_readers_terms(aggregate_doc: Record, device_files: tuple[Path, Path]) -> None:
    html = render(aggregate_doc, device_files)
    paragraph = html.split('id="prior-work"')[1].split('</p>')[0]
    for fact in ("SpQR", "error-sensitive outlier weights", "higher precision", "3–4 bits", "2306.03078", "SqueezeLLM", "sensitivity-based nonuniform fitted quantization", "dense/sparse decomposition", "2306.07629", "k largest absolute weights", "group of 128", "exact BF16 words", "0 to 127", "prime number", "seven levels", "exactly ten assignment and scale updates", "no test-driven parameter search in that fit", "selected after local outcomes", "On the evidence inspected", "targeted review", "not an exhaustive novelty or patent search", "magnitude selection", "Prime-derived per-group count", "fixed uniform template with ten scale updates", "claims no novelty", "neither SpQR nor SqueezeLLM was benchmarked", "makes no claim about speed or memory use"):
        assert fact in paragraph, "prior-work fact: " + fact
    assert "reference; zero reduction does not meet the compression limit" in html


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("offset", [-1, 0, 1])
def test_arc_near_tie_strict_integer_boundary(sign: int, offset: int) -> None:
    result = {"deltas": {"x": {"arc_delta_move": 21, "ppl_ratio_change": 0.001}}}
    row = {"classification": "WITHIN" if sign > 0 else "OUTSIDE", "arc_margin_numerator": sign * (2100 + offset), "ppl_margin": 0.1,
           "ppl_within": True, "arc_within": sign > 0, "reduction_within": True}
    text = R.class_text(row, "magnitude", result, "qwen3-32b")
    assert ("not robust to near-tie flips" in text) is (offset < 0), "strict ARC band"
    assert "PPL margin inside" not in text, "PPL separate band"
    if offset < 0:
        assert "(0.6B band; unmeasured at 32B)" in text


@pytest.mark.parametrize("label,ppl_margin,arc_margin,reduction,expected,arc_expected", [
    ("WITHIN", 0.0005, 10000, True, True, False), ("WITHIN", 0.001, 10000, True, False, False),
    ("WITHIN", 0.01, 10000, True, False, False), ("OUTSIDE", -0.0005, 10000, True, True, False),
    ("OUTSIDE", -0.0005, -10000, True, False, False), ("OUTSIDE", -0.0005, 10000, False, False, False),
    ("OUTSIDE", -0.01, -100, True, False, False), ("OUTSIDE", -0.0005, -100, True, True, True),
    pytest.param("OUTSIDE", -0.0005, 100, True, True, False, id="n1-ppl-only"),
    pytest.param("OUTSIDE", 0.0005, -100, True, False, True, id="n1-arc-only"),
])
def test_ppl_warning_and_outside_all_failing_clauses(label: str, ppl_margin: float, arc_margin: int, reduction: bool, expected: bool, arc_expected: bool) -> None:
    result = {"deltas": {"x": {"arc_delta_move": 21, "ppl_ratio_change": 0.001}}}
    row = {"classification": label, "ppl_margin": ppl_margin, "arc_margin_numerator": arc_margin,
           "ppl_within": ppl_margin >= 0, "arc_within": arc_margin >= 0, "reduction_within": reduction}
    text = R.class_text(row, "magnitude", result)
    assert ("PPL margin inside the 0.6B device change" in text) is expected, "PPL warning logic"
    assert ("not robust to near-tie flips" in text) is arc_expected, "OUTSIDE all failing limits"


@pytest.mark.parametrize("ratio,delta,n,plausible", [(1.02, -25, 2500, True), (1.0200000000000002, -25, 2500, False), (1.01, -26, 2500, False), (1.01, -24, 2500, True)])
def test_hqq8_breach_suppresses_quality_everywhere(aggregate_doc: Record, device_files: tuple[Path, Path], ratio: float, delta: int, n: int, plausible: bool) -> None:
    from cloudrun import limits

    doc = copy.deepcopy(aggregate_doc)
    row = copy.deepcopy(doc["body"]["scales"]["qwen3-0.6b"]["arms"]["hqq8"])
    doc["body"]["scales"]["qwen3-32b"]["arms"]["hqq8"] = row
    from dataclasses import asdict
    row.update(ppl=123.456789, ppl_ratio=ratio, correct_norm_count=987, n_items=n,
               comparisons={"ppl_interval": [4.123456789, 4.987654321], "arc_interval": [-8.123456789, -7.987654321], "g": 7, "l": 8},
               plausibility=asdict(limits.hqq8_plausibility(ratio, 1.0, 1000 + delta, 1000, n)))
    doc["sha256"] = A.sha256(A.canonical_json(doc["body"]))
    html = render(doc, device_files)
    assert row["plausibility"]["plausible"] is plausible
    results = html.split('<caption>32B: quality with storage</caption>')[1].split('</table>')[0]
    result_row = next(r for r in re.findall(r'<tr[^>]*>(.*?)</tr>', results, re.S) if '<th scope="row">HQQ8</th>' in r)
    for value in ("123.456789", "987 / 2500"):
        assert (value in result_row) is plausible, "HQQ8 quality suppression: " + value
    for section_id, values in (
        ("margins", (R.number(ratio),)),
        ("comparison-intervals", ("4.123457", "4.987654", "-8.123457", "-7.987654")),
    ):
        section = html.split('id="' + section_id + '"')[1].split('</section>')[0]
        arm_rows = [r for r in re.findall(r'<tr>(.*?)</tr>', section, re.S) if '<th scope="row">qwen3-32b HQQ8</th>' in r]
        assert bool(arm_rows) is plausible, "HQQ8 quality suppression: " + section_id
        for value in values:
            assert any(value in r for r in arm_rows) is plausible, "HQQ8 quality suppression: " + value
    if not plausible:
        # Ratio can equal a protocol limit elsewhere; assert it is absent from this arm's margins.
        margins = html.split('id="margins"')[1].split('</section>')[0]
        assert "qwen3-32b HQQ8" not in margins
        assert "HQQ8 failed the registered plausibility check and is not reported at this scale" in html
        assert "1.02" in html and "-1.0 pp" in html
    for value in (str(row["package_bytes"]), R.number(row["bits_per_target_weight"]), R.number(row["package_bits_per_parameter"])):
        assert re.search(r'<td[^>]*>' + re.escape(value) + '</td>', result_row), "HQQ8 storage survives breach"
    storage = html.split('id="storage-comparison"')[1].split('</section>')[0]
    plausibility_table = storage.split('<caption>HQQ8 plausibility</caption>')[1]
    assert '<th scope="row">qwen3-32b</th><td>' + ("PASS" if plausible else "FAILED; quality not reported") + '</td>' in plausibility_table


def test_06b_hqq8_breach_refuses_pinned_device_page(aggregate_doc: Record, device_files: tuple[Path, Path]) -> None:
    row = aggregate_doc["body"]["scales"]["qwen3-0.6b"]["arms"]["hqq8"]
    row["plausibility"] = {"plausible": False}
    aggregate_doc["sha256"] = A.sha256(A.canonical_json(aggregate_doc["body"]))
    with pytest.raises(R.ReportRefused, match=r"aggregate contradicts the pinned device records.*values stay in aggregate.json for the science review"):
        render(aggregate_doc, device_files)


def test_06b_hqq8_missing_plausibility_is_incomplete(aggregate_doc: Record, device_files: tuple[Path, Path]) -> None:
    aggregate_doc["body"]["scales"]["qwen3-0.6b"]["arms"]["hqq8"] = {"classification": "INCOMPLETE", "binding_state": "missing score"}
    aggregate_doc["sha256"] = A.sha256(A.canonical_json(aggregate_doc["body"]))
    html = render(aggregate_doc, device_files)
    results = html.split('<caption>0.6B: quality with storage</caption>')[1].split('</table>')[0]
    assert '<th scope="row">HQQ8</th><td colspan="8">INCOMPLETE' in results


def ledger_fixture(root: Path) -> Path:
    (root / "jobs").mkdir(parents=True)
    jobs: list[Record] = [
        {"run_id": "failed", "state": "submitted", "spec": "spec-a", "kind": "score", "arm": "hqq4", "profile": "qwen3-32b", "mode": "final", "hf_job_id": "job-a", "env": {"secret": "DO_NOT_PRINT"}, "secret_names": ["DO_NOT_PRINT"], "cost": 123, "path": "DO_NOT_PRINT"},
        {"run_id": "timeout", "state": "submitted", "spec": "spec-b"},
        {"run_id": "old", "state": "submitted", "spec": None, "arm": None},
        {"run_id": "unknown", "state": "submitted", "spec": "spec-u"},
        {"run_id": "probe", "state": "submitted", "spec": "probe", "kind": "probe"},
        {"run_id": "relaunch", "state": "submitted", "relaunch_of": "failed", "hf_job_id": "job-r"},
        {"run_id": "not-submitted", "state": "prepared", "hf_job_id": None},
        {"run_id": "completed", "state": "submitted"},
    ]
    for job in jobs:
        (root / "jobs" / (job["run_id"] + ".json")).write_bytes(A.canonical_json(job))
    outcomes = [{"run_id": "failed", "outcome": "running"}, {"run_id": "failed", "outcome": "failed"},
                {"run_id": "timeout", "outcome": "timeout"}, {"run_id": "old", "outcome": "failed"},
                {"run_id": "probe", "outcome": "failed"}, {"run_id": "probe", "outcome": "probe-result"},
                {"run_id": "relaunch", "outcome": "completed"}, {"run_id": "completed", "outcome": "completed"}]
    (root / "outcomes.jsonl").write_bytes(b"".join(A.canonical_json(row) for row in outcomes))
    return root


def test_failed_runs_ledger_shapes_and_whitelist(tmp_path: Path) -> None:
    root = ledger_fixture(tmp_path / "ledger")
    ledger = R.read_runs_ledger(root)
    html = R.failed_runs_section(ledger)
    page = Page()
    page.feed(html)
    text = " ".join(page.text)
    for value in ("failed", "timeout", "old", "none", "unknown", "no known outcome", "probe-result (diagnostic probe; not a failed measurement)", "relaunch", A.sha256((root / "outcomes.jsonl").read_bytes())):
        assert value in text, "ledger field: " + value
    assert '<th scope="row">not-submitted</th>' not in html and '<th scope="row">completed</th>' not in html
    assert "DO_NOT_PRINT" not in html and "<td>123</td>" not in html
    assert len(re.findall('<tr>', html)) == 6, "one row per submitted noncompleted run plus header"
    assert all(set(job) <= {"run_id", "spec", "kind", "arm", "profile", "mode", "hf_job_id", "relaunch_of", "state"} for job in ledger["jobs"])


def test_real_failed_runs_and_repeat_evidence() -> None:
    value = os.environ.get("QUANTLAB_PRD_ROOT")
    if value is None:
        pytest.skip("needs real runs ledger and Original/HQQ4 repeats under QUANTLAB_PRD_ROOT")
    root = Path(value) / "cloud32-v2"
    ledger = R.read_runs_ledger(root / "runs-ledger")
    html = R.failed_runs_section(ledger)
    for suffix in ("1ac141c0", "69a19dcf", "72357129", "f01dfa51", "43357474", "b267907e", "6dc33dcc"):
        assert suffix in html, "real noncompleted run: " + suffix
    assert html.count("probe-result (diagnostic probe; not a failed measurement)") >= 2
    failed_suffixes = ("1ac141c0", "69a19dcf", "72357129", "f01dfa51", "43357474")
    for suffix in failed_suffixes:
        parent = next(j["run_id"] for j in ledger["jobs"] if j["run_id"].endswith(suffix))
        assert any(j.get("relaunch_of") == parent and ledger["outcomes"].get(j["run_id"]) == "completed" for j in ledger["jobs"]), "completed real relaunch: " + suffix
    for relative in ("p8b/original-repeat.json", "p10a/hqq4-repeat.json"):
        assert json.loads((root / ".evidence" / relative).read_bytes())["byte_identical"] is True
    plan = (root / "PLAN.md").read_text(encoding="utf-8")
    assert "22%" in plan and "0.05%" in plan


def test_reproduction_job_ids_come_from_ledger(aggregate_doc: Record, device_files: tuple[Path, Path], tmp_path: Path) -> None:
    ledger = R.read_runs_ledger(ledger_fixture(tmp_path / "ledger"))
    provenance = aggregate_doc["provenance"]["provenance_runs"]
    provenance[0].update(run_id="failed")
    html = R.render(aggregate_doc, *R.read_device_inputs(*device_files), ledger)
    section = html.split('id="reproduction"')[1].split('</section>')[0]
    assert "job-a" in section, "input job id from ledger"


def test_prior_work_sources_when_available() -> None:
    value = os.environ.get("QUANTLAB_PRD_ROOT")
    if value is None:
        pytest.skip("needs prior-work source lines in QUANTLAB_PRD_ROOT")
    root = Path(value)
    baseline = (root / "cloud32-study/research-hf-baselines-20261021.md").read_text(encoding="utf-8").splitlines()
    assert "error-sensitive outlier weights" in baseline[27] and "2306.03078" in baseline[27]
    assert "sensitivity-based nonuniform fitted quantization" in baseline[28] and "2306.07629" in baseline[28]
    final = (root / "FINAL-STUDY-REPORT.md").read_text(encoding="utf-8").splitlines()
    assert "Prime selector's protected count, k" in final[46]
    assert "exact BF16 words" in final[47]
    assert "exactly ten fixed assignment/scale updates" in final[49]


def test_archived_storage_literals_against_oracle() -> None:
    value = os.environ.get("QUANTLAB_ARTIFACTS_ROOT")
    if value is None:
        pytest.skip("needs archived oracle.json under QUANTLAB_ARTIFACTS_ROOT")
    oracle = json.loads((Path(value) / "runs/parity-oracle-20261023T013036Z/oracle.json").read_bytes())
    assert R.ARCHIVED_BYTES == {arm: oracle["arms"][arm]["package_bytes"]["complete_bytes"] for arm in ("magnitude", "hqq4")}, "archived storage totals"


def test_archived_storage_note_only_for_l2_bytes(aggregate_doc: Record) -> None:
    body = aggregate_doc["body"]
    assert "earlier 0.6B study" not in R.storage_section(body), "archive note needs L2 bytes"
    for arm, size in {"original": 1519182365, "magnitude": 1083167713, "hqq4": 873131481, "hqq8": 1093332553}.items():
        body["scales"]["qwen3-0.6b"]["arms"][arm]["package_bytes"] = size
    text = R.storage_section(body)
    assert (
        "At 0.6B, complete bytes are Magnitude 1,083,167,713 and HQQ4 873,131,481 on this page, beside Magnitude "
        "1,083,120,227 and HQQ4 873,034,928 in the earlier 0.6B study (this project's own archived runs). "
        "Magnitude's code, mask, protected-value, scale and untouched-weight streams, and HQQ4's packed, scale, zero "
        "and untouched-weight streams, are each equal in size to the earlier study. The differences are file headers, "
        "non-weight files and, for Magnitude only, a coefficient template stored with each target tensor "
        "(10,976 bytes in total, against 56 bytes stored once in the earlier study)."
    ) in text, "archived storage sentence"


def test_archived_stream_sizes_and_all_l2_totals_against_records() -> None:
    artifacts, prd = os.environ.get("QUANTLAB_ARTIFACTS_ROOT"), os.environ.get("QUANTLAB_PRD_ROOT")
    if artifacts is None or prd is None:
        pytest.skip("needs oracle.json under QUANTLAB_ARTIFACTS_ROOT and L2 summaries under QUANTLAB_PRD_ROOT")
    oracle = json.loads((Path(artifacts) / "runs/parity-oracle-20261023T013036Z/oracle.json").read_bytes())
    root = Path(prd) / "cloud32-v2/.evidence/p10a/l2-summaries"
    run_ids = {"magnitude": "20261101T174409Z-c835c212", "hqq4": "20261101T165856Z-43c3e39d",
            "hqq8": "20261101T173930Z-01757f28", "original": "20261101T174842Z-71639a96"}
    summaries = {arm: json.loads((root / run / "validation-summary.json").read_bytes()) for arm, run in run_ids.items()}
    assert R.L2_BYTES == {arm: row["package_bytes"] for arm, row in summaries.items()}, "L2 storage totals"
    for arm, names in (("magnitude", ("codes", "mask", "protected", "scales")), ("hqq4", ("packed", "scale", "zero"))):
        archived = oracle["arms"][arm]["package_bytes"]["streams_total"]
        streams = summaries[arm]["stream_bytes"]
        for name in names:
            assert streams["target_stream_bytes"][name] == archived[name], arm + " stream " + name
        untouched = streams["untouched_stream_bytes"]["words"] if arm == "magnitude" else streams["untouched_payload_bytes"]
        assert untouched == archived["words"] == 622460928, arm + " untouched stream"
    assert summaries["magnitude"]["stream_bytes"]["target_stream_bytes"]["coefficients"] == 10976
    assert oracle["arms"]["magnitude"]["package_bytes"]["streams_total"]["codebook"] == 56


def element_text(html: str, element_id: str) -> str:
    class Elements(HTMLParser):
        def __init__(self) -> None:
            super().__init__()
            self.stack: list[tuple[str, str | None]] = []
            self.content: list[str] = []
        def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            if tag not in ("meta", "br", "hr", "input", "img", "link"):
                self.stack.append((tag, dict(attrs).get("id")))
        def handle_endtag(self, tag: str) -> None:
            if self.stack and self.stack[-1][0] == tag:
                self.stack.pop()
        def handle_data(self, data: str) -> None:
            if any(identity == element_id for _, identity in self.stack):
                self.content.append(data)
    parser = Elements()
    parser.feed(html)
    return " ".join(parser.content)


DEVICE_BULLETS = {
    "device-gpus": ("one GPU class", "local reference run", "cloud run", "Synthetic l1 GPU", "Synthetic l2 GPU"),
    "device-claim": ("agreement of aggregate metrics across GPU models", "not agreement item by item", "L2"),
    "device-repeats": ("byte-identical", "Original and HQQ4", "0.6B", "first completed score"),
    "device-counts": ("An item counts as changed when its raw or normalized prediction differs across GPU models; the registered text calls this an ARC disagreement.", "Items changed", "Raw count difference", "Normalized count difference", "41", "42", "43", "44", "0.020000"),
    "device-deltas": ("Raw delta move", "PPL ratio change", "Class on PPL and ARC L1", "Class on PPL and ARC L2", "-23", "-7", "0.000300", "package-reduction limit is not part"),
    "device-history": (R.DESIGN_QUOTE, "registered 4 ARC disagreements", "failed on HQQ4", "42", "-3", "+4", "2026-11-01 17:36 UTC", "12", "engineering allowance", "2026-11-01 23:18 UTC", "24", "delta check", "237", "environment check"),
    "device-rule-results": ("Comparer stop: true", "Amended rule stop: false", "Design count 4", "Registered changed 4", "12-count amendment", "24-count amendment", "PASS", "STOP"),
    "device-noise": ("22%", "0.05%", "82%", "6%", "centered normal approximation", "independence", "randomly signed", "HQQ4-sized noise", "independent arm outcomes", "failed its own check", "159", "42", "first percentile", "not measured risks"),
    "device-rule-context": ("HQQ4's result was known", "not a test of the rule", "no across-device delta had been seen"),
    "device-rule-identity": (R.RULE_COMMIT, R.HUB_FREEZE_COMMIT, R.HUB_FREEZE_UTC, "private repository", R.RULE_SOURCE_SHA256, "6ae770e90e0338d1bb7d881b", "2026-11-01T17:03:37Z"),
    "device-band": ("23 items", "cannot be told apart from GPU numerics", "at a limit or at zero", "one Original draw plus three arm draws", "-23", "+5", "not independent", "not an upper bound on noise", "by 1 items", "0.6B", "unmeasured at 32B"),
    "device-cause": ("The items whose normalized prediction changed were near-ties", "0.006", "0.14", "At 0.6B, the normalized prediction of both HQQ8 and Original changed across GPU models on 13 of the same items (HQQ8 changed on 37 items, Original on 61). This count does not test what the weight differences between them do.", "Part of the cause question was checked: the flips are near-ties, which fits device numerics and does not prove the cause.", "BF16 spacing, a possible reason, was not tested.", "Normalized margins: items whose normalized prediction changed versus all items"),
    "device-warnings": ("not robust to near-tie flips", "ARC margin", "PPL margin inside the 0.6B device change", "0.000300000", "unmeasured at 32B"),
    "device-later": ("max(2", "0.01%", "24", "0.040000%", "46 items", "237-item ceiling", "environment check", "never validates a class"),
}


@pytest.mark.parametrize("bullet", DEVICE_BULLETS)
def test_device_bullet_in_its_own_element(aggregate_doc: Record, device_files: tuple[Path, Path], bullet: str) -> None:
    text = element_text(render(aggregate_doc, device_files), bullet)
    assert text, "missing device bullet: " + bullet
    for required in DEVICE_BULLETS[bullet]:
        assert required in text, "device bullet " + bullet + ": " + required


def test_device_denominator_comes_from_aggregate(aggregate_doc: Record, device_files: tuple[Path, Path]) -> None:
    aggregate_doc["body"]["scales"]["qwen3-0.6b"]["arms"]["original"]["n_items"] = 2500
    aggregate_doc["sha256"] = A.sha256(A.canonical_json(aggregate_doc["body"]))
    html = render(aggregate_doc, device_files)
    assert "0.920000 pp" in element_text(html, "device-band"), "device n from aggregate"
    assert "92%" in element_text(html, "device-later"), "planning n from aggregate"


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("offset", [-1, 0, 1])
@pytest.mark.parametrize("profile,note", [("qwen3-0.6b", "(ARC sign is inside the 0.6B device band)"),
                                         ("qwen3-32b", "(ARC sign is inside the 0.6B device band; unmeasured at 32B)")])
def test_arc_sign_note_uses_same_strict_band(aggregate_doc: Record, device_files: tuple[Path, Path], sign: int, offset: int, profile: str, note: str) -> None:
    row = copy.deepcopy(aggregate_doc["body"]["scales"]["qwen3-0.6b"]["arms"]["hqq4"])
    aggregate_doc["body"]["scales"][profile]["arms"]["hqq4"] = row
    row.update(arc_delta_count=sign * (23 + offset), arc_delta_pp=100 * sign * (23 + offset) / row["n_items"])
    aggregate_doc["sha256"] = A.sha256(A.canonical_json(aggregate_doc["body"]))
    html = render(aggregate_doc, device_files)
    scale_name = "0.6B" if profile == "qwen3-0.6b" else "32B"
    scale_table = html.split('<caption>' + scale_name + ': quality with storage</caption>')[1].split('</table>')[0]
    cells = next(r for r in re.findall(r'<tr data-quality="true">(.*?)</tr>', scale_table, re.S) if '<th scope="row">HQQ4</th>' in r)
    assert ("ARC sign is inside" in cells) is (offset < 0), "strict ARC sign band"
    assert (note in cells) is (offset < 0), "scale-specific ARC sign note"


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("side", [-1, 0, 1])
def test_ppl_warning_strict_float_boundary(sign: int, side: int) -> None:
    import math
    band = 0.001
    distance = math.nextafter(band, 0.0 if side < 0 else math.inf) if side else band
    row = {"classification": "WITHIN" if sign > 0 else "OUTSIDE", "ppl_margin": sign * distance,
           "arc_margin_numerator": 10000, "ppl_within": sign > 0, "arc_within": True, "reduction_within": True}
    result = {"deltas": {"arm": {"arc_delta_move": 21, "ppl_ratio_change": band}}}
    text = R.class_text(row, "magnitude", result)
    assert ("PPL margin inside" in text) is (side < 0), "strict PPL band"
    assert "near-tie flips" not in text


def test_interval_levels_match_evaluator_and_page(aggregate_doc: Record, device_files: tuple[Path, Path]) -> None:
    source = (Path(__file__).resolve().parents[2] / "quantlab/evaluate.py").read_text(encoding="utf-8")
    for token in ("0.05 / 6", "0.025, 0.975", "10000", "2129"):
        assert token in source, "interval source parameter: " + token
    text = element_text(render(aggregate_doc, device_files), "comparison-intervals")
    assert (
        "The PPL interval is a 95% percentile bootstrap over fixed text blocks, with 10,000 draws and seed 2129. "
        "The ARC interval comes from two exact binomial intervals, each at level 1 − 0.05/6: one on the share of "
        "items where the arm and Original differ in normalized correctness, and one on the share of those items "
        "that are gains. Its ends are the lowest and highest net change, in percentage points, that the ends of "
        "those two intervals give. The PPL and ARC intervals do not have the same coverage. "
        "They do not measure population uncertainty."
    ) in text, "interval levels and coverage"


def test_reader_labels_resolve_in_their_sections(aggregate_doc: Record, device_files: tuple[Path, Path]) -> None:
    html = render(aggregate_doc, device_files)
    assert "The amended device result gives" in element_text(html, "device-later"), "amended result label"
    assert "46-item allowance" in element_text(html, "device-later"), "allowance label"
    assert "planning allowance" not in element_text(html, "device-later")
    assert (
        "Bound means the score is joined to its validated package. Unbound by design means a score-only Original "
        "checked against the pinned source."
    ) in element_text(html, "results"), "binding definitions"
    reproduction = element_text(html, "reproduction")
    for phrase in (
        "under the registered limit of 4 ARC disagreements.", "These two files support the device statement only.",
        "Model and package binding (loaded anchor: SHA-256 over the tensor names, shapes and BF16 bytes that the score loaded)",
    ):
        assert phrase in reproduction, "reproduction label: " + phrase


def test_prior_work_is_its_own_section_directly_after_storage(aggregate_doc: Record, device_files: tuple[Path, Path]) -> None:
    html = render(aggregate_doc, device_files)
    storage, after_storage = html.split('<section id="storage-comparison">', 1)[1].split('</section>', 1)
    assert 'id="prior-work"' not in storage, "prior work outside storage"
    assert after_storage.startswith('<section id="prior-work-section"><h2>Prior work</h2><p id="prior-work">'), "prior work section follows storage"


def test_opening_sentence_allows_incomplete_arms(aggregate_doc: Record, device_files: tuple[Path, Path]) -> None:
    html = render(aggregate_doc, device_files)
    header = html.split('<header>')[1].split('</header>')[0]
    assert (
        "The study compares the fixed Magnitude recipe with Original, HQQ4 and HQQ8 at two scales. "
        + INCOMPLETE_OPENING
    ) in header, "opening comparison and incomplete result"


@pytest.mark.parametrize("original_state", ["absent", "binding mismatch"])
def test_joined_32b_arm_keeps_measurements_without_joined_original(
    aggregate_doc: Record, device_files: tuple[Path, Path], tmp_path: Path, original_state: str,
) -> None:
    large_runs = list(make_run(tmp_path / "large", "magnitude", "qwen3-32b"))
    if original_state == "binding mismatch":
        encoded, scored = make_run(tmp_path / "large", "original", "qwen3-32b")
        path = encoded / arms.VALIDATION_SUMMARY
        validation = json.loads(path.read_bytes())
        validation["manifest_sha256"] = "f" * 64
        path.write_bytes(A.canonical_json(validation))
        large_runs += [encoded, scored]
    large = A.aggregate(large_runs)["body"]["scales"]["qwen3-32b"]
    aggregate_doc["body"]["scales"]["qwen3-32b"] = large
    aggregate_doc["sha256"] = A.sha256(A.canonical_json(aggregate_doc["body"]))
    html = render(aggregate_doc, device_files)
    assert INCOMPLETE_OPENING in html.split('</header>', 1)[0], "shape opening definition"
    assert INCOMPLETE_RESULTS in element_text(html, "results"), "shape results definition"
    scale_table = html.split('<caption>32B: quality with storage</caption>', 1)[1].split('</table>', 1)[0]
    rows = re.findall(r'<tr\b[^>]*>(.*?)</tr>', scale_table, re.S)
    magnitude = next(row for row in rows if '<th scope="row">Magnitude</th>' in row)
    measured = large["arms"]["magnitude"]
    assert f'<td>{measured["ppl"]:.6f}</td>' in magnitude, "joined arm keeps PPL without joined Original"
    assert f'<td>{measured["correct_norm_count"]} / {measured["n_items"]}</td>' in magnitude, "joined arm keeps ARC without joined Original"
    assert '<span class="label">INCOMPLETE</span>' in magnitude, "joined arm comparison is incomplete"
    assert '<br>bound</td>' in magnitude, "joined arm binding remains bound"
    assert '<td>INCOMPLETE</td><td data-storage="package_bytes">' in magnitude, "joined arm ARC delta is incomplete"
    original = next(row for row in rows if '<th scope="row">Original</th>' in row)
    binding = "missing score" if original_state == "absent" else original_state
    assert f'INCOMPLETE — {binding}</td>' in original, "Original incomplete binding reason"
    margins = html.split('<section id="margins">', 1)[1].split('</section>', 1)[0]
    margin_row = next(row for row in re.findall(r'<tr>(.*?)</tr>', margins, re.S)
                      if '<th scope="row">qwen3-32b Magnitude</th>' in row)
    assert '<th scope="row">qwen3-32b Magnitude</th><td>INCOMPLETE</td><td>INCOMPLETE</td>' in margin_row, "joined arm has no PPL margin without Original"
    assert 'ARC margin numerator INCOMPLETE; INCOMPLETE items; INCOMPLETE pp' in margin_row, "joined arm has no ARC margin without Original"
    assert f'<td>INCOMPLETE</td><td>{measured["package_bytes"]}</td>' in margin_row, "joined arm has no reduction margin without Original"
    intervals = html.split('<section id="comparison-intervals">', 1)[1].split('</section>', 1)[0]
    assert '<th scope="row">qwen3-32b Magnitude</th>' not in intervals, "joined arm has no interval without Original"


def test_device_warnings_makes_no_blanket_margin_claim(aggregate_doc: Record, device_files: tuple[Path, Path]) -> None:
    html = render(aggregate_doc, device_files)
    assert "margin to each limit is printed" not in element_text(html, "device-warnings"), "margin sentence stays deleted"


def test_joined_32b_magnitude_has_margin_when_hqq8_is_absent(
    aggregate_doc: Record, device_files: tuple[Path, Path], tmp_path: Path,
) -> None:
    large_runs = [path for arm in ("original", "magnitude")
                  for path in make_run(tmp_path / "large", arm, "qwen3-32b")]
    large = A.aggregate(large_runs)["body"]["scales"]["qwen3-32b"]
    aggregate_doc["body"]["scales"]["qwen3-32b"] = large
    aggregate_doc["sha256"] = A.sha256(A.canonical_json(aggregate_doc["body"]))
    html = render(aggregate_doc, device_files)
    assert INCOMPLETE_OPENING in html.split('</header>', 1)[0], "shape opening definition"
    assert INCOMPLETE_RESULTS in element_text(html, "results"), "shape results definition"
    scale_table = html.split('<caption>32B: quality with storage</caption>', 1)[1].split('</table>', 1)[0]
    rows = re.findall(r'<tr\b[^>]*>(.*?)</tr>', scale_table, re.S)
    magnitude = next(row for row in rows if '<th scope="row">Magnitude</th>' in row)
    assert f'<span class="label">{large["arms"]["magnitude"]["classification"]}</span>' in magnitude, "joined Magnitude class with absent HQQ8"
    hqq8 = next(row for row in rows if '<th scope="row">HQQ8</th>' in row)
    assert 'INCOMPLETE — missing score</td>' in hqq8, "absent HQQ8 result row"
    margins = html.split('<section id="margins">', 1)[1].split('</section>', 1)[0]
    assert '<th scope="row">qwen3-32b Magnitude</th>' in margins, "joined Magnitude margin with absent HQQ8"
    assert '<th scope="row">qwen3-32b HQQ8</th>' not in margins, "absent HQQ8 has no margin row"
    storage = html.split('<section id="storage-comparison">', 1)[1].split('</section>', 1)[0]
    storage_row = next(row for row in re.findall(r'<tr>(.*?)</tr>', storage, re.S)
                       if '<th scope="row">qwen3-32b</th>' in row)
    assert '<td>not storage-matched: incomplete</td>' in storage_row, "absent HQQ8 storage is incomplete"
