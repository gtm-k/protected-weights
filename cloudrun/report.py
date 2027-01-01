"""Render a pulled aggregate as one static HTML file, with the pinned P8b device record.

The two secondary files serve only the device statement. They never supply or
replace a study score. The laptop needs only the standard library.
"""
from __future__ import annotations

import argparse
import html
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from cloudrun import arms, limits
from cloudrun.aggregate import (
    FORMAT,
    INTERPRETATION_LIMITS,
    MATCHED_BITS_MAX,
    canonical_json,
    read_json,
    sha256,
)

Record = dict[str, Any]
# PLAN.md decision log, "Steps 7 to 10 on 0.6B"; checked against the files at authoring.
COMPARER_SHA256 = "740bbe3ddc82a0d634fdfe8770cc7a21c4865163076847d42e3b27608adb7bcc"
D11_RESULT_SHA256 = "b3b568ae1295c6d831adc59076ff466097f57730812b358a2454e4aedb409bb8"
RULE_SOURCE_SHA256 = "f8e6625c97c2fa66ecbe758fe581e21163cb14e6869349da4fae13cf532aa751"
RULE_COMMIT = "fd3f3a184130a2a9246e57f1ae3965c8e89e18cc"
HUB_FREEZE_COMMIT = "845346892e1b3472583c0f42a920f8704d25e20b"
HUB_FREEZE_UTC = "2026-11-01T23:48:46Z"
# Literal source text: DESIGN.md sections 5.5 and 6, respectively.
DESIGN_QUOTE = "PPL is within 0.1% relative and ARC within 4 items (0.17 pp)"
PRIOR_WORK = (
    "SpQR isolates error-sensitive outlier weights at higher precision and quantizes the remainder to 3–4 bits "
    "(2023, arXiv:2306.03078). SqueezeLLM uses sensitivity-based nonuniform fitted quantization plus "
    "dense/sparse decomposition for outliers and sensitive weights (ICML 2024, arXiv:2306.07629). "
    "This recipe keeps the k largest absolute weights in each group of 128 as exact BF16 words. "
    "Here k is the number of weights whose magnitude label, scaled 0 to 127 against the group's largest "
    "absolute value, is a prime number. The other weights use a fixed uniform template of seven levels, "
    "with exactly ten assignment and scale updates and no test-driven parameter search in that fit. "
    "The Magnitude selector itself was selected after local outcomes, as the interpretation limits explain. "
    "On the evidence inspected, the three differences are magnitude selection, the Prime-derived per-group count, "
    "and a fixed uniform template with ten scale updates; a targeted review, not an exhaustive novelty or patent search, "
    "supplied this comparison. Low bit width, fitting and protected exceptions are established by prior work, "
    "so this study claims no novelty from them; neither SpQR nor SqueezeLLM was benchmarked. "
    "The study makes no claim about speed or memory use. Quality is scored after dense BF16 reconstruction."
)
ARCHIVED_BYTES = {"magnitude": 1083120227, "hqq4": 873034928}
L2_BYTES = {"original": 1519182365, "magnitude": 1083167713, "hqq4": 873131481, "hqq8": 1093332553}
# PLAN.md decision log D10/D11; d10-noise-model.json and step8-margins.json.
# These observations are prose source material, not additional score inputs.
RESAMPLING_ANY_TRIP = {"12": 0.8172, "16": 0.5005, "20": 0.2119, "24": 0.0586, "30": 0.006}
RESAMPLING_PREDICTED_HQQ4 = 159
RESAMPLING_CONDITIONS = (
    "It adds randomly signed, whole per-choice HQQ4 device-difference vectors to each arm's L1 "
    "scores, matched by choice count. It assumes other arms have HQQ4-sized noise, which was "
    "unmeasured. It assumes independent arm outcomes when combining their stop probabilities."
)
NEAR_TIE_MARGINS = {
    "original": {"median_margin_changed": 0.005794093206835327, "median_margin_all": 0.1403164418084049},
    "magnitude": {"median_margin_changed": 0.005282827786036837, "median_margin_all": 0.14718712764362682},
    "hqq4": {"median_margin_changed": 0.0064163224134610175, "median_margin_all": 0.1385708733931696},
    "hqq8": {"median_margin_changed": 0.006019606250334597, "median_margin_all": 0.14145100312965864},
}
SHARED_HQQ8_ORIGINAL_FLIPS = 13
HQQ8_NORM_FLIPS = 37
ORIGINAL_NORM_FLIPS = 61
# runs-ledger/jobs/<run_id>.json: only job identity and submission UTC were read.
SCORE_JOBS = (
    {"arm": "hqq4", "run_id": "20261101T170335Z-d2023b12", "hf_job_id": "6ae770e90e0338d1bb7d881b", "utc": "2026-11-01T17:03:37Z"},
    {"arm": "hqq4 repeat", "run_id": "20261101T171818Z-bdf2c1fa", "hf_job_id": "6ae7745dc78863f9c62fba54", "utc": "2026-11-01T17:18:21Z"},
    {"arm": "original", "run_id": "20261101T234857Z-97799e5a", "hf_job_id": "6ae7cfec0e0338d1bb7daeb0", "utc": "2026-11-01T23:48:59Z"},
    {"arm": "magnitude", "run_id": "20261101T235828Z-abe07064", "hf_job_id": "6ae7d227c78863f9c62fee06", "utc": "2026-11-01T23:58:30Z"},
    {"arm": "hqq8", "run_id": "20261102T000900Z-1eb1e9df", "hf_job_id": "6ae7d49f0e0338d1bb7db124", "utc": "2026-11-02T00:09:03Z"},
    {"arm": "original repeat", "run_id": "20261102T002005Z-b8f9501a", "hf_job_id": "6ae7d737c78863f9c62ff0da", "utc": "2026-11-02T00:20:07Z"},
)
DISPLAY = {"original": "Original", "magnitude": "Magnitude", "hqq4": "HQQ4", "hqq8": "HQQ8"}
STORAGE_FIELDS = ("package_bytes", "bits_per_target_weight", "package_bits_per_parameter")
STYLE = """
:root {color-scheme:light; --ink:#142b43; --muted:#42576b; --paper:#fff;
 --wash:#eef3f8; --line:#b8c7d5; --accent:#214e78; --warning:#74450e;}
*{box-sizing:border-box} body{margin:0;background:var(--paper);color:var(--ink);
 font:17px/1.6 Cambria,Georgia,serif} main{max-width:1500px;margin:auto;padding:48px 4vw 80px}
header{border-left:8px solid var(--accent);padding:8px 0 8px 28px;margin-bottom:40px}
h1{font-size:clamp(2rem,4vw,3.4rem);font-weight:600;line-height:1.12;margin:0 0 18px}
h2,h3,th,caption{font-family:Calibri,'Segoe UI',sans-serif} h2{font-size:1.7rem;margin:0 0 18px}
h3{font-size:1.2rem;margin:24px 0 12px} p,li{max-width:78ch} section{margin:44px 0}
.lede{font-size:1.18rem} .source{font-size:.85rem;color:var(--muted)}
.table-wrap{overflow-x:auto;margin:18px 0} table{border-collapse:collapse;width:100%;font-size:.88rem;
 font-variant-numeric:tabular-nums} caption{text-align:left;font-weight:600;padding:0 0 10px}
th,td{padding:10px 12px;text-align:left;vertical-align:top;border-bottom:1px solid var(--line)}
thead{background:var(--wash)} tbody th{font-weight:600} td{overflow-wrap:anywhere}
.label{font-weight:bold} .note{border-left:4px solid var(--line);padding-left:18px}
.warning{color:var(--warning);font-weight:600} .small{font-size:.85rem}
code{font-size:.85em;overflow-wrap:anywhere} pre{white-space:pre-wrap;overflow-wrap:anywhere}
details{margin:16px 0} summary{cursor:pointer}
summary:focus-visible,a:focus-visible{outline:3px solid var(--accent);outline-offset:4px}
@media(max-width:650px){main{padding:24px 18px}header{padding-left:16px}th,td{padding:8px}}
@media print{main{padding:0} .table-wrap{overflow:visible} body{font-size:10pt} section{break-inside:avoid}}
"""


class ReportRefused(ValueError):
    """The page's aggregate or device evidence is not the admitted record."""


def e(value: object) -> str:
    return html.escape(str(value), quote=False)


def number(value: object, digits: int = 6) -> str:
    return "INCOMPLETE" if value is None else f"{float(value):.{digits}f}"  # type: ignore[arg-type]


def _check_device(comparer: Record, result: Record) -> None:
    if comparer.get("format") != "cloudrun-cross-device-v1" or type(comparer.get("stop")) is not bool:
        raise ReportRefused("comparer is not a cross-device record")
    if result.get("format") != "cloudrun-cross-device-d11-v1" or result.get("stop") is not False:
        raise ReportRefused("D11 requires its format and stop: false")
    if result.get("rule_source_sha256") != RULE_SOURCE_SHA256:
        raise ReportRefused("D11 rule hash differs from the Hub-dated record")
    if result.get("report_sha256") != COMPARER_SHA256:
        raise ReportRefused("D11 comparer hash differs")


def read_device_inputs(comparer: Path, result: Path) -> tuple[Record, Record]:
    records = []
    for path, expected in ((comparer, COMPARER_SHA256), (result, D11_RESULT_SHA256)):
        raw = path.read_bytes()
        if sha256(raw) != expected:
            raise ReportRefused("device input SHA-256 differs from the ledger pin")
        records.append(json.loads(raw))
    _check_device(*records)
    return records[0], records[1]


def _check_aggregate(record: Record) -> Record:
    body = record.get("body")
    if record.get("format") != FORMAT or not isinstance(body, dict) or sha256(canonical_json(body)) != record.get("sha256"):
        raise ReportRefused("aggregate format or body hash differs")
    if body.get("interpretation_limits") != list(INTERPRETATION_LIMITS):
        raise ReportRefused("an interpretation limit is missing or changed")
    for scale in body["scales"].values():
        for row in scale["arms"].values():
            if "ppl" in row and any(row.get(key) is None for key in STORAGE_FIELDS):
                raise ReportRefused("a quality cell lacks its storage cells")
    return body


def table(caption: str, headers: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
    head = "".join(f'<th scope="col">{e(h)}</th>' for h in headers)
    content = "".join("<tr>" + "".join(
        f'<th scope="row">{e(cell)}</th>' if i == 0 else f"<td>{e(cell)}</td>"
        for i, cell in enumerate(row)) + "</tr>" for row in rows)
    return f'<div class="table-wrap"><table><caption>{e(caption)}</caption><thead><tr>{head}</tr></thead><tbody>{content}</tbody></table></div>'


def noise_band(result: Record) -> tuple[int, float]:
    deltas = result["deltas"].values()
    return (max(abs(row["arc_delta_move"]) for row in deltas),
            max(abs(row["ppl_ratio_change"]) for row in result["deltas"].values()))


def class_text(row: Record, arm: str, result: Record, profile: str = "qwen3-0.6b") -> str:
    label = row["classification"]
    if arm == "original":
        return "reference; zero reduction does not meet the compression limit" if "ppl" in row else str(label)
    count_band, ratio_band = noise_band(result)
    # Strict on the WITHIN side: the limit is inclusive, so a move equal to
    # the band still passes. OUTSIDE equality cannot occur at n=2,376: its
    # integer numerator ends in 52 or 48, while the band ends in 00.
    arc_near = row.get("arc_margin_numerator") is not None and abs(row["arc_margin_numerator"]) < count_band * 100
    ppl_near = row.get("ppl_margin") is not None and abs(row["ppl_margin"]) < ratio_band
    can_flip = label == limits.WITHIN or (label == limits.OUTSIDE and row.get("reduction_within") is True
        and (row.get("ppl_within") is True or ppl_near) and (row.get("arc_within") is True or arc_near))
    scale_note = " (0.6B band; unmeasured at 32B)" if profile == "qwen3-32b" else " (0.6B band)"
    if can_flip and arc_near and (row["classification"] == limits.WITHIN or row.get("arc_within") is False):
        label += " — not robust to near-tie flips" + scale_note
    if can_flip and ppl_near and (row["classification"] == limits.WITHIN or row.get("ppl_within") is False):
        label += " — PPL margin inside the 0.6B device change" + scale_note
    return str(label)


def quality_reported(arm: str, row: Record) -> bool:
    return not (arm == "hqq8" and row.get("plausibility", {}).get("plausible") is False)


def results_section(body: Record, result: Record) -> str:
    sections = ['<section id="results"><h2>Results</h2><p>Each arm is compared with its own scale’s Original. '
                'Original is the reference; its zero reduction does not meet the compression limit. '
                "An arm is INCOMPLETE when its own score, or its scale's Original score, is absent or fails its package join. "
                'An arm whose own score joins keeps its measured values beside that label. '
                'Bound means the score is joined to its validated package. Unbound by design means a score-only Original '
                'checked against the pinned source.</p>']
    band, _ = noise_band(result)
    for profile, scale in body["scales"].items():
        scale_name = "0.6B" if profile == "qwen3-0.6b" else "32B"
        rows = []
        for arm in arms.ARMS:
            row = scale["arms"][arm]
            if "ppl" not in row:
                rows.append(f'<tr><th scope="row">{DISPLAY[arm]}</th><td colspan="8">INCOMPLETE — {e(row["binding_state"])}</td></tr>')
                continue
            if not quality_reported(arm, row):
                rows.append(f'<tr><th scope="row">{DISPLAY[arm]}</th><td colspan="3">Not reported: plausibility check failed</td>'
                            f'<td>{e(row["package_bytes"])}</td><td>{number(row["bits_per_target_weight"])}</td>'
                            f'<td>{number(row["package_bits_per_parameter"])}</td><td>{number(row.get("reduction_percent"), 4)}%</td>'
                            f'<td>{e(row["binding_state"])}</td></tr>')
                continue
            bits = number(row["bits_per_target_weight"])
            if arm == "magnitude":
                bits += ' (<q>3-bit</q> nominal label for unprotected codes only)'
            delta = number(row.get("arc_delta_pp"))
            if arm != "original" and row.get("arc_delta_count") is not None and abs(row["arc_delta_count"]) < band:
                sign_note = '(ARC sign is inside the 0.6B device band; unmeasured at 32B)' if profile == "qwen3-32b" else '(ARC sign is inside the 0.6B device band)'
                delta += ' <span class="small">' + sign_note + '</span>'
            rows.append('<tr data-quality="true">'
                f'<th scope="row">{DISPLAY[arm]}</th><td>{number(row["ppl"])}</td>'
                f'<td>{e(row["correct_norm_count"])} / {e(row["n_items"])}</td><td>{delta}</td>'
                f'<td data-storage="package_bytes">{e(row["package_bytes"])}</td>'
                f'<td data-storage="bits_per_target_weight">{bits}</td>'
                f'<td data-storage="package_bits_per_parameter">{number(row["package_bits_per_parameter"])}</td>'
                f'<td>{number(row.get("reduction_percent"), 4)}%</td>'
                f'<td><span class="label">{e(class_text(row, arm, result, profile))}</span><br>{e(row["binding_state"])}</td></tr>')
        headers = ("Arm", "PPL", "ARC normalized correct / n", "ARC delta (pp)", "Complete bytes",
                   "Bits per target weight", "Package bits per unique parameter", "Reduction", "Class and binding")
        head = "".join(f'<th scope="col">{e(h)}</th>' for h in headers)
        sections.append(f'<h3>{scale_name}</h3><div class="table-wrap"><table><caption>{scale_name}: quality with storage</caption>'
                        f'<thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>')
        if scale["driver_drift"]:
            sections.append('<p>32B driver drift was admitted by two Original scores with equal NLL and item hashes. '
                            'The driver is reported and does not gate within this scale. Drivers: '
                            + e(", ".join(str(d["driver"]) for d in scale["drivers"])) + '.</p>')
        devices = sorted({str(r["device"]) for r in scale["arms"].values() if "device" in r})
        sections.append('<p class="source">GPU class for this column: ' + e(", ".join(devices) or "INCOMPLETE") + '.</p>')
    sections.append('</section>')
    return "".join(sections)


def margins_section(body: Record, result: Record) -> str:
    rows = []
    for profile, scale in body["scales"].items():
        for arm, row in scale["arms"].items():
            if "ppl" not in row or not quality_reported(arm, row):
                continue
            rows.append((f"{profile} {DISPLAY[arm]}", number(row.get("ppl_ratio")), number(row.get("ppl_margin")),
                         f'ARC margin numerator {row.get("arc_margin_numerator", "INCOMPLETE")}; '
                         f'{number(None if row.get("arc_margin_numerator") is None else row["arc_margin_numerator"] / 100)} items; '
                         f'{number(row.get("arc_margin_pp"))} pp',
                         row.get("reduction_bytes", "INCOMPLETE"), row["package_bytes"],
                         number(row["bits_per_target_weight"]), number(row["package_bits_per_parameter"]),
                         class_text(row, arm, result, profile)))
    return ('<section id="margins"><h2>Margins to the limits</h2>'
            f'<p>PPL ratio ≤ {limits.PPL_RATIO_MAX}, ARC change ≥ {limits.ARC_CHANGE_MIN_PP:.2f} pp, '
            f'and reduction &gt; {limits.REDUCTION_MIN_EXCLUSIVE_BYTES} bytes. PPL uses float64. '
            'ARC uses the integer numerator: delta count × 100 minus limit × n. Positive margins pass; '
            'zero passes for PPL and ARC, but zero reduction fails. The class does not change when a warning is added.</p>'
            + table("The same integers classify each arm and give its ARC margin", (
                "Scale and arm", "PPL ratio", "PPL ratio margin", "ARC margin", "Reduction margin (bytes, exclusive)",
                "Complete bytes", "Bits per target weight", "Package bits per unique parameter", "Class"), rows) + '</section>')


def intervals_section(body: Record) -> str:
    rows = []
    for profile, scale in body["scales"].items():
        for arm, row in scale["arms"].items():
            if "comparisons" not in row or not quality_reported(arm, row):
                continue
            comparison = row["comparisons"]
            rows.append((profile + " " + DISPLAY[arm],
                         " to ".join(number(v) for v in comparison["ppl_interval"]),
                         " to ".join(number(v) for v in comparison["arc_interval"]),
                         comparison["g"], comparison["l"], row["package_bytes"],
                         number(row["bits_per_target_weight"]), number(row["package_bits_per_parameter"])))
    return ('<section id="comparison-intervals"><h2>Fixed-text sensitivity</h2>'
            '<p>These intervals come from the saved paired scores through compare_scores. '
            'The PPL interval is a 95% percentile bootstrap over fixed text blocks, with 10,000 draws and seed 2129. '
            'The ARC interval comes from two exact binomial intervals, each at level 1 − 0.05/6: one on the share of '
            'items where the arm and Original differ in normalized correctness, and one on the share of those items '
            'that are gains. Its ends are the lowest and highest net change, in percentage points, that the ends of '
            'those two intervals give. The PPL and ARC intervals do not have the same coverage. '
            'They do not measure population uncertainty.</p>'
            + table("Fixed-text sensitivity against the scale’s Original", (
                "Scale and arm", "PPL ratio interval", "ARC delta interval (pp)", "Gains", "Losses", "Complete bytes",
                "Bits per target weight", "Package bits per unique parameter"), rows) + '</section>')


def storage_section(body: Record) -> str:
    rows = []
    breach_notes = []
    for profile, scale in body["scales"].items():
        recipe, hqq8 = scale["arms"]["magnitude"], scale["arms"]["hqq8"]
        if all("bits_per_target_weight" in r for r in (recipe, hqq8)):
            difference = abs(recipe["bits_per_target_weight"] - hqq8["bits_per_target_weight"])
            label = "matched storage" if difference <= MATCHED_BITS_MAX else "not storage-matched"
            rows.append((profile, number(recipe["bits_per_target_weight"]), number(hqq8["bits_per_target_weight"]), number(difference), label))
        else:
            rows.append((profile, "INCOMPLETE", "INCOMPLETE", "INCOMPLETE", "not storage-matched: incomplete"))
        if not quality_reported("hqq8", hqq8):
            breach_notes.append(f'<p>{e(profile)}: HQQ8 failed the registered plausibility check and is not reported at this scale '
                                f'(PPL ratio ≤ {limits.HQQ8_PPL_RATIO_MAX}; ARC change ≥ {limits.HQQ8_ARC_CHANGE_MIN_PP:.1f} pp).</p>')
    plausibility_rows = [(profile, "INCOMPLETE" if "plausibility" not in scale["arms"]["hqq8"] else
        ("PASS" if scale["arms"]["hqq8"]["plausibility"]["plausible"] else "FAILED; quality not reported")) for profile, scale in body["scales"].items()]
    local = body["scales"]["qwen3-0.6b"]["arms"]
    archive_note = (f'<p>At 0.6B, complete bytes are Magnitude {L2_BYTES["magnitude"]:,} and HQQ4 {L2_BYTES["hqq4"]:,} on this page, '
        f'beside Magnitude {ARCHIVED_BYTES["magnitude"]:,} and HQQ4 {ARCHIVED_BYTES["hqq4"]:,} in the earlier 0.6B study '
        "(this project's own archived runs). Magnitude's code, mask, protected-value, scale and untouched-weight streams, "
        "and HQQ4's packed, scale, zero and untouched-weight streams, are each equal in size to the earlier study. "
        'The differences are file headers, non-weight files and, for Magnitude only, a coefficient template stored '
        'with each target tensor (10,976 bytes in total, against 56 bytes stored once in the earlier study).</p>'
        if all(local[arm].get("package_bytes") == size for arm, size in L2_BYTES.items()) else "")
    return ('<section id="storage-comparison"><h2>Storage comparison</h2><p>Bits per target weight = 8 × target payload bytes '
            '(codes, masks, protected values, scales and zeros) / target elements. Embeddings, lm_head and norms are not targets. '
            'Package bits per parameter = 8 × complete bytes / unique parameters. Tied weights count once among parameters; '
            'storage counts the bytes actually stored. Complete bytes hold tensor files, the manifest, diagnostics.json for Magnitude, '
            'decoder source, vendored libraries for HQQ, config and tokenizer assets. Original holds weights and assets only. '
            'Magnitude coefficients and container overhead enter complete bytes.</p>' + archive_note
            + table(f"HQQ8 and Magnitude: match requires a difference ≤ {MATCHED_BITS_MAX} bits", (
                "Scale", "Magnitude bits per target", "HQQ8 bits per target", "Absolute difference", "Storage result"), rows)
            + '<p>HQQ4 and Magnitude have different storage; their quality alone does not rank the methods.</p>'
            + f'<p>HQQ8 plausibility requires PPL ratio ≤ {limits.HQQ8_PPL_RATIO_MAX} and ARC change ≥ '
            f'{limits.HQQ8_ARC_CHANGE_MIN_PP:.1f} pp.</p>' + ''.join(breach_notes)
            + table("HQQ8 plausibility", ("Scale", "Result"), plausibility_rows) + '</section>')


def device_context(comparer: Record) -> str:
    names = {side: ", ".join(sorted({r["device"] for r in comparer["fingerprints"][side].values()})) for side in ("l1", "l2")}
    return ('<p id="device-gpus">Each column comes from one GPU class. L1 is the local reference run: '
            + e(names["l1"]) + '. L2 is the cloud run: ' + e(names["l2"]) + '.</p>'
            '<p id="device-claim">The public claim is agreement of aggregate metrics across GPU models, not agreement item by item. '
            'The 0.6B results come from L2. All arms within a scale use one GPU class.</p>')


def device_repeats() -> str:
    return ('<p id="device-repeats">On one GPU model, scores were byte-identical across repeats for Original and HQQ4 at 0.6B '
            '(NLL and item files). This statement names only the arms where repeat scores were measured. '
            'The first completed score by UTC enters the aggregate; repeats remain evidence only.</p>')


def device_measurements(result: Record, body: Record) -> str:
    storage = body["scales"]["qwen3-0.6b"]["arms"]
    def cells(arm: str) -> tuple[object, ...]:
        row = storage[arm]
        return (row.get("package_bytes", "INCOMPLETE"), number(row.get("bits_per_target_weight")), number(row.get("package_bits_per_parameter")))
    rows = [(DISPLAY[arm], r["arc_items_changed"], r["arc_raw_count_diff"], r["arc_count_diff"],
             number(100 * r["ppl_rel_diff"]) + "%", *cells(arm)) for arm, r in result["arms"].items()]
    deltas = [(DISPLAY[arm], d["arc_delta_l1"], d["arc_delta_l2"], d["arc_delta_move"], d["arc_raw_delta_move"],
               number(d["ppl_ratio_l1"]), number(d["ppl_ratio_l2"]), number(d["ppl_ratio_change"]),
               d["class_on_ppl_and_arc_l1"], d["class_on_ppl_and_arc_l2"], "PASS" if d["within_delta_limit"] else "STOP", *cells(arm)) for arm, d in result["deltas"].items()]
    return ('<div id="device-counts"><p>An item counts as changed when its raw or normalized prediction differs across GPU models; '
        'the registered text calls this an ARC disagreement.</p>' + table("L2 minus L1, same weights", (
        "Arm", "Items changed", "Raw count difference", "Normalized count difference", "PPL relative difference",
        "Complete bytes", "Bits per target weight", "Package bits per unique parameter"), rows) + '</div>'
        '<div id="device-deltas">' + table("Delta = arm minus Original; movement = L2 delta minus L1 delta", (
        "Arm", "ARC delta L1", "ARC delta L2", "Normalized delta move", "Raw delta move", "PPL ratio L1", "PPL ratio L2",
        "PPL ratio change", "Class on PPL and ARC L1", "Class on PPL and ARC L2", "Delta check",
        "Complete bytes", "Bits per target weight", "Package bits per unique parameter"), deltas)
        + '<p>The package-reduction limit is not part of this class. These classes describe PPL and ARC only.</p></div>')


def device_rule_results(comparer: Record, result: Record) -> str:
    rows = [(DISPLAY[arm], *("PASS" if r["earlier_limits"][k] else "STOP" for k in (
        "design_text_count_4", "registered_items_changed_4", "d10_count_12")),
        "PASS" if r["within_rule"] and r["within_item_ceiling"] else "STOP") for arm, r in result["arms"].items()]
    rule = result["rule"]
    return ('<div id="device-rule-results"><p>Comparer stop: ' + e(str(comparer["stop"]).lower())
        + '. Amended rule stop: ' + e(str(result["stop"]).lower()) + '. Both records are kept; the registered comparer is frozen in the job archive.</p>'
        + table("Earlier limits beside the amended result", ("Arm", "Design count 4", "Registered changed 4", "12-count amendment", "24-count amendment"), rows)
        + f'<p>The amended rule requires relative PPL difference ≤ {number(100 * rule["ppl_relative_tolerance"])}%, '
        f'raw and normalized correct-count differences ≤ {rule["arc_count_max"]} items per arm, normalized delta movement ≤ '
        f'{rule["arc_delta_move_max"]} items, and at most {rule["arc_items_changed_max"]} items changed per arm. '
        'All boundaries pass. A net count can hide canceling flips; a delta can hide a common shift. '
        'The environment is equal except device, driver and flavor. Magnitude and Original anchors remain hard gates; '
        'HQQ anchors are reported beside same-device self-determinism, equal inputs and HQQ8 plausibility.</p></div>')


def device_rule_history(result: Record) -> str:
    hqq4 = result["arms"]["hqq4"]
    return ('<h3>Rule history</h3><ol id="device-history">'
        '<li>2026-10-22, private study design: <q>' + e(DESIGN_QUOTE) + '</q>. The design allowed the science review to confirm or tighten it.</li>'
        '<li>2026-10-23: the study registered 4 ARC disagreements. It failed on HQQ4 on 2026-11-01, '
        f'with {hqq4["arc_items_changed"]} items changed although raw and normalized count differences met the design text '
        f'at {hqq4["arc_raw_count_diff"]:+d} and {hqq4["arc_count_diff"]:+d}.</li>'
        '<li>2026-11-01 17:36 UTC: the study’s owner approved 12 correct items per arm after the failed registered check. '
        'It was an engineering allowance derived from a quarter of the study’s 2-point limit, not a measured noise bound. '
        'The later review showed that a per-arm allowance does not bound arm-minus-Original movement.</li>'
        '<li>2026-11-01 23:18 UTC: the study’s owner approved 24 per arm, a 24-item normalized delta check, '
        'the 237-item ceiling and the environment check. The conditional estimates below motivated the wider allowance. '
        'The delta check judges the study’s own quantity; the design text measures net count differences.</li></ol>'
        '<p id="device-rule-context">HQQ4\'s result was known when the rule was set, so its row is not a test of the rule. '
        'No cloud Original score existed, so no across-device delta had been seen when the delta check was set. '
        'The amended rule changes the approved design; it is a decision by the study’s owner.</p>')


def device_rule_identity() -> str:
    return (f'<div id="device-rule-identity"><p>Rule commit: <code>{RULE_COMMIT}</code>. Hub commit in a private repository: '
        f'<code>{HUB_FREEZE_COMMIT}</code>, dated {HUB_FREEZE_UTC}, before the first new score. '
        f'The rule-source SHA-256 is <code>{RULE_SOURCE_SHA256}</code>.</p>'
        + table("Score jobs and submission times (UTC); repeats are evidence only", ("Arm", "Run ID", "HF job ID", "UTC"),
            [(j["arm"], j["run_id"], j["hf_job_id"], j["utc"]) for j in SCORE_JOBS]) + '</div>')


def device_noise(result: Record) -> str:
    return ('<h3>Noise estimates</h3><p id="device-noise">A centered normal approximation, assuming independence and using HQQ4’s '
        'correctness changes, estimated a stop in at least one of the three remaining arms at about 22% with 12 '
        'and 0.05% with 24. A resampling model on each arm’s own L1 item scores gave about '
        f'{RESAMPLING_ANY_TRIP["12"] * 100:.2f}% and {RESAMPLING_ANY_TRIP["24"] * 100:.2f}% '
        '(about 82% and 6%). ' + e(RESAMPLING_CONDITIONS) + ' These are conditional estimates, not measured risks. '
        'The resampling model is an uncalibrated sensitivity scenario and failed its own check: '
        f'it predicted about {RESAMPLING_PREDICTED_HQQ4} changed items for HQQ4 against the measured {result["arms"]["hqq4"]["arc_items_changed"]}, '
        'and every arm’s real count fell below its first percentile. Neither estimate is a measured risk or a bound.</p>')


def device_band(result: Record, n: int | None) -> str:
    band, _ = noise_band(result)
    rule = result["rule"]
    return (f'<p id="device-band">An ARC delta smaller than the largest measured delta move, {band} items ({number(100 * band / n if n else None)} pp), '
        'cannot be told apart from GPU numerics, at a limit or at zero. This band comes from one Original draw plus three arm draws '
        'on one pair of GPU models. The moves of '
        + e(", ".join(str(result["deltas"][arm]["arc_delta_move"]) for arm in ("magnitude", "hqq4", "hqq8")))
        + f' all include Original’s {result["arms"]["original"]["arc_count_diff"]:+d}; they are not independent observations. '
        f'It is not an upper bound on noise. It passed the limit of {rule["arc_delta_move_max"]} by '
        f'{rule["arc_delta_move_max"] - band} items. It comes from 0.6B and is unmeasured at 32B. '
        'HQQ8’s sign change across devices is not a finding.</p>')


def device_cause() -> str:
    return ('<div id="device-cause"><p>The items whose normalized prediction changed were near-ties: median normalized margin about 0.006 against about 0.14 over all items. '
        'Part of the cause question was checked: the flips are near-ties, which fits device numerics and does not prove the cause. '
        'BF16 spacing, a possible reason, was not tested. '
        f'At 0.6B, the normalized prediction of both HQQ8 and Original changed across GPU models on {SHARED_HQQ8_ORIGINAL_FLIPS} '
        f'of the same items (HQQ8 changed on {HQQ8_NORM_FLIPS} items, Original on {ORIGINAL_NORM_FLIPS}). '
        'This count does not test what the weight differences between them do.</p>'
        + table("Normalized margins: items whose normalized prediction changed versus all items (private margin record)", (
        "Arm", "Median changed", "Median all"), [(DISPLAY[arm], number(row["median_margin_changed"], 9),
        number(row["median_margin_all"], 9)) for arm, row in NEAR_TIE_MARGINS.items()]) + '</div>')


def device_warnings(result: Record) -> str:
    _, ratio_band = noise_band(result)
    return ('<p id="device-warnings">A class that can change within the ARC margin band is marked '
        '“not robust to near-tie flips” beside its unchanged label. PPL has its own warning, “PPL margin inside the 0.6B device change”, '
        f'using the largest measured ratio change, {number(ratio_band, 9)}. The bands come from 0.6B and are unmeasured at 32B.</p>')


def device_later(result: Record, n: int | None) -> str:
    later = result["later_tolerances"]
    fraction = number(100 * later["arc_delta_move"] / (abs(limits.ARC_CHANGE_MIN_PP) * n / 100) if n else None, 0)
    return ('<p id="device-later">For a later device move, the amended result defines PPL max(2 × largest measured relative difference, 0.01%); '
        'count max(2 × largest count difference, 24); delta max(2 × largest delta movement, 24). '
        f'The amended device result gives {number(100 * later["ppl_relative"])}%, {later["arc_count"]} items and '
        f'{later["arc_delta_move"]} items, respectively. Its {later["arc_items_changed_max"]}-item ceiling and environment check carry over. '
        f'The {later["arc_delta_move"]}-item allowance is about {fraction}% '
        'of the study limit; it checks little and never validates a class.</p>')


def device_section(comparer: Record, result: Record, body: Record) -> str:
    n = body["scales"]["qwen3-0.6b"]["arms"]["original"].get("n_items")
    return ('<section id="device"><h2>Device agreement</h2>' + device_context(comparer) + device_repeats()
        + device_measurements(result, body) + device_rule_results(comparer, result) + device_rule_history(result)
        + device_rule_identity() + device_noise(result) + device_band(result, n) + device_cause()
        + device_warnings(result) + device_later(result, n)
        + '<p class="source">Sources held in the private study record: design §5.5, the dated rule amendments, '
        'the cross-device comparer, the amended device result, the rule freeze, the noise model, the margin check, '
        'and the Original and HQQ4 repeat checks. The comparer, amended-result and rule hashes are printed on this page.</p></section>')


def read_runs_ledger(directory: Path) -> Record:
    """Read-only whitelist: ledger fields never supply a score or a device claim."""
    fields = ("run_id", "spec", "kind", "arm", "profile", "mode", "hf_job_id", "relaunch_of", "state")
    jobs = [{k: row.get(k) for k in fields} for path in sorted((directory / "jobs").glob("*.json"))
            for row in [read_json(path)]]
    raw = (directory / "outcomes.jsonl").read_bytes()
    outcomes = {}
    for line in raw.splitlines():
        if line.strip():
            row = json.loads(line)
            outcomes[row.get("run_id")] = row.get("outcome")
    return {"jobs": jobs, "outcomes": outcomes, "outcomes_sha256": sha256(raw)}


def failed_runs_section(ledger: Record) -> str:
    rows = []
    for job in ledger["jobs"]:
        if job.get("state") != "submitted" and not job.get("hf_job_id"):
            continue
        run = job.get("run_id")
        outcome = ledger["outcomes"].get(run, "no known outcome")
        if outcome == "completed":
            continue
        if outcome == "probe-result":
            outcome = "probe-result (diagnostic probe; not a failed measurement)"
        relaunched = ", ".join(sorted(j["run_id"] for j in ledger["jobs"] if j.get("relaunch_of") == run)) or "none"
        rows.append(tuple(job.get(k) or "none" for k in ("run_id", "spec", "kind", "arm", "profile", "mode"))
                    + (outcome or "none", relaunched))
    return ('<section id="failed-runs"><h2>Failed runs and probes</h2><p>Submitted runs whose last recorded outcome is not completed are listed below. '
        'A single-spec diagnostic probe exits non-zero by construction; its probe-result outcome is separate from a failed measurement.</p>'
        + table("Submitted runs without a completed outcome", ("Run ID", "Spec", "Kind", "Arm", "Scale", "Mode", "Outcome", "Relaunched as"), rows)
        + '<p class="source">Private outcomes record SHA-256: <code>' + e(ledger["outcomes_sha256"]) + '</code>.</p></section>')


def reproduction_section(record: Record, body: Record, ledger: Record) -> str:
    rows = []
    for profile, scale in body["scales"].items():
        for arm, row in scale["arms"].items():
            if "ppl" in row:
                rows.append((profile + " " + DISPLAY[arm], row["model_revision"], row["loaded_state_anchor"],
                             row["manifest_sha256"] or "unbound by design", row["driver"]))
    decoders: list[tuple[str, str, str]] = []
    for profile, scale in body["scales"].items():
        for arm, row in scale["arms"].items():
            decoders.extend((profile + " " + DISPLAY[arm], f["path"], f["sha256"]) for f in row.get("decoder_file_hashes", []))
    return ('<section id="reproduction"><h2>Reproduction</h2><p>Reproduction on another GPU uses '
            '<code>scripts/check_cross_device.py</code> after the comparer, because the comparer on its own reports a stop under the registered limit of 4 ARC disagreements. '
            'The inputs are the first completed scores and their bound encode runs. The aggregate exports aggregate values only; '
            '32B per-item evidence stays in the job. No tuning is part of this comparison.</p>'
            '<p>Aggregate source revision: <code>' + e(body["source_sha"]) + '</code>. Aggregate archive: <code>'
            + e(body["aggregate_revision"] or "not supplied for local run") + '</code>. Score archive: <code>'
            + e(body["score_revision"]) + '</code>. Body SHA-256: <code>' + e(record["sha256"]) + '</code>.</p>'
            '<p>Score provenance: <code>' + e(canonical_json(body["score"]).decode().strip()) + '</code>.</p>'
            + table("Input runs and job ids from the private ledger", ("Run ID", "HF job ID"),
                    [(r["run_id"], next((j.get("hf_job_id") or "none" for j in ledger["jobs"]
                      if j.get("run_id") == r["run_id"]), "none")) for r in record["provenance"]["provenance_runs"]])
            + table("Model and package binding (loaded anchor: SHA-256 over the tensor names, shapes and BF16 bytes that the score loaded)", ("Scale and arm", "Model revision", "Loaded anchor", "Manifest SHA-256", "Driver"), rows)
            + '<details><summary>Decoder file hashes</summary>' + table("Files carried by the decoder package", ("Scale and arm", "File", "SHA-256"), decoders) + '</details>'
            '<details><summary>Unhashed run provenance</summary><pre>'
            + e(json.dumps(record["provenance"], indent=2, sort_keys=True)) + '</pre></details>'
            '<p class="source">Device comparer SHA-256: <code>' + COMPARER_SHA256 + '</code>. Amended device result SHA-256: <code>'
            + D11_RESULT_SHA256 + '</code>. These two files support the device statement only.</p></section>')


def render(record: Record, comparer: Record, result: Record, ledger: Record) -> str:
    body = _check_aggregate(record)
    _check_device(comparer, result)
    local_hqq8 = body["scales"]["qwen3-0.6b"]["arms"]["hqq8"]
    if "plausibility" in local_hqq8 and not quality_reported("hqq8", local_hqq8):
        raise ReportRefused("aggregate contradicts the pinned device records: 0.6B HQQ8 failed plausibility; "
                            "the values stay in aggregate.json for the science review")
    return ('<!doctype html><html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            '<title>Qwen3 quantization study — results and limits</title><style>' + STYLE + '</style></head><body><main>'
            '<header><h1>Qwen3 quantization study</h1><p class="lede">Quality, stored bytes and the limits of the comparison</p>'
            '<p>The study compares the fixed Magnitude recipe with Original, HQQ4 and HQQ8 at two scales. '
            'INCOMPLETE means that the comparison on that row could not be completed. Every quality row carries its storage. Registered means fixed in the private study record before the named comparison. A stop means a check failed and requires review.</p></header>'
            + results_section(body, result) + margins_section(body, result) + intervals_section(body) + storage_section(body)
            + '<section id="prior-work-section"><h2>Prior work</h2><p id="prior-work">' + e(PRIOR_WORK) + '</p></section>'
            + failed_runs_section(ledger) + device_section(comparer, result, body)
            + '<section id="interpretation"><h2>Interpretation limits</h2><ul>'
            + ''.join('<li>' + e(limit) + '</li>' for limit in INTERPRETATION_LIMITS) + '</ul>'
            '<p class="source">Source: the private study design and interpretation decision record.</p></section>'
            + reproduction_section(record, body, ledger) + '</main></body></html>')


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aggregate", type=Path, required=True)
    parser.add_argument("--comparer", type=Path, required=True)
    parser.add_argument("--d11-result", type=Path, required=True)
    parser.add_argument("--runs-ledger", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    content = render(read_json(args.aggregate), *read_device_inputs(args.comparer, args.d11_result), read_runs_ledger(args.runs_ledger))
    with args.out.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(content)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
