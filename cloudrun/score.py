"""``python -m cloudrun score``: WikiText-2 perplexity and ARC-Easy acc_norm of one arm (PLAN.md P5).

This stage reproduces the archive's ``quantlab.run.score_live_arm`` (``run.py:2158``) and its
audits without importing ``quantlab.run``. In order:

1. ``deterministic_settings()`` first; then the mode check (``dev`` reads the validation split;
   ``final`` reads the test split and needs ``--allow-test`` naming the same profile).
2. The pinned dataset files of that one split, checked before and after ``quantlab.scoring_io``
   reads them (``cloudrun.inputs``); dev keeps ``DEV_MAX_TARGETS`` targets and the first
   ``DEV_ARC_ITEMS`` items, as ``run.py`` did for development.
3. The pinned tokenizer and config; the token audits ``evaluate.audit_wikitext_tokens`` and
   ``audit_arc_tokenization`` and the independent ARC re-derivation ``reference_arc_audit``
   (ported from ``run.py:2101`` with ``reference_root`` as an argument). Final mode then asserts
   ``FINAL_TARGETS`` and ``FINAL_ITEMS`` before any model is loaded.
4. ``hf32_load.load_sharded_model`` with the profile, on one device, no ``device_map``.
5. The runtime audit (flag values, dtype, placement, attention), ``score_arm`` (the port: the
   state anchor before and after each scorer, ``score_wikitext``, then ``score_arc`` with
   ``reference_root``, ``scoring_io.match_scored_inputs`` on both), the runtime audit again, and
   ``score/score-summary.json``.

Batch size 1 and no padding are fixed inside the frozen ``evaluate._forward``:
``model(input_ids=torch.tensor([ids], dtype=torch.long, device=_device(model)))``; the
``evaluate.py`` file hash covers it. Every call to ``score_arc``, ``audit_arc_tokenization`` and
``_references`` passes ``reference_root``, so the frozen Windows default is never read.

Import order (decision log, "P1b host module"): ``dense_transformers_imports()`` runs at import,
before this module imports ``quantlab.evaluate`` or ``quantlab.hf32_load`` (both import
``quantlab.load``, and with it ``transformers.cache_utils``), so a visible vendored hqq stays
unloaded.
"""

from __future__ import annotations

import ast
import hashlib
import os
import re
import sys
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace
from typing import cast

from cloudrun import arms, inputs, runtime, status
from quantlab.dense_imports import dense_transformers_imports
from quantlab.hf32_contract import PROFILES, QWEN3_32B, Arm, Profile
from quantlab.hf32_source import SourceManifest, load_input_pins

dense_transformers_imports()

import numpy as np  # noqa: E402  (after dense_transformers_imports, on purpose)
import torch  # noqa: E402

from quantlab import ErrorCode, ErrorSection, PilotError, state_digest  # noqa: E402
from quantlab.evaluate import (  # noqa: E402
    REFERENCE_HASHES,
    Tokenizer,
    _references,
    audit_arc_tokenization,
    audit_wikitext_tokens,
    canonical_json,
    contained_path,
    score_arc,
    score_wikitext,
)
from quantlab.hf32_load import load_sharded_model  # noqa: E402
from quantlab.load import _deterministic_flags, deterministic_settings  # noqa: E402
from quantlab.scoring_io import (  # noqa: E402
    Record,
    _fail,
    _local_tokenizer,
    _record,
    match_scored_inputs,
)

MODES = arms.MODES
SPLITS: Mapping[str, str] = inputs.MODE_SPLITS
DEV_MAX_TARGETS = 8192
DEV_ARC_ITEMS = 100
FINAL_TARGETS = 299_077
FINAL_ITEMS = 2_376
SCORE_DIR = "score"
SUMMARY_NAME = "score-summary.json"
SUMMARY_FORMAT = "cloudrun-score-summary-v1"
NLL_DTYPE = "<f8"
ITEMS_DTYPE = "jsonl"
# The values deterministic_settings() sets; the runtime audit asserts each one.
EXPECTED_FLAGS: Mapping[str, object] = {
    "seed": 2129,
    "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
    "deterministic_algorithms": True,
    "warn_only": False,
    "cudnn_benchmark": False,
    "cudnn_deterministic": True,
    "cuda_matmul_allow_tf32": False,
    "cudnn_allow_tf32": False,
}
# The scoring fingerprint (PLAN.md P5 runtime_fingerprint, P10a FINGERPRINT_FIELDS).
FINGERPRINT_FIELDS = (
    "device",
    "flavor",
    "driver",
    "torch",
    "cuda",
    "cudnn",
    "attention_implementation",
    "deterministic_flags",
    "cuda_matmul_allow_tf32",
    "cudnn_allow_tf32",
    "reference_hashes",
    "model_dtype",
    "placement",
)
AUDIT_NAMES = (
    "audit_wikitext_tokens",
    "audit_arc_tokenization",
    "reference_arc_audit",
    "runtime_before_scoring",
    "runtime_after_scoring",
)


class ScoreRefused(Exception):
    """The score request or its runtime breaks a rule of the score stage."""

    refusal_id = "score-refused"

    def __init__(self, message: str, *, refusal_id: str | None = None) -> None:
        super().__init__(message)
        if refusal_id is not None:
            self.refusal_id = refusal_id


@dataclass(frozen=True)
class ScoreRequest:
    """One score stage. Every path enters here.

    ``model_dir`` is the pinned model snapshot (config and tokenizer for every arm, weights for
    Original). Original resolves its weights from ``model_dir``; any other arm passes the dense
    ``source`` it decoded, the validated ``anchor``, and the input package's ``input_run_id`` and
    ``input_manifest_sha256`` (P6).
    """

    arm: Arm
    profile: Profile
    mode: str
    allow_test: str | None
    model_dir: Path
    data_layout: str
    data_roots: Mapping[str, Path]
    reference_root: Path
    out: Path
    device: str
    run_id: str | None = None
    hf_job_id: str | None = None
    flavor: str | None = None
    model_pins: Path | None = None
    dataset_pins: Path = inputs.DATASET_PINS_PATH
    dataset_pins_sha256: str = inputs.DATASET_PINS_SHA256
    source: SourceManifest | None = None
    anchor: str | None = None
    input_run_id: str | None = None
    input_manifest_sha256: str | None = None
    validated_anchor: str | None = None
    input_validation: Callable[[], Mapping[str, object]] | None = None


@dataclass
class Prepared:
    """Inputs and audits, ready for a model; produced before any weight is read."""

    split: str
    max_targets: int | None
    rows: list[str]
    items: list[Record]
    tokenizer: Tokenizer
    config_sha256: str
    dataset_files: dict[str, inputs.DatasetFile]
    audits: dict[str, Record] = field(default_factory=dict)


def check_mode(mode: str, profile: Profile, allow_test: str | None) -> str:
    """The split this mode reads. ``final`` needs ``--allow-test`` naming this profile."""
    arms.check_mode(mode, profile.name, allow_test)
    return SPLITS[mode]


def check_device(device: str) -> str:
    """One explicit device: ``cpu`` or ``cuda:<index>``; never a device map."""
    kind, _, index = device.partition(":")
    if device != "cpu" and (kind != "cuda" or not index.isdigit() or str(int(index)) != index):
        raise ScoreRefused("device must be 'cpu' or 'cuda:<index>'")
    return device


def check_arm_inputs(request: ScoreRequest) -> None:
    """Original reads its own snapshot; any other arm needs its dense source and package ids."""
    decoded = (
        request.source,
        request.anchor,
        request.input_run_id,
        request.input_manifest_sha256,
    )
    if request.arm is Arm.ORIGINAL and (
        request.source is not None or request.anchor is not None
        or ((request.input_run_id is None) != (request.input_manifest_sha256 is None))
    ):
        raise ScoreRefused("the original arm takes no dense source or incomplete input package")
    if request.arm is not Arm.ORIGINAL and any(value is None for value in decoded):
        raise ScoreRefused("a decoded arm needs its dense source, anchor and input package")


def reference_arc_audit(
    tokenizer: Tokenizer, items: list[Record], audited: Record, *, reference_root: Path
) -> str:
    """Independently re-derive every scored choice with the pinned harness ``_encode_pair``.

    Port of ``quantlab.run.reference_arc_audit`` (``run.py:2101``) with ``reference_root`` in place
    of ``REAL_PROJECT_ROOT / "artifacts/reference"``. Returns the re-derived
    ``tokenization_sha256``, which must equal the audited one.
    """
    source = reference_root / "model.py"
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != REFERENCE_HASHES["model.py"]:
        _fail(ErrorCode.PROTOCOL_INVALID, ErrorSection.ARC)
    module = ast.parse(raw)
    cls = next(n for n in module.body if isinstance(n, ast.ClassDef) and n.name == "TemplateLM")
    method = next(
        n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_encode_pair"
    )
    namespace: Record = {}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"), namespace)
    reference = cast(
        Callable[[object, str, str], tuple[list[int], list[int]]], namespace["_encode_pair"]
    )
    carrier = SimpleNamespace(
        backend="causal",
        tok_encode=lambda text: tokenizer.encode(text, add_special_tokens=False),
    )
    records: list[Record] = []
    for item in items:
        texts = cast(list[str], _record(item["choices"])["text"])
        contexts: list[list[int]] = []
        continuations: list[list[int]] = []
        for text in texts:
            context, continuation = reference(
                carrier, f"Question: {item['question']}\nAnswer:", " " + text
            )
            contexts.append(context)
            continuations.append(continuation)
        records.append(
            {
                "item_id": item["id"],
                "context_ids": contexts,
                "continuation_ids": continuations,
                "character_lengths": [len(text) for text in texts],
            }
        )
    derived = hashlib.sha256(canonical_json(records)).hexdigest()
    if derived != audited["tokenization_sha256"]:
        _fail(ErrorCode.PROTOCOL_INVALID, ErrorSection.ARC)
    return derived


def write_record(path: Path, record: Record, root: Path) -> None:
    """Write canonical JSON once (exclusive create), inside ``root``, flushed to disk."""
    contained_path(root, path)
    with path.open("xb") as stream:
        stream.write(canonical_json(record))
        stream.flush()
        os.fsync(stream.fileno())


def score_arm(
    model: torch.nn.Module,
    tokenizer: Tokenizer,
    rows: list[str],
    items: list[Record],
    audits: Record,
    directory: Path,
    root: Path,
    anchor: str,
    *,
    max_targets: int | None,
    reference_root: Path,
) -> Record:
    """Port of ``quantlab.run.score_live_arm`` (``run.py:2158``) without the smoke branch.

    The state anchor is checked before and after each scorer; each scorer's record is saved
    before its match, so completed score bytes survive a later failure.
    """
    if state_digest(model.state_dict()) != anchor:
        _fail(ErrorCode.INTEGRITY, ErrorSection.STATE)
    wiki = score_wikitext(model, tokenizer, rows, max_targets, directory / "wikitext", root)
    write_record(directory / "wikitext-score.json", wiki, root)
    match_scored_inputs(wiki, None, audits)
    if state_digest(model.state_dict()) != anchor:
        _fail(ErrorCode.INTEGRITY, ErrorSection.STATE)
    arc = score_arc(model, tokenizer, items, directory / "arc", root, reference_root=reference_root)
    write_record(directory / "arc-score.json", arc, root)
    match_scored_inputs(None, arc, audits)
    if state_digest(model.state_dict()) != anchor:
        _fail(ErrorCode.INTEGRITY, ErrorSection.STATE)
    return {"wikitext": wiki, "arc": arc}


def runtime_fingerprint(
    model: torch.nn.Module, device: str, flavor: str | None, reference_root: Path
) -> Record:
    """The scoring fingerprint, after asserting the value of every flag the score depends on."""
    flags = _deterministic_flags()
    wrong = sorted(name for name in EXPECTED_FLAGS if flags.get(name) != EXPECTED_FLAGS[name])
    if wrong or set(flags) != set(EXPECTED_FLAGS):
        raise ScoreRefused("runtime audit: flags differ from the required values: " + ", ".join(
            wrong or sorted(set(flags) ^ set(EXPECTED_FLAGS))), refusal_id='score-runtime-audit')
    dtypes = sorted({str(value.dtype) for value in model.parameters()})
    devices = sorted({str(value.device) for value in (*model.parameters(), *model.buffers())})
    attention = getattr(getattr(model, "config", None), "_attn_implementation", None)
    if dtypes != ["torch.bfloat16"]:
        raise ScoreRefused("runtime audit: model parameters are not all bfloat16", refusal_id='score-runtime-audit')
    if devices != [device]:
        raise ScoreRefused("runtime audit: model is not placed on the one requested device", refusal_id='score-runtime-audit')
    if attention != "eager":
        raise ScoreRefused("runtime audit: attention implementation is not eager", refusal_id='score-runtime-audit')
    if getattr(model, "hf_device_map", None) is not None:
        raise ScoreRefused("runtime audit: model carries a device map", refusal_id='score-runtime-audit')
    gpu = None
    if device.startswith("cuda"):
        gpu = torch.cuda.get_device_name(torch.device(device))
    cudnn = torch.backends.cudnn.version()  # type: ignore[no-untyped-call]  # torch stub gap
    fingerprint: Record = {
        "device": "cpu" if gpu is None else gpu,
        "flavor": flavor,
        "driver": runtime._driver_version(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "cudnn": cudnn,
        "attention_implementation": attention,
        "deterministic_flags": dict(flags),
        "cuda_matmul_allow_tf32": flags["cuda_matmul_allow_tf32"],
        "cudnn_allow_tf32": flags["cudnn_allow_tf32"],
        "reference_hashes": _references(reference_root=reference_root),
        "model_dtype": dtypes[0],
        "placement": {"device": device, "single_device": True, "device_map": None},
    }
    return {name: fingerprint[name] for name in FINGERPRINT_FIELDS}


def prepare(request: ScoreRequest) -> Prepared:
    """Steps 1-3: settings, mode, pinned rows of one split, tokenizer, audits, final counts."""
    deterministic_settings()
    split = check_mode(request.mode, request.profile, request.allow_test)
    check_device(request.device)
    check_arm_inputs(request)
    pins = inputs.load_dataset_pins(request.dataset_pins, request.dataset_pins_sha256)
    files = inputs.dataset_files(pins, request.data_roots, request.data_layout, split)
    rows, items = inputs.read_rows(files, mode=request.mode)
    max_targets: int | None = None
    if request.mode == "dev":
        max_targets, items = DEV_MAX_TARGETS, items[:DEV_ARC_ITEMS]
    config_sha256 = inputs.verify_model_assets(
        request.model_dir, request.profile, request.model_pins
    )
    tokenizer = _local_tokenizer(request.model_dir)
    prepared = Prepared(split, max_targets, rows, items, tokenizer, config_sha256, files)
    wiki = audit_wikitext_tokens(tokenizer, rows, max_targets)
    arc = audit_arc_tokenization(tokenizer, items, reference_root=request.reference_root)
    derived = reference_arc_audit(tokenizer, items, arc, reference_root=request.reference_root)
    prepared.audits = {
        "audit_wikitext_tokens": wiki,
        "audit_arc_tokenization": arc,
        "reference_arc_audit": {"passed": True, "tokenization_sha256": derived},
    }
    if request.mode == "final":
        check_final_counts(wiki["target_count"], arc["n"])
        check_final_tokens(request.profile, wiki, arc)
    return prepared


def check_final_tokens(profile: Profile, wiki: Record, arc: Record) -> None:
    """Both production profiles use the protocol audits in the authenticated HF32 pins."""
    if profile.name not in PROFILES:
        return  # synthetic profiles have their own test-only tokenizers
    protocol = cast(Record, load_input_pins(QWEN3_32B)["protocol"])
    audits = cast(Record, protocol["audits"])
    for name, actual, key in (("wikitext", wiki, "token_sha256"),
                               ("arc", arc, "tokenization_sha256")):
        expected = cast(Record, cast(Record, audits[f"{name}-audit.json"])["fields"])
        if actual.get(key) != expected[key]:
            raise ScoreRefused(f"final token hash differs from the pin: {name} {key}", refusal_id='score-final-token-pins')


def check_final_counts(n_targets: object, n_items: object) -> None:
    if n_targets != FINAL_TARGETS or n_items != FINAL_ITEMS:
        raise ScoreRefused(
            f"final counts differ: n_targets {n_targets} (expected {FINAL_TARGETS}), "
            f"n_items {n_items} (expected {FINAL_ITEMS})"
        , refusal_id='score-input-counts')


def run_score(
    request: ScoreRequest,
    provenance: status.Provenance,
    precheck: Callable[[], None] | None = None,
) -> Record:
    """The whole stage inside one status line pair; returns the written summary.

    ``precheck`` (P6: the stage chain's request check, when score is its first stage) runs first
    inside the status lines, so a refused request still ends them with ``ok: false``.
    """
    identity = status.StageIdentity(
        stage="score",
        arm=request.arm.value,
        profile=request.profile.name,
        mode=request.mode,
        run_id=request.run_id,
        hf_job_id=request.hf_job_id,
    )
    summary: Record = {}
    with status.stage_status(request.out, identity, provenance, meter=_meter(request)):
        if precheck is not None:
            precheck()
        if request.input_validation is not None:
            binding = request.input_validation()
            request = replace(request, input_run_id=cast(str, binding["run_id"]),
                              input_manifest_sha256=cast(str, binding["manifest_sha256"]),
                              validated_anchor=cast(str, binding["validated_anchor"]))
        if (request.input_run_id is not None
                and arms.RUN_ID_PATTERN.fullmatch(request.input_run_id) is None):
            raise ScoreRefused("input run id is invalid", refusal_id="score-input-run-id")
        if (request.input_manifest_sha256 is not None
                and re.fullmatch(r"[0-9a-f]{64}", request.input_manifest_sha256) is None):
            raise ScoreRefused("input manifest SHA-256 is invalid", refusal_id="score-input-manifest")
        try:
            summary = _score(request, provenance)
        finally:
            error = sys.exception()
            if isinstance(error, PilotError):
                if error.section is ErrorSection.STATE:
                    error.refusal_id = "score-state-anchor"  # type: ignore[attr-defined]  # Preserve PilotError.
                elif error.section is ErrorSection.AUDIT:
                    error.refusal_id = "score-reference-file"  # type: ignore[attr-defined]  # Preserve PilotError.
    return summary


def _meter(request: ScoreRequest) -> status.Meter:
    def measure() -> status.Resources:
        peak_cuda = None
        # torch.cuda.is_initialized has no annotations in the pinned torch.
        initialized = torch.cuda.is_initialized()  # type: ignore[no-untyped-call]
        if request.device.startswith("cuda") and initialized:
            peak_cuda = int(torch.cuda.max_memory_allocated(torch.device(request.device)))
        return status.Resources(
            bytes_written=status.bytes_under(request.out), peak_cuda_bytes=peak_cuda
        )

    return measure


def _score(request: ScoreRequest, provenance: status.Provenance) -> Record:
    deterministic_settings()
    prepared = prepare(request)
    out = request.out
    directory = out / SCORE_DIR
    directory.mkdir(exist_ok=False)
    audits: Record = {
        "wikitext": prepared.audits["audit_wikitext_tokens"],
        "arc": prepared.audits["audit_arc_tokenization"],
    }
    if request.arm is Arm.ORIGINAL:
        resolved = inputs.resolve_model(request.model_dir, request.profile, request.model_pins)
        source, anchor = resolved.source, resolved.source.state_anchor
        if resolved.config_sha256 != prepared.config_sha256:
            raise ScoreRefused("model pins changed between the asset audit and the source audit", refusal_id='score-model-revision')
    else:
        source, anchor = cast(SourceManifest, request.source), cast(str, request.anchor)
    if request.validated_anchor is not None and request.validated_anchor != anchor:
        raise ScoreRefused("source anchor differs from the validation summary",
                           refusal_id="score-state-anchor")
    model, load = load_sharded_model(
        source,
        request.model_dir,
        request.device,
        expected_config_sha256=prepared.config_sha256,
        profile=request.profile,
    )
    loaded_anchor = cast(str, load["state_sha256_after"])
    if loaded_anchor != anchor:
        _fail(ErrorCode.INTEGRITY, ErrorSection.STATE)
    before = runtime_fingerprint(model, request.device, request.flavor, request.reference_root)
    scores = score_arm(
        model,
        prepared.tokenizer,
        prepared.rows,
        prepared.items,
        audits,
        directory,
        out,
        anchor,
        max_targets=prepared.max_targets,
        reference_root=request.reference_root,
    )
    after = runtime_fingerprint(model, request.device, request.flavor, request.reference_root)
    if after != before:
        raise ScoreRefused("runtime audit: the fingerprint changed during scoring", refusal_id='score-runtime-audit')
    wiki, arc = _record(scores["wikitext"]), _record(scores["arc"])
    if request.mode == "final":
        check_final_counts(wiki["target_count"], arc["n"])
    summary = _summary(request, provenance, prepared, load, before, after, wiki, arc)
    write_record(directory / SUMMARY_NAME, summary, out)
    return summary


def _summary(
    request: ScoreRequest,
    provenance: status.Provenance,
    prepared: Prepared,
    load: Record,
    before: Record,
    after: Record,
    wiki: Record,
    arc: Record,
) -> Record:
    nll_path = request.out / cast(str, wiki["nll_file"])
    nll = np.load(nll_path, allow_pickle=False)
    items_path = request.out / cast(str, arc["items_file"])
    items_lines = items_path.read_bytes().count(b"\n")
    if str(nll.dtype.str) != NLL_DTYPE or nll.shape != (wiki["target_count"],):
        raise ScoreRefused("nll.npy is not one float64 value per target", refusal_id='score-input-counts')
    if items_lines != arc["n"]:
        raise ScoreRefused("items.jsonl does not hold one line per item", refusal_id='score-input-counts')
    audits: Record = {
        **prepared.audits,
        "runtime_before_scoring": {"passed": True},
        "runtime_after_scoring": {"passed": True, "equal_to_before": after == before},
    }
    return {
        "format": SUMMARY_FORMAT,
        "profile": request.profile.name,
        "model_id": request.profile.model_id,
        "model_revision": request.profile.revision,
        "arm": request.arm.value,
        "mode": request.mode,
        "split": prepared.split,
        "max_targets": prepared.max_targets,
        "n_targets": wiki["target_count"],
        "n_items": arc["n"],
        "ppl": wiki["ppl"],
        "acc": arc["acc"],
        "acc_norm": arc["acc_norm"],
        "correct_count": arc["correct_count"],
        "correct_norm_count": arc["correct_norm_count"],
        "nll": {
            "path": wiki["nll_file"],
            "sha256": wiki["nll_sha256"],
            "dtype": NLL_DTYPE,
            "count": int(nll.shape[0]),
            "nbytes": nll_path.stat().st_size,
        },
        "items": {
            "path": arc["items_file"],
            "sha256": arc["items_sha256"],
            "dtype": ITEMS_DTYPE,
            "count": items_lines,
            "nbytes": items_path.stat().st_size,
        },
        "loaded_state_anchor": load["state_sha256_after"],
        "input_run_id": request.input_run_id,
        "input_manifest_sha256": request.input_manifest_sha256,
        "fingerprint": before,
        "audits": {name: audits[name] for name in AUDIT_NAMES},
        "datasets": {
            name: {"split": file.split, "sha256": file.sha256, "nbytes": file.nbytes}
            for name, file in prepared.dataset_files.items()
        },
        "dataset_pins_sha256": request.dataset_pins_sha256,
        "model_pins_sha256": request.profile.pins_sha256,
        "config_sha256": prepared.config_sha256,
        "load": {
            "tied_storage_groups": load["tied_storage_groups"],
            "buffer_hashes": load["buffer_hashes"],
            "state_sha256_before": load["state_sha256_before"],
        },
        "run_id": request.run_id,
        "hf_job_id": request.hf_job_id,
        "provenance": asdict(provenance),
        "wikitext": wiki,
        "arc": arc,
    }
