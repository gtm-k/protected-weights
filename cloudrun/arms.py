"""Arms, stages, the output layout and the command-line argument set, as data (PLAN.md P6).

This module is the contract that P7, P8a and P10a cite. It imports only the standard library, so
``python -m cloudrun --help`` and P8a's ``jobs.toml`` check need nothing else; tests pin every
value here to its source (``hf32_contract``, ``score``, ``hf32_codec``).

Command line (``cli.py`` builds its parsers from ``STAGE_ARGUMENTS``, ``PROBE_ARGUMENTS`` and
``PLUMBING_ARGUMENTS``)::

    python -m cloudrun <stage> [<stage> ...] --arm <a> --profile <p> --mode <dev|final>
        [--allow-test <p>] --inputs <name>=<dir> ... --out <dir> [--executor E] [--workers N] ...

One invocation runs one or more stages, in ``STAGES`` order, in one process with one ``--out``
folder: a job runs one ``python -m cloudrun`` command (the bootstrap's single entry), and the
encode job's watchdog must see encode and validate as one piece of work. Typical chains:
``encode validate publish`` (an encode job) and ``decode score publish`` (a score job, which
reads the encode job's prefix through ``--inputs input-run=<dir>``). Original has no package
payloads: its ``encode`` writes the Original manifest (``hf32_hqq.build_original_manifest``),
``validate`` re-derives it, and ``decode`` checks the input manifest only; its score reads the
pinned snapshot.

Job-local directories are ``dense/``, ``hqq-scratch/`` and ``decoder-code/`` (the verified
Magnitude decoder and contract copy). ``JOB_LOCAL_ONLY`` excludes each from publication.

``--inputs`` names each read-only input folder: ``INPUT_NAMES``. ``REQUIRED_INPUTS`` gives the
inputs each stage needs; ``input-run`` is optional and, when given, is where ``decode`` and
``score`` find the package and ``validation-summary.json`` (otherwise ``--out``).
"""

from __future__ import annotations

import importlib.util
import re
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

# --------------------------------------------------------------------------- arms


@dataclass(frozen=True)
class ArmSpec:
    """One arm: its encoder, validator and decoder (``module:function`` or a decoder file name in
    ``quantlab/`` that the package carries a copy of), and the device they run on."""

    name: str
    encoder: str
    validator: str
    decoder: str | None
    device: str
    nbits: int | None


ARM_MAP: Mapping[str, ArmSpec] = MappingProxyType(
    {
        "original": ArmSpec(
            name="original",
            encoder="quantlab.hf32_hqq:build_original_manifest",
            validator="quantlab.hf32_hqq:build_original_manifest",
            decoder=None,
            device="cpu",
            nbits=None,
        ),
        "hqq4": ArmSpec(
            name="hqq4",
            encoder="quantlab.hf32_hqq:encode_hqq",
            validator="quantlab.hf32_hqq:validate_hqq",
            decoder="hf32_hqq_decoder.py",
            device="cuda:0",
            nbits=4,
        ),
        "hqq8": ArmSpec(
            name="hqq8",
            encoder="quantlab.hf32_hqq:encode_hqq",
            validator="quantlab.hf32_hqq:validate_hqq",
            decoder="hf32_hqq_decoder.py",
            device="cuda:0",
            nbits=8,
        ),
        "magnitude": ArmSpec(
            name="magnitude",
            encoder="quantlab.hf32_codec:encode_magnitude",
            validator="quantlab.hf32_codec:validate_magnitude",
            decoder="hf32_decoder.py",
            device="cpu",
            nbits=None,
        ),
    }
)
ARMS = tuple(ARM_MAP)
def _profile_names(contract: Path) -> tuple[str, ...]:
    """Read the standard-library contract without importing quantlab's torch entry point."""
    spec = importlib.util.spec_from_file_location("_cloudrun_arm_contract", contract)
    if spec is None or spec.loader is None:
        raise ImportError("profile contract unavailable")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return tuple(module.PROFILES)


PROFILES = _profile_names(Path(__file__).resolve().parents[1] / "quantlab" / "hf32_contract.py")
MODES = ("dev", "final")
DATA_LAYOUTS = ("hub", "local")
EXECUTORS = ("thread", "process")
MAX_WORKERS = 32

# --------------------------------------------------------------------------- stages and layout

# Canonical order; a chain names a strictly increasing subsequence.
STAGES = ("encode", "validate", "decode", "score", "publish")

STATUS_FILE = "status.jsonl"
PACKAGE_DIR = "package"
VALIDATION_SUMMARY = "validation-summary.json"
DENSE_DIR = "dense"
SCORE_DIR = "score"
SCORE_SUMMARY = "score/score-summary.json"
PROGRESS_FILE = "encode-progress.jsonl"
PROBE_FILE = "probe.json"
PUBLISH_RECORD = "publish.json"
TERMINAL_FILE = "publish-end.json"
FAILURE_RECORD = "failed-publish.json"
FAILED_PROBE_FILE = "failed-probe.json"
FAILURE_NAMES = {STATUS_FILE: "failed-status.jsonl", PROGRESS_FILE: "failed-encode-progress.jsonl",
                 PROBE_FILE: FAILED_PROBE_FILE}
HQQ_SCRATCH_DIR = "hqq-scratch"
DECODER_CODE_DIR = "decoder-code"
# What publish copies to the job's prefix, when present. ``dense/`` is never published (A2).
PUBLISHED = (STATUS_FILE, PACKAGE_DIR, VALIDATION_SUMMARY, SCORE_DIR, PROGRESS_FILE, PROBE_FILE)
JOB_LOCAL_ONLY = (DENSE_DIR, HQQ_SCRATCH_DIR, DECODER_CODE_DIR)

INPUT_NAMES = ("model", "wikitext", "arc", "reference", "input-run")
REQUIRED_INPUTS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "encode": ("model",),
        "validate": ("model",),
        "decode": (),
        "score": ("model", "wikitext", "arc", "reference"),
        "publish": (),
    }
)
# Stage arguments that only some stages need (checked after parsing, per chain).
REQUIRED_BY_STAGE: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {"validate": ("run_id",), "score": ("data_layout", "device"), "publish": ("publish_to",)}
)
# Non-Original production codec chains require this bound; test profiles are exempt.
CODEC_REQUIRED_BY_STAGE: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {"encode": ("abort_after_projected_seconds",), "validate": ("abort_after_projected_seconds",)}
)


class StageRefused(Exception):
    """A stage rule failed. Each raise site supplies a fixed, pull-safe identifier."""

    # Preserve the existing traceback identity while sharing the mode rule here.
    __module__ = "cloudrun.stages"

    def __init__(self, message: str, *, refusal_id: str) -> None:
        self.refusal_id = refusal_id
        super().__init__(message)


def check_mode(mode: str, profile_name: str, allow_test: str | None) -> None:
    """Shared mode rule, with no scoring-stack import."""
    if mode not in MODES:
        raise StageRefused(f"unknown mode {mode!r}", refusal_id="mode-unknown")
    if mode == "dev" and allow_test is not None:
        raise StageRefused("--allow-test is accepted only in final mode", refusal_id="dev-allow-test")
    if mode == "final" and allow_test != profile_name:
        raise StageRefused("final mode needs --allow-test naming the profile",
                           refusal_id="final-allow-test")

# --------------------------------------------------------------------------- argument set


@dataclass(frozen=True)
class Argument:
    """One command-line argument, as argparse keywords. ``kind`` is ``text``, ``path``,
    ``int``, ``float``, ``run_id``, ``bool``, ``const`` (store_const into ``dest``) or
    ``inputs`` (``NAME=DIR``)."""

    flag: str
    dest: str
    kind: str
    choices: tuple[str, ...] = ()
    required: bool = False
    group: str | None = None
    const: str | None = None
    nargs: str | int | None = None
    append: bool = False
    metavar: str | tuple[str, ...] | None = None
    default: object = None
    help: str = ""


MODE_GROUP = "mode"
RUN_ID_PATTERN = re.compile(r"[A-Za-z0-9._-]{1,64}")


def run_id(text: str) -> str:
    if RUN_ID_PATTERN.fullmatch(text) is None:
        raise ValueError("run id must match [A-Za-z0-9._-]{1,64}")
    return text


STAGE_ARGUMENTS: tuple[Argument, ...] = (
    Argument("--arm", "arm", "text", ARMS, required=True),
    Argument("--profile", "profile", "text", PROFILES, required=True),
    Argument("--mode", "mode", "text", MODES, group=MODE_GROUP),
    Argument("--dev", "mode", "const", group=MODE_GROUP, const="dev", help="--mode dev"),
    Argument("--final", "mode", "const", group=MODE_GROUP, const="final", help="--mode final"),
    Argument("--allow-test", "allow_test", "text", metavar="PROFILE",
             help="final mode only; must name --profile"),
    Argument("--inputs", "inputs", "inputs", nargs="+", metavar="NAME=DIR", default=(),
             help="read-only inputs: " + ", ".join(INPUT_NAMES)),
    Argument("--data-layout", "data_layout", "text", DATA_LAYOUTS, help="score only"),
    Argument("--out", "out", "path", required=True, metavar="DIR",
             help="job-local output folder"),
    Argument("--publish-to", "publish_to", "path", metavar="DIR",
             help="publish only: the job's own read-write prefix"),
    Argument("--executor", "executor", "text", EXECUTORS,
             help="Magnitude only; default process when --workers > 1, else thread"),
    Argument("--workers", "workers", "int", default=1, help="Magnitude only; 1 to 32"),
    Argument("--abort-after-projected-seconds", "abort_after_projected_seconds", "int",
             metavar="S", help="watchdog: abort when the projected finish passes S"),
    Argument("--decode-timeout-seconds", "decode_timeout_seconds", "float", metavar="S",
             help="decoder child timeout; absent, the job timeout bounds it"),
    Argument("--cgroup-root", "cgroup_root", "path", metavar="DIR",
             help="container memory controller root"),
    Argument("--device", "device", "text", help="score only: cpu or cuda:<index>"),
    Argument("--run-id", "run_id", "run_id"),
    Argument("--hf-job-id", "hf_job_id", "text"),
    Argument("--flavor", "flavor", "text"),
    Argument("--bootstrap-record", "bootstrap_record", "path", metavar="FILE",
             help="the verified bootstrap.json; its code identities reach the status lines"),
)

PROBE_ARGUMENTS: tuple[Argument, ...] = (
    Argument("--arm", "arm", "text", ("magnitude",), required=True),
    Argument("--profile", "profile", "text", PROFILES, required=True),
    Argument("--inputs", "inputs", "inputs", nargs="+", metavar="NAME=DIR", required=True,
             help="model=<dir>"),
    Argument("--out", "out", "path", required=True, metavar="DIR"),
    Argument("--publish-to", "publish_to", "path", metavar="DIR"),
    Argument("--cgroup-root", "cgroup_root", "path", metavar="DIR"),
    Argument("--configuration", "configurations", "text", append=True, required=True,
             metavar="EXECUTOR:WORKERS:SECONDS",
             help="one timed configuration, run in the order given"),
    Argument("--shared", "shared", "text", nargs="+", required=True, metavar="TENSOR",
             help="the 4 shared tensors every configuration encodes first"),
    Argument("--extra", "extra", "text", nargs="+", default=(), metavar="TENSOR",
             help="further targets, in order (default: stratified by depth)"),
    Argument("--run-id", "run_id", "run_id"),
    Argument("--hf-job-id", "hf_job_id", "text"),
    Argument("--flavor", "flavor", "text"),
    Argument("--bootstrap-record", "bootstrap_record", "path", metavar="FILE"),
)

PLUMBING_CHECKS = ("basic", "gpu", "large-object")
# Arguments only the bootstrap-facts checks need (basic, gpu); checked after parsing.
PLUMBING_BOOTSTRAP_ARGUMENTS = (
    "code",
    "bootstrap_record",
    "workdir",
    "code_repo",
    "hub_commit_sha",
    "archive_sha256",
    "source_sha",
    "model_revision",
)
PLUMBING_ARGUMENTS: tuple[Argument, ...] = (
    Argument("--check", "check", "text", PLUMBING_CHECKS, required=True),
    Argument("--run-id", "run_id", "run_id", required=True),
    Argument("--flavor", "flavor", "text", required=True),
    Argument("--out", "out", "path", required=True, metavar="DIR"),
    Argument("--own-prefix", "own_prefix", "path", required=True, metavar="DIR",
             help="own read-write mount"),
    Argument("--code", "code", "path", metavar="DIR", help="the code tree the job runs from"),
    Argument("--bootstrap-record", "bootstrap_record", "path", metavar="FILE"),
    Argument("--workdir", "workdir", "path", metavar="DIR"),
    Argument("--code-repo", "code_repo", "text"),
    Argument("--hub-commit-sha", "hub_commit_sha", "text"),
    Argument("--archive-sha256", "archive_sha256", "text"),
    Argument("--source-sha", "source_sha", "text"),
    Argument("--model-revision", "model_revision", "text"),
    Argument("--readonly-mount", "readonly_mount", "text", nargs=3, append=True,
             metavar=("NAME", "DIR", "REVISION"),
             help="a read-only mount to list and to try a negative write in ('-' for no revision)"),
    Argument("--size-gb", "size_gb", "float", help="large-object only: GB (10^9 bytes) to stream"),
    Argument("--cgroup-root", "cgroup_root", "path", metavar="DIR"),
    Argument("--no-inputs", "no_inputs", "bool", default=False,
             help="explicitly allow a plumbing check with no input verifier"),
)


def chain_is_ordered(stages: tuple[str, ...]) -> bool:
    """A chain names known stages, each once, in ``STAGES`` order."""
    positions = [STAGES.index(stage) for stage in stages if stage in STAGES]
    return (
        bool(stages)
        and len(positions) == len(stages)
        and all(left < right for left, right in zip(positions, positions[1:], strict=False))
    )
