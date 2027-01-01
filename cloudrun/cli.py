"""Command line for ``python -m cloudrun``.

The argument sets are data in ``cloudrun.arms`` (the P6 contract); this module only turns them
into parsers. Every handler imports its module lazily, so ``--help`` and ``<command> --help`` need
nothing beyond the standard library: no quantlab, no launcher module, no ``scrub`` and no
huggingface_hub. Commands without a handler in this revision exit 2 with a message on stderr.

Stage commands (``encode``, ``validate``, ``decode``, ``score``, ``publish``) share one argument
set; the stage names come first and may name a chain, for example
``python -m cloudrun encode validate publish --arm hqq4 ...``.
"""

from __future__ import annotations

import argparse
import importlib
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, TypeVar, overload

from cloudrun import arms

NOT_IMPLEMENTED = 2
STAGE_COMMANDS = arms.STAGES

COMMANDS: tuple[tuple[str, str], ...] = (
    ("plumbing", "cloud plumbing checks (bootstrap facts, own-prefix write, mounts, GPU, large object)"),
    ("encode", "encode one arm into a package on job-local disk"),
    ("validate", "run the full package validator and write validation-summary.json"),
    ("decode", "decode a package to dense BF16 on job-local disk and check the anchor"),
    ("publish", "copy an output to the job's mounted prefix and re-hash it"),
    ("score", "score WikiText-2 perplexity and ARC-Easy acc_norm"),
    ("probe", "time the per-tensor encode and validate paths"),
    ("oracle-compare", "compare a run folder with the parity oracle"),
    ("pull", "pull allow-listed, schema-checked, scrubbed files (launcher only)"),
    ("upload", "build and upload the code archive (launcher only)"),
    ("launch", "submit one job spec under the spend bound (launcher only)"),
    ("scrub", "check files for secrets and private paths"),
)
_KIND_TYPES: dict[str, Any] = {"text": str, "path": Path, "int": int, "float": float,
                               "run_id": arms.run_id}
_Namespace = TypeVar("_Namespace")


class Parser(argparse.ArgumentParser):
    @overload
    def parse_args(self, args: Sequence[str] | None = None,
                   namespace: None = None) -> argparse.Namespace: ...

    @overload
    def parse_args(self, args: Sequence[str] | None, namespace: _Namespace) -> _Namespace: ...

    @overload
    def parse_args(self, *, namespace: _Namespace) -> _Namespace: ...

    def parse_args(self, args: Sequence[str] | None = None,
                   namespace: Any = None) -> Any:
        parsed = super().parse_args(args, namespace)
        if (parsed.command in STAGE_COMMANDS
                and "validate" in (parsed.command, *parsed.then) and parsed.run_id is None):
            self.error("a validate chain requires --run-id")
        return parsed


def add_arguments(parser: argparse.ArgumentParser, arguments: Sequence[arms.Argument]) -> None:
    """Add an ``arms`` argument set to ``parser``; one mutually exclusive group per ``group``."""
    groups: dict[str, argparse._MutuallyExclusiveGroup] = {}
    for argument in arguments:
        target: Any = parser
        if argument.group is not None:
            if argument.group not in groups:
                groups[argument.group] = parser.add_mutually_exclusive_group(required=True)
            target = groups[argument.group]
        options: dict[str, Any] = {"dest": argument.dest, "help": argument.help or None}
        if argument.kind == "const":
            options.update(action="store_const", const=argument.const)
        elif argument.kind == "bool":
            options.update(action="store_true", default=argument.default)
        else:
            options["type"] = str if argument.kind == "inputs" else _KIND_TYPES[argument.kind]
            if argument.choices:
                options["choices"] = argument.choices
            if argument.nargs is not None:
                options["nargs"] = argument.nargs
            if argument.append:
                options["action"] = "append"
            if argument.metavar is not None:
                options["metavar"] = argument.metavar
            if argument.default is not None:
                options["default"] = argument.default
            if argument.group is None:
                options["required"] = argument.required
        target.add_argument(argument.flag, **options)


def build_parser() -> argparse.ArgumentParser:
    parser = Parser(
        prog="python -m cloudrun",
        description="cloud32-v2 runner. Paths enter by argument.",
    )
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    for name, summary in COMMANDS:
        command = commands.add_parser(name, help=summary, description=summary)
        if name in STAGE_COMMANDS:
            command.add_argument(
                "then",
                nargs="*",
                metavar="STAGE",
                help="further stages, in the order " + " ".join(arms.STAGES),
            )
            add_arguments(command, arms.STAGE_ARGUMENTS)
        if name == "probe":
            add_arguments(command, arms.PROBE_ARGUMENTS)
        if name == "plumbing":
            add_arguments(command, arms.PLUMBING_ARGUMENTS)
        if name == "scrub":
            command.add_argument(
                "--check",
                nargs="+",
                type=Path,
                required=True,
                metavar="FILE",
                help="files to check; exit 1 if any pattern matches",
            )
        if name == "oracle-compare":
            command.add_argument("--out", type=Path, required=True, metavar="FILE")
            command.add_argument("--run-folder", type=Path, required=True)
            command.add_argument("--oracle", type=Path, required=True)
            command.add_argument("--artifacts-root", type=Path, required=True)
            command.add_argument("--model", type=Path, required=True)
            command.add_argument("--hqq4-repeat", type=Path, required=True)
            command.add_argument("--ppl-relative-tolerance", type=float, required=True,
                                 help="registered A4 policy")
            command.add_argument("--arc-disagreements-max", type=int, required=True,
                                 help="registered A4 policy")
            command.add_argument("--waiver-evidence", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    selected = list(sys.argv[1:] if argv is None else argv)
    if selected and selected[0] in ("pull", "upload", "launch"):
        module = importlib.import_module(f"cloudrun.launcher.{selected[0]}")
        return int(module.main(selected[1:]))
    args = build_parser().parse_args(selected)
    command: str = args.command
    if command == "scrub":
        return _scrub(args.check)
    if command == "plumbing":
        return _plumbing(args)
    if command in STAGE_COMMANDS:
        return _stages(args)
    if command == "probe":
        return _probe(args)
    if command == "oracle-compare":
        return _oracle_compare(args)
    print(f"cloudrun: '{command}' is not implemented in this revision", file=sys.stderr)
    return NOT_IMPLEMENTED


def _plumbing(args: argparse.Namespace) -> int:
    from cloudrun import plumbing

    return plumbing.run_command(args)


def _stages(args: argparse.Namespace) -> int:
    from cloudrun import stages

    return stages.run_command(args)


def _probe(args: argparse.Namespace) -> int:
    from cloudrun import probe

    return probe.run_command(args)


def _scrub(paths: list[Path]) -> int:
    from cloudrun import scrub

    return scrub.check_files(paths)


def _oracle_compare(args: argparse.Namespace) -> int:
    from cloudrun import parity

    return parity.run_command(args)
