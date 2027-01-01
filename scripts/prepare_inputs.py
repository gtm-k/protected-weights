"""Pinned public preparation; test datasets are downloaded/hashed as opaque bytes."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import traceback
import urllib.parse
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict, cast

import numpy as np

from quantlab import ErrorCode, ErrorSection, PilotError, safe_error_summary

MODEL_ID = "Qwen/Qwen3-0.6B"
MODEL_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
MODEL_SHA256 = "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"
MODEL_BYTES = 1_503_300_328
INVENTORY_SHA256 = "ffa622919918271f7ea0dd759fe845f6ee729fdc2e86ab967f85a3baabf0944d"
REFERENCE_REVISION = "d6de81643928d653435c431bae19945d41d32520"
HF_ENDPOINT = "https://huggingface.co"
MODEL_FILES = (
    "model.safetensors", "config.json", "generation_config.json", "merges.txt",
    "tokenizer_config.json", "tokenizer.json", "vocab.json",
)
SYSTEM_ENV_KEYS = ("PATH", "SystemRoot", "WINDIR", "TEMP", "TMP", "COMSPEC")
TARGET_NAME = re.compile(
    r"model\.layers\.(0|[1-9]|1[0-9]|2[0-7])\."
    r"(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)\.weight"
)


class TensorRecord(TypedDict):
    name: str
    shape: list[int]
    dtype: str
    numel: int
    nbytes: int
    sha256: str
    target: bool


class SourceInventory(TypedDict):
    schema_version: int
    model_id: str
    revision: str
    source_file: str
    source_sha256: str
    source_bytes: int
    tensors: list[TensorRecord]


@dataclass(frozen=True)
class PublicInput:
    path: str
    repository: str
    revision: str
    filename: str
    repo_type: str = "model"
    sha256: str | None = None


def public_inputs() -> tuple[PublicInput, ...]:
    """Closed set of pinned files; there is no endpoint/revision CLI override."""
    inputs = [
        PublicInput(
            f"artifacts/original/{name}", MODEL_ID, MODEL_REVISION, name,
            sha256=MODEL_SHA256 if name == "model.safetensors" else None,
        )
        for name in MODEL_FILES
    ]
    for name, repo, revision, subset, test_sha in (
        ("wikitext", "Salesforce/wikitext", "b08601e04326c79dfdd32d625aee71d232d685c3",
         "wikitext-2-raw-v1", "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91"),
        ("arc", "allenai/ai2_arc", "210d026faf9955653af8916fad021475a3f00453",
         "ARC-Easy", "4160597d618ae851c7eb04e281574f3f654776216ac6b6641588d64527b47177"),
    ):
        for split in ("validation", "test"):
            destination = (
                f"artifacts/data/{name}/validation.parquet" if split == "validation"
                else f".review/four-version-pilot/sealed-inputs/{name}.bin"
            )
            inputs.append(PublicInput(
                destination, repo, revision, f"{subset}/{split}-00000-of-00001.parquet",
                "dataset", test_sha if split == "test" else None,
            ))
    return tuple(inputs)


def file_digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def build_child_environment(
    scratch: Path, *, inherited: Mapping[str, str] | None = None, offline: bool = False
) -> dict[str, str]:
    """Build from empty, reading only six OS values, with a fresh HF/NETRC home.

    Caller supplies a unique empty scratch directory. No token, proxy, config,
    cookie, credential override, or other inherited value is read or retained.
    """
    source = os.environ if inherited is None else inherited
    env: dict[str, str] = {}
    for key in SYSTEM_ENV_KEYS:
        actual = next((name for name in source if name.casefold() == key.casefold()), None)
        if actual is not None:
            env[key] = source[actual]
    scratch.mkdir(parents=True, exist_ok=True)
    hf_home = scratch / "hf-home"
    hf_home.mkdir()  # Refuse reuse of a home that may contain credentials.
    netrc = scratch / "empty.netrc"
    with netrc.open("xb"):
        pass
    env.update({
        "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1", "HF_HOME": str(hf_home.resolve()),
        "NETRC": str(netrc.resolve()), "HF_ENDPOINT": HF_ENDPOINT,
        "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
        "HF_HUB_DISABLE_XET": "1", "DO_NOT_TRACK": "1",
        "PIP_CONFIG_FILE": os.devnull, "PIP_KEYRING_PROVIDER": "disabled",
        "PIP_DISABLE_PIP_VERSION_CHECK": "1",
    })
    if offline:
        env.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1"})
    return env


def run_clean_child(
    command: Sequence[str], scratch: Path, *, inherited: Mapping[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    """Run an explicit command with the same allowlist used for public preparation."""
    env = build_child_environment(scratch, inherited=inherited)
    return subprocess.run(
        list(command), env=env, check=True, text=True, encoding="utf-8", errors="replace",
        timeout=3600,
    )


def _write_immutable(content: bytes, output: Path) -> None:
    if output.is_symlink():
        raise PilotError(ErrorCode.INTEGRITY, ErrorSection.SETUP)
    if output.exists():
        if output.read_bytes() != content:
            raise PilotError(ErrorCode.INTEGRITY, ErrorSection.SETUP)
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as handle:
        handle.write(content)


def inventory_bytes(inventory: SourceInventory) -> bytes:
    # Match the approved infra insertion order, indent2, default ensure_ascii and LF.
    return (json.dumps(inventory, indent=2, allow_nan=False) + "\n").encode("utf-8")


def write_inventory(inventory: SourceInventory, output: Path) -> None:
    _write_immutable(inventory_bytes(inventory), output)


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise PilotError(ErrorCode.INTEGRITY, ErrorSection.SETUP)
        result[key] = value
    return result


def _object(value: object) -> dict[str, object]:
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise PilotError(ErrorCode.INTEGRITY, ErrorSection.SETUP)
    return cast(dict[str, object], value)


def _integers(value: object) -> list[int]:
    if not isinstance(value, list) or not all(type(item) is int and item >= 0 for item in value):
        raise PilotError(ErrorCode.INTEGRITY, ErrorSection.SETUP)
    return cast(list[int], value)


def build_source_inventory(source: Path) -> SourceInventory:
    """Inspect raw storage only: bounded header, exact BF16 spans, no model loading."""
    if source.is_symlink():
        raise PilotError(ErrorCode.INTEGRITY, ErrorSection.SETUP)
    file_size = source.stat().st_size
    records: list[TensorRecord] = []
    spans: list[tuple[int, int]] = []
    with source.open("rb") as handle:
        prefix = handle.read(8)
        if len(prefix) != 8:
            raise PilotError(ErrorCode.INTEGRITY, ErrorSection.SETUP)
        header_length = struct.unpack("<Q", prefix)[0]
        if not 0 < header_length <= 8 * 1024 * 1024 or 8 + header_length > file_size:
            raise PilotError(ErrorCode.INTEGRITY, ErrorSection.SETUP)
        try:
            parsed: object = json.loads(handle.read(header_length), object_pairs_hook=_unique_object)
        except (ValueError, UnicodeError) as error:
            raise PilotError(ErrorCode.INTEGRITY, ErrorSection.SETUP) from error
        header = _object(parsed)
        for name in sorted(header, key=lambda item: item.encode("utf-8")):
            if name == "__metadata__":
                continue
            entry = _object(header[name])
            if set(entry) != {"dtype", "shape", "data_offsets"} or entry["dtype"] != "BF16":
                raise PilotError(ErrorCode.INTEGRITY, ErrorSection.SETUP)
            shape = _integers(entry["shape"])
            offsets = _integers(entry["data_offsets"])
            numel = math.prod(shape)
            if len(offsets) != 2:
                raise PilotError(ErrorCode.INTEGRITY, ErrorSection.SETUP)
            start, end = offsets
            if end < start or end - start != 2 * numel or 8 + header_length + end > file_size:
                raise PilotError(ErrorCode.INTEGRITY, ErrorSection.SETUP)
            target = TARGET_NAME.fullmatch(name) is not None
            if target and len(shape) != 2:
                raise PilotError(ErrorCode.INTEGRITY, ErrorSection.SETUP)
            spans.append((start, end))
            handle.seek(8 + header_length + start)
            remaining = end - start
            tensor_hash = hashlib.sha256()
            while remaining:
                block = handle.read(min(8 * 1024 * 1024, remaining))
                if not block or len(block) % 2:
                    raise PilotError(ErrorCode.INTEGRITY, ErrorSection.SETUP)
                words = np.frombuffer(block, dtype="<u2")
                if bool(np.any((words & 0x7F80) == 0x7F80)):
                    raise PilotError(ErrorCode.NONFINITE, ErrorSection.SETUP)
                tensor_hash.update(block)
                remaining -= len(block)
            records.append(TensorRecord(
                name=name, shape=shape, dtype="BF16", numel=numel, nbytes=end-start,
                sha256=tensor_hash.hexdigest(), target=target,
            ))
    cursor = 0
    for start, end in sorted(spans):
        if start != cursor:
            raise PilotError(ErrorCode.INTEGRITY, ErrorSection.SETUP)
        cursor = end
    if cursor != file_size - 8 - header_length:
        raise PilotError(ErrorCode.INTEGRITY, ErrorSection.SETUP)
    return SourceInventory(
        schema_version=1, model_id=MODEL_ID, revision=MODEL_REVISION,
        source_file="model.safetensors", source_sha256=file_digest(source),
        source_bytes=file_size, tensors=records,
    )


def verify_frozen_inventory(inventory: SourceInventory) -> None:
    records = inventory["tensors"]
    if (
        inventory["source_sha256"] != MODEL_SHA256 or inventory["source_bytes"] != MODEL_BYTES
        or len(records) != 311 or sum(record["target"] for record in records) != 196
        or sum(record["numel"] for record in records) != 751_632_384
        or sum(record["numel"] for record in records if record["target"]) != 440_401_920
        or hashlib.sha256(inventory_bytes(inventory)).hexdigest() != INVENTORY_SHA256
    ):
        raise PilotError(ErrorCode.INTEGRITY, ErrorSection.SETUP)
    by_name = {record["name"]: record for record in records}
    if by_name["lm_head.weight"]["sha256"] != by_name["model.embed_tokens.weight"]["sha256"]:
        raise PilotError(ErrorCode.INTEGRITY, ErrorSection.SETUP)


def _partial_directory(output: Path, scratch_dir: Path) -> Path:
    """Require persistent scratch outside the input directory on its filesystem."""
    output.parent.mkdir(parents=True, exist_ok=True)
    scratch_dir.mkdir(parents=True, exist_ok=True)
    scratch = scratch_dir.resolve()
    if (
        scratch.is_relative_to(output.parent.resolve())
        or scratch.stat().st_dev != output.parent.stat().st_dev
    ):
        raise PilotError(ErrorCode.CONFIG, ErrorSection.SETUP)
    return scratch


def download_http(url: str, output: Path, *, scratch_dir: Path) -> None:
    """Stream public bytes with no proxy, cookie, auth handler, or URL credentials.

    CLI URLs come only from the pinned reference list below. A loopback HTTP URL
    is used by synthetic tests; the CLI offers no URL input.
    """
    parsed = urllib.parse.urlsplit(url)
    if parsed.username is not None or parsed.password is not None or parsed.scheme not in {"http", "https"}:
        raise PilotError(ErrorCode.CONFIG, ErrorSection.SETUP)
    if output.is_symlink():
        raise PilotError(ErrorCode.INTEGRITY, ErrorSection.SETUP)
    partial_dir = _partial_directory(output, scratch_dir)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with tempfile.NamedTemporaryFile(dir=partial_dir, delete=False) as handle:
        partial = Path(handle.name)
        # A failed attempt remains as local partial bytes and never replaces output.
        with opener.open(url, timeout=60) as response:
            shutil.copyfileobj(response, handle, length=8 * 1024 * 1024)
    if output.exists():
        if file_digest(output) != file_digest(partial):
            raise PilotError(ErrorCode.INTEGRITY, ErrorSection.SETUP)
        partial.unlink()
        return
    # Same-filesystem hard-link creation exposes complete bytes atomically and
    # refuses an existing destination. A failed publication retains its partial.
    os.link(partial, output)
    partial.unlink()


def download_hf(item: PublicInput, output: Path, *, scratch_dir: Path) -> None:
    """Fetch a pinned anonymous file, verify known hashes before atomic publication."""
    from huggingface_hub import hf_hub_download

    if output.is_symlink():
        raise PilotError(ErrorCode.INTEGRITY, ErrorSection.SETUP)
    if output.exists() and item.sha256 is not None:
        if file_digest(output) != item.sha256:
            raise PilotError(ErrorCode.INTEGRITY, ErrorSection.SETUP)
        return
    if item.sha256 is None:
        # A pinned revision is the authority when no reviewed literal hash exists.
        # Never promote unchecked existing bytes or an untrusted local registry.
        cached = Path(hf_hub_download(
            repo_id=item.repository, filename=item.filename, revision=item.revision,
            repo_type=item.repo_type, token=False, endpoint=HF_ENDPOINT, force_download=True,
        ))
    else:
        cached = Path(hf_hub_download(
            repo_id=item.repository, filename=item.filename, revision=item.revision,
            repo_type=item.repo_type, token=False, endpoint=HF_ENDPOINT,
        ))
    if item.sha256 is not None and file_digest(cached) != item.sha256:
        raise PilotError(ErrorCode.INTEGRITY, ErrorSection.SETUP)
    if output.exists():
        if file_digest(output) != file_digest(cached):
            raise PilotError(ErrorCode.INTEGRITY, ErrorSection.SETUP)
        return
    partial_dir = _partial_directory(output, scratch_dir)
    with tempfile.NamedTemporaryFile(dir=partial_dir, delete=False) as handle:
        partial = Path(handle.name)
        with cached.open("rb") as prepared:
            shutil.copyfileobj(prepared, handle, length=8 * 1024 * 1024)
    os.link(partial, output)
    partial.unlink()


def _download_inputs(root: Path) -> None:
    partials = root / ".review/four-version-pilot/scratch/prepare-inputs/partials"
    records: list[dict[str, object]] = []
    for item in public_inputs():
        output = root / item.path
        download_hf(item, output, scratch_dir=partials)
        observed = file_digest(output)
        if item.sha256 is not None and observed != item.sha256:
            raise PilotError(ErrorCode.INTEGRITY, ErrorSection.SETUP)
        record = {"path": item.path, "sha256": observed, "nbytes": output.stat().st_size}
        records.append(record)
        print(json.dumps(record, allow_nan=False), flush=True)
    for remote, local in (
        ("lm_eval/api/model.py", "model.py"), ("lm_eval/api/task.py", "task.py"),
        ("lm_eval/models/huggingface.py", "huggingface.py"),
        ("lm_eval/tasks/arc/arc_easy.yaml", "arc_easy.yaml"),
    ):
        relative = f"artifacts/reference/{local}"
        output = root / relative
        download_http(
            f"https://raw.githubusercontent.com/EleutherAI/lm-evaluation-harness/{REFERENCE_REVISION}/{remote}",
            output,
            scratch_dir=partials,
        )
        record = {"path": relative, "sha256": file_digest(output), "nbytes": output.stat().st_size}
        records.append(record)
        print(json.dumps(record, allow_nan=False), flush=True)
    _write_immutable(
        (json.dumps(records, indent=2, allow_nan=False) + "\n").encode("utf-8"),
        root / "artifacts/environment/input-files.json",
    )


def _prepare(root: Path, mode: str) -> None:
    if mode in {"download", "all"}:
        _download_inputs(root)
    if mode in {"inventory", "all"}:
        inventory = build_source_inventory(root / "artifacts/original/model.safetensors")
        verify_frozen_inventory(inventory)
        write_inventory(inventory, root / "artifacts/environment/source-inventory.json")
        print(json.dumps({"inventory_sha256": INVENTORY_SHA256, "tensors": 311}, allow_nan=False), flush=True)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--mode", choices=("download", "inventory", "all"), default="all")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    root = args.project_root.resolve()
    scratch = root / ".review/four-version-pilot/scratch/prepare-inputs"
    scratch.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(prefix="public-", dir=scratch) as temporary:
            if args.worker:
                clean = build_child_environment(Path(temporary))
                os.environ.clear()
                os.environ.update(clean)
                _prepare(root, args.mode)
            else:
                run_clean_child([
                    sys.executable, "-m", "scripts.prepare_inputs", "--project-root", str(root),
                    "--mode", args.mode, "--worker",
                ], Path(temporary))
    except (PilotError, OSError, subprocess.SubprocessError) as error:
        with (scratch / "operator-errors.log").open(
            "a", encoding="utf-8", errors="replace", newline="\n"
        ) as log:
            traceback.print_exception(error, file=log)
        print(safe_error_summary(error, section=ErrorSection.SETUP), file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
