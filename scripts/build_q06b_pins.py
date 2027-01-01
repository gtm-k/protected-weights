"""Build ``configs/q06b-input-pins.json``, the Qwen3-0.6B source pins (cloud32-v2 P2a).

The pins use the schema of ``configs/hf32-input-pins.json`` with a single-file layout:
``single_file`` names the one weight file in place of ``weight_map`` and ``index_sha256``.
Every value comes from local records of the archived 0.6B study; nothing is downloaded.

* ``files``: the seven files of ``scripts/prepare_inputs.MODEL_FILES`` under
  ``artifacts/original/``, each with its size, SHA-256 and Hub git blob OID. A file present
  on disk is hashed. The Hub OID is the download ETag for a plain file and the OID of the
  Git LFS pointer (computed from SHA-256 and size) for an LFS file; the ETag of an LFS file
  is its SHA-256. ``artifacts/environment/input-files.json`` must agree on size and SHA-256.
* ``config``, ``config_sha256``: the parsed and hashed ``artifacts/original/config.json``.
* ``total_tensor_bytes``: the tensor bytes of ``source-inventory.json``.

The archived ``artifacts/environment/source-inventory.json`` must hash to
``prepare_inputs.INVENTORY_SHA256``. Its model id, revision, file name, file SHA-256 and size,
tensor count (311), target count (196) and tied ``lm_head.weight`` must all agree.
``artifacts/original/model.safetensors`` was deleted after the 2026-10-16 archive upload. When
it is absent, its row is taken from the inventory and the pinned constants, and the output
says so. When it is present it is hashed and must match.

Usage, from the repo root::

    python -m scripts.build_q06b_pins [--artifacts DIR] [--out PATH]
    python -m scripts.build_q06b_pins --check     # rebuild and compare with the committed file
    python -m scripts.build_q06b_pins --verify-source REPORT.json

``--verify-source`` builds the ``qwen3-0.6b`` source manifest from the real local files
(``hf32_source.build_source_manifest``) and compares every tensor digest and the
whole-source digest with ``source-inventory.json`` and the two archived package manifests.
It needs ``artifacts/original/model.safetensors``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import cast

from quantlab.hf32_contract import QWEN3_06B, canonical_json
from scripts.prepare_inputs import (
    INVENTORY_SHA256,
    MODEL_BYTES,
    MODEL_FILES,
    MODEL_ID,
    MODEL_REVISION,
    MODEL_SHA256,
)

REPO = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO / "configs" / "q06b-input-pins.json"
SINGLE_FILE = "model.safetensors"
TENSOR_COUNT = 311
TARGET_COUNT = 196
TIED = ("lm_head.weight", "model.embed_tokens.weight")
ARCHIVED_MANIFESTS = (
    "runs/magnitude-20261015-01/packages/magnitude-uniform3-fit10/manifest.json",
    "runs/comparison-20261015-02/packages/hqq4/manifest.json",
)
LFS_POINTER = "version https://git-lfs.github.com/spec/v1\noid sha256:{sha256}\nsize {nbytes}\n"
Json = dict[str, object]


class PinsError(Exception):
    """A local record disagrees with another, or a required file is missing."""


def artifacts_root(value: Path | None) -> Path:
    """The ``--artifacts`` value, else ``QUANTLAB_ARTIFACTS_ROOT``, else ``<repo>/artifacts``."""
    if value is not None:
        return value
    configured = os.environ.get("QUANTLAB_ARTIFACTS_ROOT")
    return Path(configured) if configured else REPO / "artifacts"


def git_blob_oid(raw: bytes) -> str:
    return hashlib.sha1(b"blob " + str(len(raw)).encode("ascii") + b"\0" + raw).hexdigest()


def lfs_pointer_oid(sha256: str, nbytes: int) -> str:
    """The Hub's git blob OID of an LFS file: the OID of its pointer file."""
    return git_blob_oid(LFS_POINTER.format(sha256=sha256, nbytes=nbytes).encode("ascii"))


def _hash_file(path: Path) -> tuple[int, str, str]:
    sha = hashlib.sha256()
    size = path.stat().st_size
    git = hashlib.sha1(b"blob " + str(size).encode("ascii") + b"\0")
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            sha.update(block)
            git.update(block)
    if path.stat().st_size != size:
        raise PinsError(f"{path.name} changed while hashed")
    return size, sha.hexdigest(), git.hexdigest()


def _etag(root: Path, name: str) -> str:
    """The download ETag recorded by huggingface_hub; also checks the recorded revision."""
    path = root / "environment/original-download-cache/huggingface/download" / f"{name}.metadata"
    lines = path.read_text(encoding="ascii").splitlines()
    if len(lines) < 2 or lines[0] != MODEL_REVISION:
        raise PinsError(f"{name}: download metadata names another revision")
    if re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", lines[1]) is None:
        raise PinsError(f"{name}: download metadata has no ETag")
    return lines[1]


def check_inventory(root: Path) -> Json:
    """Load ``source-inventory.json`` and check it against the pinned constants."""
    raw = (root / "environment" / "source-inventory.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != INVENTORY_SHA256:
        raise PinsError("source-inventory.json does not hash to INVENTORY_SHA256")
    inventory = cast(Json, json.loads(raw))
    if (inventory.get("schema_version") != 1 or inventory.get("model_id") != MODEL_ID
            or inventory.get("revision") != MODEL_REVISION
            or inventory.get("source_file") != SINGLE_FILE
            or inventory.get("source_sha256") != MODEL_SHA256
            or inventory.get("source_bytes") != MODEL_BYTES):
        raise PinsError("source-inventory.json disagrees with the pinned model constants")
    tensors = cast(list[Json], inventory["tensors"])
    names = [cast(str, row["name"]) for row in tensors]
    if (len(tensors) != TENSOR_COUNT or names != sorted(set(names), key=str.encode)
            or sum(row["target"] is True for row in tensors) != TARGET_COUNT):
        raise PinsError("source-inventory.json tensor list is not the archived 311/196 list")
    for row in tensors:
        shape = cast(list[int], row["shape"])
        if (row["dtype"] != "BF16" or row["numel"] != math.prod(shape)
                or row["nbytes"] != 2 * math.prod(shape)):
            raise PinsError(f"source-inventory.json row {row['name']} is inconsistent")
    by_name = {cast(str, row["name"]): row for row in tensors}
    if by_name[TIED[0]]["sha256"] != by_name[TIED[1]]["sha256"]:
        raise PinsError("lm_head.weight does not alias model.embed_tokens.weight")
    return inventory


def file_rows(root: Path) -> tuple[list[Json], list[str]]:
    """One pins row per model file; the second value lists the notes for the output."""
    recorded = {cast(str, row["path"]): row for row in cast(
        list[Json], json.loads((root / "environment" / "input-files.json").read_bytes()))}
    rows: list[Json] = []
    notes: list[str] = []
    for name in sorted(MODEL_FILES, key=str.encode):
        path = root / "original" / name
        record = recorded[f"artifacts/original/{name}"]
        etag = _etag(root, name)
        if path.is_file():
            nbytes, sha256, content_oid = _hash_file(path)
        elif name == SINGLE_FILE:
            nbytes, sha256, content_oid = MODEL_BYTES, MODEL_SHA256, ""
            notes.append(f"{name} is absent: its size and SHA-256 come from the inventory and "
                         "the prepare_inputs constants; run --check after a restore")
        else:
            raise PinsError(f"artifacts/original/{name} is missing")
        if (nbytes, sha256) != (record["nbytes"], record["sha256"]):
            raise PinsError(f"{name} disagrees with input-files.json")
        if len(etag) == 64:
            if etag != sha256:
                raise PinsError(f"{name}: the LFS ETag is not the file SHA-256")
            oid = lfs_pointer_oid(sha256, nbytes)
        else:
            if content_oid != etag:
                raise PinsError(f"{name}: the git blob OID is not the download ETag")
            oid = etag
        rows.append({"path": name, "nbytes": nbytes, "git_blob_oid": oid, "sha256": sha256})
    return rows, notes


def build(root: Path) -> tuple[bytes, list[str]]:
    """Return the canonical pins bytes and the notes."""
    inventory = check_inventory(root)
    rows, notes = file_rows(root)
    config_raw = (root / "original" / "config.json").read_bytes()
    config = cast(Json, json.loads(config_raw))
    if config.get("tie_word_embeddings") is not True:
        raise PinsError("config.json does not tie the word embeddings")
    total = sum(cast(int, row["nbytes"]) for row in cast(list[Json], inventory["tensors"]))
    pins: Json = {
        "schema_version": 1,
        "model_id": MODEL_ID,
        "revision": MODEL_REVISION,
        "config": config,
        "config_sha256": hashlib.sha256(config_raw).hexdigest(),
        "files": rows,
        "single_file": SINGLE_FILE,
        "total_tensor_bytes": total,
        "provenance": {"source_inventory_sha256": INVENTORY_SHA256},
    }
    return canonical_json(pins), notes


def verify_source(root: Path) -> Json:
    """Build the real ``qwen3-0.6b`` source manifest and compare it with the archive."""
    from quantlab.hf32_source import build_source_manifest, load_input_pins

    if not (root / "original" / SINGLE_FILE).is_file():
        raise PinsError("artifacts/original/model.safetensors is absent; restore it first")
    inventory = check_inventory(root)
    source = build_source_manifest(
        root / "original", load_input_pins(QWEN3_06B), profile=QWEN3_06B)
    actual = {tensor.name: tensor.sha256 for tensor in source.tensors}
    expected = {cast(str, row["name"]): row["sha256"]
                for row in cast(list[Json], inventory["tensors"])}
    report: Json = {
        "profile": QWEN3_06B.name,
        "state_anchor": source.state_anchor,
        "tensors": len(actual),
        "inventory_tensor_matches": sum(actual.get(name) == value
                                        for name, value in expected.items()),
    }
    for relative in ARCHIVED_MANIFESTS:
        manifest = cast(Json, json.loads((root / relative).read_bytes()))
        archived = cast(dict[str, Json], manifest["tensors"])
        report[relative] = {
            "source_sha256": manifest["source_sha256"],
            "source_sha256_matches": manifest["source_sha256"] == source.state_anchor,
            "tensor_matches": sum(actual.get(name) == row["source_sha256"]
                                  for name, row in archived.items()),
            "tensors": len(archived),
        }
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the Qwen3-0.6B source pins.")
    parser.add_argument("--artifacts", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--check", action="store_true",
                        help="compare with the existing file instead of writing it")
    parser.add_argument("--verify-source", type=Path, default=None, metavar="REPORT",
                        help="build the real source manifest and write the comparison report")
    arguments = parser.parse_args(argv)
    if arguments.verify_source is not None:
        report = verify_source(artifacts_root(arguments.artifacts))
        arguments.verify_source.write_bytes(canonical_json(report))
        print(canonical_json(report).decode("utf-8"), end="")
        archived = [cast(Json, report[name]) for name in ARCHIVED_MANIFESTS]
        complete = report["inventory_tensor_matches"] == report["tensors"] == TENSOR_COUNT and all(
            row["source_sha256_matches"] and row["tensor_matches"] == row["tensors"]
            for row in archived)
        return 0 if complete else 1
    raw, notes = build(artifacts_root(arguments.artifacts))
    for note in notes:
        print(f"note: {note}")
    digest = hashlib.sha256(raw).hexdigest()
    if arguments.check:
        if arguments.out.read_bytes() != raw:
            print(f"MISMATCH: {arguments.out.name} differs from the rebuilt pins")
            return 1
        print(f"OK {arguments.out.name} sha256 {digest}")
        return 0
    if arguments.out.exists():
        print(f"refusing to overwrite {arguments.out.name}; use --check")
        return 1
    arguments.out.write_bytes(raw)
    print(f"wrote {arguments.out.name} sha256 {digest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
