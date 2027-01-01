"""Write ``tests/hf32/golden/qwen32-specs.json`` from the frozen code at ``276daef``.

The golden values pin the Qwen3-32B container behaviour before the cloud32-v2 profile edits
(PLAN.md P2a, "Golden values, not self-comparison"). Run it in a clean ``git worktree`` at
``276daef`` with the shared ``.venv`` Python in isolated mode, so that only that worktree's
``quantlab`` and ``tests`` packages are importable::

    git worktree add <scratch>/golden-276daef 276daef
    cd <scratch>/golden-276daef
    python -I <this file> --repo . --out <worktree>/tests/hf32/golden/qwen32-specs.json

The script refuses a repo whose HEAD is not ``276daef`` or whose tree is not clean, and it
checks that every imported ``quantlab`` module comes from that repo.

What it records:

* ``specs``: the 707 tensor names of ``qwen32_tensor_specs()`` in order, with shapes and roles.
* ``synthetic``: a seeded synthetic source with the real 32B tensor names, roles, 17-shard
  weight map and config, but small shapes. The 276daef code builds its source manifest, the
  Magnitude package (encode, replay, standalone decode) and the Original manifest. The
  anchors and per-tensor digests are kept as they are. The manifests and summaries are kept
  with the permitted fields masked (``mask_manifest``, ``mask_summary``).
* ``framing``: ``streamed_state_anchor`` values for fixed records (alias once or twice, name
  order, one dimension changed, BF16 -0 or +0).
* ``generator``: the source commit and the Python, NumPy and torch versions.

The module imports only the standard library and NumPy at import time. The P2a equivalence
tests import ``build_snapshot``, ``mask_manifest`` and ``mask_summary`` from here, so the
synthetic bytes and the mask have one definition.
"""

from __future__ import annotations

import argparse
import dataclasses
import enum
import hashlib
import importlib
import json
import platform
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterator
from pathlib import Path
from types import ModuleType
from typing import cast

import numpy as np
from numpy.typing import NDArray

GOLDEN_COMMIT = "276daef59e605a7a8d313bad77fba3ec36acb035"
SCHEMA_VERSION = 1
SEED = 2129
MASK = "<masked>"
# Files whose bytes are the frozen contract or a decoder; their hashes and sizes are permitted
# to differ after the P2a contract edit and re-pin (PLAN.md P2a, "32B equivalence vs golden").
EMBEDDED_CODE = ("hf32_contract.py", "hf32_decoder.py", "hf32_hqq_decoder.py")
MASKED_TOP_LEVEL = ("contract_sha256", "format", "nbits")
TARGET_ROLES = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)
# Small synthetic shapes per role. Every target keeps shape[1] % 128 == 0 and numel % 256 == 0.
TARGET_SHAPES = {
    "self_attn.q_proj": (4, 256),
    "self_attn.k_proj": (2, 128),
    "self_attn.v_proj": (2, 128),
    "self_attn.o_proj": (2, 256),
    "mlp.gate_proj": (6, 128),
    "mlp.up_proj": (6, 128),
    "mlp.down_proj": (2, 384),
}
# Layers 0 and 63 carry more rows, so that row batches of 8 split a tensor.
WIDE_LAYERS = {0: {"self_attn.q_proj": (10, 256), "mlp.down_proj": (10, 384)},
               63: {"self_attn.q_proj": (10, 256), "mlp.down_proj": (10, 384)}}
UNTOUCHED_SHAPES = {
    "lm_head.weight": (16, 8),
    "model.embed_tokens.weight": (16, 8),
    "model.norm.weight": (8,),
    "input_layernorm.weight": (8,),
    "post_attention_layernorm.weight": (8,),
    "self_attn.q_norm.weight": (4,),
    "self_attn.k_norm.weight": (4,),
}
ASSETS = {
    "generation_config.json": b'{"synthetic": "generation_config"}\n',
    "merges.txt": b"#version: synthetic\n",
    "tokenizer.json": b'{"synthetic": "tokenizer"}\n',
    "tokenizer_config.json": b'{"synthetic": "tokenizer_config"}\n',
    "vocab.json": b'{"synthetic": 0}\n',
}

WriteShard = Callable[[Path, list[tuple[str, tuple[int, ...], bytes]]], bytes]
Json = dict[str, object]


def _canonical(value: object) -> bytes:
    """The contract's canonical JSON (sorted keys, compact, UTF-8, final newline)."""
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False)
    return (text + "\n").encode("utf-8")


def _file_row(path: Path) -> Json:
    raw = path.read_bytes()
    oid = hashlib.sha1(b"blob " + str(len(raw)).encode("ascii") + b"\0" + raw).hexdigest()
    return {"path": path.name, "nbytes": len(raw), "git_blob_oid": oid,
            "sha256": hashlib.sha256(raw).hexdigest()}


def synthetic_shape(name: str, role: str | None) -> tuple[int, ...]:
    if role is None:
        if name in UNTOUCHED_SHAPES:
            return UNTOUCHED_SHAPES[name]
        return UNTOUCHED_SHAPES[name.split(".", 3)[3]]
    layer = int(name.split(".")[2])
    return WIDE_LAYERS.get(layer, {}).get(role, TARGET_SHAPES[role])


def _bf16_words(values: NDArray[np.float64]) -> NDArray[np.uint16]:
    bits = values.astype(np.float32).view(np.uint32)
    return ((bits + 32767 + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def synthetic_words(rng: np.random.Generator, name: str, shape: tuple[int, ...]) -> bytes:
    """Seeded BF16 little-endian words; layer 0 q_proj carries the edge-case rows."""
    count = int(np.prod(shape))
    words = _bf16_words(rng.normal(scale=0.05, size=count)).reshape(shape)
    if name == "model.layers.0.self_attn.q_proj.weight":
        # A=0 group with a signed zero; all +1; mixed signed ones and zeros; the extreme
        # finite word with a prime-label run (no eligible values); exact label-half ties.
        words[0] = 0
        words[0, 0] = 0x8000
        words[1] = 0x3F80
        words[2] = np.resize(np.array([0x3F80, 0xBF80, 0, 0x8000], dtype=np.uint16), shape[1])
        words[3, :128] = np.array([0x7F7F] + [0x7F4C] * 127, dtype=np.uint16)
        words[4, :128] = np.resize(np.array([0x3F00, 0xBF00, 0x3E80], dtype=np.uint16), 128)
    return words.astype("<u2").tobytes()


def build_snapshot(root: Path, pins32: Json, write_shard: WriteShard,
                   specs32: list[tuple[str, str | None]]) -> tuple[Json, list[Json]]:
    """Write the seeded synthetic 32B-named snapshot under ``root``; return its pins and specs.

    ``pins32`` is the real ``configs/hf32-input-pins.json`` (config and weight map) and
    ``specs32`` the 707 ``(name, role)`` pairs in order. The returned pins hold the keys the
    source path reads, with the real model id and revision.
    """
    root.mkdir()
    rng = np.random.default_rng(SEED)
    weight_map = cast(dict[str, str], pins32["weight_map"])
    specs: list[Json] = []
    raw: dict[str, bytes] = {}
    for name, role in specs32:
        shape = synthetic_shape(name, role)
        specs.append({"name": name, "shape": list(shape), "role": role})
        raw[name] = synthetic_words(rng, name, shape)
    shards: dict[str, list[tuple[str, tuple[int, ...], bytes]]] = {}
    for row in specs:
        name = cast(str, row["name"])
        shape = tuple(cast(list[int], row["shape"]))
        shards.setdefault(weight_map[name], []).append((name, shape, raw[name]))
    for shard in sorted(shards, key=lambda item: item.encode("utf-8")):
        write_shard(root / shard, shards[shard])
    total = sum(len(item) for item in raw.values())
    config = _canonical(pins32["config"])
    index = _canonical({"metadata": {"total_size": total}, "weight_map": weight_map})
    (root / "config.json").write_bytes(config)
    (root / "model.safetensors.index.json").write_bytes(index)
    for name, content in ASSETS.items():
        (root / name).write_bytes(content)
    files = [_file_row(path) for path in sorted(root.iterdir(),
                                                key=lambda item: item.name.encode("utf-8"))]
    pins: Json = {
        "schema_version": 1,
        "model_id": pins32["model_id"],
        "revision": pins32["revision"],
        "config": pins32["config"],
        "config_sha256": hashlib.sha256(config).hexdigest(),
        "index_sha256": hashlib.sha256(index).hexdigest(),
        "files": files,
        "weight_map": weight_map,
        "total_tensor_bytes": total,
    }
    return pins, specs


def mask_manifest(wire: Json) -> Json:
    """Mask the permitted fields of one package manifest wire (PLAN.md P2a).

    Permitted: ``contract_sha256``, ``format``, ``nbits`` (top level or in a tensor entry)
    and the size and hash of the embedded decoder and contract files. All other fields stay.
    """
    result: Json = {}
    for key, value in wire.items():
        if key in MASKED_TOP_LEVEL:
            result[key] = MASK
        elif key == "files":
            result[key] = [_mask_file(cast(Json, row)) for row in cast(list[object], value)]
        elif key == "tensors":
            result[key] = [{k: v for k, v in cast(Json, row).items() if k != "nbits"}
                           for row in cast(list[object], value)]
        else:
            result[key] = value
    return result


def _mask_file(row: Json) -> Json:
    if row["path"] in EMBEDDED_CODE:
        return dict(row, nbytes=MASK, sha256=MASK)
    return dict(row)


def mask_summary(summary: Json) -> Json:
    """Mask an encode or replay summary: the package total and the manifest's own hash.

    The manifest hash and its inventory row follow from the masked ``contract_sha256``; the
    package total follows from the embedded file sizes.
    """
    result = dict(summary)
    result["package_bytes"] = MASK
    result["manifest_sha256"] = MASK
    rows = []
    for item in cast(list[object], summary["files"]):
        row = _mask_file(cast(Json, item))
        if row["path"] == "manifest.json":
            row = dict(row, sha256=MASK)
        rows.append(row)
    result["files"] = rows
    return result


def jsonable(value: object) -> object:
    """Plain JSON values for dataclasses, enums, tuples and paths (tests use it too)."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {field.name: jsonable(getattr(value, field.name))
                for field in dataclasses.fields(value)}
    if isinstance(value, enum.Enum):
        return value.value
    if isinstance(value, tuple | list):
        return [jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, Path):
        raise TypeError("absolute paths are not golden values")
    return value


FRAMING: tuple[tuple[str, list[tuple[str, list[int], str]]], ...] = (
    ("alias-once", [("a.weight", [2], "0000803f")]),
    ("alias-twice", [("a.weight", [2], "0000803f"), ("b.weight", [2], "0000803f")]),
    ("name-order", [("a.weight", [2], "0000803f"), ("c.weight", [1], "0040")]),
    ("one-dimension", [("a.weight", [1, 2], "0000803f")]),
    ("positive-zero", [("a.weight", [1], "0000")]),
    ("negative-zero", [("a.weight", [1], "0080")]),
)


def framing_records(rows: list[tuple[str, list[int], str]]
                    ) -> Iterator[tuple[str, tuple[int, ...], Iterator[bytes]]]:
    for name, shape, words in rows:
        yield name, tuple(shape), iter([bytes.fromhex(words)])


def _module(repo: Path, name: str) -> ModuleType:
    module = importlib.import_module(name)
    origin = Path(str(module.__file__)).resolve()
    if not origin.is_relative_to(repo):
        raise SystemExit(f"{name} was not imported from the golden repo")
    return module


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True,
                          text=True).stdout.strip()


def generate(repo: Path, scratch: Path) -> Json:
    """Run the 276daef code paths in ``repo`` and return the golden document."""
    repo = repo.resolve()
    if _git(repo, "rev-parse", "HEAD") != GOLDEN_COMMIT:
        raise SystemExit("the golden repo HEAD is not 276daef")
    if _git(repo, "status", "--porcelain", "--untracked-files=all"):
        raise SystemExit("the golden repo tree is not clean")
    sys.path.insert(0, str(repo))
    contract = _module(repo, "quantlab.hf32_contract")
    source_module = _module(repo, "quantlab.hf32_source")
    codec = _module(repo, "quantlab.hf32_codec")
    decoder = _module(repo, "quantlab.hf32_decoder")
    hqq = _module(repo, "quantlab.hf32_hqq")
    support = _module(repo, "tests.hf32.support")
    quantlab = _module(repo, "quantlab")
    import torch

    real_specs = contract.qwen32_tensor_specs()
    specs_wire = [{"name": name, "shape": list(spec.shape), "role": spec.role}
                  for name, spec in real_specs.items()]
    pins32 = json.loads((repo / "configs" / "hf32-input-pins.json").read_bytes())
    snapshot = scratch / "snapshot"
    pins, synthetic = build_snapshot(snapshot, pins32, support.write_shard,
                                     [(row["name"], row["role"]) for row in specs_wire])
    specs = {cast(str, row["name"]): contract.TensorSpec(tuple(cast(list[int], row["shape"])),
                                                         row["role"]) for row in synthetic}
    decoder_specs = {name: decoder.C.TensorSpec(spec.shape, spec.role)
                     for name, spec in specs.items()}
    # The 276daef code has one fixed 32B spec list; substitute only the shapes, as its own
    # synthetic tests do (tests/hf32/test_codec.py and test_source.py at 276daef).
    setattr(source_module, "derive_tensor_specs", lambda _contract: specs)  # noqa: B010
    setattr(contract, "qwen32_tensor_specs", lambda: specs)  # noqa: B010
    setattr(hqq, "qwen32_tensor_specs", lambda: specs)  # noqa: B010
    setattr(decoder.C, "qwen32_tensor_specs", lambda: decoder_specs)  # noqa: B010

    source = source_module.build_source_manifest(snapshot, pins)
    tensors = [{"name": item.name, "shape": list(item.shape), "role": item.role,
                "shard_id": item.shard_id, "offset": item.offset, "nbytes": item.nbytes,
                "sha256": item.sha256} for item in source.tensors]
    state = {item.name: torch.frombuffer(bytearray(b"".join(item.blocks())),
                                         dtype=torch.bfloat16).reshape(item.shape)
             for item in source.tensors}
    package = scratch / "magnitude"
    encoded = codec.encode_magnitude(source, package, workers=1)
    manifest_raw = (package / "manifest.json").read_bytes()
    replayed = codec.validate_magnitude(source, package, workers=1)
    dense = scratch / "dense"
    decoded_anchor = decoder.decode(package, dense, encoded["state_anchor"])
    original = hqq.build_original_manifest(source, source_pin=source.revision)
    framing = {label: contract.streamed_state_anchor(framing_records(rows))
               for label, rows in FRAMING}
    return {
        "schema_version": SCHEMA_VERSION,
        "generator": {
            "script": "scripts/build_golden_hf32.py",
            "source_commit": GOLDEN_COMMIT,
            "python": platform.python_version(),
            "python_major_minor": f"{sys.version_info.major}.{sys.version_info.minor}",
            "numpy": np.__version__,
            "torch": torch.__version__,
            "seed": SEED,
        },
        "specs": specs_wire,
        "framing": framing,
        "synthetic": {
            "pins_sha256": hashlib.sha256(_canonical(pins)).hexdigest(),
            "files": pins["files"],
            "specs": synthetic,
            "source": {
                "revision": source.revision,
                "files": jsonable(source.files),
                "tensors": tensors,
                "state_anchor": source.state_anchor,
                "state_digest": quantlab.state_digest(state),
            },
            "magnitude": {
                "manifest": mask_manifest(json.loads(manifest_raw)),
                "encode": mask_summary(encoded),
                "validate": mask_summary(replayed),
                "decode_anchor": decoded_anchor,
            },
            "original": {
                "manifest": mask_manifest(cast(Json, jsonable(original))),
                "inventory": hqq.original_inventory(source),
            },
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Write the 276daef hf32 golden file.")
    parser.add_argument("--repo", type=Path, required=True,
                        help="clean git worktree at 276daef")
    parser.add_argument("--out", type=Path, required=True, help="golden JSON to write")
    parser.add_argument("--scratch", type=Path, default=None,
                        help="parent folder for temporary files")
    arguments = parser.parse_args()
    if arguments.out.exists():
        raise SystemExit("refusing to overwrite an existing golden file")
    with tempfile.TemporaryDirectory(prefix="golden-hf32-", dir=arguments.scratch) as temporary:
        document = generate(arguments.repo, Path(temporary))
    arguments.out.parent.mkdir(parents=True, exist_ok=True)
    arguments.out.write_bytes(
        (json.dumps(document, indent=1, sort_keys=True, ensure_ascii=True) + "\n").encode("ascii"))


if __name__ == "__main__":
    main()
