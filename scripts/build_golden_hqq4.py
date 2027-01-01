"""Write the HQQ golden files under ``tests/hf32/golden/`` from the frozen code at ``276daef``.

The golden values pin the native HQQ behaviour before the cloud32-v2 bit-width edit (PLAN.md
P3, "Golden HQQ4"; shared rule "Golden values, not self-comparison"; RU-A review 1, F2, F3 and
F12). They are made in WSL on the RTX A4500 from a clean ``276daef`` tree. A ``git worktree``
made from Windows stores a Windows gitdir path that git cannot use under WSL, so the tree is a
``git archive`` export::

    git archive --format=tar -o <scratch>/golden-276daef.tar 276daef      # Windows checkout
    mkdir <export> && tar -x -C <export> -f <scratch>/golden-276daef.tar   # WSL
    python -I scripts/build_golden_hqq4.py --repo <export> --out-dir <new folder> \\
        --deps <artifacts>/environment/comparison-deps \\
        --freeze <artifacts>/runs/comparison-20261015-02/freeze.json --scratch <folder>

An export has no ``.git``. The script therefore recomputes the export's git tree hash with a
throwaway git index outside the export (``git add -A -f``, ``git write-tree``, no eol
conversion) and refuses unless it equals ``276daef^{tree}``. It checks again after the run, so
the export stayed unchanged, and it checks that every imported ``quantlab`` and ``tests``
module comes from the tree it runs.

It writes five files:

* ``hqq4-golden.json`` and ``hqq4-native.safetensors``, from the unpatched export:

  * ``preset``: the preset-bearing statements of 276daef ``native_quantize`` and
    ``decode_native`` (``preset_reference``; kept from P3 for the record).
  * ``native``: seeded BF16 tensors (normal, outlier-heavy, constant and near-constant groups,
    signed zeros, heavy tails, wide magnitudes), each quantized by 276daef ``native_quantize``:
    the metadata and its SHA-256, the packed, scale and zero arrays and the decoded tensor.
    ``native.magnitude`` adds seeded cases outside the package source (group magnitudes 1e2 to
    1e4, ranges near the FP16 limit, large means with small spreads, the 8-bit zero-point edge)
    with the 276daef ``decode_native`` output; a case that 276daef refuses is recorded as an
    expected refusal with its exact error, not as arrays.
  * ``package``: a 707-tensor source (the eight seeded targets and tiny untouched tensors;
    276daef packages always hold 707 tensors) encoded by 276daef ``encode_hqq``, replayed by
    ``validate_hqq`` and decoded by the 276daef standalone decoder: the manifest with the P2a
    permitted fields masked (``build_golden_hf32.mask_manifest``), the per-payload streams (byte
    lengths and SHA-256) and the anchors. ``mask`` records that mask and the masked paths.
* ``hqq8-golden.json`` and ``hqq8-native.safetensors``: the same seeded and magnitude cases
  through 276daef ``native_quantize`` and ``decode_native`` at 8 bits. The bit width is tied
  to six lines at 276daef (``WIDTH_PATCHES``). The export is copied to a separate folder, only
  those lines are patched (each line's text is checked first), the AST difference between the
  export and the copy must be exactly those lines, and the cases run from the copy in a child
  process. The patches and the AST difference are recorded.
* ``hqq-276daef-ast.json``: the 276daef reference ASTs (``ast.dump`` without positions) and
  sources of every top-level definition and statement of ``quantlab/hf32_hqq.py`` and
  ``quantlab/hf32_hqq_decoder.py``, and the definitions that the guarded roots (``AST_ROOTS``)
  reach. The preset-equality test compares the current modules with them.

Every document records the generator's own SHA-256. The module imports only the standard
library and NumPy at import time. The tests import ``build_source``, ``untouched_rows``,
``payload_streams``, ``reach``, ``differences`` and ``masked_paths`` from here, so the source
bytes, the stream reader, the reach rule and the AST comparison have one definition.
"""

from __future__ import annotations

import argparse
import ast
import difflib
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import shutil
import struct
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

GOLDEN_COMMIT = "276daef59e605a7a8d313bad77fba3ec36acb035"
GOLDEN_TREE = "a0169b6af5b43744a7f54cae52269d603855ba87"
SCHEMA_VERSION = 1
SEED = 2129
MAGNITUDE_SEED = 2130
# 276daef ``_check_source`` requires the 32B revision, and its manifest parser 707 tensors.
SOURCE_REVISION = "9216db5781bf21249d130ec9da846c4624c16137"
PACKAGE_TENSORS = 707
JSON_NAME = "hqq4-golden.json"
DATA_NAME = "hqq4-native.safetensors"
HQQ8_JSON_NAME = "hqq8-golden.json"
HQQ8_DATA_NAME = "hqq8-native.safetensors"
AST_NAME = "hqq-276daef-ast.json"
CHILD_JSON_NAME = "hqq8-child.json"
EXPORT_METHOD = (
    "git archive --format=tar 276daef from the Windows checkout (core.autocrlf=input, no "
    ".gitattributes at 276daef), extracted with tar -x into a new folder under WSL; the tree "
    "hash is recomputed with a throwaway git index outside the export (core.autocrlf=false, "
    "git add -A -f, git write-tree) before and after the run"
)
# The functions whose preset-bearing statements the P3 record keeps.
PRESET_FUNCTIONS = (
    ("quantlab/hf32_hqq.py", "native_quantize"),
    ("quantlab/hf32_hqq_decoder.py", "decode_native"),
)
HQQ_FILE = "quantlab/hf32_hqq.py"
DECODER_FILE = "quantlab/hf32_hqq_decoder.py"
DECODER_IMPORT = "quantlab.hf32_hqq_decoder"
# The guarded roots of the preset-equality check (RU-A F2): what they reach in the two modules
# is compared whole with 276daef.
AST_ROOTS = (
    (HQQ_FILE, "native_quantize"),
    (HQQ_FILE, "native_runtime"),
    (DECODER_FILE, "decode_native"),
    (DECODER_FILE, "decode"),
    (DECODER_FILE, "vendor_quantizer"),
)
# The 276daef lines that tie native_quantize and decode_native (and the validators they call)
# to 4 bits: (file, line, 276daef text, 8-bit text).
WIDTH_PATCHES = (
    (HQQ_FILE, 301,
     "        tensor.numel() // 2 + tensor.numel() // 128 * 8 + 8 + MAX_PAYLOAD_HEADER_BYTES",
     "        tensor.numel() + tensor.numel() // 128 * 8 + 8 + MAX_PAYLOAD_HEADER_BYTES"),
    (HQQ_FILE, 312, "            nbits=4,", "            nbits=8,"),
    (DECODER_FILE, 82,
     '    for key, value in (("nbits", 4), ("group_size", 128), ("axis", 1)):',
     '    for key, value in (("nbits", 8), ("group_size", 128), ("axis", 1)):'),
    (DECODER_FILE, 97, '        ("packing", "4bit_u8"),', '        ("packing", "8bit_u8"),'),
    (DECODER_FILE, 116,
     "        or count // 2 + count // 128 * 8 + 8 + C.MAX_PAYLOAD_HEADER_BYTES",
     "        or count + count // 128 * 8 + 8 + C.MAX_PAYLOAD_HEADER_BYTES"),
    (DECODER_FILE, 122,
     '        ("packed", torch.uint8, (groups // 2, 128)),',
     '        ("packed", torch.uint8, (groups, 128)),'),
)
# Nodes compared as one unit: a parameter list, a keyword argument, an import.
ATOMIC_NODES = (ast.arguments, ast.keyword, ast.alias, ast.Import, ast.ImportFrom)
# In a changed run of unequal length, nodes at least this alike (difflib ratio) pair up.
SIMILAR = 0.6
DEFINITIONS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
ERROR_FIELDS = ("code", "check", "stage", "shard_id", "tensor_name", "chunk_range")
Json = dict[str, object]
WriteShard = Callable[[Path, list[tuple[str, tuple[int, ...], bytes]]], bytes]
Row = tuple[str, tuple[int, ...], str | None, bytes]
Difference = tuple[str, object, object]


def _canonical(value: object) -> bytes:
    """The contract's canonical JSON (sorted keys, compact, UTF-8, final newline)."""
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False)
    return (text + "\n").encode("utf-8")


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _bf16_words(values: NDArray[np.float64]) -> NDArray[np.uint16]:
    """Round to nearest even BF16 words (finite inputs only)."""
    bits = values.astype(np.float32).view(np.uint32)
    return ((bits + 32767 + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def _groups(words: NDArray[np.uint16]) -> NDArray[np.uint16]:
    """The 128-wide HQQ groups (``axis=1``) of a row-major tensor, as a writable view."""
    return words.reshape(-1, 128)


def make_cases(rng: np.random.Generator) -> list[Row]:
    """The seeded target tensors: names sort before ``u*``, shape[1] % 128 == 0, numel % 256 == 0."""
    cases: list[Row] = []

    def add(name: str, role: str, words: NDArray[np.uint16]) -> None:
        cases.append((name, tuple(int(d) for d in words.shape), role,
                      words.astype("<u2").tobytes()))

    # Plain normal weights.
    add("t0.normal.weight", "self_attn.q_proj",
        _bf16_words(rng.normal(scale=0.02, size=(8, 512))))
    # Outlier-heavy: one to three outliers of 25-100 sigma in every group; group 0 holds one
    # extreme positive outlier, group 1 outliers of both signs.
    values = rng.normal(scale=0.02, size=(8, 512))
    grouped = values.reshape(-1, 128)
    for group in grouped:
        count = int(rng.integers(1, 4))
        positions = rng.choice(128, size=count, replace=False)
        group[positions] = rng.choice([-1.0, 1.0], size=count) * rng.uniform(0.5, 2.0, size=count)
    grouped[0] = rng.normal(scale=0.01, size=128)
    grouped[0, 17] = 4.0
    grouped[1, 3], grouped[1, 64], grouped[1, 127] = 3.0, -3.0, 2.5
    add("t1.outliers.weight", "self_attn.k_proj", _bf16_words(values))
    # Constant and near-constant groups between normal ones.
    words = _bf16_words(rng.normal(scale=0.02, size=(4, 512)))
    groups = _groups(words)
    groups[0] = 0x0000  # all +0
    groups[1] = 0x8000  # all -0
    groups[2] = np.resize(np.array([0x0000, 0x8000], dtype=np.uint16), 128)  # mixed signed zeros
    groups[3] = 0x3F80  # all +1
    groups[4] = 0xBEC0  # all -0.375
    groups[5] = 0x4049  # all 3.140625
    groups[6] = _bf16_words(np.full(128, 1e-3))  # all 1e-3
    # Range far below the 1e-4 denominator floor: 1e-6 with one-ulp steps.
    groups[7] = _bf16_words(np.full(128, 1e-6)) + np.resize(np.arange(3, dtype=np.uint16), 128)
    # One ulp of range around 0.5, just above the floor.
    groups[8] = np.resize(np.array([0x3F00, 0x3F01], dtype=np.uint16), 128)
    groups[9] = np.resize(np.array([0x3E80, 0xBE80], dtype=np.uint16), 128)  # +-0.25
    groups[10, :] = 0x3F80
    groups[10, 77] = 0x4120  # constant +1 with one 10.0
    add("t2.constant.weight", "self_attn.v_proj", words)
    # Heavy tails: Student t with 2 degrees of freedom.
    add("t3.heavy.weight", "self_attn.o_proj",
        _bf16_words(np.clip(rng.standard_t(2.0, size=(4, 1024)) * 0.01, -50.0, 50.0)))
    # Exact grid values and a signed zero (the 276daef test input, two rows wide).
    ties = (np.arange(512, dtype=np.float64).reshape(2, 256) / 97) - 2
    tie_words = _bf16_words(ties)
    tie_words[0, 0] = 0x8000
    add("t4.ties.weight", "mlp.gate_proj", tie_words)
    # Group magnitudes from 1e-4 to 1e2.
    values = rng.normal(size=(4, 512))
    grouped = values.reshape(-1, 128)
    grouped *= (10.0 ** rng.uniform(-4.0, 2.0, size=(grouped.shape[0], 1)))
    add("t5.scales.weight", "mlp.up_proj", _bf16_words(values))
    # One-sided groups: all positive, all negative, constant but one element.
    values = rng.normal(scale=0.02, size=(2, 512))
    grouped = values.reshape(-1, 128)
    grouped[0] = rng.uniform(0.1, 0.2, size=128)
    grouped[1] = -rng.uniform(0.1, 0.2, size=128)
    grouped[2] = -0.05
    grouped[2, 100] = 0.05
    add("t6.signs.weight", "mlp.down_proj", _bf16_words(values))
    # A larger normal tensor with 0.5 percent outliers of 20 sigma.
    values = rng.normal(scale=0.03, size=(32, 1024))
    mask = rng.random(size=values.shape) < 0.005
    values[mask] = rng.choice([-0.6, 0.6], size=int(mask.sum()))
    add("t7.large.weight", "self_attn.q_proj", _bf16_words(values))
    return cases


def _row(name: str, role: str, words: NDArray[np.uint16]) -> Row:
    return (name, tuple(int(d) for d in words.shape), role, words.astype("<u2").tobytes())


def magnitude_cases(rng: np.random.Generator) -> list[Row]:
    """Seeded magnitude cases (RU-A F2, systems lens), outside the package source.

    FP16 holds HQQ's scale and zero and its CUDA optimizer runs in FP16, so large magnitudes
    and the 8-bit zero point ``-min * 255 / range`` are the cases to pin. 65280 is the largest
    BF16 value below the FP16 limit 65504; 65536 is above it.
    """
    cases: list[Row] = []
    values = rng.normal(size=(4, 512))  # zero-mean groups with magnitudes 1e2 to 1e4
    values.reshape(-1, 128)[:] *= 10.0 ** rng.uniform(2.0, 4.0, size=(16, 1))
    cases.append(_row("w0.magnitudes.weight", "self_attn.q_proj", _bf16_words(values)))
    grouped = np.zeros((8, 128))  # ranges near the FP16 limit
    grouped[0] = rng.uniform(-65280.0, 65280.0, size=128)
    grouped[1] = rng.uniform(0.0, 65280.0, size=128)
    grouped[2] = -rng.uniform(0.0, 65280.0, size=128)
    grouped[3] = np.resize([65280.0, -65280.0], 128)
    grouped[4] = rng.uniform(3e4, 65280.0, size=128)
    grouped[5] = np.clip(rng.normal(scale=1e4, size=128), -65280.0, 65280.0)
    grouped[6] = 65280.0
    grouped[7] = rng.uniform(-3.2e4, 3.2e4, size=128)
    cases.append(_row("w1.fp16-range.weight", "self_attn.k_proj",
                      _bf16_words(grouped.reshape(2, 512))))
    means = 10.0 ** rng.uniform(2.0, 4.0, size=(16, 1)) * rng.choice([-1.0, 1.0], size=(16, 1))
    spread = means * (1.0 + 0.01 * rng.uniform(-1.0, 1.0, size=(16, 128)))  # 1 percent
    cases.append(_row("w2.offsets.weight", "self_attn.v_proj",
                      _bf16_words(spread.reshape(4, 512))))
    # Near-constant groups with a nonzero mean: zero to two BF16 ulps above it.
    means = np.repeat([100.0, 1000.0, 1e4, -100.0, -1000.0, 250.0, 3.3, 7.9], 128)
    words = _bf16_words(means.reshape(2, 512))
    _groups(words)[:] += np.resize(np.arange(3, dtype=np.uint16), 128)
    cases.append(_row("w3.ulp-spread.weight", "mlp.gate_proj", words))
    # One-ulp groups whose 8-bit zero point |min| * 255 / range is near the FP16 limit.
    pairs = ((127.0, 127.5), (-256.0, -255.0), (254.0, 255.0), (32640.0, 32768.0))
    words = np.stack([np.resize(_bf16_words(np.array(pair)), 128) for pair in pairs])
    cases.append(_row("w4.zero-limit.weight", "mlp.up_proj", words.reshape(2, 256)))
    values = rng.normal(scale=0.02, size=(2, 128))  # one value above the FP16 range
    values[1, 5] = 65536.0
    cases.append(_row("w5.above-fp16.weight", "mlp.down_proj", _bf16_words(values)))
    return cases


def untouched_rows(count: int) -> list[Row]:
    """Tiny finite untouched BF16 tensors ``u0000.weight`` ... (no randomness)."""
    rows: list[Row] = []
    for index in range(count):
        words = np.array([0x8000, 0x3F80, (index * 37) % 0x3F00], dtype="<u2")
        rows.append((f"u{index:04d}.weight", (3,), None, words.tobytes()))
    return rows


def build_source(root: Path, rows: list[Row], contract: ModuleType, source_module: ModuleType,
                 write_shard: WriteShard) -> Any:
    """Write one shard and ``config.json`` under ``root``; return its ``SourceManifest``.

    ``contract`` and ``source_module`` are ``quantlab.hf32_contract`` and
    ``quantlab.hf32_source`` of the code under test (276daef or later); the steps are those of
    the 276daef ``tests/hf32/test_hqq.py`` ``tiny_source``.
    """
    root.mkdir()
    path = root / "source.safetensors"
    write_shard(path, [(name, shape, raw) for name, shape, _, raw in rows])
    specs = {name: contract.TensorSpec(shape, role) for name, shape, role, _ in rows}
    tensors = source_module.inspect_safetensor(path, specs)
    (root / "config.json").write_bytes(b"{}\n")
    files = tuple(
        contract.FileRecord(p.name, p.stat().st_size, hashlib.sha256(p.read_bytes()).hexdigest())
        for p in sorted(root.iterdir())
    )
    anchor = contract.streamed_state_anchor((t.name, t.shape, t.blocks()) for t in tensors)
    return source_module.SourceManifest(root, SOURCE_REVISION, files, tensors, anchor)


def payload_streams(path: Path) -> Json:
    """Read one Safetensors payload: header bytes and, per stream, dtype, shape, bytes, SHA-256.

    An independent reader (standard library only): the byte lengths are the header's
    ``data_offsets`` spans, and each hash covers exactly that span of the file.
    """
    raw = path.read_bytes()
    size = struct.unpack("<Q", raw[:8])[0]
    header = cast(dict[str, Any], json.loads(raw[8 : 8 + size]))
    header.pop("__metadata__", None)
    streams: Json = {}
    for key in sorted(header):
        start, stop = header[key]["data_offsets"]
        data = raw[8 + size + start : 8 + size + stop]
        streams[key] = {
            "dtype": header[key]["dtype"],
            "shape": header[key]["shape"],
            "nbytes": stop - start,
            "sha256": hashlib.sha256(data).hexdigest(),
        }
    return {"header_bytes": 8 + size, "file_bytes": len(raw), "streams": streams}


def masked_paths(value: object, path: str = "", marker: str = "<masked>") -> list[str]:
    """The JSON paths whose value is ``marker``; list items are labelled by path or name."""
    if isinstance(value, str):
        return [path] if value == marker else []
    if isinstance(value, dict):
        return [found for key in sorted(value)
                for found in masked_paths(value[key], f"{path}/{key}", marker)]
    if isinstance(value, list):
        found = []
        for index, item in enumerate(value):
            label = item.get("path", item.get("name", index)) if isinstance(item, dict) else index
            found += masked_paths(item, f"{path}/{label}", marker)
        return found
    return []


def _calls(node: ast.AST, attributes: set[str], names: set[str]) -> bool:
    for item in ast.walk(node):
        if isinstance(item, ast.Call):
            func = item.func
            if isinstance(func, ast.Attribute) and func.attr in attributes:
                return True
            if isinstance(func, ast.Name) and func.id in names:
                return True
    return False


def preset_reference(source: str, function: str) -> Json:
    """The preset-bearing statements of ``function`` in ``source``, as ``ast.unparse`` text.

    * ``quantize``: the positional arguments and keywords of the single ``*.quantize(...)``
      call, or ``None`` if the function makes none.
    * ``statements``: in order, every simple statement that does not hold that call but calls
      ``*.dequantize``, ``*.to`` or ``dict``, or assigns into ``meta[...]``: the FP32 CUDA input,
      the dequantization lines and the BF16 output.
    """
    tree = ast.parse(source)
    found = [node for node in tree.body
             if isinstance(node, ast.FunctionDef) and node.name == function]
    if len(found) != 1:
        raise ValueError(f"expected one function {function}")
    quantize = [node for node in ast.walk(found[0]) if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute) and node.func.attr == "quantize"]
    if len(quantize) > 1:
        raise ValueError(f"more than one quantize call in {function}")
    call: Json | None = None
    if quantize:
        keywords = {}
        for keyword in quantize[0].keywords:
            if keyword.arg is None or keyword.arg in keywords:
                raise ValueError("quantize keywords must be named once each")
            keywords[keyword.arg] = ast.unparse(keyword.value)
        call = {"args": [ast.unparse(arg) for arg in quantize[0].args], "keywords": keywords}
    statements = []
    for node in ast.walk(found[0]):
        if not isinstance(node, ast.Assign | ast.AugAssign | ast.AnnAssign | ast.Return
                          | ast.Expr):
            continue
        if quantize and any(item is quantize[0] for item in ast.walk(node)):
            continue
        into_meta = isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name)
            and target.value.id == "meta" for target in node.targets)
        if into_meta or _calls(node, {"dequantize", "to"}, {"dict"}):
            statements.append((node.lineno, node.col_offset, ast.unparse(node)))
    return {"quantize": call, "statements": [text for _, _, text in sorted(statements)]}


# --- whole-AST comparison (RU-A F2) -----------------------------------------------------------


def node_dump(node: object) -> str:
    """``ast.dump`` without positions for a node, ``repr`` for anything else."""
    return ast.dump(node) if isinstance(node, ast.AST) else repr(node)


def node_text(node: object) -> str:
    """Source text of a node (``ast.unparse``), its type name when that text is empty (an
    operator), ``<absent>`` for no node."""
    if node is None:
        return "<absent>"
    if not isinstance(node, ast.AST):
        return repr(node)
    return ast.unparse(node) or type(node).__name__


def differences(before: object, after: object, path: str) -> list[Difference]:
    """The smallest differing node pairs of two ASTs, in traversal order: (path, old, new).

    A node of ``ATOMIC_NODES`` differs as a whole. List fields are aligned by content
    (``list_differences``), so an inserted statement is one difference.
    """
    if node_dump(before) == node_dump(after):
        return []
    if (isinstance(before, ast.AST) and type(before) is type(after)
            and not isinstance(before, ATOMIC_NODES)):
        found: list[Difference] = []
        for field in before._fields:
            old, new = getattr(before, field, None), getattr(after, field, None)
            if isinstance(old, list) and isinstance(new, list):
                found += list_differences(old, new, f"{path}.{field}")
            elif isinstance(old, ast.AST) and isinstance(new, ast.AST):
                found += differences(old, new, f"{path}.{field}")
            elif node_dump(old) != node_dump(new):
                return [(path, before, after)]
        return found
    return [(path, before, after)]


def _similar_pairs(before: list[Any], after: list[Any]) -> list[tuple[int, int]]:
    """The order-preserving pairing of two runs with the largest summed similarity
    (``difflib`` ratio of the source texts); only nodes of one type and at least ``SIMILAR``
    alike pair up."""
    score = [[0.0] * (len(after) + 1) for _ in range(len(before) + 1)]
    for i, old in enumerate(before):
        for j, new in enumerate(after):
            best = max(score[i][j + 1], score[i + 1][j])
            if type(old) is type(new):
                ratio = difflib.SequenceMatcher(None, node_text(old), node_text(new),
                                                autojunk=False).ratio()
                if ratio >= SIMILAR:
                    best = max(best, score[i][j] + ratio)
            score[i + 1][j + 1] = best
    pairs, i, j = [], len(before), len(after)
    while i and j:
        if score[i][j] == score[i - 1][j]:
            i -= 1
        elif score[i][j] == score[i][j - 1]:
            j -= 1
        else:
            pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
    return pairs[::-1]


def list_differences(before: list[Any], after: list[Any], path: str) -> list[Difference]:
    """Differences of two node lists, aligned by content. A changed run of equal length pairs
    up element by element (``[i]``, the 276daef index). In a run of unequal length the most
    similar nodes pair up (``_similar_pairs``); the rest are removals ``[-i]`` and insertions
    ``[+j]``."""
    matcher = difflib.SequenceMatcher(None, [node_dump(x) for x in before],
                                      [node_dump(x) for x in after], autojunk=False)
    found: list[Difference] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        if i2 - i1 == j2 - j1:
            pairs = [(k, k) for k in range(i2 - i1)]
        else:
            pairs = _similar_pairs(before[i1:i2], after[j1:j2])
        old, new = i1, j1  # report in order: removals and insertions before each pair
        for a, b in [*((i1 + a, j1 + b) for a, b in pairs), (i2, j2)]:
            found += [(f"{path}[-{k}]", before[k], None) for k in range(old, a)]
            found += [(f"{path}[+{k}]", None, after[k]) for k in range(new, b)]
            if a < i2:
                found += differences(before[a], after[b], f"{path}[{a}]")
            old, new = a + 1, b + 1
    return found


def bindings(tree: ast.Module, name: str) -> list[ast.stmt]:
    """The top-level definitions and assignments of ``tree`` that bind ``name``."""
    found: list[ast.stmt] = []
    for node in tree.body:
        if isinstance(node, DEFINITIONS) and node.name == name:
            found.append(node)
        elif isinstance(node, ast.Assign | ast.AnnAssign | ast.AugAssign):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(isinstance(item, ast.Name) and item.id == name
                   for target in targets for item in ast.walk(target)):
                found.append(node)
    return found


def _resolve(trees: Mapping[str, ast.Module], module: str, name: str) -> tuple[str, str]:
    """Where a name used in ``module`` is defined: a name that ``hf32_hqq`` imports from the
    decoder is the decoder's; any other name is looked up in ``module`` itself."""
    if module == HQQ_FILE:
        for node in trees[HQQ_FILE].body:
            if isinstance(node, ast.ImportFrom) and node.module == DECODER_IMPORT:
                for alias in node.names:
                    if (alias.asname or alias.name) == name:
                        return (DECODER_FILE, alias.name)
    return (module, name)


def reach(trees: Mapping[str, ast.Module],
          roots: Iterable[tuple[str, str]] = AST_ROOTS) -> list[tuple[str, str]]:
    """Every top-level definition or assignment of the two modules that ``roots`` reach, through
    the names used in reached definitions and in the values of reached assignments. Names bound
    elsewhere (the contract, the standard library) end the walk."""
    seen: set[tuple[str, str]] = set()
    stack = list(roots)
    while stack:
        module, name = stack.pop()
        nodes = bindings(trees[module], name)
        if (module, name) in seen or not nodes:
            continue
        seen.add((module, name))
        for node in nodes:
            stack += [_resolve(trees, module, item.id) for item in ast.walk(node)
                      if isinstance(item, ast.Name)]
    return sorted(seen)


def _ast_record(node: ast.AST) -> Json:
    """Source text and dump of one top-level node; the source must parse back to the dump."""
    source = ast.unparse(node)
    reparsed = ast.parse(source).body
    if len(reparsed) != 1 or ast.dump(reparsed[0]) != ast.dump(node):
        raise SystemExit("an AST record does not round-trip through ast.unparse")
    return {"source": source, "dump": ast.dump(node)}


def ast_reference(repo: Path) -> Json:
    """The 276daef reference ASTs of both HQQ modules and the definitions the roots reach."""
    trees = {module: ast.parse((repo / module).read_text(encoding="utf-8"))
             for module in (HQQ_FILE, DECODER_FILE)}
    modules: Json = {}
    for module, tree in trees.items():
        names = [node.name for node in tree.body if isinstance(node, DEFINITIONS)]
        if len(names) != len(set(names)):
            raise SystemExit(f"{module} defines a name twice")
        modules[module] = {
            "sha256": _sha256((repo / module).read_bytes()),
            "statements": [_ast_record(node) for node in tree.body
                           if not isinstance(node, DEFINITIONS)],
            "definitions": {node.name: _ast_record(node) for node in tree.body
                            if isinstance(node, DEFINITIONS)},
        }
    return {"roots": [list(root) for root in AST_ROOTS],
            "reached": [list(item) for item in reach(trees)], "modules": modules}


# --- the 8-bit patch set (RU-A F2, HQQ8 golden) -----------------------------------------------


def apply_width_patches(export: Path, copy: Path) -> list[Json]:
    """Copy ``export`` to ``copy`` and patch only ``WIDTH_PATCHES`` there.

    Each line's 276daef text is checked before it is replaced. Every other file must stay
    byte-identical, and the AST difference of each patched module must be exactly one node on
    each listed line. Returns that difference.
    """
    shutil.copytree(export, copy, symlinks=True)
    for module, line, before, after in WIDTH_PATCHES:
        lines = (copy / module).read_bytes().split(b"\n")
        if lines[line - 1] != before.encode("utf-8"):
            raise SystemExit(f"{module}:{line} is not the expected 276daef line")
        lines[line - 1] = after.encode("utf-8")
        (copy / module).write_bytes(b"\n".join(lines))
    patched = {module for module, *_ in WIDTH_PATCHES}
    files = sorted(p.relative_to(export).as_posix() for p in export.rglob("*") if p.is_file())
    if files != sorted(p.relative_to(copy).as_posix() for p in copy.rglob("*") if p.is_file()):
        raise SystemExit("the patched copy holds other files")
    if any((export / f).read_bytes() != (copy / f).read_bytes() for f in files if f not in patched):
        raise SystemExit("the patched copy changed a file outside the patch set")
    found: list[Json] = []
    for module in sorted(patched):
        old = ast.parse((export / module).read_text(encoding="utf-8"))
        new = ast.parse((copy / module).read_text(encoding="utf-8"))
        for where, a, b in differences(old, new, module):
            found.append({"file": module, "line": getattr(b, "lineno", None),
                          "end_line": getattr(b, "end_lineno", None), "path": where,
                          "before": node_text(a), "after": node_text(b)})
    listed = sorted((module, line) for module, line, *_ in WIDTH_PATCHES)
    if (sorted((row["file"], row["line"]) for row in found) != listed
            or any(row["line"] != row["end_line"] for row in found)):
        raise SystemExit("the AST difference is not exactly the listed width patch set")
    return found


# --- running the 276daef code ---------------------------------------------------------------


@dataclass(frozen=True)
class Tree:
    """The ``quantlab`` modules and test helpers imported from one tree (export or copy)."""

    root: Path
    contract: ModuleType
    source: ModuleType
    hqq: ModuleType
    decoder: ModuleType
    support: ModuleType
    fixtures: ModuleType


def _module(repo: Path, name: str) -> ModuleType:
    module = importlib.import_module(name)
    origin = Path(str(module.__file__)).resolve()
    if not origin.is_relative_to(repo):
        raise SystemExit(f"{name} was not imported from the golden export")
    return module


def load_tree(repo: Path, deps: Path, freeze: Path) -> Tree:
    """Import the code of ``repo``; its test helpers authenticate the frozen HQQ dependency
    files by the freeze."""
    sys.path.insert(0, str(repo))
    os.environ["HF32_HQQ_DEPS_DIR"] = str(deps)
    os.environ["HF32_HQQ_FREEZE_JSON"] = str(freeze)
    return Tree(repo, _module(repo, "quantlab.hf32_contract"),
                _module(repo, "quantlab.hf32_source"), _module(repo, "quantlab.hf32_hqq"),
                _module(repo, "quantlab.hf32_hqq_decoder"), _module(repo, "tests.hf32.support"),
                _module(repo, "tests.hf32.test_hqq"))


def tree_hash(export: Path, scratch: Path) -> str:
    """Git tree hash of every file under ``export``, from a throwaway index outside it."""
    git_dir = Path(tempfile.mkdtemp(prefix="treehash-", dir=scratch)) / "index.git"
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "GIT_CONFIG_NOSYSTEM": "1",
           "GIT_CONFIG_GLOBAL": os.devnull, "HOME": str(git_dir.parent), "LC_ALL": "C"}
    base = ["git", "-c", "core.autocrlf=false", "-c", "core.safecrlf=false",
            "-c", "core.fileMode=true", "-c", "core.symlinks=true",
            f"--git-dir={git_dir}", f"--work-tree={export}"]
    try:
        subprocess.run([*base, "init", "-q"], check=True, env=env, capture_output=True)
        subprocess.run([*base, "add", "-A", "-f", "."], check=True, env=env, capture_output=True,
                       cwd=export)
        result = subprocess.run([*base, "write-tree"], check=True, env=env, capture_output=True,
                                text=True, cwd=export)
    finally:
        shutil.rmtree(git_dir.parent)
    return result.stdout.strip()


def _nvidia_smi() -> str:
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
        check=True, capture_output=True, text=True)
    return result.stdout.strip()


def _tensor(raw: bytes, shape: tuple[int, ...]) -> Any:
    import torch

    return torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(shape)


def native_record(tree: Tree, row: Row, arrays: Mapping[str, Any], metadata: Json,
                  decoded: Any) -> Json:
    """The golden record of one quantized case (P3's fields)."""
    name, shape, role, raw = row
    error = (decoded.float() - _tensor(raw, shape).float()).abs().max().item()
    return {
        "name": name,
        "role": role,
        "shape": list(shape),
        "input_sha256": _sha256(raw),
        "metadata": metadata,
        "metadata_sha256": _sha256(tree.contract.canonical_json(metadata)),
        "arrays": {key: {"dtype": str(value.dtype).removeprefix("torch."),
                         "shape": list(value.shape),
                         "nbytes": value.numel() * value.element_size(),
                         "sha256": tree.hqq.raw_hash(value)} for key, value in arrays.items()},
        "decoded_sha256": tree.hqq.raw_hash(decoded),
        "max_abs_error": error,
    }


def native_cases(tree: Tree, cases: list[Row], files: tuple[Any, ...]
                 ) -> tuple[list[Json], dict[str, Any]]:
    """P3's native HQQ4 records of the seeded targets; every case must quantize."""
    root = tree.fixtures.dependency_root()
    records, out = [], {}
    for row in cases:
        name, shape = row[0], row[1]
        tensor = _tensor(row[3], shape)
        arrays, metadata, decoded = tree.hqq.native_quantize(tensor, root, files)
        records.append(native_record(tree, row, arrays, metadata, decoded))
        out[f"{name}/input"] = tensor.clone()
        out[f"{name}/decoded"] = decoded
        for key, value in arrays.items():
            out[f"{name}/{key}"] = value
    return records, out


def refusal(row: Row, error: Exception) -> Json:
    """An expected refusal: the case and the exact error of the 276daef code."""
    fields = {key: getattr(error, key) for key in ERROR_FIELDS}
    return {"name": row[0], "role": row[2], "shape": list(row[1]), "input_sha256": _sha256(row[3]),
            "error": {"type": type(error).__name__, "module": type(error).__module__,
                      "message": str(error),
                      **{key: None if value is None else getattr(value, "value", value)
                         for key, value in fields.items()}}}


def native_width(tree: Tree, cases: list[Row], files: tuple[Any, ...]
                 ) -> tuple[list[Json], list[Json], dict[str, Any]]:
    """Each case through ``native_quantize`` and then ``decode_native`` of ``tree``.

    A coded refusal (``HF32Error`` of the contract or of the decoder's contract copy) is
    recorded with its exact error; any other exception stops the run.
    """
    root = tree.fixtures.dependency_root()
    coded = (tree.contract.HF32Error, tree.decoder.C.HF32Error)
    records, refusals, out = [], [], {}
    for row in cases:
        name, shape = row[0], row[1]
        tensor = _tensor(row[3], shape)
        out[f"{name}/input"] = tensor.clone()
        try:
            arrays, metadata, decoded = tree.hqq.native_quantize(tensor, root, files)
        except coded as error:
            refusals.append(refusal(row, error))
            continue
        with tree.hqq.native_runtime(root, files) as native:
            decoded_native = tree.decoder.decode_native(arrays, metadata, native.Quantizer)
        record = native_record(tree, row, arrays, metadata, decoded)
        records.append(record | {"decode_native_sha256": tree.hqq.raw_hash(decoded_native)})
        out.update({f"{name}/decoded": decoded, f"{name}/decode_native": decoded_native})
        out.update({f"{name}/{key}": value for key, value in arrays.items()})
    return records, refusals, out


def package_section(tree: Tree, cases: list[Row], scratch: Path, files: tuple[Any, ...]) -> Json:
    """P3's 707-tensor package: encode, replay and standalone decode by the 276daef code."""
    root, contract, hqq, decoder = (tree.fixtures.dependency_root(), tree.contract, tree.hqq,
                                    tree.decoder)
    rows = cases + untouched_rows(PACKAGE_TENSORS - len(cases))
    specs = {name: contract.TensorSpec(shape, role) for name, shape, role, _ in rows}
    decoder_specs = {name: decoder.C.TensorSpec(shape, role) for name, shape, role, _ in rows}
    # The 276daef code has one fixed 32B spec list; substitute only the spec list, as its own
    # synthetic tests and the P2a golden generator do.
    setattr(contract, "qwen32_tensor_specs", lambda: specs)  # noqa: B010
    setattr(hqq, "qwen32_tensor_specs", lambda: specs)  # noqa: B010
    setattr(decoder.C, "qwen32_tensor_specs", lambda: decoder_specs)  # noqa: B010
    source = build_source(scratch / "source", rows, contract, tree.source, tree.support.write_shard)
    package = scratch / "package"
    encoded = hqq.encode_hqq(source, package, root, dependency_files=files,
                             source_pin=source.revision, scratch=scratch / "spool")
    manifest_raw = (package / "manifest.json").read_bytes()
    replay = hqq.validate_hqq(source, package, root, dependency_files=files,
                              source_pin=source.revision,
                              expected_manifest_sha256=_sha256(manifest_raw))
    decoded_package = decoder.decode(package, scratch / "dense", encoded.decoded_anchor,
                                     expected_source_pin=source.revision,
                                     expected_manifest_sha256=_sha256(manifest_raw))
    wire = json.loads(manifest_raw)
    payloads = [{"name": entry["name"], "path": entry["payloads"][0],
                 **payload_streams(package / entry["payloads"][0])}
                for entry in wire["tensors"] if entry["role"] is not None]
    return {
        "source_revision": source.revision,
        "untouched": PACKAGE_TENSORS - len(cases),
        "source": {"files": [{"path": row.path, "nbytes": row.nbytes, "sha256": row.sha256}
                             for row in source.files], "state_anchor": source.state_anchor},
        # Every package file but manifest.json is in the manifest's file list, and every
        # tensor's source and decoded digest in its tensor entries.
        "manifest": _p2a_helpers().mask_manifest(wire),
        "payloads": payloads,
        "encode": {"source_anchor": encoded.source_anchor,
                   "decoded_anchor": encoded.decoded_anchor},
        "validate": replay,
        "decode": decoded_package,
    }


def generator_info(tree: Tree, files: tuple[Any, ...]) -> Json:
    """Where and how the golden values were made (P3's fields and the generator's SHA-256)."""
    import torch

    device = torch.cuda.get_device_properties(0)
    records = [{"path": row.path, "nbytes": row.nbytes, "sha256": row.sha256} for row in files]
    return {
        "script": "scripts/build_golden_hqq4.py",
        "script_sha256": _sha256(Path(__file__).read_bytes()),
        "source_commit": GOLDEN_COMMIT,
        "source_tree": GOLDEN_TREE,
        "export_method": EXPORT_METHOD,
        "python": platform.python_version(),
        "python_major_minor": f"{sys.version_info.major}.{sys.version_info.minor}",
        "platform": platform.platform(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),  # type: ignore[no-untyped-call]
        "safetensors": importlib.metadata.version("safetensors"),
        "device": torch.cuda.get_device_name(0),
        "device_capability": list(torch.cuda.get_device_capability(0)),
        "device_memory_bytes": device.total_memory,
        "nvidia_smi": _nvidia_smi(),
        "seed": SEED,
        "dependencies": {
            "source": "artifacts/environment/comparison-deps, authenticated by the 276daef "
                      "tests/hf32/test_hqq.py dependency_files() against the freeze",
            "freeze_sha256": tree.fixtures.FREEZE_SHA256,
            "records_sha256": hashlib.sha256(_canonical(records)).hexdigest(),
            "files": len(records),
        },
    }


def _require_cuda() -> None:
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")


def hqq4_document(tree: Tree, scratch: Path) -> tuple[Json, dict[str, Any]]:
    """The HQQ4 golden from the unpatched export: P3's sections in P3's order, then the
    magnitude cases and the mask record."""
    _require_cuda()
    files = tree.fixtures.dependency_files()
    cases = make_cases(np.random.default_rng(SEED))
    records, arrays = native_cases(tree, cases, files)
    package = package_section(tree, cases, scratch, files)
    preset = {function: preset_reference((tree.root / path).read_text(encoding="utf-8"), function)
              for path, function in PRESET_FUNCTIONS}
    magnitude, refusals, more = native_width(
        tree, magnitude_cases(np.random.default_rng(MAGNITUDE_SEED)), files)
    p2a = _p2a_helpers()
    helper = Path(__file__).with_name("build_golden_hf32.py")
    generator = generator_info(tree, files) | {
        "magnitude_seed": MAGNITUDE_SEED,
        "mask_helper": "scripts/build_golden_hf32.py",
        "mask_helper_sha256": _sha256(helper.read_bytes()),
    }
    document: Json = {
        "schema_version": SCHEMA_VERSION,
        "generator": generator,
        "preset": preset,
        "native": {"data_file": DATA_NAME, "cases": records,
                   "magnitude": {"cases": magnitude, "refusals": refusals}},
        "package": package,
        "mask": {"marker": p2a.MASK, "top_level": list(p2a.MASKED_TOP_LEVEL),
                 "embedded_code": list(p2a.EMBEDDED_CODE), "tensor_keys_removed": ["nbits"],
                 "paths": masked_paths(package["manifest"], "/package/manifest", p2a.MASK)},
    }
    return document, arrays | more


def run_hqq8_child(copy: Path, scratch: Path, deps: Path, freeze: Path) -> tuple[Json, Path]:
    """Run the patched copy in a fresh ``python -I`` process; return its result and data file."""
    out = scratch / "hqq8-child"
    subprocess.run([sys.executable, "-I", str(Path(__file__).resolve()), "--hqq8-child",
                    str(copy), "--out-dir", str(out), "--deps", str(deps), "--freeze",
                    str(freeze), "--scratch", str(scratch)], check=True, cwd=scratch)
    return cast(Json, json.loads((out / CHILD_JSON_NAME).read_bytes())), out / HQQ8_DATA_NAME


def hqq8_child(copy: Path, out: Path, deps: Path, freeze: Path) -> None:
    """Child process: every seeded and magnitude case through the patched 8-bit code."""
    from safetensors.torch import save_file

    tree = load_tree(copy.resolve(), deps, freeze)
    _require_cuda()
    import torch

    files = tree.fixtures.dependency_files()
    cases = (make_cases(np.random.default_rng(SEED))
             + magnitude_cases(np.random.default_rng(MAGNITUDE_SEED)))
    records, refusals, arrays = native_width(tree, cases, files)
    out.mkdir()
    save_file(arrays, str(out / HQQ8_DATA_NAME))
    result = {"device": torch.cuda.get_device_name(0), "cases": records, "refusals": refusals}
    (out / CHILD_JSON_NAME).write_bytes(_canonical(result))


def hqq8_document(tree: Tree, child: Json, patch_difference: list[Json],
                  files: tuple[Any, ...]) -> Json:
    """The HQQ8 golden: the patched 276daef code's records, the patches and their AST
    difference. Nothing is masked."""
    generator = generator_info(tree, files)
    if child["device"] != generator["device"]:
        raise SystemExit("the 8-bit child ran on another device")
    return {
        "schema_version": SCHEMA_VERSION,
        "generator": generator | {"magnitude_seed": MAGNITUDE_SEED},
        "width_patches": [{"file": module, "line": line, "before": before, "after": after}
                          for module, line, before, after in WIDTH_PATCHES],
        "patch_ast_difference": patch_difference,
        "native": {"data_file": HQQ8_DATA_NAME, "cases": child["cases"],
                   "refusals": child["refusals"]},
        "masked_paths": [],
    }


@dataclass(frozen=True)
class Outputs:
    hqq4: Json
    hqq4_arrays: dict[str, Any]
    hqq8: Json
    hqq8_data: Path
    ast_reference: Json


def generate(repo: Path, scratch: Path, deps: Path, freeze: Path) -> Outputs:
    """Run the 276daef code paths in ``repo`` (HQQ4) and in a patched copy (HQQ8)."""
    repo = repo.resolve()
    if tree_hash(repo, scratch) != GOLDEN_TREE:
        raise SystemExit("the export is not the 276daef tree")
    reference = ast_reference(repo) | {"schema_version": SCHEMA_VERSION}
    copy = scratch / "hqq8-276daef-patched"
    patch_difference = apply_width_patches(repo, copy)
    tree = load_tree(repo, deps, freeze)
    hqq4, arrays = hqq4_document(tree, scratch)
    child, data = run_hqq8_child(copy, scratch, deps, freeze)
    files = tree.fixtures.dependency_files()
    hqq8 = hqq8_document(tree, child, patch_difference, files)
    if tree_hash(repo, scratch) != GOLDEN_TREE:
        raise SystemExit("the export changed during the run")
    reference["generator"] = {key: value for key, value in generator_info(tree, files).items()
                              if key in {"script", "script_sha256", "source_commit",
                                         "source_tree", "export_method", "python",
                                         "python_major_minor"}}
    return Outputs(hqq4, arrays, hqq8, data, reference)


def _p2a_helpers() -> ModuleType:
    """P2a's permitted-field mask (``mask_manifest``), loaded by file path.

    ``python -I`` keeps the script folder off ``sys.path``, and the export must win for
    ``quantlab`` and ``tests``; the P2a module imports only the standard library and NumPy.
    """
    path = Path(__file__).with_name("build_golden_hf32.py")
    spec = importlib.util.spec_from_file_location("_p2a_build_golden_hf32", path)
    if spec is None or spec.loader is None:
        raise SystemExit("cannot load the P2a golden helpers")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_json(path: Path, document: Json) -> None:
    path.write_bytes(
        (json.dumps(document, indent=1, sort_keys=True, ensure_ascii=True) + "\n").encode("ascii"))


def write_outputs(out_dir: Path, outputs: Outputs) -> None:
    """Write the five golden files; each document records its data file's SHA-256."""
    from safetensors.torch import save_file

    out_dir.mkdir(parents=True)
    save_file(outputs.hqq4_arrays, str(out_dir / DATA_NAME))
    shutil.copyfile(outputs.hqq8_data, out_dir / HQQ8_DATA_NAME)
    for document, name in ((outputs.hqq4, DATA_NAME), (outputs.hqq8, HQQ8_DATA_NAME)):
        native = cast(Json, document["native"])
        native["data_sha256"] = _sha256((out_dir / name).read_bytes())
    _write_json(out_dir / JSON_NAME, outputs.hqq4)
    _write_json(out_dir / HQQ8_JSON_NAME, outputs.hqq8)
    _write_json(out_dir / AST_NAME, outputs.ast_reference)


def main() -> None:
    sys.dont_write_bytecode = True
    parser = argparse.ArgumentParser(description="Write the 276daef HQQ golden files.")
    parser.add_argument("--repo", type=Path, help="git archive export of 276daef")
    parser.add_argument("--out-dir", type=Path, required=True, help="new folder for the files")
    parser.add_argument("--deps", type=Path, required=True, help="frozen HQQ dependency folder")
    parser.add_argument("--freeze", type=Path, required=True, help="freeze.json of the deps")
    parser.add_argument("--scratch", type=Path, required=True,
                        help="parent folder for temporary files")
    parser.add_argument("--hqq8-child", type=Path, help=argparse.SUPPRESS)
    arguments = parser.parse_args()
    if arguments.out_dir.exists():
        raise SystemExit("refusing to write into an existing folder")
    if arguments.hqq8_child is not None:
        hqq8_child(arguments.hqq8_child, arguments.out_dir, arguments.deps, arguments.freeze)
        return
    if arguments.repo is None:
        parser.error("--repo is required")
    with tempfile.TemporaryDirectory(prefix="golden-hqq-", dir=arguments.scratch) as temporary:
        outputs = generate(arguments.repo, Path(temporary), arguments.deps, arguments.freeze)
        write_outputs(arguments.out_dir, outputs)


if __name__ == "__main__":
    main()
