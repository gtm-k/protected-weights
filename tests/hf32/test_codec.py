"""Tiny synthetic codec/replay acceptance; no model or dataset access."""
from __future__ import annotations

import dataclasses
import functools
import hashlib
import importlib
import importlib.util
import io
import json
import math
import os
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator as Records
from concurrent.futures import ALL_COMPLETED, Future, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from threading import Event
from types import ModuleType
from typing import IO, Any, TypedDict, cast

import numpy as np
import pytest

from quantlab import protected
from quantlab.hf32_codec import _encode_tensor as REAL_ENCODE_TENSOR
from quantlab.hf32_codec import _validate_tensor as REAL_VALIDATE_TENSOR
from quantlab.hf32_contract import (
    QWEN3_32B,
    TARGET_ROLES,
    Check,
    ErrorCode,
    FileRecord,
    HF32Error,
    Profile,
    TensorSpec,
    canonical_json,
    streamed_state_anchor,
)
from quantlab.hf32_source import (
    FileIdentity,
    SourceManifest,
    SourceTensor,
    build_source_manifest,
    checked_regular_file,
    file_digests,
)
from quantlab.hf32_source import _identity as source_identity
from tests.hf32.support import source_profile, synthetic_profile, write_shard


def codec_module() -> ModuleType:
    assert importlib.util.find_spec("quantlab.hf32_codec") is not None, "streamed codec missing"
    return importlib.import_module("quantlab.hf32_codec")


def synthetic_source(root: Path, *, multiblock: bool = False) -> SourceManifest:
    root.mkdir()
    rng = np.random.default_rng(2129)
    values = rng.normal(size=(11, 256)).astype(np.float32)
    bits = values.view(np.uint32)
    words = ((bits + 32767 + ((bits >> 16) & 1)) >> 16).astype(np.uint16)
    # A=0, no eligible (127 prime), signed zero, exact label-half, ties, extremes.
    words[0] = 0
    words[0, 0] = 0x8000
    words[1] = 0x3F80
    words[2] = np.resize(np.array([0x3F80, 0xBF80, 0, 0x8000], dtype=np.uint16), 256)
    words[3, :128] = np.array([0x7F7F] + [0x7F4C] * 127, dtype=np.uint16)
    raw_rows = [
        ("a.weight", (11, 256), words.tobytes(), "mlp.up_proj"),
        ("z.norm.weight", (600001,) if multiblock else (3,),
         (np.resize(np.array([0, 0x3F80, 0x8000, 0xBF80], dtype="<u2"), 600001).tobytes()
          if multiblock else bytes.fromhex("0000803f0080")), None),
        ("é.weight", (1, 128), words[4, :128].tobytes(), "mlp.down_proj"),
    ]
    raw_rows += [(f"zz{i:03d}.norm", (1,), b"\x80\x3f", None) for i in range(704)]
    raw_rows.sort(key=lambda row: row[0].encode("utf-8"))
    path = root / "source.safetensors"
    write_shard(path, [(name, shape, raw) for name, shape, raw, _ in raw_rows])
    header = struct.unpack("<Q", path.read_bytes()[:8])[0]
    offset = 8 + header
    tensors = []
    for name, shape, raw, role in raw_rows:
        tensors.append(SourceTensor(path, name, shape, role, offset, len(raw),
                                    hashlib.sha256(raw).hexdigest(), path.name))
        offset += len(raw)
    (root / "config.json").write_bytes(b"{}\n")
    files = tuple(FileRecord(p.name, p.stat().st_size, hashlib.sha256(p.read_bytes()).hexdigest())
                  for p in sorted(root.iterdir()))
    anchor = streamed_state_anchor((t.name, t.shape, t.blocks()) for t in tensors)
    return SourceManifest(root, QWEN3_32B.revision, files, tuple(tensors), anchor)


@pytest.fixture
def source(tmp_path: Path) -> SourceManifest:
    """The tiny 707-tensor source; tests pass ``source_profile(source)`` as its profile."""
    return synthetic_source(tmp_path / "source")


def test_continuous_bitstream_literal_vectors() -> None:
    m = codec_module()
    vectors: list[tuple[int, list[list[int]], bytes]] = [
        (1, [[1, 0, 1], [1, 0, 0, 1, 1, 1]], b"\xcd\x01"),
        (3, [[0, 1], [2, 3, 4], [5, 6]], bytes.fromhex("88c61a")),
        (3, [[], []], b""),
    ]
    for width, sections, want in vectors:
        output = io.BytesIO()
        writer = m.BitWriter(width, output)
        for symbols in sections:
            writer.extend(np.array(symbols, dtype=np.uint8))
        writer.finish()
        assert output.getvalue() == want


def test_streamed_package_worker_batch_parity_and_independent_replay(
    source: SourceManifest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    m = codec_module()
    first, second = tmp_path / "one", tmp_path / "four"
    one = m.encode_magnitude(source, first, workers=1, profile=source_profile(source))
    real = m.iter_word_groups
    monkeypatch.setattr(m, "iter_word_groups", lambda tensor: real(tensor, rows=3))
    encode_tensor = m._encode_tensor
    second_done = Event()
    completion: list[int] = []
    callbacks: list[str] = []
    handles: dict[str, IO[bytes] | IO[str]] = {}
    real_open = Path.open
    def opened(path: Path, mode: str = "r", buffering: int = -1,
               encoding: str | None = None, errors: str | None = None,
               newline: str | None = None) -> IO[bytes] | IO[str]:
        handle = real_open(path, mode, buffering, encoding, errors, newline)
        if path.parent == second / "tensors" and mode == "xb":
            handles[path.name] = handle
        return handle
    monkeypatch.setattr(Path, "open", opened)
    names = {tensor.name: index for index, tensor in enumerate(source.tensors)}
    def observed(done: int, total: int, name: str) -> None:
        try:
            assert name in names, "callback must identify a manifest-known completed tensor"
            assert done == len(callbacks) + 1 and total == 707
            filename = f"{names[name]:03d}.safetensors"
            assert handles[filename].closed, "payload writer must close before completion callback"
            assert (second / "tensors" / filename).stat().st_size > 0
            callbacks.append(name)
        except BaseException:
            second_done.set()
            raise
        if name == source.tensors[1].name:
            second_done.set()
    def reordered(index: int, *args: object, **kwargs: object) -> None:
        if index == 0:
            assert second_done.wait(60), "worker1 must complete while worker0 waits"
        encode_tensor(index, *args, **kwargs)
        completion.append(index)
    monkeypatch.setattr(m, "_encode_tensor", reordered)
    four = m.encode_magnitude(source, second, workers=4, progress=observed,
                              profile=source_profile(source))
    assert completion.index(1) < completion.index(0)
    assert callbacks.index(source.tensors[1].name) < callbacks.index(source.tensors[0].name)
    assert len(callbacks) == len(set(callbacks)) == len(source.tensors)
    assert one == four
    assert {p.relative_to(first).as_posix(): p.read_bytes() for p in first.rglob("*") if p.is_file()} == {
        p.relative_to(second).as_posix(): p.read_bytes() for p in second.rglob("*") if p.is_file()
    }

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("replay must not invoke fitter")
    monkeypatch.setattr(m, "fit_groups", forbidden)
    verified = m.validate_magnitude(source, first, workers=4, profile=source_profile(source))
    assert verified == one
    decoder = importlib.import_module("quantlab.hf32_decoder")
    dense = tmp_path / "dense"
    assert decoder.decode(first, dense, one["state_anchor"],
                          profile=source_profile(source)) == one["state_anchor"]
    assert len(list(dense.glob("*.safetensors"))) == len(source.tensors)
    assert (dense / "config.json").read_bytes() == (source.snapshot / "config.json").read_bytes()
    assert not list(first.glob("*.tmp"))


def test_replay_matches_isolated_historical_oracle(
    source: SourceManifest, tmp_path: Path,
) -> None:
    m = codec_module()
    result = m.encode_magnitude(source, tmp_path / "package", profile=source_profile(source))
    oracle = _historical(source, tmp_path)
    assert result["diagnostics"] == oracle["diagnostics"]
    assert result["state_anchor"] == oracle["anchor"]
    for name, expected in oracle["tensors"].items():
        entry = next(row for row in json.loads((tmp_path / "package/manifest.json").read_bytes())[
            "tensors"] if row["name"] == name)
        decoder = importlib.import_module("quantlab.hf32_decoder")
        with decoder.PayloadReader(tmp_path / "package" / entry["payloads"][0], entry) as payload:
            if entry["role"] is None:
                continue
            assert payload.read("scales", 0, len(expected["scales"]) // 2).hex() == expected["scales"]
            for stream in ("codes", "mask", "protected"):
                assert payload.read(stream, 0, payload.lengths[stream]).hex() == expected[stream]
        tensor = next(tensor for tensor in source.tensors if tensor.name == name)
        original = np.frombuffer(b"".join(tensor.blocks()), dtype="<u2").reshape(-1, 128)
        encoded = m.fit_groups(original, "uniform", selection="magnitude")
        replayed = m._verify_fit(original, m._verify_coefficients("uniform"), False,
                                 selection="magnitude")
        for key, historical in expected["groups"].items():
            assert getattr(encoded, key).tobytes().hex() == historical, key
            assert getattr(replayed, key).tobytes().hex() == historical, key


class OracleTensor(TypedDict):
    codes: str
    mask: str
    protected: str
    scales: str
    groups: dict[str, str]


class OracleResult(TypedDict):
    diagnostics: dict[str, object]
    anchor: str
    tensors: dict[str, OracleTensor]


def _historical(source: SourceManifest, root: Path) -> OracleResult:
    # Filled with exact pinned source fixtures; isolated process does no project imports.
    import os
    import subprocess
    import sys
    fixture = Path(__file__).parents[1] / "fixtures/hf32/codec"
    request = root / "oracle-input.json"
    request.write_bytes(canonical_json([
        [t.name, list(t.shape), t.role, b"".join(t.blocks()).hex()] for t in source.tensors
    ]))
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    child = subprocess.run([sys.executable, "-I", "-B", str(fixture / "oracle.py"),
                            str(request)], cwd=root, env=env, capture_output=True,
                           text=True, timeout=60, check=False)
    assert child.returncode == 0, child.stderr
    return cast(OracleResult, json.loads(child.stdout))


@pytest.mark.parametrize("mutation", [
    "protected", "code7", "padding", "scale", "noeligible-scale", "header", "range", "count", "untouched",
    "decoder", "contract", "diagnostics", "extra",
])
def test_package_corruption_rejected_after_rehash(
    mutation: str, source: SourceManifest, tmp_path: Path,
) -> None:
    m = codec_module()
    package = tmp_path / "package"
    m.encode_magnitude(source, package, profile=source_profile(source))
    manifest = json.loads((package / "manifest.json").read_bytes())
    entry = manifest["tensors"][0]
    payload_path = package / entry["payloads"][0]
    raw = bytearray(payload_path.read_bytes())
    header_size = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8:8 + header_size])
    if mutation in ("protected", "code7", "padding", "scale", "noeligible-scale"):
        stream = {"protected": "protected", "code7": "codes",
                  "padding": "codes", "scale": "scales", "noeligible-scale": "scales"}[mutation]
        start, end = header[stream]["data_offsets"]
        offset = 8 + header_size + start
        if mutation == "protected":
            raw[offset] ^= 1
        elif mutation == "code7":
            raw[offset] |= 7
        elif mutation == "padding":
            # Make a real forbidden tail bit; eligible stream is non-byte-aligned.
            logical = entry["stream_lengths"]["codes"] * 3
            assert logical % 8
            raw[8 + header_size + end - 1] |= 0x80
        elif mutation == "noeligible-scale":
            # Row1 starts at group2 and is entirely protected (label127 is prime).
            raw[offset + 8:offset + 12] = struct.pack("<f", 2.0)
        else:
            raw[offset:offset + 4] = struct.pack("<f", 0)
        payload_path.write_bytes(raw)
    elif mutation in ("header", "range"):
        key = "dtype" if mutation == "header" else "data_offsets"
        start, stop = header["codes"]["data_offsets"]
        header["codes"][key] = "F32" if mutation == "header" else [start + 1, stop + 1]
        altered = canonical_json(header).rstrip()
        altered += b" " * (-len(altered) % 8)
        payload_path.write_bytes(struct.pack("<Q", len(altered)) + altered + raw[8+header_size:])
    elif mutation == "count":
        entry["protected_count"] += 1
    elif mutation == "untouched":
        path = package / manifest["tensors"][1]["payloads"][0]
        value = bytearray(path.read_bytes())
        value[-1] ^= 1
        path.write_bytes(value)
    elif mutation in ("decoder", "contract", "diagnostics"):
        path = package / {"decoder": "hf32_decoder.py", "contract": "hf32_contract.py",
                          "diagnostics": "diagnostics.json"}[mutation]
        path.write_bytes(path.read_bytes() + b" ")
    else:
        (package / "unexpected").write_bytes(b"x")
    # Structural and replay checks must reject even an attacker-updated inventory.
    for row in manifest["files"]:
        path = package / row["path"]
        row["nbytes"] = path.stat().st_size
        row["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    (package / "manifest.json").write_bytes(canonical_json(manifest))
    with pytest.raises(m.HF32Error):
        m.validate_magnitude(source, package, profile=source_profile(source))


@pytest.mark.parametrize("workers", [0, 33, True])
def test_worker_bounds_reject_before_output(
    workers: int, source: SourceManifest, tmp_path: Path,
) -> None:
    m = codec_module()
    with pytest.raises(m.HF32Error):
        m.encode_magnitude(source, tmp_path / "package", workers=workers,
                           profile=source_profile(source))
    assert not (tmp_path / "package").exists()


@pytest.mark.parametrize("executor", ["fork", "Thread", "", None, 1])
def test_unknown_executor_rejected_before_output(
    executor: object, source: SourceManifest, tmp_path: Path,
) -> None:
    m = codec_module()
    for stage in (m.encode_magnitude, m.validate_magnitude):
        with pytest.raises(m.HF32Error) as caught:
            stage(source, tmp_path / "package", profile=source_profile(source),
                  executor=executor)
        assert (caught.value.code, caught.value.check) == (
            m.C.ErrorCode.CONFIG, m.C.Check.SOURCE_CONFIG)
        assert not (tmp_path / "package").exists()
    with pytest.raises(m.HF32Error) as unprofiled:
        m._run(source, 2, print, None, executor="process")
    assert unprofiled.value.code is m.C.ErrorCode.CONFIG


def test_independent_label_half_and_tie_ranking() -> None:
    m = codec_module()
    words = np.zeros((1, 128), dtype=np.uint16)
    words[0, :6] = [0x42FE, 0x3FC0, 0x4020, 0x4080, 0x4080, 0x4080]
    checked = m._verify_fit(words, m._verify_coefficients("uniform"), False,
                            selection="magnitude")
    assert np.flatnonzero(checked.mask[0]).tolist() == [0, 3, 4]
    #4.5 rounds half-up to prime5; nearest-even would yield nonprime4 and lose k=2.
    words[:] = 0
    words[0, :2] = [0x42FE, 0x4090]
    checked = m._verify_fit(words, m._verify_coefficients("uniform"), False,
                            selection="magnitude")
    assert np.flatnonzero(checked.mask[0]).tolist() == [0, 1]


def test_invalid_updates_and_degenerate_rules_match_reference() -> None:
    m = codec_module()
    words = np.zeros((4, 128), dtype=np.uint16)
    words[0, 0] = 0x8000
    words[1] = 0x3F80
    words[2, :3] = [0x3F80, 0xBF80, 0x3F80]
    words[3] = [0x7F7F, 0x7F7D] + [0x7F4C] * 126
    checked = m._verify_fit(words, m._verify_coefficients("uniform"), False,
                            selection="magnitude")
    assert checked.no_eligible.tolist() == [False, True, False, False]
    assert checked.all_zero.tolist() == [True, False, True, False]
    assert checked.scales[:3].tolist() == [1.0, 1.0, 1.0]
    assert checked.best_steps[:3].tolist() == [-1, -1, -1]
    assert checked.invalid_repeats.tolist() == [False, False, False, True]


def test_manifest_limit_precedes_unbounded_read(
    source: SourceManifest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    m = codec_module()
    package = tmp_path / "oversized"
    package.mkdir()
    (package / "manifest.json").write_bytes(b" " * (8 * 1024 * 1024 + 1))
    real = Path.read_bytes
    real_open = Path.open
    reads: list[int] = []
    class GuardedReader(io.BufferedReader):
        def read(self, size: int | None = -1) -> bytes:
            assert size is not None and 0 <= size <= 8 * 1024 * 1024 + 1
            reads.append(size)
            return super().read(size)
    def opened(path: Path, mode: str = "r", buffering: int = -1,
               encoding: str | None = None, errors: str | None = None,
               newline: str | None = None) -> IO[bytes] | IO[str]:
        if path.name == "manifest.json":
            assert mode == "rb"
            return GuardedReader(io.FileIO(path, "rb"))
        return real_open(path, mode, buffering, encoding, errors, newline)
    def bounded(path: Path) -> bytes:
        assert path.name != "manifest.json", "manifest must use an explicit bounded read"
        return real(path)
    monkeypatch.setattr(Path, "read_bytes", bounded)
    monkeypatch.setattr(Path, "open", opened)
    with pytest.raises(m.HF32Error):
        m._manifest(package, source, source_profile(source))
    # Small malformed metadata also exercises a real read if an oversized file
    # is rejected by a future stat-before-open optimization.
    with real_open(package / "manifest.json", "wb") as stream:
        stream.write(b"{}")
    with pytest.raises(m.HF32Error):
        m._manifest(package, source, source_profile(source))
    assert reads


def test_historical_fixtures_match_literal_source_pins() -> None:
    # Git blob equality to c32a58327e706bc886f63a8e4a5163931c4b1611 is a
    # separately recorded pre-merge audit. Runtime worker bundles contain no Git.
    fixture = Path(__file__).parents[1] / "fixtures/hf32/codec"
    pins = {
        "__init__.py": "49718bd7cd3b916de8e323df8ee1a5a3440f02829fef70fd59255d0f567000f7",
        "codebook.py": "485950896440f0e1014e7e5f263e017e0a41bf985ff6e9de048c67ee6aa658af",
        "codebook_numerics.py": "d2fc654e5189002098e41902e615eb721328a00015c3486da50a35ba6acc1707",
        "numerics.py": "cd572c7f2d542a618c0cc0610095d6faa001ae2f53f2cf24cf38df45dcf4a741",
        "codec.py": "fcd8a57852c120a7058abefc5fa10bbf63d00eb242208109686fa5de39fc5845",
    }
    for name, expected in pins.items():
        assert hashlib.sha256((fixture / ("historical_" + name)).read_bytes()).hexdigest() == expected


def test_rounding_literal_vectors_and_separate_torch_reference() -> None:
    import torch
    decoder = importlib.import_module("quantlab.hf32_decoder")
    # Exact halfway cases: even lower/upper BF16 mantissas, negative values and -0.
    values = np.array([0.0, -0.0, 1.0, 1.00390625, 1.01171875,
                       -1.00390625, -1.01171875], dtype=np.float64)
    literal = np.array([0, 0x8000, 0x3F80, 0x3F80, 0x3F82, 0xBF80, 0xBF82],
                       dtype=np.uint16)
    actual = decoder.round_words(values)
    assert np.array_equal(actual, literal)
    reference = torch.from_numpy(values).float().to(torch.bfloat16).view(torch.uint16).numpy()
    assert np.array_equal(actual, reference)
    assert np.array_equal(codec_module()._verify_round(values), literal)


def test_statistics_uses_global_left_fold(tmp_path: Path) -> None:
    m = codec_module()
    first, second = tmp_path / "first.diag", tmp_path / "second.diag"
    first.write_bytes(m.DIAGNOSTIC.pack(1e16, 0, 0, 0))
    second.write_bytes(m.DIAGNOSTIC.pack(1.0, 0, 0, 0) * 2)
    statistics = m._Statistics()
    statistics.read(first, 1)
    statistics.read(second, 2)
    assert statistics.sse == ((1e16 + 1.0) + 1.0)
    assert statistics.sse != 1e16 + (1.0 + 1.0)
    assert statistics.histogram == [3] + [0] * 10


def test_standalone_decoder_without_quantlab_or_fitter(
    source: SourceManifest, tmp_path: Path,
) -> None:
    package = tmp_path / "package"
    codec = codec_module()
    built = codec.encode_magnitude(source, package, profile=source_profile(source))
    result = codec.validate_magnitude(source, package, workers=1,
                                      profile=source_profile(source))
    assert result == built
    fixture = Path(__file__).parents[1] / "fixtures/hf32/codec"
    child = subprocess.run([sys.executable, "-I", "-B", str(fixture / "standalone.py"),
                            str(package), str(tmp_path / "dense"), str(result["state_anchor"])],
                           cwd=tmp_path, capture_output=True, text=True, timeout=90)
    assert child.returncode == 0, child.stderr
    report = json.loads(child.stdout)
    assert report == {"anchor": result["state_anchor"], "isolated": True}
    original = Path(__file__).parents[2] / "quantlab/hf32_contract.py"
    assert (package / "hf32_contract.py").read_bytes() == original.read_bytes()
    assert any(row["path"] == "hf32_contract.py" and row["nbytes"] == original.stat().st_size
               for row in result["files"])
    (package / "hf32_contract.py").write_bytes(original.read_bytes() +
        b"\nraise RuntimeError('UNVERIFIED_CONTRACT_EXECUTED')\n")
    rejected = subprocess.run([sys.executable, "-I", "-B", str(fixture / "standalone.py"),
                               str(package), str(tmp_path / "tampered-dense"),
                               str(result["state_anchor"])],
                              cwd=tmp_path, capture_output=True, text=True, timeout=30)
    assert rejected.returncode != 0
    assert "UNVERIFIED_CONTRACT_EXECUTED" not in rejected.stdout + rejected.stderr
    assert not (tmp_path / "tampered-dense").exists()


def test_actual_stream_readers_and_batches_stay_bounded_and_exhausted(
    source: SourceManifest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from collections.abc import Iterator
    m = codec_module()
    decoder = importlib.import_module("quantlab.hf32_decoder")
    groups = m.iter_word_groups
    exhausted: list[str] = []
    seen_rows: list[int] = []
    def batches(tensor: SourceTensor) -> Iterator[object]:
        for batch in groups(tensor):
            rows = batch.stop_row - batch.start_row
            assert 0 < rows <= 8
            assert len(batch.raw) == rows * tensor.shape[1] * 2
            seen_rows.append(rows)
            yield batch
        exhausted.append(tensor.name)
    monkeypatch.setattr(m, "iter_word_groups", batches)
    source_blocks = SourceTensor.blocks
    completed: set[str] = set()
    def blocks(tensor: SourceTensor) -> Iterator[bytes]:
        for block in source_blocks(tensor):
            assert len(block) <= 1024 * 1024
            yield block
        completed.add(tensor.name)
    monkeypatch.setattr(SourceTensor, "blocks", blocks)
    read = decoder.PayloadReader.read
    requests: list[int] = []
    def bounded(reader: object, name: str, offset: int, count: int) -> bytes:
        assert 0 <= count <= 1024 * 1024
        requests.append(count)
        return cast(bytes, read(reader, name, offset, count))
    monkeypatch.setattr(decoder.PayloadReader, "read", bounded)
    unpack = decoder.np.unpackbits
    unpack_sizes: list[int] = []
    def unpack_bounded(*args: object, **kwargs: object) -> object:
        unpacked = unpack(*args, **kwargs)
        # At most8 rows of the widest tiny target,3 bits/value, plus edge byte.
        assert unpacked.size <= 8 * 256 * 3 + 16
        unpack_sizes.append(unpacked.size)
        return unpacked
    monkeypatch.setattr(decoder.np, "unpackbits", unpack_bounded)
    package = tmp_path / "package"
    profile = source_profile(source)
    result = m.encode_magnitude(source, package, workers=4, profile=profile)
    assert m.validate_magnitude(source, package, workers=1, profile=profile) == result
    targets = [tensor.name for tensor in source.tensors if tensor.role is not None]
    assert sorted(exhausted) == sorted(targets * 2)
    assert completed == {tensor.name for tensor in source.tensors}
    assert 8 in seen_rows and 3 in seen_rows and 1 in seen_rows
    assert requests and unpack_sizes


def test_metadata_only_real32b_cardinality_and_payload_bounds() -> None:
    """Metadata geometry only; this is not measured32B runtime or RSS evidence."""
    from quantlab import hf32_contract as contract
    from tests.hf32.support import package_manifest
    specs = contract.qwen32_tensor_specs()
    assert len(specs) == 707
    assert sum(spec.role is not None for spec in specs.values()) == 448
    assert sum(spec.role is None for spec in specs.values()) == 259
    for spec in specs.values():
        if spec.role is None:
            upper = 2 * spec.numel + contract.MAX_PAYLOAD_HEADER_BYTES + 8
            assert upper <= contract.MAX_UNTOUCHED_PAYLOAD_BYTES
        else:
            # All-protected maximizes payload bytes: U16 words dominate3-bit codes.
            upper = (2 * spec.numel + (spec.numel + 7) // 8 +
                     4 * (spec.numel // 128) + 56 + contract.MAX_PAYLOAD_HEADER_BYTES + 8)
            assert upper <= contract.MAX_TARGET_PAYLOAD_BYTES
    manifest = package_manifest("magnitude")
    raw = canonical_json(manifest)
    parsed = contract.parse_package_manifest(raw, expected_contract_sha256="2" * 64,
                                             expected_source_pin=QWEN3_32B.revision,
                                             profile=QWEN3_32B)
    assert len(parsed.files) == 707 and len(raw) < contract.MAX_MANIFEST_BYTES
    #707 payloads, six audited assets, decoder, shared contract, diagnostics, manifest.
    assert 707 + 6 + 4 <= contract.MAX_PACKAGE_FILES


def test_packed_reader_rejects_invalid_arguments_before_unpack(
    source: SourceManifest, tmp_path: Path,
) -> None:
    m = codec_module()
    decoder = importlib.import_module("quantlab.hf32_decoder")
    package = tmp_path / "package"
    m.encode_magnitude(source, package, profile=source_profile(source))
    entry = json.loads((package / "manifest.json").read_bytes())["tensors"][0]
    with decoder.PayloadReader(package / entry["payloads"][0], entry) as payload:
        for offset, count, width in [(0, 1, 0), (0, 1, 4), (-1, 1, 1),
                                      (0, -1, 1), (0, True, 1)]:
            with pytest.raises(decoder.ContractError):
                payload.packed("mask", offset, count, width)
        # A byte's padding is not part of the logical eligible-value stream.
        with pytest.raises(decoder.ContractError):
            payload.packed("codes", entry["stream_lengths"]["codes"], 1, 3)


def test_decoder_rejects_output_inside_input_before_any_write(
    source: SourceManifest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    codec = codec_module()
    decoder = importlib.import_module("quantlab.hf32_decoder")
    package = tmp_path / "package"
    result = codec.encode_magnitude(source, package, profile=source_profile(source))
    before = decoder.C.inventory_regular_files(package)
    destination = package / "nested-dense"
    with pytest.raises(decoder.ContractError):
        decoder.decode(package, destination, result["state_anchor"],
                       profile=source_profile(source))
    assert not destination.exists(), "rejected output must not mutate its input package"
    assert decoder.C.inventory_regular_files(package) == before


def test_allowlisted_fixture_bundle_without_git() -> None:
    """The worker bundle must run literal, numerical and standalone parity without Git."""
    with tempfile.TemporaryDirectory(prefix="hf32-fixture-bundle-") as temporary:
        root = Path(__file__).parents[2]
        bundle = Path(temporary) / "bundle"
        paths = [
            "pyproject.toml", "tests/hf32/support.py", "tests/hf32/test_codec.py",
            "quantlab/__init__.py", "quantlab/numerics.py", "quantlab/codebook_numerics.py",
            "quantlab/codec.py", "quantlab/decoder.py", "quantlab/hf32_contract.py",
            "quantlab/hf32_source.py", "quantlab/hf32_decoder.py", "quantlab/hf32_codec.py",
            *["tests/fixtures/hf32/codec/" + name for name in (
                "historical___init__.py", "historical_numerics.py",
                "historical_codebook_numerics.py", "historical_codec.py", "historical_codebook.py",
                "oracle.py", "standalone.py")],
        ]
        # hf32_codec checks the frozen and protected files at import (PLAN.md P2b).
        paths += [path for path in protected.checked_files() if path not in paths]
        for relative in paths:
            destination = bundle / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / relative, destination)
        env = dict(os.environ, PATH="", PYTHONPATH="", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
        assert shutil.which("git", path=env["PATH"]) is None
        assert not any((parent / ".git").exists() for parent in (bundle, *bundle.parents))
        selected = [
            "test_historical_fixtures_match_literal_source_pins",
            "test_replay_matches_isolated_historical_oracle",
            "test_standalone_decoder_without_quantlab_or_fitter",
        ]
        child = subprocess.run(
            [sys.executable, "-I", "-B", "-m", "pytest", "-q", "--import-mode=importlib",
             "--basetemp", str(Path(temporary) / "test-temp"),
             *["tests/hf32/test_codec.py::" + name for name in selected]],
            cwd=bundle, env=env, capture_output=True, text=True, timeout=180,
        )
        assert child.returncode == 0, child.stdout + child.stderr
        assert "3 passed" in child.stdout and "skipped" not in child.stdout
        historical = bundle / "tests/fixtures/hf32/codec/historical_numerics.py"
        historical.write_bytes(historical.read_bytes() + b"\n")
        rejected = subprocess.run(
            [sys.executable, "-I", "-B", "-m", "pytest", "-q", "--import-mode=importlib",
             "--basetemp", str(Path(temporary) / "tamper-temp"),
             "tests/hf32/test_codec.py::" + selected[0]],
            cwd=bundle, env=env, capture_output=True, text=True, timeout=30,
        )
        assert rejected.returncode == 1
        assert "1 failed" in rejected.stdout and "skipped" not in rejected.stdout

@pytest.mark.parametrize("unknown_name", [False, True])
def test_standalone_cli_declared_payload_error_is_coded_and_safe(
    tmp_path: Path, unknown_name: bool,
) -> None:
    from quantlab import hf32_contract as contract
    from tests.hf32.support import package_manifest
    decoder = importlib.import_module("quantlab.hf32_decoder")
    package = tmp_path / "package"
    package.mkdir()
    manifest = package_manifest("magnitude")
    manifest["source_pin"] = QWEN3_32B.revision
    manifest["contract_sha256"] = decoder.CONTRACT_SHA256
    entry = manifest["tensors"][0]
    name = cast(str, entry["name"])
    payload = cast(list[str], entry["payloads"])[0]
    for row in manifest["files"]:
        if row["path"] == payload:
            row["nbytes"] = contract.MAX_UNTOUCHED_PAYLOAD_BYTES + 1
    if unknown_name:
        entry["name"] = "CANARY_UNTRUSTED_PACKAGE_TENSOR"
    (package / "manifest.json").write_bytes(canonical_json(manifest))
    child = subprocess.run(
        [sys.executable, "-I", "-B",
         str(Path(__file__).parents[2] / "quantlab/hf32_decoder.py"), str(package),
         str(tmp_path / "dense"), "4" * 64, "qwen3-32b"],
        cwd=tmp_path, capture_output=True, text=True, timeout=30,
    )
    assert child.returncode == 1
    assert child.stderr == "", child.stderr
    assert len(child.stdout.splitlines()) == 1
    record = json.loads(child.stdout)
    assert record == {
        "code": "INTEGRITY" if unknown_name else "RESOURCE_CAP", "stage": None,
        "check_id": "schema" if unknown_name else "payload", "tensor_name": None,
        "shard_id": None, "chunk_range": None,
    }
    assert "Traceback" not in child.stdout
    assert name not in child.stdout and "CANARY_UNTRUSTED_PACKAGE_TENSOR" not in child.stdout
    assert not (tmp_path / "dense").exists()


def test_multiblock_untouched_tail_replay_and_standalone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from collections.abc import Iterator

    from quantlab import hf32_contract as contract
    codec = codec_module()
    decoder = importlib.import_module("quantlab.hf32_decoder")
    source = synthetic_source(tmp_path / "source", multiblock=True)
    profile = source_profile(source)
    tensor = next(t for t in source.tensors if t.name == "z.norm.weight")
    assert len(source.tensors) == 707 and tensor.shape == (600001,)
    expected = b"".join(tensor.blocks())
    assert len(expected) == 1200002
    sizes = [contract.BLOCK_BYTES, 1200002 - contract.BLOCK_BYTES]
    assert 0 < sizes[1] < contract.BLOCK_BYTES
    stage = "encode"
    source_reads: dict[str, list[int]] = {"encode": [], "replay": []}
    payload_reads: list[tuple[int, int]] = []
    original_blocks = SourceTensor.blocks
    def blocks(value: SourceTensor) -> Iterator[bytes]:
        for block in original_blocks(value):
            assert 0 < len(block) <= contract.BLOCK_BYTES
            if value.name == tensor.name:
                source_reads[stage].append(len(block))
            yield block
    monkeypatch.setattr(SourceTensor, "blocks", blocks)
    original_read = decoder.PayloadReader.read
    def read(reader: object, name: str, offset: int, count: int) -> bytes:
        assert 0 <= count <= contract.BLOCK_BYTES
        if cast(ModuleType, reader).entry.name == tensor.name and name == "words":
            payload_reads.append((offset, count))
        return cast(bytes, original_read(reader, name, offset, count))
    monkeypatch.setattr(decoder.PayloadReader, "read", read)
    package = tmp_path / "package"
    built = codec.encode_magnitude(source, package, profile=profile)
    stage = "replay"
    assert codec.validate_magnitude(source, package, profile=profile) == built
    for reads in source_reads.values():
        assert reads and len(reads) % 2 == 0
        assert reads == sizes * (len(reads) // 2)
    assert payload_reads == [(0, sizes[0]), (sizes[0], sizes[1])]
    fixture = Path(__file__).parents[1] / "fixtures/hf32/codec/standalone.py"
    dense = tmp_path / "dense"
    child = subprocess.run(
        [sys.executable, "-I", "-B", str(fixture), str(package), str(dense),
         str(built["state_anchor"])], cwd=tmp_path, capture_output=True, text=True, timeout=90,
    )
    assert child.returncode == 0, child.stdout + child.stderr
    assert json.loads(child.stdout) == {"anchor": built["state_anchor"], "isolated": True}
    index = json.loads((dense / "model.safetensors.index.json").read_bytes())
    raw = (dense / index["weight_map"][tensor.name]).read_bytes()
    header = struct.unpack("<Q", raw[:8])[0]
    assert raw[8 + header:] == expected
    manifest = json.loads((package / "manifest.json").read_bytes())
    entry = next(row for row in manifest["tensors"] if row["name"] == tensor.name)
    payload = package / entry["payloads"][0]
    valid = payload.read_bytes()
    base = 8 + struct.unpack("<Q", valid[:8])[0]
    for label, offset in (("boundary", contract.BLOCK_BYTES - 2), ("tail", len(expected) - 2)):
        altered = bytearray(valid)
        altered[base + offset] ^= 1
        payload.write_bytes(altered)
        for row in manifest["files"]:
            if row["path"] == entry["payloads"][0]:
                row["sha256"] = hashlib.sha256(altered).hexdigest()
        (package / "manifest.json").write_bytes(canonical_json(manifest))
        with pytest.raises(codec.HF32Error) as failure:
            codec.validate_magnitude(source, package, profile=profile)
        assert failure.value.check is contract.Check.RECONSTRUCTION
        rejected = subprocess.run(
            [sys.executable, "-I", "-B", str(fixture), str(package),
             str(tmp_path / ("rejected-" + label)), str(built["state_anchor"]), "--cli"],
            cwd=tmp_path, capture_output=True, text=True, timeout=90,
        )
        assert rejected.returncode == 1
        assert rejected.stderr == "", rejected.stderr
        assert len(rejected.stdout.splitlines()) == 1
        assert json.loads(rejected.stdout) == {
            "code": "INTEGRITY", "stage": None, "check_id": "reconstruction",
            "tensor_name": None, "shard_id": None, "chunk_range": None,
        }
        assert "Traceback" not in rejected.stdout and tensor.name not in rejected.stdout


# PLAN.md P2b determinism: the worker count and the executor change no output byte.
# Workers are spawned processes under the process executor, so every hook below is a
# module-level function: the child imports this module and finds it by name.

DETERMINISM_COUNT = 40
DETERMINISM_WORKERS = (1, 4, 16, 32)
# Each spawned worker imports torch through quantlab (about 1.5 GB of commit charge per
# process on the Windows host, measured in P2b), so 16 and 32 processes exceed what Windows
# can commit there; the WSL job-environment gate runs the full matrix.
WINDOWS_PROCESS_LIMIT = 4


def _delayed_encode(delays: Path, index: int, tensor: SourceTensor,
                    *args: Any, **kwargs: Any) -> None:
    """Wait this tensor's delay, read from a file so that spawned workers see it, then encode."""
    time.sleep(json.loads(delays.read_text(encoding="utf-8"))[tensor.name])
    REAL_ENCODE_TENSOR(index, tensor, *args, **kwargs)


def _delayed_validate(delays: Path, index: int, tensor: SourceTensor,
                      *args: Any, **kwargs: Any) -> None:
    """The same file-based delay for validate, so its completion order varies too (F37)."""
    time.sleep(json.loads(delays.read_text(encoding="utf-8"))[tensor.name])
    REAL_VALIDATE_TENSOR(index, tensor, *args, **kwargs)


def _failing_or_slow(victim: str, slow: float, raised: Path | None, index: int,
                     tensor: SourceTensor, *args: Any, **kwargs: Any) -> None:
    """Raise a coded error at ``victim`` at once (its wall time goes to ``raised``); every
    other tensor waits ``slow`` seconds, then encodes."""
    if tensor.name == victim:
        if raised is not None:
            raised.write_text(repr(time.time()), encoding="utf-8")
        raise HF32Error(ErrorCode.NUMERIC_INVALID, check=Check.RECONSTRUCTION,
                        tensor_name=tensor.name, shard_id=tensor.shard_id)
    time.sleep(slow)
    REAL_ENCODE_TENSOR(index, tensor, *args, **kwargs)


def _failure_with_blocked_peer(ready: Path, release: Path, index: int,
                                tensor: SourceTensor, *args: Any, **kwargs: Any) -> None:
    """Synchronize by files: task 0 cannot finish before the parent finishes stopping it."""
    if index == 0:
        ready.write_bytes(b"ready")
        while not release.exists():
            time.sleep(0.01)
        REAL_ENCODE_TENSOR(index, tensor, *args, **kwargs)
    else:
        while not ready.exists():
            time.sleep(0.01)
        raise HF32Error(ErrorCode.NUMERIC_INVALID, check=Check.RECONSTRUCTION,
                        tensor_name=tensor.name, shard_id=tensor.shard_id)


def _coded_or_killed(release: Path, index: int, tensor: SourceTensor) -> None:
    if index == 0:
        while not release.exists():
            time.sleep(0.01)
        os.kill(os.getpid(), getattr(signal, "SIGKILL", signal.SIGTERM))
    else:
        raise HF32Error(ErrorCode.NUMERIC_INVALID, check=Check.RECONSTRUCTION,
                        tensor_name=tensor.name, shard_id=tensor.shard_id)


def _killing(victim: str, stage: str, index: int, tensor: SourceTensor,
             *args: Any, **kwargs: Any) -> None:
    """Kill the worker process that reaches ``victim``; otherwise run the real stage task."""
    if tensor.name == victim:
        os.kill(os.getpid(), getattr(signal, "SIGKILL", signal.SIGTERM))
    real = REAL_ENCODE_TENSOR if stage == "encode" else REAL_VALIDATE_TENSOR
    real(index, tensor, *args, **kwargs)


def _completion_order_fold(completed: list[str], source: SourceManifest,
                           scratch: Path) -> tuple[str, dict[str, object]]:
    """Mutant of ``hf32_codec._fold``: its FP64 SSE left fold follows completion order."""
    m = codec_module()
    statistics = m._Statistics()
    position = {name: rank for rank, name in enumerate(completed)}
    for index, tensor in sorted(enumerate(source.tensors), key=lambda row: position[row[1].name]):
        if tensor.role is not None:
            statistics.read(scratch / f"{index:03d}.diag", math.prod(tensor.shape) // 128)

    def records() -> Records[tuple[str, tuple[int, ...], Records[bytes]]]:
        for index, tensor in enumerate(source.tensors):
            if tensor.role is not None:
                yield tensor.name, tensor.shape, m._raw_blocks(scratch / f"{index:03d}.raw")
            else:
                yield tensor.name, tensor.shape, tensor.blocks()

    return streamed_state_anchor(records()), statistics.record()


def _determinism_source(root: Path, count: int = DETERMINISM_COUNT, shards: int = 1) -> tuple[
        SourceManifest, Profile, dict[str, object]]:
    """``count`` tensors of widely varying sizes, built and audited from pins.

    Along the UTF-8 name order, large targets with large values (even positions) alternate
    with small targets with small values and small untouched tensors. Under several workers
    the small tensors submitted after a large one finish before it, and the FP64 SSE sum of
    the fold then depends on the order in which it adds the groups. ``shards`` > 1 gives the
    sharded layout of the 32B profile: tensor ``i`` in shard ``i % shards``, an index file and
    a ``weight_map`` in the pins.
    """
    root.mkdir(parents=True)
    rng = np.random.default_rng(4031)
    rows: list[tuple[str, tuple[int, ...], bytes, str | None]] = []
    for index in range(count):
        name = f"t{index:02d}.weight"
        role: str | None = TARGET_ROLES[index % len(TARGET_ROLES)]
        scale = 1.0
        if index % 4 == 3:
            shape: tuple[int, ...] = (max(1, 6000 // (index + 1)),)
            role = None
        elif index % 2 == 0:
            shape, scale = (48 - index // 2, 512), 1e4
        else:
            # Fine BF16 steps: these group SSE values round once the running sum is large,
            # so the sum is exact in neither order (a sum of coarse values would be exact).
            shape, scale = (1 + index % 7, 128 * (1 + index % 3)), 1e-2
        values = (rng.standard_normal(math.prod(shape)) * scale).astype(np.float32)
        bits = values.view(np.uint32).astype(np.uint64)
        words = ((bits + 32767 + ((bits >> 16) & 1)) >> 16).astype("<u2")
        rows.append((name, shape, words.tobytes(), role))
    total = sum(len(raw) for _, _, raw, _ in rows)
    layout: dict[str, object] = {"single_file": "model.safetensors"}
    if shards == 1:
        write_shard(root / "model.safetensors",
                    [(name, shape, raw) for name, shape, raw, _ in rows])
    else:
        names = [f"model-{k + 1:05d}-of-{shards:05d}.safetensors" for k in range(shards)]
        weights = {row[0]: names[index % shards] for index, row in enumerate(rows)}
        for shard in names:
            write_shard(root / shard, [(name, shape, raw) for name, shape, raw, _ in rows
                                       if weights[name] == shard])
        index_raw = canonical_json({"metadata": {"total_size": total}, "weight_map": weights})
        (root / "model.safetensors.index.json").write_bytes(index_raw)
        layout = {"weight_map": weights, "index_sha256": hashlib.sha256(index_raw).hexdigest()}
    config = dict(QWEN3_32B.config_fields(), attention_bias=False)
    config_raw = canonical_json(config)
    (root / "config.json").write_bytes(config_raw)
    files = []
    for path in sorted(root.iterdir()):
        size, sha, oid = file_digests(path)
        files.append({"path": path.name, "nbytes": size, "git_blob_oid": oid, "sha256": sha})
    revision = "4" * 40
    pins: dict[str, object] = {
        "schema_version": 1, "model_id": "test/determinism", "revision": revision,
        "config": config, "config_sha256": hashlib.sha256(config_raw).hexdigest(),
        "files": files, "total_tensor_bytes": total, **layout,
    }
    specs = {name: TensorSpec(shape, role) for name, shape, _, role in rows}
    profile = synthetic_profile(specs, name="test-determinism", pins=pins,
                                model_id="test/determinism", revision=revision,
                                shard_count=shards,
                                single_file="model.safetensors" if shards == 1 else None)
    return build_source_manifest(root, pins, profile=profile), profile, pins


def _package_digests(package: Path) -> dict[str, str]:
    return {path.relative_to(package).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(package.rglob("*")) if path.is_file()}


def _keys(value: object) -> set[str]:
    if isinstance(value, dict):
        return set(value) | {key for item in value.values() for key in _keys(item)}
    if isinstance(value, list):
        return {key for item in value for key in _keys(item)}
    return set()


@dataclasses.dataclass(frozen=True)
class Determinism:
    source: SourceManifest
    profile: Profile
    pins: dict[str, object]
    delays: Path
    reference: dict[str, str]
    summary: dict[str, object]


@pytest.fixture(scope="module")
def determinism(tmp_path_factory: pytest.TempPathFactory) -> Determinism:
    """The 40-tensor source, its delay file and the one-thread reference package."""
    m = codec_module()
    root = tmp_path_factory.mktemp("determinism")
    source, profile, pins = _determinism_source(root / "source")
    assert len(source.tensors) == DETERMINISM_COUNT
    largest = max(tensor.nbytes for tensor in source.tensors)
    # Delay grows with size, so under several workers small tensors finish first.
    delays = root / "delays.json"
    delays.write_text(json.dumps({tensor.name: 0.02 + 0.4 * tensor.nbytes / largest
                                  for tensor in source.tensors}), encoding="utf-8")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(m, "_encode_tensor", functools.partial(_delayed_encode, delays))
        summary = m.encode_magnitude(source, root / "reference", workers=1, profile=profile)
    return Determinism(source, profile, pins, delays, _package_digests(root / "reference"),
                       summary)


def _configurations() -> list[Any]:
    result = []
    for executor in ("thread", "process"):
        for workers in DETERMINISM_WORKERS:
            marks = []
            if executor == "process" and workers > WINDOWS_PROCESS_LIMIT:
                marks.append(pytest.mark.skipif(
                    os.name == "nt", reason="16 and 32 spawned workers each import torch; "
                    "beyond the Windows commit limit; the WSL gate runs them"))
            result.append(pytest.param(executor, workers, marks=marks,
                                       id=f"{executor}-{workers}"))
    return result


@pytest.mark.parametrize(("executor", "workers"), _configurations())
def test_package_bytes_do_not_depend_on_workers_or_executor(
    executor: str, workers: int, determinism: Determinism, tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    m = codec_module()
    monkeypatch.setattr(m, "_encode_tensor", functools.partial(_delayed_encode, determinism.delays))
    monkeypatch.setattr(m, "_validate_tensor",
                        functools.partial(_delayed_validate, determinism.delays))
    completed: list[str] = []
    validated: list[str] = []
    package = tmp_path / "package"
    summary = m.encode_magnitude(
        determinism.source, package, workers=workers,
        progress=lambda done, total, name: completed.append(name),
        profile=determinism.profile, executor=executor, pins=determinism.pins)
    names = [tensor.name for tensor in determinism.source.tensors]
    assert sorted(completed) == names
    if workers > 1:
        assert completed != names, "the delay must make small tensors finish first"
    assert _package_digests(package) == determinism.reference
    assert summary == determinism.summary
    manifest = json.loads((package / "manifest.json").read_bytes())
    assert not _keys(manifest) & {"workers", "executor"}
    assert m.validate_magnitude(determinism.source, package, workers=workers,
                                progress=lambda done, total, name: validated.append(name),
                                profile=determinism.profile, executor=executor,
                                pins=determinism.pins) == determinism.summary
    assert sorted(validated) == names
    if workers > 1:
        assert validated != names, "the delay must make small tensors validate first"
    assert _package_digests(package) == determinism.reference


@pytest.mark.parametrize("executor", ["thread", "process"])
def test_fold_in_completion_order_is_caught(
    executor: str, determinism: Determinism, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mutation proof: a fold that follows completion order changes the package bytes."""
    m = codec_module()
    monkeypatch.setattr(m, "_encode_tensor", functools.partial(_delayed_encode, determinism.delays))
    completed: list[str] = []
    monkeypatch.setattr(m, "_fold", functools.partial(_completion_order_fold, completed))

    def encode(package: Path, workers: int) -> dict[str, str]:
        completed.clear()
        m.encode_magnitude(determinism.source, package, workers=workers,
                           progress=lambda done, total, name: completed.append(name),
                           profile=determinism.profile, executor=executor,
                           pins=determinism.pins)
        return _package_digests(package)

    # In submission order (one worker) the mutant is exact; out of order it is not.
    assert encode(tmp_path / "one", 1) == determinism.reference
    mutated = encode(tmp_path / "four", 4)
    targets = [tensor.name for tensor in determinism.source.tensors if tensor.role is not None]
    assert [name for name in completed if name in set(targets)] != targets
    assert mutated != determinism.reference
    assert mutated["diagnostics.json"] != determinism.reference["diagnostics.json"]


def _flip_target_byte(path: Path, offset: int) -> None:
    raw = bytearray(path.read_bytes())
    raw[offset] ^= 0x01
    path.write_bytes(bytes(raw))


def file_identity(path: Path) -> FileIdentity:
    """The file identity the source audit records and every read compares (``_stable_reader``)."""
    return source_identity(checked_regular_file(path))


def _error_fields(error: BaseException) -> tuple[object, ...]:
    """Type, message and every coded field of a refusal, for exact comparisons."""
    assert isinstance(error, HF32Error)
    return (type(error), str(error), error.code, error.check, error.tensor_name, error.shard_id)


def test_tampered_source_tensor_fails_with_one_code_under_both_executors(tmp_path: Path) -> None:
    m = codec_module()
    failures = {}
    for executor in ("thread", "process"):
        source, profile, pins = _determinism_source(tmp_path / executor / "source", count=8)
        tensor = source.tensors[1]
        before = file_identity(tensor.path)
        _flip_target_byte(tensor.path, tensor.offset + tensor.nbytes // 2)
        assert file_identity(tensor.path) != before, "the rewrite must change the audited identity"
        package = tmp_path / executor / "package"
        with pytest.raises(HF32Error) as caught:
            m.encode_magnitude(source, package, workers=4, profile=profile,
                               executor=executor, pins=pins)
        failures[executor] = _error_fields(caught.value)
        assert not (package / "manifest.json").exists()
    # Both executors meet the change at the read-time check of the audited file identity
    # (``_stable_reader``): workers read through the parent's audited descriptors (F1).
    assert failures["thread"] == failures["process"] == (
        HF32Error, "INTEGRITY", ErrorCode.INTEGRITY, Check.SOURCE_FILE, None, "model.safetensors")


def test_tampered_source_tensor_fails_validate_with_one_error_under_both_executors(
        tmp_path: Path) -> None:
    """F18 (P1b row 276): a source byte changed after encode is refused by validate_magnitude."""
    m = codec_module()
    failures = {}
    for executor in ("thread", "process"):
        source, profile, pins = _determinism_source(tmp_path / executor / "source", count=8)
        package = tmp_path / executor / "package"
        m.encode_magnitude(source, package, workers=1, profile=profile, pins=pins)
        before = _package_digests(package)
        tensor = source.tensors[2]
        assert tensor.role is not None
        identity = file_identity(tensor.path)
        _flip_target_byte(tensor.path, tensor.offset + tensor.nbytes // 2)
        assert file_identity(tensor.path) != identity, "the rewrite must change the identity"
        with pytest.raises(HF32Error) as caught:
            m.validate_magnitude(source, package, workers=2, profile=profile,
                                 executor=executor, pins=pins)
        failures[executor] = _error_fields(caught.value)
        assert _package_digests(package) == before, "validate must not change the package"
    assert failures["thread"] == failures["process"] == (
        HF32Error, "INTEGRITY", ErrorCode.INTEGRITY, Check.SOURCE_FILE, None, "model.safetensors")


def test_bytes_swapped_after_a_passing_audit_fail_the_read_time_check(tmp_path: Path) -> None:
    """F18: bytes swapped inside a tensor after the parent's audit are refused at read time.

    Refresh only the file identity after a same-size swap. This lets the identity check pass
    on both platforms, while the tensor's audited sha256 must still refuse the changed bytes.
    """
    m = codec_module()
    failures = {}
    names = {}
    for executor in ("thread", "process"):
        source, profile, pins = _determinism_source(tmp_path / executor / "source", count=8)
        tensor = source.tensors[2]
        assert tensor.role is not None
        names[executor] = tensor.name
        size = tensor.path.stat().st_size
        half = tensor.nbytes // 4 * 2  # whole BF16 words, so every value stays finite
        with tensor.path.open("r+b") as handle:
            handle.seek(tensor.offset)
            raw = handle.read(tensor.nbytes)
            swapped = raw[half:] + raw[:half]
            assert swapped != raw
            handle.seek(tensor.offset)
            handle.write(swapped)
        assert tensor.path.stat().st_size == size
        identity = file_identity(tensor.path)
        source = dataclasses.replace(source, tensors=tuple(
            dataclasses.replace(item, file_identity=identity) if item.path == tensor.path else item
            for item in source.tensors))
        package = tmp_path / executor / "package"
        with pytest.raises(HF32Error) as caught:
            m.encode_magnitude(source, package, workers=2, profile=profile,
                               executor=executor, pins=pins)
        failures[executor] = _error_fields(caught.value)
        assert not (package / "manifest.json").exists()
    expected = (HF32Error, "INTEGRITY", ErrorCode.INTEGRITY, Check.SOURCE_TENSOR,
                names["thread"], "model.safetensors")
    assert names["thread"] == names["process"]
    assert failures["thread"] == failures["process"] == expected


def test_tampered_package_tensor_fails_with_one_error_under_both_executors(
    determinism: Determinism, tmp_path: Path,
) -> None:
    m = codec_module()
    package = tmp_path / "package"
    shutil.copytree(determinism.source.snapshot.parent / "reference", package)
    manifest = json.loads((package / "manifest.json").read_bytes())
    entry = manifest["tensors"][4]
    assert entry["role"] is not None
    payload = package / entry["payloads"][0]
    raw = payload.read_bytes()
    header = json.loads(raw[8:8 + struct.unpack("<Q", raw[:8])[0]])
    start = 8 + struct.unpack("<Q", raw[:8])[0] + header["scales"]["data_offsets"][0]
    _flip_target_byte(payload, start + 1)
    for row in manifest["files"]:
        if row["path"] == entry["payloads"][0]:
            row["sha256"] = hashlib.sha256(payload.read_bytes()).hexdigest()
    (package / "manifest.json").write_bytes(canonical_json(manifest))
    failures = {}
    for executor in ("thread", "process"):
        with pytest.raises(HF32Error) as caught:
            m.validate_magnitude(determinism.source, package, workers=4,
                                 profile=determinism.profile, executor=executor,
                                 pins=determinism.pins)
        error = caught.value
        failures[executor] = (error.code, error.check, error.tensor_name, error.chunk_range)
    assert failures["thread"] == failures["process"]
    assert failures["thread"][:3] == (ErrorCode.INTEGRITY, Check.RECONSTRUCTION, entry["name"])


@pytest.mark.parametrize("stage", ["encode", "validate"])
def test_killed_worker_process_fails_the_stage_loudly(
    stage: str, determinism: Determinism, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    m = codec_module()
    victim = determinism.source.tensors[5].name
    name = "_encode_tensor" if stage == "encode" else "_validate_tensor"
    monkeypatch.setattr(m, name, functools.partial(_killing, victim, stage))
    package = tmp_path / "package"
    if stage == "validate":
        shutil.copytree(determinism.source.snapshot.parent / "reference", package)
    before = _package_digests(package) if stage == "validate" else {}
    with pytest.raises(BrokenProcessPool, match="terminated abruptly"):
        run = m.encode_magnitude if stage == "encode" else m.validate_magnitude
        run(determinism.source, package, workers=4, profile=determinism.profile,
            executor="process", pins=determinism.pins)
    if stage == "encode":
        assert not (package / "manifest.json").exists()
    else:
        assert _package_digests(package) == before
    assert not list(tmp_path.glob("hf32-*"))


# RU-A review 1, F1: each process worker receives the parent's audited manifest once (the pool
# initializer) and checks it against what the pins determine before its first task. The
# fixtures below run that worker side in this process (initializer, then ``_in_child``), and
# the end-to-end tests show that a refusal in a spawned worker reaches the caller with its code.

def _forged(source: SourceManifest, **changes: object) -> SourceManifest:
    """``source`` with its first tensor's descriptor changed."""
    first = dataclasses.replace(source.tensors[0], **changes)  # type: ignore[arg-type]
    return dataclasses.replace(source, tensors=(first, *source.tensors[1:]))


def _forge_file(source: SourceManifest, path: str, **changes: object) -> SourceManifest:
    files = tuple(dataclasses.replace(row, **changes) if row.path == path else row  # type: ignore[arg-type]
                  for row in source.files)
    return dataclasses.replace(source, files=files)


def _size(source: SourceManifest, extra: int) -> tuple[int, ...]:
    identity = source.tensors[0].file_identity
    assert identity is not None
    return (*identity[:2], identity[2] + extra, *identity[3:])


Forge = Any  # Callable[[Determinism], tuple[SourceManifest, object, Profile]]
FIRST = "t00.weight"
SHARD = "model.safetensors"
SOURCE_CONFIG_REFUSAL = (HF32Error, "CONFIG", ErrorCode.CONFIG, Check.SOURCE_CONFIG, None, None)
WORKER_REFUSALS: list[tuple[str, Forge, tuple[object, ...]]] = [
    ("reordered", lambda d: (dataclasses.replace(
        d.source, tensors=(d.source.tensors[1], d.source.tensors[0], *d.source.tensors[2:])),
        d.pins, d.profile),
     (HF32Error, "INTEGRITY", ErrorCode.INTEGRITY, Check.SOURCE_TENSOR, None, None)),
    ("duplicate-name", lambda d: (dataclasses.replace(
        d.source, tensors=(d.source.tensors[0], *d.source.tensors)), d.pins, d.profile),
     (HF32Error, "INTEGRITY", ErrorCode.INTEGRITY, Check.SOURCE_TENSOR, None, None)),
    ("no-file-identity", lambda d: (_forged(d.source, file_identity=None), d.pins, d.profile),
     (HF32Error, "INTEGRITY", ErrorCode.INTEGRITY, Check.SOURCE_TENSOR, FIRST, SHARD)),
    ("no-file-sha256", lambda d: (_forged(d.source, file_sha256=None), d.pins, d.profile),
     (HF32Error, "INTEGRITY", ErrorCode.INTEGRITY, Check.SOURCE_TENSOR, FIRST, SHARD)),
    ("no-shard-id", lambda d: (_forged(d.source, shard_id=None), d.pins, d.profile),
     (HF32Error, "INTEGRITY", ErrorCode.INTEGRITY, Check.SOURCE_TENSOR, FIRST, None)),
    ("pins-hash", lambda d: (d.source, dict(d.pins, schema_version=2), d.profile),
     SOURCE_CONFIG_REFUSAL),
    ("registered-profile", lambda d: (
        d.source, d.pins, dataclasses.replace(d.profile, name="qwen3-0.6b")),
     SOURCE_CONFIG_REFUSAL),
    ("revision", lambda d: (dataclasses.replace(d.source, revision="5" * 40), d.pins, d.profile),
     SOURCE_CONFIG_REFUSAL),
    ("file-record-size", lambda d: (_forge_file(d.source, SHARD, nbytes=0), d.pins, d.profile),
     (HF32Error, "INTEGRITY", ErrorCode.INTEGRITY, Check.SOURCE_FILE, None, SHARD)),
    ("file-record-sha256", lambda d: (
        _forge_file(d.source, "config.json", sha256="0" * 64), d.pins, d.profile),
     (HF32Error, "INTEGRITY", ErrorCode.INTEGRITY, Check.SOURCE_FILE, None, "config.json")),
    ("unknown-name", lambda d: (_forged(d.source, name="t00.weightx"), d.pins, d.profile),
     (HF32Error, "INTEGRITY", ErrorCode.INTEGRITY, Check.SOURCE_TENSOR, "t00.weightx", SHARD)),
    ("shape", lambda d: (_forged(d.source, shape=(
        d.source.tensors[0].shape[0] * 2, d.source.tensors[0].shape[1] // 2)), d.pins, d.profile),
     (HF32Error, "INTEGRITY", ErrorCode.INTEGRITY, Check.SOURCE_TENSOR, FIRST, SHARD)),
    ("role", lambda d: (_forged(d.source, role=None), d.pins, d.profile),
     (HF32Error, "INTEGRITY", ErrorCode.INTEGRITY, Check.SOURCE_TENSOR, FIRST, SHARD)),
    ("nbytes", lambda d: (_forged(d.source, nbytes=d.source.tensors[0].nbytes + 2),
                          d.pins, d.profile),
     (HF32Error, "INTEGRITY", ErrorCode.INTEGRITY, Check.SOURCE_TENSOR, FIRST, SHARD)),
    ("wrong-shard", lambda d: (_forged(d.source, shard_id="model-00001-of-00002.safetensors"),
                               d.pins, d.profile),
     (HF32Error, "INTEGRITY", ErrorCode.INTEGRITY, Check.SOURCE_TENSOR, FIRST,
      "model-00001-of-00002.safetensors")),
    ("wrong-path", lambda d: (_forged(d.source, path=d.source.snapshot / "copy.safetensors"),
                              d.pins, d.profile),
     (HF32Error, "INTEGRITY", ErrorCode.INTEGRITY, Check.SOURCE_TENSOR, FIRST, SHARD)),
    ("file-sha256", lambda d: (_forged(d.source, file_sha256="0" * 64), d.pins, d.profile),
     (HF32Error, "INTEGRITY", ErrorCode.INTEGRITY, Check.SOURCE_TENSOR, FIRST, SHARD)),
    ("file-size", lambda d: (_forged(d.source, file_identity=_size(d.source, 2)),
                             d.pins, d.profile),
     (HF32Error, "INTEGRITY", ErrorCode.INTEGRITY, Check.SOURCE_TENSOR, FIRST, SHARD)),
]


def _worker_side(monkeypatch: pytest.MonkeyPatch, received: SourceManifest, pins: object,
                 profile: Profile) -> list[tuple[int, str]]:
    """The process worker's side, in this process: the pool initializer, then every task."""
    m = codec_module()
    monkeypatch.setattr(m, "_CHILD_RECEIVED", {})
    monkeypatch.setattr(m, "_CHILD_SOURCES", {})
    m._receive_source(received, pins, profile)
    calls: list[tuple[int, str]] = []
    for index, tensor in enumerate(received.tensors):
        m._in_child(lambda i, t: calls.append((i, t.name)), received.snapshot, profile,
                    index, tensor)
    return calls


@pytest.mark.parametrize(("case", "forge", "refusal"), WORKER_REFUSALS,
                         ids=[row[0] for row in WORKER_REFUSALS])
def test_worker_refuses_a_manifest_the_pins_do_not_bind(
    case: str, forge: Forge, refusal: tuple[object, ...], determinism: Determinism,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    received, pins, profile = forge(determinism)
    with pytest.raises(HF32Error) as caught:
        _worker_side(monkeypatch, received, pins, profile)
    assert _error_fields(caught.value) == refusal


def test_worker_accepts_the_audited_manifest_and_any_slice_of_it(
    determinism: Determinism, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Positive control: per-tensor checks, so a probe-local slice is accepted (PLAN.md P6)."""
    source = determinism.source
    assert _worker_side(monkeypatch, source, determinism.pins, determinism.profile) == [
        (index, tensor.name) for index, tensor in enumerate(source.tensors)]
    piece = dataclasses.replace(source, tensors=source.tensors[5::9])
    assert _worker_side(monkeypatch, piece, determinism.pins, determinism.profile) == [
        (index, tensor.name) for index, tensor in enumerate(piece.tensors)]
    # ``pins=None`` reads the profile's committed pins file, which this test profile lacks.
    with pytest.raises(HF32Error) as caught:
        _worker_side(monkeypatch, source, None, determinism.profile)
    assert _error_fields(caught.value) == (
        HF32Error, "FREEZE_MISMATCH", ErrorCode.FREEZE_MISMATCH, Check.SOURCE_CONFIG, None, None)


def test_worker_binds_each_tensor_to_its_weight_map_shard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The sharded (32B) layout: each tensor is bound to the shard its pinned ``weight_map``
    names, with that shard's path, file sha256 and size; a slice is accepted."""
    source, profile, pins = _determinism_source(tmp_path / "source", count=8, shards=2)
    assert {tensor.shard_id for tensor in source.tensors} == {
        "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"}
    assert _worker_side(monkeypatch, source, pins, profile) == [
        (index, tensor.name) for index, tensor in enumerate(source.tensors)]
    piece = dataclasses.replace(source, tensors=source.tensors[1::3])
    assert _worker_side(monkeypatch, piece, pins, profile) == [
        (index, tensor.name) for index, tensor in enumerate(piece.tensors)]
    # Bound in every field to the other shard: consistent, but not the pinned weight_map row.
    first, second = source.tensors[0], source.tensors[1]
    assert first.shard_id != second.shard_id
    moved = dataclasses.replace(first, path=second.path, shard_id=second.shard_id,
                                file_sha256=second.file_sha256,
                                file_identity=second.file_identity)
    with pytest.raises(HF32Error) as caught:
        _worker_side(monkeypatch, dataclasses.replace(
            source, tensors=(moved, *source.tensors[1:])), pins, profile)
    assert _error_fields(caught.value) == (
        HF32Error, "INTEGRITY", ErrorCode.INTEGRITY, Check.SOURCE_TENSOR, first.name,
        second.shard_id)


@pytest.mark.parametrize("case", ["descriptor", "position", "context"])
def test_worker_refuses_a_task_that_differs_from_its_copy(
    case: str, determinism: Determinism, monkeypatch: pytest.MonkeyPatch,
) -> None:
    m = codec_module()
    source = determinism.source
    _worker_side(monkeypatch, source, determinism.pins, determinism.profile)
    first = source.tensors[0]
    index, tensor, snapshot = 0, first, source.snapshot
    if case == "descriptor":
        tensor = dataclasses.replace(first, offset=first.offset + 2)
    elif case == "position":
        index = 1
    else:
        snapshot = source.snapshot / "other"
    with pytest.raises(HF32Error) as caught:
        m._in_child(print, snapshot, determinism.profile, index, tensor)
    assert _error_fields(caught.value) == (SOURCE_CONFIG_REFUSAL if case == "context" else (
        HF32Error, "INTEGRITY", ErrorCode.INTEGRITY, Check.SOURCE_TENSOR, FIRST, None))


def _only_in_run(real: Any, change: Any) -> Any:
    """``iter_source_tensors`` as ``_run`` alone sees it: ``change`` applied to its list."""
    def tensors(source: SourceManifest) -> Records[SourceTensor]:
        items = list(real(source))
        if sys._getframe(1).f_code.co_name == "_run":
            items = change(items)
        return iter(items)
    return tensors


@pytest.mark.parametrize("case", ["per-task", "initializer", "pins"])
def test_process_worker_refuses_forged_descriptors(
    case: str, determinism: Determinism, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Spawned workers: each refusal crosses the process boundary as its coded ``HF32Error``.

    ``per-task``: the parent sends a descriptor that differs from the initializer's copy.
    ``initializer``: the manifest itself binds a tensor to another file sha256 than the pins.
    ``pins``: a pins object whose hash differs from ``profile.pins_sha256``.
    """
    m = codec_module()
    source, pins = determinism.source, determinism.pins
    first = source.tensors[0]
    refusal: tuple[object, ...]
    if case == "per-task":
        forged = dataclasses.replace(first, offset=first.offset + 2)
        monkeypatch.setattr(m, "iter_source_tensors", _only_in_run(
            m.iter_source_tensors, lambda items: [forged, *items[1:]]))
        refusal = (HF32Error, "INTEGRITY", ErrorCode.INTEGRITY, Check.SOURCE_TENSOR, FIRST, None)
    elif case == "initializer":
        source = _forged(source, file_sha256="0" * 64)
        refusal = (HF32Error, "INTEGRITY", ErrorCode.INTEGRITY, Check.SOURCE_TENSOR, FIRST, SHARD)
    else:
        pins = dict(pins, schema_version=2)
        refusal = SOURCE_CONFIG_REFUSAL
    package = tmp_path / "package"
    with pytest.raises(HF32Error) as caught:
        m.encode_magnitude(source, package, workers=2, profile=determinism.profile,
                           executor="process", pins=pins)
    assert _error_fields(caught.value) == refusal
    assert not (package / "manifest.json").exists()
    assert not list(tmp_path.glob("hf32-*"))


def _append_name(sink: list[str], done: int, total: int, name: str) -> None:
    sink.append(name)


def test_a_slice_of_named_tensors_runs_under_both_executors(
    determinism: Determinism, tmp_path: Path,
) -> None:
    """P6's probe passes a probe-local slice of the audited manifest straight to ``_run``."""
    m = codec_module()
    chosen = determinism.source.tensors[3::7]
    assert {tensor.role is None for tensor in chosen} == {True, False}
    piece = dataclasses.replace(determinism.source, tensors=chosen)
    position = {tensor.name: index for index, tensor in enumerate(determinism.source.tensors)}
    expected = {f"tensors/{index:03d}.safetensors":
                determinism.reference[f"tensors/{position[tensor.name]:03d}.safetensors"]
                for index, tensor in enumerate(chosen)}
    for executor in ("thread", "process"):
        base = tmp_path / executor
        (base / "package" / "tensors").mkdir(parents=True)
        (base / "scratch").mkdir()
        done: list[str] = []
        m._run(piece, 2, functools.partial(REAL_ENCODE_TENSOR, package=base / "package",
                                           scratch=base / "scratch"),
               functools.partial(_append_name, done), executor=executor,
               profile=determinism.profile, pins=determinism.pins)
        assert sorted(done) == [tensor.name for tensor in chosen]
        assert _package_digests(base / "package") == expected, executor


@pytest.mark.parametrize("executor", ["thread", "process"])
@pytest.mark.parametrize("stage", ["encode", "validate"])
def test_a_skipped_tensor_fails_the_completed_count_check(
    stage: str, executor: str, determinism: Determinism, tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F30: a task that never runs (here the last, untouched tensor) fails the stage.

    In validate, the fold takes untouched tensors from the source, so without the count check
    the skipped payload would go unchecked while the anchor still matched.
    """
    m = codec_module()
    last = determinism.source.tensors[-1]
    assert last.role is None
    monkeypatch.setattr(m, "iter_source_tensors", _only_in_run(
        m.iter_source_tensors, lambda items: items[:-1]))
    package = tmp_path / "package"
    if stage == "validate":
        shutil.copytree(determinism.source.snapshot.parent / "reference", package)
    before = _package_digests(package) if stage == "validate" else {}
    run = m.encode_magnitude if stage == "encode" else m.validate_magnitude
    with pytest.raises(HF32Error) as caught:
        run(determinism.source, package, workers=2, profile=determinism.profile,
            executor=executor, pins=determinism.pins)
    assert _error_fields(caught.value) == (
        HF32Error, "COUNT", ErrorCode.COUNT, Check.WORKER, None, None)
    if stage == "encode":
        assert not (package / "manifest.json").exists()
    else:
        assert _package_digests(package) == before


@pytest.mark.parametrize("executor", ["thread", "process"])
def test_a_duplicate_submit_fails_the_completed_count_check(
    executor: str, determinism: Determinism, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Submitting the last (index, tensor) twice must fail even when both tasks succeed."""
    m = codec_module()

    def duplicate(items: Records[SourceTensor]) -> Records[tuple[int, SourceTensor]]:
        indexed = list(enumerate(items))
        return iter([*indexed, indexed[-1]])

    monkeypatch.setattr(m, "enumerate", duplicate, raising=False)
    source = dataclasses.replace(determinism.source, tensors=determinism.source.tensors[:2])
    completed: list[str] = []
    with pytest.raises(HF32Error) as caught:
        m._run(source, 2, _append_task_name, functools.partial(_append_name, completed),
               executor=executor, profile=determinism.profile, pins=determinism.pins)
    assert _error_fields(caught.value) == (
        HF32Error, "COUNT", ErrorCode.COUNT, Check.WORKER, None, None)
    assert sorted(completed) == [source.tensors[0].name, source.tensors[1].name,
                                  source.tensors[1].name]


def _append_task_name(index: int, tensor: SourceTensor) -> None:
    """A picklable, successful task for count-check fixtures."""


class _StopProcess:
    """Fault-injected process: joins consume virtual time, never host time or real workers."""

    def __init__(self, pid: int, clock: list[float], events: list[tuple[str, int, float]],
                 *, fault: str = "", survives: bool = False) -> None:
        self.pid, self.clock, self.events = pid, clock, events
        self.fault, self.survives = fault, survives
        self.killed = False
        self.alive = True

    def terminate(self) -> None:
        self.events.append(("terminate", self.pid, self.clock[0]))
        if self.fault == "terminate":
            raise RuntimeError("terminate failed")

    def kill(self) -> None:
        self.events.append(("kill", self.pid, self.clock[0]))
        if self.fault == "kill":
            raise RuntimeError("kill failed")
        self.killed = True

    def join(self, timeout: float | None = None) -> None:
        assert timeout is not None, "unbounded join"
        self.events.append(("join", self.pid, timeout))
        if self.fault == "join":
            raise RuntimeError("join failed")
        if self.killed and not self.survives:
            self.alive = False
        if self.alive:
            self.clock[0] += timeout

    def is_alive(self) -> bool:
        if self.fault == "is_alive":
            raise RuntimeError("liveness failed")
        return self.alive


class _StopPool(ProcessPoolExecutor):
    """Completed futures plus fake processes exercise the real _run/_stop boundary."""

    processes: list[_StopProcess] = []
    errors: list[BaseException | None] = []
    shutdown_calls: list[tuple[bool, bool]] = []
    fault = ""

    def __init__(self, **kwargs: Any) -> None:
        self._processes = {p.pid: p for p in self.processes}  # type: ignore[misc]
        self.submitted = 0

    def __getattribute__(self, name: str) -> Any:
        if name == "_processes" and self.fault == "processes":
            raise RuntimeError("process snapshot failed")
        return super().__getattribute__(name)

    def submit(self, fn: Any, /, *args: Any, **kwargs: Any) -> Future[Any]:
        future: Future[None] = Future()
        error = self.errors[self.submitted]
        self.submitted += 1
        if error is None:
            future.set_result(None)
        else:
            future.set_exception(error)
        return future

    def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
        self.shutdown_calls.append((wait, cancel_futures))
        assert not wait, "unbounded pool exit after stop"
        assert cancel_futures
        if self.fault == "shutdown":
            raise RuntimeError("shutdown failed")


def _stop_fixture(monkeypatch: pytest.MonkeyPatch, *, fault: str = "", count: int = 1,
                  survives: bool = False) -> tuple[list[float], list[tuple[str, int, float]]]:
    m = codec_module()
    clock: list[float] = [0.0]
    events: list[tuple[str, int, float]] = []
    monkeypatch.setattr(m, "ProcessPoolExecutor", _StopPool)
    monkeypatch.setattr(m, "time", type("Clock", (), {"monotonic": lambda: clock[0]}),
                        raising=False)
    monkeypatch.setattr(_StopPool, "fault", fault)
    monkeypatch.setattr(_StopPool, "shutdown_calls", [])
    monkeypatch.setattr(_StopPool, "processes", [
        _StopProcess(1000 + i, clock, events, fault=fault, survives=survives)
        for i in range(count)])
    return clock, events


def _run_stop_error(monkeypatch: pytest.MonkeyPatch, determinism: Determinism) -> HF32Error:
    m = codec_module()
    error = HF32Error(ErrorCode.NUMERIC_INVALID, check=Check.RECONSTRUCTION,
                      tensor_name=FIRST, shard_id=SHARD)
    monkeypatch.setattr(_StopPool, "errors", [error])
    source = dataclasses.replace(determinism.source, tensors=determinism.source.tensors[:1])
    with pytest.raises(HF32Error) as caught:
        m._run(source, 1, _append_task_name, None, executor="process",
               profile=determinism.profile, pins=determinism.pins)
    assert caught.value is error
    assert _error_fields(caught.value) == (
        HF32Error, "NUMERIC_INVALID", ErrorCode.NUMERIC_INVALID, Check.RECONSTRUCTION, FIRST, SHARD)
    return caught.value


def test_stop_uses_one_deadline_per_phase_for_all_32_workers(
    determinism: Determinism, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Removing either shared deadline costs 32 bounds instead of one on the virtual clock."""
    clock, events = _stop_fixture(monkeypatch, count=32, survives=True)
    _run_stop_error(monkeypatch, determinism)
    bound = codec_module().STOP_JOIN_SECONDS
    assert clock[0] == 2 * bound
    assert events[:32] == [("terminate", 1000 + i, 0.0) for i in range(32)]
    assert events[32:64] == [("join", 1000 + i, bound if i == 0 else 0.0)
                             for i in range(32)]
    assert events[64:96] == [("kill", 1000 + i, bound) for i in range(32)]
    assert events[96:] == [("join", 1000 + i, bound if i == 0 else 0.0)
                           for i in range(32)]


@pytest.mark.parametrize(("fault", "note"), [
    ("processes", "HF32 worker snapshot failed: process snapshot failed"),
    ("shutdown", "HF32 pool shutdown failed: shutdown failed"),
    ("terminate", "HF32 worker terminate failed: terminate failed"),
    ("join", "HF32 worker join failed: join failed"),
    ("is_alive", "HF32 worker liveness failed: liveness failed"),
    ("kill", "HF32 worker kill failed: kill failed"),
], ids=["processes", "shutdown", "terminate", "join", "is_alive", "kill"])
def test_stop_step_exception_does_not_replace_the_task_error(
    fault: str, note: str, determinism: Determinism, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _, events = _stop_fixture(monkeypatch, fault=fault, count=2)
    error = _run_stop_error(monkeypatch, determinism)
    assert note in error.__notes__
    assert note in capsys.readouterr().err
    assert _StopPool.shutdown_calls == [(False, True)]
    if fault != "processes":
        assert [event[0] for event in events] == (
            ["terminate"] * 2 + ["join"] * 2 + ["kill"] * 2 + ["join"] * 2)


def test_worker_surviving_final_wait_is_visible_without_replacing_the_task_error(
    determinism: Determinism, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    _stop_fixture(monkeypatch, survives=True)
    error = _run_stop_error(monkeypatch, determinism)
    message = "HF32 worker still alive after stop deadlines: pid=1000"
    assert message in error.__notes__
    assert message in capsys.readouterr().err


@pytest.mark.parametrize("exited", [True, False])
def test_worker_sentinel_overrides_stale_liveness(
    exited: bool, determinism: Determinism, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import multiprocessing

    child = multiprocessing.get_context("spawn").Process(target=time.sleep,
                                                         args=(0 if exited else 120,))
    child.start()
    if exited:
        child.join(10)
        assert child.exitcode == 0, "the fixture child must exit before testing stale liveness"
    _stop_fixture(monkeypatch, survives=True)
    monkeypatch.setattr(_StopProcess, "sentinel", child.sentinel, raising=False)
    try:
        error = _run_stop_error(monkeypatch, determinism)
        survivors = codec_module()._wait_workers(cast(Any, _StopPool.processes), error)
        assert bool(survivors) is not exited, "a ready worker sentinel confirms exit despite stale is_alive"
        message = "HF32 worker still alive after stop deadlines: pid=1000"
        assert (message in getattr(error, "__notes__", [])) is not exited
        assert (message in capsys.readouterr().err) is not exited
    finally:
        if child.is_alive():
            child.kill()
        child.join(5)
        child.close()


@pytest.mark.parametrize("sink", ["note", "stderr"])
def test_stop_diagnostic_failure_does_not_replace_the_task_error(
    sink: str, determinism: Determinism, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _stop_fixture(monkeypatch, survives=True)

    def failed(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("diagnostic failed")

    if sink == "note":
        monkeypatch.setattr(HF32Error, "add_note", failed)
    else:
        monkeypatch.setattr(sys.stderr, "write", failed)
    error = _run_stop_error(monkeypatch, determinism)
    message = "HF32 worker still alive after stop deadlines: pid=1000"
    if sink == "note":
        assert message in capsys.readouterr().err
    else:
        assert message in error.__notes__


@pytest.mark.parametrize("stage", ["encode", "validate"])
@pytest.mark.parametrize("task_error", [True, False], ids=["task-fails", "task-succeeds"])
def test_scratch_cleanup_preserves_task_error_and_raises_after_success(
    stage: str, task_error: bool, determinism: Determinism, tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    m = codec_module()
    package = tmp_path / "package"
    if stage == "validate":
        shutil.copytree(determinism.source.snapshot.parent / "reference", package)
    real_cleanup = tempfile.TemporaryDirectory.cleanup

    def held_scratch(directory: Any) -> None:
        real_cleanup(directory)
        if Path(directory.name).name.startswith(("hf32-fit-", "hf32-replay-")):
            raise PermissionError("scratch held")

    def failed(*args: Any, **kwargs: Any) -> None:
        raise HF32Error(ErrorCode.NUMERIC_INVALID, check=Check.RECONSTRUCTION,
                        tensor_name=FIRST, shard_id=SHARD)

    monkeypatch.setattr(tempfile.TemporaryDirectory, "cleanup", held_scratch)
    if task_error:
        monkeypatch.setattr(m, "_encode_tensor" if stage == "encode" else "_validate_tensor", failed)
    run = m.encode_magnitude if stage == "encode" else m.validate_magnitude
    with pytest.raises(HF32Error if task_error else PermissionError) as caught:
        run(determinism.source, package, profile=determinism.profile, pins=determinism.pins)
    if task_error:
        assert _error_fields(caught.value) == (
            HF32Error, "NUMERIC_INVALID", ErrorCode.NUMERIC_INVALID, Check.RECONSTRUCTION,
            FIRST, SHARD)
        if stage == "encode":
            assert not (package / "manifest.json").exists()
    else:
        assert type(caught.value) is PermissionError
        assert str(caught.value) == "scratch held"


@pytest.mark.parametrize("errors,expected", [
    ([BrokenProcessPool("worker killed"), HF32Error(ErrorCode.NUMERIC_INVALID)],
     (HF32Error, "NUMERIC_INVALID")),
    ([BrokenProcessPool("worker killed"), ValueError("task failed")], (ValueError, "task failed")),
    ([HF32Error(ErrorCode.CONFIG), HF32Error(ErrorCode.NUMERIC_INVALID)], (HF32Error, "CONFIG")),
    ([ValueError("first task"), HF32Error(ErrorCode.NUMERIC_INVALID)], (ValueError, "first task")),
    ([BrokenProcessPool("first killed"), BrokenProcessPool("second killed")],
     (BrokenProcessPool, "first killed")),
])
def test_same_batch_error_rule(
    errors: list[BaseException], expected: tuple[type[BaseException], str],
    determinism: Determinism, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stop_fixture(monkeypatch)
    monkeypatch.setattr(_StopPool, "errors", errors)
    m = codec_module()
    real_wait = m.wait
    monkeypatch.setattr(m, "wait", lambda futures, **kwargs: real_wait(
        futures, return_when=ALL_COMPLETED))
    source = dataclasses.replace(determinism.source, tensors=determinism.source.tensors[:2])
    with pytest.raises(expected[0]) as caught:
        m._run(source, 2, _append_task_name, None, executor="process",
               profile=determinism.profile, pins=determinism.pins)
    assert (type(caught.value), str(caught.value)) == expected


def test_coded_failure_and_killed_worker_in_one_batch_keeps_the_coded_error(
    determinism: Determinism, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real spawned workers, one wait batch: index 1's delivered code beats killed index 0."""
    m = codec_module()
    release = tmp_path / "kill-release"
    source = dataclasses.replace(determinism.source, tensors=determinism.source.tensors[:2])
    real_wait = m.wait
    observed: list[tuple[type[BaseException], str]] = []

    def one_batch(pending: dict[Future[None], int], **kwargs: Any) -> Any:
        coded = next(future for future, index in pending.items() if index == 1)
        real_wait([coded], return_when=ALL_COMPLETED)
        # Release the killer only once the coded exception crossed the spawn pipe.
        release.write_bytes(b"kill")
        batch = real_wait(pending, return_when=ALL_COMPLETED)
        for future in sorted(batch[0], key=pending.__getitem__):
            error = future.exception()
            assert error is not None
            observed.append((type(error), str(error)))
        return batch

    monkeypatch.setattr(m, "wait", one_batch)
    with pytest.raises(HF32Error) as caught:
        m._run(source, 2, functools.partial(_coded_or_killed, release), None,
               executor="process", profile=determinism.profile, pins=determinism.pins)
    assert _error_fields(caught.value) == (
        HF32Error, "NUMERIC_INVALID", ErrorCode.NUMERIC_INVALID, Check.RECONSTRUCTION,
        source.tensors[1].name, SHARD)
    assert observed == [
        (BrokenProcessPool, "A process in the process pool was terminated abruptly "
                            "while the future was running or pending."),
        (HF32Error, "NUMERIC_INVALID")]


def test_first_failure_stops_the_process_pool_and_keeps_its_error(
    determinism: Determinism, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F32: stop a blocked peer and preserve the error, without host-dependent time limits."""
    m = codec_module()
    victim = determinism.source.tensors[1].name
    ready, release = tmp_path / "ready", tmp_path / "release"
    monkeypatch.setattr(m, "_encode_tensor",
                        functools.partial(_failure_with_blocked_peer, ready, release))
    real_stop = m._stop
    stopped: list[Any] = []

    def stop(pool: Any, error: BaseException) -> None:
        stopped.extend((pool._processes or {}).values())
        try:
            real_stop(pool, error)
            assert stopped and all(not process.is_alive() for process in stopped)
        finally:
            release.write_bytes(b"release")  # also unblock a mutant that failed to stop

    monkeypatch.setattr(m, "_stop", stop)
    package = tmp_path / "package"
    with pytest.raises(HF32Error) as caught:
        m.encode_magnitude(determinism.source, package, workers=2, profile=determinism.profile,
                           executor="process", pins=determinism.pins)
    assert _error_fields(caught.value) == (
        HF32Error, "NUMERIC_INVALID", ErrorCode.NUMERIC_INVALID, Check.RECONSTRUCTION, victim,
        SHARD)
    assert ready.exists() and release.exists()
    assert stopped and all(not process.is_alive() for process in stopped)
    assert not (package / "tensors" / "000.safetensors").exists()
    assert not (package / "manifest.json").exists()
    assert not list(tmp_path.glob("hf32-*"))


def test_first_failure_under_threads_submits_no_further_task(
    determinism: Determinism, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F32, thread executor: in-flight threads cannot be stopped, but nothing new starts."""
    m = codec_module()
    victim = determinism.source.tensors[1]
    started: list[str] = []

    def failing(index: int, tensor: SourceTensor, *args: Any, **kwargs: Any) -> None:
        started.append(tensor.name)
        _failing_or_slow(victim.name, 0.5, None, index, tensor, *args, **kwargs)

    monkeypatch.setattr(m, "_encode_tensor", failing)
    with pytest.raises(HF32Error) as caught:
        m.encode_magnitude(determinism.source, tmp_path / "package", workers=2,
                           profile=determinism.profile, pins=determinism.pins)
    assert _error_fields(caught.value) == (
        HF32Error, "NUMERIC_INVALID", ErrorCode.NUMERIC_INVALID, Check.RECONSTRUCTION,
        victim.name, SHARD)
    assert sorted(started) == sorted(tensor.name for tensor in determinism.source.tensors[:2])


def test_unpatched_process_executor_matches_the_reference(
    determinism: Determinism, tmp_path: Path,
) -> None:
    """F22: the production path, ``functools.partial(_encode_tensor, ...)`` with no wrapper."""
    m = codec_module()
    assert m._encode_tensor is REAL_ENCODE_TENSOR
    assert m._validate_tensor is REAL_VALIDATE_TENSOR
    package = tmp_path / "package"
    summary = m.encode_magnitude(determinism.source, package, workers=2,
                                 profile=determinism.profile, executor="process",
                                 pins=determinism.pins)
    assert _package_digests(package) == determinism.reference
    assert summary == determinism.summary
    assert m.validate_magnitude(determinism.source, package, workers=2,
                                profile=determinism.profile, executor="process",
                                pins=determinism.pins) == determinism.summary


def _corrupt_first_group(field: str, result: Any) -> Any:
    values = getattr(result, field)
    if field == "scales":
        values[0] = values[0] * 2
    else:
        values[0, 0] ^= 1
    return result


@pytest.mark.parametrize("field", ["words", "codes", "scales"])
def test_validate_refuses_corrupted_fitter_output(
    field: str, source: SourceManifest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1b row 112 (F11): a fitter output that differs from the independent replay is refused.

    ``_freeze`` refuses a fitter defined outside ``codebook_numerics.py``, so the corrupting
    wrapper reaches ``_encode_tensor`` only while ``_freeze`` is patched out for the encode.
    The unpatched ``validate_magnitude`` replays every group with ``_verify_fit`` and refuses
    the package on the first corrupted tensor.
    """
    m = codec_module()
    real = m.fit_groups
    package = tmp_path / "package"
    with monkeypatch.context() as patch:
        patch.setattr(m, "_freeze", lambda: None)
        patch.setattr(m, "fit_groups", lambda *args, **kwargs: _corrupt_first_group(
            field, real(*args, **kwargs)))
        m.encode_magnitude(source, package, profile=source_profile(source))
    assert m.fit_groups is real
    with pytest.raises(HF32Error) as caught:
        m.validate_magnitude(source, package, profile=source_profile(source))
    assert _error_fields(caught.value)[:5] == (
        HF32Error, "INTEGRITY", ErrorCode.INTEGRITY, Check.RECONSTRUCTION, "a.weight")


def _foreign_fitter(*args: object, **kwargs: object) -> object:
    raise AssertionError("the freeze check must refuse this fitter before any call")


def test_encode_refuses_a_fitter_from_another_file(
    source: SourceManifest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F36: the ``_freeze()`` call in ``encode_magnitude`` refuses a rebound fitter."""
    m = codec_module()
    monkeypatch.setattr(m, "fit_groups", _foreign_fitter)
    with pytest.raises(HF32Error) as caught:
        m.encode_magnitude(source, tmp_path / "package", profile=source_profile(source))
    assert _error_fields(caught.value) == (
        HF32Error, "FREEZE_MISMATCH", ErrorCode.FREEZE_MISMATCH, Check.RUNTIME, None, None)
    assert not (tmp_path / "package").exists()


def test_both_stages_refuse_a_changed_kernel_hash(
    source: SourceManifest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F36: ``_freeze()`` in encode and the kernel-hash loop in validate each refuse it."""
    m = codec_module()
    profile = source_profile(source)
    package = tmp_path / "package"
    m.encode_magnitude(source, package, profile=profile)
    monkeypatch.setitem(m.KERNEL_HASHES, "codec.py", "0" * 64)
    refusal = (HF32Error, "FREEZE_MISMATCH", ErrorCode.FREEZE_MISMATCH, Check.RUNTIME, None, None)
    with pytest.raises(HF32Error) as encode:
        m.encode_magnitude(source, tmp_path / "second", profile=profile)
    assert _error_fields(encode.value) == refusal
    assert not (tmp_path / "second").exists()
    with pytest.raises(HF32Error) as validate:
        m.validate_magnitude(source, package, profile=profile)
    assert _error_fields(validate.value) == refusal


def test_a_wrong_source_anchor_fails_the_final_source_rechecks(
    source: SourceManifest, tmp_path: Path,
) -> None:
    """F36: the final re-reads of the source in encode and in validate compare its anchor."""
    m = codec_module()
    forged = dataclasses.replace(source, state_anchor="0" * 64)
    profile = source_profile(forged)
    package = tmp_path / "package"
    with pytest.raises(HF32Error) as encode:
        m.encode_magnitude(forged, package, profile=profile)
    assert _error_fields(encode.value) == (
        HF32Error, "INTEGRITY", ErrorCode.INTEGRITY, Check.SOURCE_TENSOR, None, None)
    # Encode wrote the package before its final check; its manifest carries the forged anchor.
    assert json.loads((package / "manifest.json").read_bytes())["source_anchor"] == "0" * 64
    with pytest.raises(HF32Error) as validate:
        m.validate_magnitude(forged, package, profile=profile)
    assert _error_fields(validate.value) == (
        HF32Error, "INTEGRITY", ErrorCode.INTEGRITY, Check.RECONSTRUCTION, None, None)
