"""Synthetic contract and streamed-anchor checks; no pretrained model inputs."""

from __future__ import annotations

import copy
import hashlib
import io
import json
import math
import os
import struct
import subprocess
import sys
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import BinaryIO, cast

import pytest

from quantlab.hf32_contract import (
    QWEN3_32B,
    HF32Error,
    digest,
    object_fields,
    relative_path,
    sequence,
    uint,
)

CONTRACT = Path(__file__).resolve().parents[2] / "quantlab" / "hf32_contract.py"
HISTORICAL_ROOT = Path(__file__).resolve().parents[1] / "fixtures" / "hf32" / "source"
HISTORICAL_SHA256 = "49718bd7cd3b916de8e323df8ee1a5a3440f02829fef70fd59255d0f567000f7"


def _child(code: str, cwd: Path, cache: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.upper().endswith(("_TOKEN", "_API_KEY"))
    }
    cache.mkdir()
    env.update(
        HF_HOME=str(cache),
        HF_HUB_CACHE=str(cache / "hub"),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    return subprocess.run(
        [sys.executable, "-I", "-B", "-c", code, *arguments],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )


def test_contract_file_path_import_has_no_library_import_or_output(tmp_path: Path) -> None:
    # Importing quantlab to reach the sidecar would execute this planted sentinel.
    package = tmp_path / "quantlab"
    package.mkdir()
    (package / "__init__.py").write_text(
        "print('PLANTED-IMPORT-OUTPUT'); raise RuntimeError('library import')", encoding="utf-8"
    )
    for name in ("torch.py", "numpy.py"):
        (tmp_path / name).write_text("raise RuntimeError('library import')", encoding="utf-8")
    child = _child(
        "import importlib.util,json,sys;"
        "sys.path.insert(0,sys.argv[2]);"
        "s=importlib.util.spec_from_file_location('isolated_contract',sys.argv[1]);"
        "m=importlib.util.module_from_spec(s);sys.modules[s.name]=m;s.loader.exec_module(m);"
        "print(json.dumps([n for n in ('quantlab','torch','numpy') if n in sys.modules]))",
        tmp_path,
        tmp_path / "empty-cache",
        str(CONTRACT),
        str(tmp_path),
    )
    assert child.returncode == 0, child.stderr
    assert child.stdout.strip() == "[]"
    assert child.stderr == ""


def test_streamed_anchor_matches_isolated_historical_physical_state(tmp_path: Path) -> None:
    from quantlab.hf32_contract import streamed_state_anchor

    # Deliberately not shard/name order; shared storage must count as two physical names.
    records = [
        ("z.weight", (2, 2), [0, 0x8000, 0x3F80, 0xBF80]),
        (
            "\u00e9.weight",
            (1, 2),
            [0x3F00, 0xBF00],
        ),
        ("a.weight", (2, 2), [0, 0x8000, 0x3F80, 0xBF80]),
        ("scalar", (), [0x0001]),
    ]
    oracle = _child(
        "import hashlib,importlib.util,json,sys,torch;from pathlib import Path;"
        "p=(Path(sys.argv[1])/'historical_init.py').resolve();raw=p.read_bytes();"
        "assert hashlib.sha256(raw).hexdigest()==sys.argv[3],'unapproved historical oracle';"
        "s=importlib.util.spec_from_file_location('historical_quantlab',p);"
        "m=importlib.util.module_from_spec(s);sys.modules[s.name]=m;"
        "assert Path(s.origin).resolve()==p and Path(m.__file__).resolve()==p;"
        "exec(compile(raw,str(p),'exec'),m.__dict__);state_digest=m.state_digest;"
        "assert Path(state_digest.__code__.co_filename).resolve()==p;"
        "assert 'quantlab' not in sys.modules;"
        "rows=json.loads(sys.argv[2]);state={};"
        "\nfor n,s,w in rows:\n"
        " v=[x if x<32768 else x-65536 for x in w];"
        "state[n]=torch.tensor(v,dtype=torch.int16).reshape(s).view(torch.bfloat16)\n"
        "state['z.weight']=state['a.weight'];print(state_digest(state))",
        tmp_path,
        tmp_path / "oracle-cache",
        str(HISTORICAL_ROOT),
        json.dumps(records),
        HISTORICAL_SHA256,
    )
    assert oracle.returncode == 0, oracle.stderr
    ordered = sorted(records, key=lambda record: record[0].encode("utf-8"))
    raw_records = []
    for name, shape, words in ordered:
        raw = struct.pack("<" + "H" * len(words), *words)
        # Odd boundaries exercise the carry rather than requiring word-aligned producers.
        raw_records.append((name, shape, [raw[:1], raw[1:3], b"", raw[3:]]))
    assert streamed_state_anchor(raw_records) == oracle.stdout.strip()
    positive = [("zero", (1,), [b"\x00\x00"])]
    negative = [("zero", (1,), [b"\x00\x80"])]
    assert streamed_state_anchor(positive) != streamed_state_anchor(negative)


@pytest.mark.parametrize(
    "records",
    [
        [("b", (1,), [b"\0\0"]), ("a", (1,), [b"\0\0"])],
        [("a", (1,), [b"\0\0"]), ("a", (1,), [b"\0\0"])],
        [("a", (1,), [b"\0"])],
        [("a", (1,), [b"\0\0\0\0"])],
        [("a", (True,), [b"\0\0"])],
        [("a", (-1,), [])],
        [("a", (1,), [b"\x80\x7f"])],  # +Inf
        [("a", (1,), [b"\x81\xff"])],  # NaN
        [("a", (2,), [b"\x00\x80\xff\x7f"])],  # aligned NaN after odd false match
    ],
)
def test_anchor_rejects_order_count_shape_and_nonfinite_corruptions(records: object) -> None:
    from quantlab.hf32_contract import HF32Error, streamed_state_anchor

    with pytest.raises(HF32Error):
        streamed_state_anchor(records)  # type: ignore[arg-type]  # Deliberate invalid input.


@pytest.mark.parametrize(
    "raw",
    [b'{"a":1,"a":2}', b'{"nested":{"a":0,"a":1}}', b'{"a":NaN}', b"[]", b"\xef\xbb\xbf{}"],
)
def test_json_rejects_duplicates_nonfinite_and_nonobject(raw: bytes) -> None:
    from quantlab.hf32_contract import HF32Error, read_json

    with pytest.raises(HF32Error):
        read_json(raw, limit=1024)


def test_json_and_uint_checks_reject_bombs_and_boolean_counts() -> None:
    from quantlab.hf32_contract import HF32Error, read_json, uint

    assert read_json(b'{"n":1}', limit=7) == {"n": 1}
    for raw in (b'{"n":10}', b'{"n":1}' * 10):
        with pytest.raises(HF32Error):
            read_json(raw, limit=7)
    for value in (True, -1, 2**64, 1.0, "1"):
        with pytest.raises(HF32Error):
            uint(value)


def test_inventory_audits_actual_regular_file_bytes_in_utf8_order(tmp_path: Path) -> None:
    from quantlab.hf32_contract import HF32Error, inventory_regular_files

    (tmp_path / "z.bin").write_bytes(b"z")
    nested = (
        tmp_path
        / "\u00e9"
    )
    nested.mkdir()
    (nested / "a.bin").write_bytes(b"abc")
    manifest = tmp_path / "manifest.json"
    manifest.write_bytes(b"{}\n")
    observed = inventory_regular_files(tmp_path)
    assert [row.path for row in observed] == [
        "manifest.json",
        "z.bin",
        "\u00e9/a.bin",
    ]
    assert sum(row.nbytes for row in observed) == 7
    assert observed[2].sha256 == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    with pytest.raises(HF32Error):
        inventory_regular_files(tmp_path, expected_paths={"z.bin"})
    with pytest.raises(HF32Error):
        inventory_regular_files(tmp_path, max_files=2)


def test_inventory_rejects_links_and_hardlink_duplicates(tmp_path: Path) -> None:
    from quantlab.hf32_contract import HF32Error, inventory_regular_files

    source = tmp_path / "file"
    source.write_bytes(b"actual")
    os.link(source, tmp_path / "alias")
    with pytest.raises(HF32Error):
        inventory_regular_files(tmp_path)


@pytest.mark.parametrize(
    "path", ["../escape", "/absolute", "a\\b", "a//b", "./a", "a/..", "a:stream"]
)
def test_file_schema_rejects_noncontained_paths(path: str) -> None:
    from quantlab.hf32_contract import HF32Error, parse_file_record

    with pytest.raises(HF32Error):
        parse_file_record({"path": path, "nbytes": 1, "sha256": "a" * 64})


def test_file_schema_rejects_wrong_types_extra_fields_and_bad_digests() -> None:
    from quantlab.hf32_contract import HF32Error, parse_file_record

    row: dict[str, object] = {"path": "payload.bin", "nbytes": 1, "sha256": "a" * 64}
    assert parse_file_record(row).nbytes == 1
    for changed in (
        {**row, "nbytes": True},
        {**row, "sha256": "A" * 64},
        {**row, "secret": "PLANTED"},
    ):
        with pytest.raises(HF32Error):
            parse_file_record(changed)


def test_safe_errors_export_only_closed_codes_and_inventory_known_coordinates() -> None:
    from quantlab.hf32_contract import (
        Check,
        ErrorCode,
        HF32Error,
        Stage,
        safe_error_record,
    )

    error = HF32Error(
        ErrorCode.NONFINITE,
        check=Check.SOURCE_TENSOR,
        stage=Stage.A,
        tensor_name="weight",
        shard_id="shard.safetensors",
        chunk_range=(0, 8),
    )
    safe = safe_error_record(error, known_tensors={"weight"}, known_shards={"shard.safetensors"})
    assert safe == {
        "code": "NONFINITE",
        "stage": "A",
        "check_id": "source_tensor",
        "tensor_name": "weight",
        "shard_id": "shard.safetensors",
        "chunk_range": [0, 8],
    }
    assert str(error) == "NONFINITE"
    hidden = safe_error_record(RuntimeError("PLANTED-ROW-ANSWER-SECRET"))
    assert hidden["code"] == "WORKER_EXIT"
    assert "PLANTED" not in json.dumps(hidden)
    with pytest.raises(HF32Error):
        safe_error_record(error, known_tensors=set(), known_shards={"shard.safetensors"})


def test_digest_receipt_binds_inventory_and_rejects_mutation() -> None:
    from quantlab.hf32_contract import HF32Error, canonical_json, parse_digest_receipt

    receipt: dict[str, object] = {
        "schema_version": 1,
        "attempt_id": "synthetic-1",
        "stage": "A",
        "source_pin": "1" * 40,
        "runtime_sha256": "2" * 64,
        "inputs_sha256": "3" * 64,
        "manifest_sha256": "4" * 64,
        "state_anchor": "5" * 64,
        "files": [
            {"path": "payload.bin", "nbytes": 3, "sha256": hashlib.sha256(b"abc").hexdigest()}
        ],
    }
    raw = canonical_json(receipt)
    parsed = parse_digest_receipt(raw, expected_paths={"payload.bin"})
    assert parsed.attempt_id == "synthetic-1"
    assert parsed.files[0].nbytes == 3
    for changed in (
        {**receipt, "stage": "SECRET"},
        {**receipt, "schema_version": True},
        {**receipt, "files": receipt["files"] * 2},  # type: ignore[operator]
        {**receipt, "state_anchor": "F" * 64},
        {**receipt, "row": "PLANTED"},
    ):
        with pytest.raises(HF32Error):
            parse_digest_receipt(canonical_json(changed), expected_paths={"payload.bin"})
    with pytest.raises(HF32Error):
        parse_digest_receipt(raw, expected_paths={"other.bin"})


def test_json_numeric_overflow_is_rejected_at_every_depth() -> None:
    from quantlab.hf32_contract import read_json

    for raw in (b'{"v":1e999}', b'{"v":[{"n":-1e999}]}'):
        with pytest.raises(HF32Error):
            read_json(raw)


def test_shared_package_schema_binds_shapes_counts_files_and_contract() -> None:
    from quantlab.hf32_contract import (
        Arm,
        canonical_json,
        parse_package_manifest,
        parse_tensor_entry,
    )

    row: dict[str, object] = {
        "schema_version": 1,
        "format": "cloud32-magnitude-v1",
        "arm": "magnitude",
        "source_pin": QWEN3_32B.revision,
        "contract_sha256": "2" * 64,
        "source_anchor": "3" * 64,
        "decoded_anchor": "4" * 64,
        "files": [{"path": "tensor.safetensors", "nbytes": 256, "sha256": "5" * 64}],
        "tensors": [
            {
                "name": "model.layers.0.self_attn.q_proj.weight",
                "dtype": "BF16",
                "shape": [1, 128],
                "role": "self_attn.q_proj",
                "source_sha256": "6" * 64,
                "decoded_sha256": "7" * 64,
                "payloads": ["tensor.safetensors"],
                "group_count": 1,
                "protected_count": 32,
                "stream_lengths": {"codes": 96, "mask": 128, "protected": 32, "scales": 1},
                "hqq_meta_sha256": None,
            }
        ],
    }
    parsed = parse_tensor_entry(
        sequence(row["tensors"], 707)[0], arm=Arm.MAGNITUDE, files={"tensor.safetensors"}
    )
    assert parsed.shape == (1, 128)
    assert parsed.group_count == 1
    for key, value in (
        ("group_count", True),
        ("protected_count", 129),
        ("payloads", ["unlisted.bin"]),
        ("shape", [1, 127]),
        ("role", "secret"),
        ("stream_lengths", {"codes": 95, "mask": 128, "protected": 32, "scales": 1}),
    ):
        changed = copy.deepcopy(row)
        object_fields(sequence(changed["tensors"], 707)[0])[key] = value
        with pytest.raises(HF32Error):
            parse_tensor_entry(
                sequence(changed["tensors"], 707)[0],
                arm=Arm.MAGNITUDE,
                files={"tensor.safetensors"},
            )
    with pytest.raises(HF32Error):
        parse_package_manifest(
            canonical_json(row), expected_contract_sha256="8" * 64, expected_source_pin=QWEN3_32B.revision,
            profile=QWEN3_32B,
        )


def test_real_metadata_derives_exact_physical_names_roles_and_untied_shapes() -> None:
    from quantlab.hf32_source import derive_tensor_specs, load_input_pins

    pins = load_input_pins(QWEN3_32B)
    specs = derive_tensor_specs(pins, QWEN3_32B)
    assert len(specs) == 707
    assert sum(spec.role is not None for spec in specs.values()) == 448
    assert sum(2 * spec.numel for spec in specs.values()) == 65_524_246_528
    assert specs["lm_head.weight"].shape == (151936, 5120)
    assert specs["model.layers.63.self_attn.q_proj.weight"].shape == (8192, 5120)
    assert specs["model.layers.63.self_attn.k_proj.weight"].shape == (1024, 5120)
    changed = copy.deepcopy(pins)
    object_fields(changed["config"])["tie_word_embeddings"] = True
    with pytest.raises(HF32Error):
        derive_tensor_specs(changed, QWEN3_32B)


def test_production_entry_rejects_tiny_contract_before_reading_source(tmp_path: Path) -> None:
    from quantlab.hf32_source import build_source_manifest

    with pytest.raises(HF32Error):
        build_source_manifest(tmp_path / "does-not-exist", {"model_id": "toy"},
                              profile=QWEN3_32B)


def test_source_helpers_sort_cross_shard_names_and_partial_row_batches(tmp_path: Path) -> None:
    from quantlab.hf32_contract import TensorSpec
    from quantlab.hf32_source import inspect_safetensor, iter_word_groups
    from tests.hf32.support import write_shard

    words = struct.pack("<" + "H" * (10 * 128), *([0x8000, 0x3F80] * (5 * 128)))
    path = tmp_path / "b.safetensors"
    write_shard(
        path,
        [
            (
                "\u00e9.weight",
                (1,),
                b"\0\0",
            ),
            ("a.weight", (10, 128), words),
        ],
    )
    tensors = inspect_safetensor(
        path,
        {
            "\u00e9.weight": TensorSpec(
                (1,), None
            ),
            "a.weight": TensorSpec((10, 128), "mlp.up_proj"),
        },
    )
    assert [tensor.name for tensor in tensors] == [
        "a.weight",
        "\u00e9.weight",
    ]
    assert tensors[0].sha256 == hashlib.sha256(words).hexdigest()
    batches = list(iter_word_groups(tensors[0]))
    assert [(batch.start_row, batch.stop_row) for batch in batches] == [(0, 8), (8, 10)]
    assert b"".join(batch.raw for batch in batches) == words
    assert max(len(batch.raw) for batch in batches) == 2048
    assert list(tensors[1].blocks()) == [b"\0\0"]


@pytest.mark.parametrize(
    "corruption",
    [
        "dtype",
        "shape",
        "metadata",
        "overlap",
        "gap",
        "trailing",
        "nonfinite",
        "duplicate",
        "bomb",
        "names",
    ],
)
def test_source_header_rejects_corruptions(tmp_path: Path, corruption: str) -> None:
    from quantlab.hf32_contract import TensorSpec
    from quantlab.hf32_source import inspect_safetensor

    header: dict[str, object] = {"x": {"dtype": "BF16", "shape": [2], "data_offsets": [0, 4]}}
    payload = b"\0\0\0\x80"
    if corruption == "dtype":
        object_fields(header["x"])["dtype"] = "F32"
    if corruption == "shape":
        object_fields(header["x"])["shape"] = [True]
    if corruption == "metadata":
        header["__metadata__"] = {"bad": 1}
    if corruption == "overlap":
        header["y"] = header["x"]
    if corruption == "gap":
        object_fields(header["x"])["data_offsets"] = [2, 6]
        payload += b"\0\0"
    if corruption == "trailing":
        payload += b"\0\0"
    if corruption == "nonfinite":
        payload = b"\x80\x7f\0\0"
    if corruption == "names":
        header = {"y": header["x"]}
    encoded = json.dumps(header).encode()
    if corruption == "duplicate":
        encoded = b'{"x":{},"x":{}}'
    size = 2**40 if corruption == "bomb" else len(encoded)
    path = tmp_path / "tiny.safetensors"
    path.write_bytes(struct.pack("<Q", size) + encoded + payload)
    with pytest.raises(HF32Error):
        inspect_safetensor(path, {"x": TensorSpec((2,), None)})


@pytest.mark.parametrize("arm", ["original", "magnitude", "hqq4"])
def test_full_package_metadata_accepts_all_physical_tensors(arm: str) -> None:
    from quantlab.hf32_contract import canonical_json, parse_package_manifest
    from tests.hf32.support import package_manifest

    row = package_manifest(arm)
    parsed = parse_package_manifest(
        canonical_json(row), expected_contract_sha256="2" * 64, expected_source_pin=QWEN3_32B.revision,
            profile=QWEN3_32B,
    )
    assert len(parsed.tensors) == 707
    assert sum(item.role is not None for item in parsed.tensors) == 448
    assert sum(2 * math.prod(item.shape) for item in parsed.tensors) == 65_524_246_528
    assert len(parsed.files) == (24 if arm == "original" else 707)
    assert max(item.nbytes for item in parsed.files) > (2**31 if arm == "original" else 2**30)


@pytest.mark.parametrize(
    "arm,role,limit",
    [
        ("magnitude", "mlp.down_proj", 384 * 1024**2),
        ("hqq4", "mlp.down_proj", 384 * 1024**2),
        ("magnitude", None, 2 * 1024**3),
        ("hqq4", None, 2 * 1024**3),
    ],
)
def test_compressed_package_enforces_per_payload_limits(
    arm: str, role: str | None, limit: int
) -> None:
    from quantlab.hf32_contract import canonical_json, parse_package_manifest
    from tests.hf32.support import package_manifest

    row = package_manifest(arm)
    tensor = next(item for item in row["tensors"] if item["role"] == role)
    payload = next(
        item for item in row["files"] if item["path"] == sequence(tensor["payloads"], 1)[0]
    )
    payload["nbytes"] = limit
    parse_package_manifest(
        canonical_json(row), expected_contract_sha256="2" * 64, expected_source_pin=QWEN3_32B.revision,
            profile=QWEN3_32B,
    )
    payload["nbytes"] = limit + 1
    with pytest.raises(HF32Error):
        parse_package_manifest(
            canonical_json(row), expected_contract_sha256="2" * 64, expected_source_pin=QWEN3_32B.revision,
            profile=QWEN3_32B,
        )


@pytest.mark.parametrize("reader", ["blocks", "groups", "inspect"])
def test_source_reader_rejects_mutation_during_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reader: str
) -> None:
    from quantlab.hf32_contract import TensorSpec
    from quantlab.hf32_source import inspect_safetensor, iter_word_groups
    from tests.hf32.support import write_shard

    path = tmp_path / "tiny.safetensors"
    raw = b"\0\0" * (10 * 128)
    write_shard(path, [("x", (10, 128), raw)])
    spec = {"x": TensorSpec((10, 128), "mlp.up_proj")}
    tensor = inspect_safetensor(path, spec)[0]
    if reader == "inspect":
        original_open = Path.open

        class MutatingReader(io.BufferedReader):
            def __init__(self) -> None:
                super().__init__(cast(io.RawIOBase, original_open(path, "rb", buffering=0)))

            def read(self, size: int | None = -1) -> bytes:
                data = super().read(size)
                if size == len(raw):
                    with original_open(path, "ab") as output:
                        output.write(b"\0\0")
                return data

        monkeypatch.setattr(Path, "open", lambda self, *args, **kwargs: MutatingReader())
        with pytest.raises(HF32Error):
            inspect_safetensor(path, spec)
    else:
        iterator = tensor.blocks() if reader == "blocks" else iter_word_groups(tensor)
        next(iterator)
        with path.open("ab") as output:
            output.write(b"\0\0")
        with pytest.raises(HF32Error):
            list(iterator)


def test_source_finite_error_has_only_known_source_coordinates(tmp_path: Path) -> None:
    from quantlab.hf32_contract import Check, TensorSpec, safe_error_record
    from quantlab.hf32_source import inspect_safetensor
    from tests.hf32.support import write_shard

    path = tmp_path / "tiny.safetensors"
    write_shard(path, [("known", (1,), b"\x80\x7f")])
    with pytest.raises(HF32Error) as caught:
        inspect_safetensor(path, {"known": TensorSpec((1,), None)})
    assert caught.value.check is Check.SOURCE_TENSOR
    assert caught.value.tensor_name == "known"
    # Generic helper has no inventory proof for the path; no shard is claimed.
    assert caught.value.shard_id is None
    safe = safe_error_record(caught.value, known_tensors={"known"})
    assert safe["code"] == "NONFINITE"


def test_package_source_pin_must_equal_callers_frozen_source() -> None:
    from quantlab.hf32_contract import canonical_json, parse_package_manifest
    from tests.hf32.support import package_manifest

    row = package_manifest("magnitude")
    with pytest.raises(HF32Error):
        parse_package_manifest(
            canonical_json(row), expected_contract_sha256="2" * 64, expected_source_pin="f" * 40,
            profile=QWEN3_32B,
        )


@pytest.mark.parametrize(
    "corruption", ["none", "wrong-shard", "config", "index-hash", "tokenizer", "word-nonfinite"]
)
def test_production_metadata_composition_with_instrumented_payload_boundaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, corruption: str
) -> None:
    """All707 headers/spans are real checks; crypto/payload/anchor are instrumented.

    No source/model payload files are made. This proves production composition,
    not a real32B input audit. Tiny-file tests prove the substituted boundaries.
    """
    import contextlib
    import io

    from quantlab import hf32_source as source
    from quantlab.hf32_contract import Check, ErrorCode, FileRecord, canonical_json

    pins = source.load_input_pins(QWEN3_32B)
    specs = source.derive_tensor_specs(pins, QWEN3_32B)
    weights = {
        name: relative_path(value) for name, value in object_fields(pins["weight_map"]).items()
    }
    expected_files = sequence(pins["files"], 24)
    metadata = {
        relative_path(row["path"]): row for item in expected_files for row in [object_fields(item)]
    }
    # Real semantic config/index files only. File-byte crypto below is substituted.
    (tmp_path / "config.json").write_bytes(canonical_json(pins["config"]))
    index = {"metadata": {"total_size": pins["total_tensor_bytes"]}, "weight_map": weights}
    (tmp_path / "model.safetensors.index.json").write_bytes(canonical_json(index))
    headers: dict[str, bytes] = {}
    spans: dict[str, list[tuple[int, int]]] = {}
    for shard in sorted(set(weights.values())):
        header = {}
        cursor = 0
        expected_spans = []
        for name, spec in specs.items():
            if weights[name] != shard:
                continue
            size = 2 * spec.numel
            header[name] = {
                "dtype": "BF16",
                "shape": list(spec.shape),
                "data_offsets": [cursor, cursor + size],
            }
            expected_spans.append((cursor, size))
            cursor += size
        length = uint(metadata[shard]["nbytes"]) - cursor - 8
        if corruption == "wrong-shard" and shard.endswith("00017.safetensors"):
            # Use an actual known tensor from another shard, preserving bytes/shape.
            old = next(iter(header))
            alien = next(name for name in specs if weights[name] != shard)
            header[alien] = header.pop(old)
        encoded = canonical_json(header)
        assert len(encoded) <= length <= 1024**2
        headers[shard] = struct.pack("<Q", length) + encoded + b" " * (length - len(encoded))
        spans[shard] = [(8 + length + offset, size) for offset, size in expected_spans]
    calls: list[str] = []

    def inventory(root: Path, *, expected_paths: set[str]) -> tuple[FileRecord, ...]:
        assert root == tmp_path
        assert expected_paths == set(metadata)
        result = []
        for name, row in sorted(metadata.items()):
            checksum = digest(row["sha256"]) if row["sha256"] is not None else "e" * 64
            if name == "config.json":
                checksum = digest(pins["config_sha256"])
            if name == "model.safetensors.index.json":
                checksum = digest(pins["index_sha256"])
            if corruption == "index-hash" and name == "model.safetensors.index.json":
                checksum = "0" * 64
            result.append(FileRecord(name, uint(row["nbytes"]), checksum))
        return tuple(result)

    observed = inventory(tmp_path, expected_paths=set(metadata))

    def digests(path: Path) -> tuple[int, str, str]:
        name = path.relative_to(tmp_path).as_posix()
        calls.append(name)
        row = metadata[name]
        record = next(item for item in observed if item.path == name)
        sha = record.sha256
        oid = digest(row["git_blob_oid"], 40)
        if corruption == "tokenizer" and name == "tokenizer_config.json":
            oid = "0" * 40
        return uint(row["nbytes"]), sha, oid

    current = [""]

    @contextlib.contextmanager
    def reader(
        path: Path, expected_identity: object = None, expected_sha256: object = None
    ) -> Iterator[tuple[BinaryIO, int]]:
        assert path.parent == tmp_path and path.name in headers
        current[0] = path.name
        yield cast(BinaryIO, io.BytesIO(headers[path.name])), uint(metadata[path.name]["nbytes"])

    payload_spans: list[tuple[str, int, int]] = []

    def span_digest(handle: BinaryIO, size: int) -> str:
        payload_spans.append((current[0], handle.tell(), size))
        if corruption == "word-nonfinite":
            raise HF32Error(ErrorCode.NONFINITE, check=Check.STATE_ANCHOR)
        return "6" * 64

    def anchor(records: Iterable[tuple[str, Sequence[int], Iterable[bytes]]]) -> str:
        rows = list(records)
        assert [name for name, _, _ in rows] == list(specs)
        assert sum(math.prod(shape) * 2 for _, shape, _ in rows) == 65_524_246_528
        return "7" * 64

    def checked(path: Path) -> os.stat_result:
        from types import SimpleNamespace

        info = (tmp_path / "config.json").stat()
        return cast(os.stat_result, SimpleNamespace(
            st_dev=info.st_dev, st_ino=info.st_ino, st_size=uint(metadata[path.name]["nbytes"]),
            st_mtime_ns=info.st_mtime_ns, st_ctime_ns=info.st_ctime_ns,
            st_mode=info.st_mode, st_nlink=info.st_nlink,
        ))

    monkeypatch.setattr(source, "checked_regular_file", checked)
    monkeypatch.setattr(source, "file_digests", digests)
    monkeypatch.setattr(source, "_read_metadata", lambda path, **kwargs: path.read_bytes())
    monkeypatch.setattr(source, "_stable_reader", reader)
    # Metadata-scale fixture has headers only; tiny real-byte tests verify authentication.
    monkeypatch.setattr(source, "_authenticated_reader", reader)
    monkeypatch.setattr(source, "_bf16_span_digest", span_digest)
    monkeypatch.setattr(source, "streamed_state_anchor", anchor)
    if corruption == "config":
        (tmp_path / "config.json").write_bytes(b'{"tie_word_embeddings":true}')
    if corruption != "none":
        with pytest.raises(HF32Error) as caught:
            source.build_source_manifest(tmp_path, pins, profile=QWEN3_32B)
        if corruption in {"wrong-shard", "word-nonfinite"}:
            assert caught.value.shard_id in headers
            assert caught.value.check in {Check.SOURCE_HEADER, Check.SOURCE_TENSOR}
            if corruption == "word-nonfinite":
                assert caught.value.tensor_name in specs
        return
    manifest = source.build_source_manifest(tmp_path, pins, profile=QWEN3_32B)
    assert len(manifest.files) == 24 and len(manifest.tensors) == 707
    assert len(calls) == 48 and set(calls) == set(metadata)  # Audit plus final receipt check.
    assert len(payload_spans) == 707
    for shard, expected in spans.items():
        assert sorted(
            (offset, size) for actual, offset, size in payload_spans if actual == shard
        ) == sorted(expected)
    assert manifest.state_anchor == "7" * 64
    assert all(item.shard_id == weights[item.name] for item in manifest.tensors)
    assert all(item.file_identity is not None and item.file_sha256 is not None
               for item in manifest.tensors)
    assert sum(item.role is not None for item in source.iter_source_tensors(manifest)) == 448


@pytest.mark.parametrize(
    "corruption",
    [
        "missing",
        "duplicate",
        "wrong-shape",
        "wrong-role",
        "wrong-source-pin",
        "wrong-contract",
        "payload-alias",
        "unlisted-payload",
        "path",
        "file-duplicate",
        "file-order",
        "self-hash",
        "bool-count",
        "stream-length",
        "extra-field",
        "bad-digest",
        "zero-payload",
    ],
)
def test_full_package_rejects_structural_corruption(corruption: str) -> None:
    from quantlab.hf32_contract import canonical_json, parse_package_manifest
    from tests.hf32.support import package_manifest

    row = package_manifest("magnitude")
    tensors, files = row["tensors"], row["files"]
    target = next(item for item in tensors if item["role"] is not None)
    if corruption == "missing":
        tensors.pop()
    if corruption == "duplicate":
        tensors[-1] = copy.deepcopy(tensors[-2])
    if corruption == "wrong-shape":
        tensors[0]["shape"] = [151936, 5119]
    if corruption == "wrong-role":
        target["role"] = "self_attn.q_proj"
    if corruption == "wrong-source-pin":
        row["source_pin"] = "f" * 40
    if corruption == "wrong-contract":
        row["contract_sha256"] = "f" * 64
    if corruption == "payload-alias":
        tensors[1]["payloads"] = tensors[0]["payloads"]
    if corruption == "unlisted-payload":
        target["payloads"] = ["unlisted.safetensors"]
    if corruption == "path":
        files[0]["path"] = "../outside"
    if corruption == "file-duplicate":
        files[1] = files[0]
    if corruption == "file-order":
        files.reverse()
    if corruption == "self-hash":
        files.append({"path": "manifest.json", "nbytes": 1, "sha256": "a" * 64})
        files.sort(key=lambda item: relative_path(item["path"]).encode())
    if corruption == "bool-count":
        target["group_count"] = True
    if corruption == "stream-length":
        object_fields(target["stream_lengths"])["mask"] = (
            uint(object_fields(target["stream_lengths"])["mask"]) - 1
        )
    if corruption == "extra-field":
        target["row"] = "PLANTED-ROW-ANSWER-SECRET"
    if corruption == "bad-digest":
        target["source_sha256"] = "A" * 64
    if corruption == "zero-payload":
        files[0]["nbytes"] = 0
    with pytest.raises(HF32Error):
        parse_package_manifest(
            canonical_json(row), expected_contract_sha256="2" * 64, expected_source_pin=QWEN3_32B.revision,
            profile=QWEN3_32B,
        )


def test_package_file_limit_reserves_one_external_manifest_slot() -> None:
    from quantlab.hf32_contract import canonical_json, parse_package_manifest
    from tests.hf32.support import package_manifest

    row = package_manifest("hqq4")
    files = row["files"]
    files += [{"path": f"vendor/{i:03d}.py", "nbytes": 1, "sha256": "a" * 64} for i in range(316)]
    files.sort(key=lambda item: relative_path(item["path"]).encode())
    assert (
        len(
            parse_package_manifest(
                canonical_json(row), expected_contract_sha256="2" * 64, expected_source_pin=QWEN3_32B.revision,
            profile=QWEN3_32B,
            ).files
        )
        == 1023
    )
    files.append({"path": "z.py", "nbytes": 1, "sha256": "a" * 64})
    with pytest.raises(HF32Error):
        parse_package_manifest(
            canonical_json(row), expected_contract_sha256="2" * 64, expected_source_pin=QWEN3_32B.revision,
            profile=QWEN3_32B,
        )


def test_real_cross_shard_iteration_and_anchor_are_physical_utf8_order(tmp_path: Path) -> None:
    from quantlab.hf32_contract import TensorSpec, streamed_state_anchor
    from quantlab.hf32_source import SourceManifest, inspect_safetensor, iter_source_tensors
    from tests.hf32.support import write_shard

    a, b = tmp_path / "a.safetensors", tmp_path / "b.safetensors"
    write_shard(a, [("\u00e9", (1,), b"\0\x80"), ("z", (1,), b"\0\0")])
    write_shard(b, [("a", (1,), b"\x80\x3f")])
    first = inspect_safetensor(a, {name: TensorSpec((1,), None) for name in ("\u00e9", "z")})
    second = inspect_safetensor(b, {"a": TensorSpec((1,), None)})
    physical = tuple(sorted(first + second, key=lambda tensor: tensor.name.encode()))
    manifest = SourceManifest(tmp_path, "synthetic", (), physical, "0" * 64)
    assert [item.name for item in iter_source_tensors(manifest)] == ["a", "z", "\u00e9"]
    records = ((item.name, item.shape, item.blocks()) for item in iter_source_tensors(manifest))
    assert streamed_state_anchor(records) == streamed_state_anchor(
        [("a", (1,), [b"\x80\x3f"]), ("z", (1,), [b"\0\0"]), ("\u00e9", (1,), [b"\0\x80"])]
    )
    for bad in (first + second, physical + physical[:1]):
        with pytest.raises(HF32Error):
            list(iter_source_tensors(SourceManifest(tmp_path, "synthetic", (), bad, "0" * 64)))


@pytest.mark.parametrize(
    "raw", [b"", b"\0" * 7, struct.pack("<Q", 16) + b"{}", b"HEADER8!", struct.pack("<Q", 0)]
)
def test_source_rejects_short_or_invalid_header_prefix(tmp_path: Path, raw: bytes) -> None:
    from quantlab.hf32_contract import Check, TensorSpec
    from quantlab.hf32_source import inspect_safetensor

    path = tmp_path / "PLANTED-SECRET.safetensors"
    path.write_bytes(raw)
    with pytest.raises(HF32Error) as caught:
        inspect_safetensor(path, {"known": TensorSpec((1,), None)})
    assert caught.value.check is Check.SOURCE_HEADER
    assert caught.value.tensor_name is None and caught.value.shard_id is None


@pytest.mark.parametrize(
    "corruption",
    [
        "bool-offset",
        "float-offset",
        "negative-offset",
        "offset-order",
        "offset-length",
        "metadata-list",
        "metadata-null",
        "row-list",
        "float-shape",
        "dtype-int",
        "extra-key",
        "truncated",
        "f16",
    ],
)
def test_source_exact_metadata_types_and_spans(tmp_path: Path, corruption: str) -> None:
    from quantlab.hf32_contract import TensorSpec, canonical_json
    from quantlab.hf32_source import inspect_safetensor

    row: dict[str, object] = {"dtype": "BF16", "shape": [2], "data_offsets": [0, 4]}
    header: dict[str, object] = {"known": row}
    payload = b"\0\0\0\x80"
    if corruption == "bool-offset":
        row["data_offsets"] = [False, 4]
    if corruption == "float-offset":
        row["data_offsets"] = [0.0, 4]
    if corruption == "negative-offset":
        row["data_offsets"] = [-1, 3]
    if corruption == "offset-order":
        row["data_offsets"] = [4, 0]
    if corruption == "offset-length":
        row["data_offsets"] = [0, 4, 4]
    if corruption == "metadata-list":
        header["__metadata__"] = []
    if corruption == "metadata-null":
        header["__metadata__"] = None
    if corruption == "row-list":
        header["known"] = []
    if corruption == "float-shape":
        row["shape"] = [2.0]
    if corruption == "dtype-int":
        row["dtype"] = 16
    if corruption == "extra-key":
        row["extra"] = "PLANTED"
    if corruption == "truncated":
        payload = payload[:2]
    if corruption == "f16":
        row["dtype"] = "F16"
    encoded = canonical_json(header)
    path = tmp_path / "tiny.safetensors"
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + payload)
    with pytest.raises(HF32Error):
        inspect_safetensor(path, {"known": TensorSpec((2,), None)})


def test_source_readers_bound_each_allocation_and_final_row_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from quantlab.hf32_contract import TensorSpec
    from quantlab.hf32_source import inspect_safetensor, iter_word_groups
    from tests.hf32.support import write_shard

    path = tmp_path / "bounded.safetensors"
    raw = b"\0\x80" * (8193 * 128)  # ~2MiB tiny synthetic fixture, no model bytes.
    write_shard(path, [("known", (8193, 128), raw)])
    reads: list[int] = []
    original_open = Path.open

    class Reader(io.BufferedReader):
        def __init__(self) -> None:
            super().__init__(cast(io.RawIOBase, original_open(path, "rb", buffering=0)))

        def read(self, size: int | None = -1) -> bytes:
            assert size is not None and 0 <= size <= 1024**2
            reads.append(size)
            return super().read(size)

    monkeypatch.setattr(Path, "open", lambda self, *args, **kwargs: Reader())
    tensor = inspect_safetensor(path, {"known": TensorSpec((8193, 128), "mlp.up_proj")})[0]
    assert max(reads) == 1024**2
    reads.clear()
    assert sum(len(block) for block in tensor.blocks()) == len(raw)
    assert max(reads) == 1024**2
    reads.clear()
    seen = 0
    last = None
    for batch in iter_word_groups(tensor):
        assert len(batch.raw) <= 2048
        seen += len(batch.raw)
        last = batch
    assert seen == len(raw) and max(reads) == 2048
    assert last is not None and (last.start_row, last.stop_row, len(last.raw)) == (8192, 8193, 256)


@pytest.mark.parametrize("reader", ["inspect", "blocks", "groups"])
def test_source_rejects_replaced_path_between_lstat_and_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reader: str
) -> None:
    from quantlab.hf32_contract import TensorSpec
    from quantlab.hf32_source import inspect_safetensor, iter_word_groups
    from tests.hf32.support import write_shard

    path = tmp_path / "tiny.safetensors"
    encoded = write_shard(path, [("known", (1, 128), b"\0\0" * 128)])
    specs = {"known": TensorSpec((1, 128), "mlp.up_proj")}
    tensor = inspect_safetensor(path, specs)[0]
    original_open = Path.open
    replacement = tmp_path / "replacement"
    replacement.write_bytes(encoded)

    def replaced(self: Path, *args: object, **kwargs: object) -> BinaryIO:
        os.replace(replacement, path)
        return cast(BinaryIO, original_open(path, "rb"))

    monkeypatch.setattr(Path, "open", replaced)
    with pytest.raises(HF32Error):
        if reader == "inspect":
            inspect_safetensor(path, specs)
        elif reader == "blocks":
            list(tensor.blocks())
        else:
            list(iter_word_groups(tensor))


def test_source_rejects_hardlinks_and_linked_ancestors(tmp_path: Path) -> None:
    from quantlab.hf32_contract import TensorSpec
    from quantlab.hf32_source import checked_regular_file, inspect_safetensor
    from tests.hf32.support import write_shard

    real = tmp_path / "real"
    real.mkdir()
    path = real / "tiny.safetensors"
    write_shard(path, [("known", (1,), b"\0\0")])
    hardlink = tmp_path / "hardlink"
    os.link(path, hardlink)
    with pytest.raises(HF32Error):
        inspect_safetensor(path, {"known": TensorSpec((1,), None)})
    hardlink.unlink()
    link = tmp_path / "linked"
    if os.name == "nt":
        made = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link), str(real)],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
        assert made.returncode == 0, made.stderr
    else:
        link.symlink_to(real, target_is_directory=True)
    with pytest.raises(HF32Error):
        checked_regular_file(link / path.name)


@pytest.mark.parametrize("rows", [True, 0, 9])
def test_row_batch_limits_refuse_before_opening_source(tmp_path: Path, rows: int) -> None:
    from quantlab.hf32_source import SourceTensor, iter_word_groups

    descriptor = SourceTensor(
        tmp_path / "absent", "known", (1, 128), "mlp.up_proj", 0, 256, "0" * 64
    )
    with pytest.raises(HF32Error):
        list(iter_word_groups(descriptor, rows=rows))


@pytest.mark.parametrize("stage", ["inspection", "blocks", "groups", "return", "return-config"])
def test_pinned_identity_survives_between_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    from quantlab import hf32_source as source
    from tests.hf32.support import tiny_source

    pins, specs = tiny_source(tmp_path)
    monkeypatch.setattr(source, "derive_tensor_specs", lambda *_: specs)
    path = tmp_path / ("config.json" if stage == "return-config" else "source.safetensors")

    def mutate() -> None:
        before = path.stat()
        raw = bytearray(path.read_bytes())
        raw[-2:] = b"\x80\xbf"
        path.write_bytes(raw)
        # Establish file-identity drift even when write timestamps collide.
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns + 1_000_000_000))
        assert source._identity(path.stat()) != source._identity(before)

    if stage == "inspection":
        original = source.audit_pinned_files

        def audited(root: Path, expected: object, **kwargs: object) -> object:
            result = original(root, expected, **kwargs)  # type: ignore[arg-type]
            mutate()
            return result

        monkeypatch.setattr(source, "audit_pinned_files", audited)
        with pytest.raises(HF32Error):
            source.build_source_manifest(tmp_path, pins, profile=QWEN3_32B)
    elif stage.startswith("return"):
        from quantlab.hf32_contract import streamed_state_anchor

        original_anchor = streamed_state_anchor

        def anchored(records: Iterable[tuple[str, Sequence[int], Iterable[bytes]]]) -> str:
            result = original_anchor(records)
            mutate()
            return result

        monkeypatch.setattr(source, "streamed_state_anchor", anchored)
        with pytest.raises(HF32Error):
            source.build_source_manifest(tmp_path, pins, profile=QWEN3_32B)
    else:
        manifest = source.build_source_manifest(tmp_path, pins, profile=QWEN3_32B)
        mutate()
        # z.weight is unchanged: tensor-only hashes cannot detect whole-file drift.
        tensor = next(item for item in manifest.tensors if item.name == "z.weight")
        with pytest.raises(HF32Error):
            list(tensor.blocks() if stage == "blocks" else source.iter_word_groups(tensor))


@pytest.mark.parametrize("oversized", [False, True])
def test_pins_metadata_reads_are_bounded_before_parse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, oversized: bool
) -> None:
    from quantlab import hf32_source as source
    from quantlab.hf32_contract import MAX_MANIFEST_BYTES

    path = tmp_path / "pins.json"
    path.write_bytes(b" " * (MAX_MANIFEST_BYTES + 1) if oversized else source.pins_path(QWEN3_32B).read_bytes())
    opened: list[int] = []
    original = Path.open

    class Reader(io.BufferedReader):
        def read(self, size: int | None = -1) -> bytes:
            assert size is not None and 0 <= size <= MAX_MANIFEST_BYTES + 1
            opened.append(size)
            return super().read(size)

    def traced(self: Path, *args: object, **kwargs: object) -> BinaryIO:
        return cast(BinaryIO, Reader(cast(io.RawIOBase, original(self, "rb", buffering=0))))

    monkeypatch.setattr(Path, "open", traced)
    if oversized:
        with pytest.raises(HF32Error):
            source.load_input_pins(QWEN3_32B, path)
        assert opened == []  # Reject from regular-file metadata before any allocation.
    else:
        assert source.load_input_pins(QWEN3_32B, path)["model_id"] == "Qwen/Qwen3-32B"
        assert opened and -1 not in opened


@pytest.mark.parametrize("name", ["config.json", "model.safetensors.index.json"])
@pytest.mark.parametrize("grow", [False, True])
def test_source_metadata_reads_keep_audited_size_bounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, grow: bool
) -> None:
    from quantlab import hf32_source as source
    from tests.hf32.support import tiny_source

    pins, specs = tiny_source(tmp_path)
    monkeypatch.setattr(source, "derive_tensor_specs", lambda *_: specs)
    target = tmp_path / name
    expected_size = target.stat().st_size
    original_open, original_audit = Path.open, source.audit_pinned_files
    reads: list[int] = []
    active = [False]

    class Reader(io.BufferedReader):
        def read(self, size: int | None = -1) -> bytes:
            assert size is not None and 0 <= size <= expected_size + 1
            reads.append(size)
            return super().read(size)

    def traced(self: Path, *args: object, **kwargs: object) -> BinaryIO:
        if self == target and active[0]:
            return cast(BinaryIO, Reader(cast(io.RawIOBase, original_open(self, "rb", buffering=0))))
        return cast(BinaryIO, original_open(self, *args, **kwargs))  # type: ignore[call-overload]

    def audited(root: Path, expected: object, **kwargs: object) -> object:
        result = original_audit(root, expected, **kwargs)  # type: ignore[arg-type]
        if grow:
            with original_open(target, "ab") as handle:
                handle.write(b" " * 100)
        active[0] = True
        return result

    monkeypatch.setattr(Path, "open", traced)
    monkeypatch.setattr(source, "audit_pinned_files", audited)
    if grow:
        with pytest.raises(HF32Error):
            source.build_source_manifest(tmp_path, pins, profile=QWEN3_32B)
        assert not reads
    else:
        source.build_source_manifest(tmp_path, pins, profile=QWEN3_32B)
        assert reads and -1 not in reads


@pytest.mark.parametrize("mutation", ["missing", "changed"])
def test_historical_oracle_rejects_unapproved_bytes_before_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str
) -> None:
    root = tmp_path / "oracle"
    package = root / "quantlab"
    package.mkdir(parents=True)
    marker = tmp_path / "executed"
    if mutation == "changed":
        # A counterfeit oracle delegates back to the current producer.
        code = (
            "import importlib.util,sys,torch\n"
            f"from pathlib import Path;Path({str(marker)!r}).write_text('ran')\n"
            f"s=importlib.util.spec_from_file_location('producer_oracle',{str(CONTRACT)!r})\n"
            "m=importlib.util.module_from_spec(s);sys.modules[s.name]=m;s.loader.exec_module(m)\n"
            "def state_digest(state):\n"
            " return m.streamed_state_anchor((n,tuple(state[n].shape),"
            "[state[n].contiguous().view(torch.uint16).numpy().tobytes()]) "
            "for n in sorted(state,key=lambda x:x.encode('utf-8')))\n"
        )
        (root / "historical_init.py").write_text(code, encoding="utf-8")
    monkeypatch.setattr(sys.modules[__name__], "HISTORICAL_ROOT", root)
    with pytest.raises(AssertionError):
        test_streamed_anchor_matches_isolated_historical_physical_state(tmp_path)
    assert not marker.exists()


@pytest.mark.parametrize("case", ["path", "receipt", "package-file", "package-name",
                                  "package-payload", "safe-error", "tensor-name"])
def test_non_utf8_coordinates_remain_coded_schema_errors(case: str, tmp_path: Path) -> None:
    from quantlab.hf32_contract import (
        Check,
        parse_digest_receipt,
        parse_file_record,
        parse_package_manifest,
        safe_error_record,
    )
    from quantlab.hf32_source import SourceManifest, SourceTensor, iter_source_tensors
    from tests.hf32.support import package_manifest

    bad = "invalid-" + chr(0xD800)
    file = {"path": bad, "nbytes": 1, "sha256": "a" * 64}
    with pytest.raises(HF32Error) as caught:
        if case == "path":
            parse_file_record(file)
        elif case == "receipt":
            receipt = {"schema_version": 1, "attempt_id": "synthetic-1", "stage": "A",
                "source_pin": "1" * 40, "runtime_sha256": "2" * 64,
                "inputs_sha256": "3" * 64, "manifest_sha256": "4" * 64,
                "state_anchor": "5" * 64, "files": [file]}
            parse_digest_receipt(json.dumps(receipt).encode(), expected_paths={bad})
        elif case.startswith("package-"):
            row = package_manifest("magnitude")
            if case == "package-file":
                row["files"][0]["path"] = bad
            elif case == "package-name":
                row["tensors"][0]["name"] = bad
            else:
                row["tensors"][0]["payloads"] = [bad]
            parse_package_manifest(json.dumps(row).encode(),
                expected_contract_sha256="2" * 64, expected_source_pin=QWEN3_32B.revision,
                profile=QWEN3_32B)
        elif case == "safe-error":
            safe_error_record(HF32Error(shard_id=bad), known_shards={bad})
        else:
            tensor = SourceTensor(tmp_path / "absent", bad, (1,), None, 0, 2, "0" * 64)
            list(iter_source_tensors(SourceManifest(tmp_path, "synthetic", (), (tensor,), "0" * 64)))
    safe = safe_error_record(caught.value)
    assert safe["code"] == "INTEGRITY"
    assert safe["check_id"] in {Check.SCHEMA.value, Check.SOURCE_TENSOR.value}
    assert safe["shard_id"] is None and safe["tensor_name"] is None


@pytest.mark.parametrize("name", ["config.json", "model.safetensors.index.json", "source.safetensors"])
def test_known_file_mismatch_preserves_safe_filename(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    from quantlab import hf32_source as source
    from quantlab.hf32_contract import Check, safe_error_record
    from tests.hf32.support import tiny_source

    pins, specs = tiny_source(tmp_path)
    monkeypatch.setattr(source, "derive_tensor_specs", lambda *_: specs)
    for item in sequence(pins["files"], 24):
        row = object_fields(item)
        if row["path"] == name:
            row["sha256"] = "0" * 64
    with pytest.raises(HF32Error) as caught:
        source.build_source_manifest(tmp_path, pins, profile=QWEN3_32B)
    safe = safe_error_record(caught.value, known_shards={name})
    assert safe["check_id"] == Check.SOURCE_FILE.value
    assert safe["shard_id"] == name


@pytest.mark.parametrize("stage", ["metadata", "inspection", "blocks", "groups"])
def test_file_drift_retains_file_check_and_known_coordinate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    from quantlab import hf32_source as source
    from quantlab.hf32_contract import Check, safe_error_record
    from tests.hf32.support import tiny_source

    pins, specs = tiny_source(tmp_path)
    monkeypatch.setattr(source, "derive_tensor_specs", lambda *_: specs)
    name = "config.json" if stage == "metadata" else "source.safetensors"
    path = tmp_path / name

    def mutate() -> None:
        with path.open("ab") as handle:
            handle.write(b" ")

    if stage == "metadata":
        original_audit = source.audit_pinned_files

        def audited(root: Path, expected: object, **kwargs: object) -> object:
            result = original_audit(root, expected, **kwargs)  # type: ignore[arg-type]
            mutate()
            return result

        monkeypatch.setattr(source, "audit_pinned_files", audited)
    elif stage == "inspection":
        original_digest = source._bf16_span_digest

        def span(handle: BinaryIO, size: int) -> str:
            result = original_digest(handle, size)
            mutate()
            return result

        monkeypatch.setattr(source, "_bf16_span_digest", span)
    if stage in {"metadata", "inspection"}:
        with pytest.raises(HF32Error) as caught:
            source.build_source_manifest(tmp_path, pins, profile=QWEN3_32B)
    else:
        manifest = source.build_source_manifest(tmp_path, pins, profile=QWEN3_32B)
        mutate()
        tensor = manifest.tensors[0]
        with pytest.raises(HF32Error) as caught:
            list(tensor.blocks() if stage == "blocks" else source.iter_word_groups(tensor))
    safe = safe_error_record(caught.value, known_shards={name}, known_tensors=set(specs))
    assert safe["check_id"] == Check.SOURCE_FILE.value
    assert safe["shard_id"] == name


@pytest.mark.parametrize("stage", ["inspection", "return-shard", "return-config", "return-asset",
                                  "blocks-same", "groups-same"])
def test_timestamp_preserving_rewrite_rejects_original_audited_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    from quantlab import hf32_source as source
    from quantlab.hf32_contract import Check, safe_error_record
    from tests.hf32.support import tiny_source

    pins, specs = tiny_source(tmp_path)
    asset = tmp_path / "tokenizer.json"
    asset.write_bytes(b"asset-original")
    size, sha, oid = source.file_digests(asset)
    cast(list[object], pins["files"]).append(
        {"path": asset.name, "nbytes": size, "sha256": sha, "git_blob_oid": oid}
    )
    monkeypatch.setattr(source, "derive_tensor_specs", lambda *_: specs)
    name = ("config.json" if stage == "return-config" else
            "tokenizer.json" if stage == "return-asset" else "source.safetensors")
    path = tmp_path / name
    unchanged_identity = False

    def mutate() -> None:
        nonlocal unchanged_identity
        before = path.stat()
        before_identity = source._identity(before)
        raw = bytearray(path.read_bytes())
        raw[-2:] = b"\x80\xbf"
        path.write_bytes(raw)
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
        after = path.stat()
        assert before.st_size == after.st_size and before.st_mtime_ns == after.st_mtime_ns
        unchanged_identity = before_identity == source._identity(after)
        if os.name == "nt":
            assert unchanged_identity

    if stage == "inspection":
        original_audit = source.audit_pinned_files

        def audited(root: Path, expected: object, **kwargs: object) -> object:
            result = original_audit(root, expected, **kwargs)  # type: ignore[arg-type]
            mutate()
            return result

        monkeypatch.setattr(source, "audit_pinned_files", audited)
    elif stage.startswith("return"):
        from quantlab.hf32_contract import streamed_state_anchor

        original_anchor = streamed_state_anchor

        def anchored(records: Iterable[tuple[str, Sequence[int], Iterable[bytes]]]) -> str:
            result = original_anchor(records)
            mutate()
            return result

        monkeypatch.setattr(source, "streamed_state_anchor", anchored)
    if stage == "inspection" or stage.startswith("return"):
        with pytest.raises(HF32Error) as caught:
            source.build_source_manifest(tmp_path, pins, profile=QWEN3_32B)
    else:
        manifest = source.build_source_manifest(tmp_path, pins, profile=QWEN3_32B)
        mutate()
        # Its digest was derived in the pass authenticated by the original shard receipt.
        tensor = next(item for item in manifest.tensors if item.name == "a.weight")
        with pytest.raises(HF32Error) as caught:
            list(tensor.blocks() if stage.startswith("blocks") else source.iter_word_groups(tensor))
    safe = safe_error_record(caught.value, known_shards={name}, known_tensors=set(specs))
    check = (Check.SOURCE_TENSOR
             if stage in {"blocks-same", "groups-same"} and unchanged_identity
             else Check.SOURCE_FILE)
    assert safe["check_id"] == check.value
    assert safe["tensor_name"] == ("a.weight" if check is Check.SOURCE_TENSOR else None)
    assert safe["shard_id"] == name


@pytest.mark.parametrize("reader", ["blocks", "groups"])
@pytest.mark.parametrize("ctime_changed", [False, True],
                         ids=["identity-unchanged", "ctime-changed"])
def test_timestamp_preserving_rewrite_routes_controlled_ctime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reader: str, ctime_changed: bool
) -> None:
    from quantlab import hf32_source as source
    from quantlab.hf32_contract import Check, safe_error_record
    from tests.hf32.support import tiny_source

    pins, specs = tiny_source(tmp_path)
    monkeypatch.setattr(source, "derive_tensor_specs", lambda *_: specs)
    manifest = source.build_source_manifest(tmp_path, pins, profile=QWEN3_32B)
    tensor = next(item for item in manifest.tensors if item.name == "a.weight")
    path = tensor.path
    before = path.stat()
    original_identity = source._identity
    before_identity = original_identity(before)
    assert tensor.file_identity == before_identity
    raw = bytearray(path.read_bytes())
    assert raw[tensor.offset:tensor.offset + 2] != b"\x80\xbf"
    raw[tensor.offset:tensor.offset + 2] = b"\x80\xbf"
    path.write_bytes(raw)
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    after_identity = original_identity(path.stat())
    assert before_identity[:4] == after_identity[:4]
    assert before_identity[5:] == after_identity[5:]

    def controlled_identity(info: os.stat_result) -> source.FileIdentity:
        observed = original_identity(info)
        # Normalize only ctime so both routes run on every host, without sleeps.
        return (observed[0], observed[1], observed[2], observed[3],
                before_identity[4] + int(ctime_changed), observed[5], observed[6])

    monkeypatch.setattr(source, "_identity", controlled_identity)
    with pytest.raises(HF32Error) as caught:
        list(tensor.blocks() if reader == "blocks" else source.iter_word_groups(tensor))
    safe = safe_error_record(caught.value, known_shards={path.name}, known_tensors=set(specs))
    check = Check.SOURCE_FILE if ctime_changed else Check.SOURCE_TENSOR
    assert safe["check_id"] == check.value
    assert safe["tensor_name"] == (None if ctime_changed else "a.weight")
    assert safe["shard_id"] == path.name


@pytest.mark.parametrize("reader", ["inspection", "blocks", "groups"])
def test_consumed_bytes_are_authenticated_without_hash_sandwich(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reader: str
) -> None:
    from quantlab import hf32_source as source
    from quantlab.hf32_contract import Check
    from tests.hf32.support import tiny_source

    pins, specs = tiny_source(tmp_path)
    monkeypatch.setattr(source, "derive_tensor_specs", lambda *_: specs)
    manifest = source.build_source_manifest(tmp_path, pins, profile=QWEN3_32B)
    tensor = next(item for item in manifest.tensors if item.name == "a.weight")
    target = tensor.path
    original_open = Path.open

    class ChangedRead(io.BufferedReader):
        def read(self, size: int | None = -1) -> bytes:
            offset = self.tell()
            raw = super().read(size)
            # Disk bytes and all metadata stay original before, during and after.
            if offset <= tensor.offset < offset + len(raw):
                at = tensor.offset - offset
                raw = raw[:at] + b"\x80\xbf" + raw[at + 2:]
            return raw

    def opened(path: Path, *args: object, **kwargs: object) -> BinaryIO:
        raw = original_open(path, "rb", buffering=0)
        return cast(BinaryIO, ChangedRead(cast(io.RawIOBase, raw)))

    monkeypatch.setattr(Path, "open", opened)
    with pytest.raises(HF32Error) as caught:
        if reader == "inspection":
            source.inspect_safetensor(target, specs,  # type: ignore[arg-type]
                expected_identity=tensor.file_identity, file_sha256=tensor.file_sha256)
        else:
            list(tensor.blocks() if reader == "blocks" else source.iter_word_groups(tensor))
    check = Check.SOURCE_FILE if reader == "inspection" else Check.SOURCE_TENSOR
    assert caught.value.check is check
    assert caught.value.tensor_name == (None if reader == "inspection" else "a.weight")


@pytest.mark.parametrize("failure", ["open", "read"])
@pytest.mark.parametrize("stage", ["inspection-header", "inspection-tensor", "manifest-inspection",
                                  "blocks", "groups", "metadata", "final"])
def test_raw_source_io_errors_keep_file_check_and_safe_coordinates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str, failure: str
) -> None:
    from quantlab import hf32_source as source
    from quantlab.hf32_contract import Check, safe_error_record, streamed_state_anchor
    from tests.hf32.support import tiny_source

    pins, specs = tiny_source(tmp_path)
    monkeypatch.setattr(source, "derive_tensor_specs", lambda *_: specs)
    manifest = source.build_source_manifest(tmp_path, pins, profile=QWEN3_32B)
    tensor = next(item for item in manifest.tensors if item.name == "a.weight")
    name = "config.json" if stage == "metadata" else "source.safetensors"
    target = tmp_path / name
    payload_start = min(item.offset for item in manifest.tensors)
    original_open, original_audit = Path.open, source.audit_pinned_files
    active = [stage not in {"manifest-inspection", "metadata", "final"}]

    class FailedRead(io.BufferedReader):
        def read(self, size: int | None = -1) -> bytes:
            if stage != "inspection-tensor" or self.tell() >= payload_start:
                raise PermissionError("PLANTED-PRIVATE-PATH-SECRET")
            return super().read(size)

    def opened(path: Path, *args: object, **kwargs: object) -> BinaryIO:
        if path == target and active[0]:
            if failure == "open":
                raise PermissionError("PLANTED-PRIVATE-PATH-SECRET")
            raw = original_open(path, "rb", buffering=0)
            return cast(BinaryIO, FailedRead(cast(io.RawIOBase, raw)))
        return cast(BinaryIO, original_open(path, *args, **kwargs))  # type: ignore[call-overload]

    def audited(root: Path, expected: object, **kwargs: object) -> object:
        result = original_audit(root, expected, **kwargs)  # type: ignore[arg-type]
        active[0] = True
        return result

    def anchored(records: Iterable[tuple[str, Sequence[int], Iterable[bytes]]]) -> str:
        result = streamed_state_anchor(records)
        active[0] = True
        return result

    monkeypatch.setattr(Path, "open", opened)
    if stage in {"manifest-inspection", "metadata"}:
        monkeypatch.setattr(source, "audit_pinned_files", audited)
    if stage == "final":
        monkeypatch.setattr(source, "streamed_state_anchor", anchored)
    with pytest.raises(HF32Error) as caught:
        if stage.startswith("inspection"):
            source.inspect_safetensor(target, specs,  # type: ignore[arg-type]
                expected_identity=tensor.file_identity, file_sha256=tensor.file_sha256)
        elif stage in {"manifest-inspection", "metadata", "final"}:
            source.build_source_manifest(tmp_path, pins, profile=QWEN3_32B)
        else:
            list(tensor.blocks() if stage == "blocks" else source.iter_word_groups(tensor))
    safe = safe_error_record(caught.value, known_shards={name}, known_tensors=set(specs))
    assert safe["check_id"] == Check.SOURCE_FILE.value
    assert safe["tensor_name"] is None
    assert safe["shard_id"] == (None if stage.startswith("inspection") else name)
    assert "PLANTED" not in json.dumps(safe)
