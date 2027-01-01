"""cloud32-v2 P3: the HQQ8 arm (``nbits=8``) beside HQQ4.

PLAN.md P3 and decision log "HQQ8": the frozen HQQ preset with ``nbits=8`` and the
``8bit_u8`` packing (``numel`` bytes) next to ``4bit_u8`` (``numel // 2`` bytes). These tests
cover the HQQ8 correctness on one real Qwen3-0.6B projection tensor, the package round trip,
the bits per target weight from package bytes, the stream-length and bounds fixtures at both
widths and the label-mismatch fixtures. The golden HQQ4 equality and the preset-equality test
are in ``test_hqq.py``.

Device-bound tests take ``require_a4500``: in the gate run (``CLOUDRUN_REQUIRE_A4500=1``) a
missing RTX A4500 fails them; elsewhere they skip. The real tensor is read through
``QUANTLAB_ARTIFACTS_ROOT`` (default ``<repo>/artifacts``); that test skips only when the root
is absent. Every refusal asserts the exact exception type, message, code and check.
"""

from __future__ import annotations

import ast
import dataclasses
import hashlib
import json
import math
import os
import shutil
from collections.abc import Callable, Iterator
from fractions import Fraction
from functools import partial
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from quantlab import hf32_contract, hf32_hqq, hf32_hqq_decoder, hf32_source
from quantlab.hf32_contract import (
    HQQ_NBITS,
    MAX_TARGET_PAYLOAD_BYTES,
    PACKAGE_FORMATS,
    QWEN3_32B,
    Arm,
    Check,
    ErrorCode,
    HF32Error,
    TensorSpec,
    canonical_json,
    qwen32_tensor_specs,
)
from quantlab.hf32_source import SourceManifest, SourceTensor
from scripts import build_golden_hqq4 as GH
from tests.hf32.support import SyntheticProfile, source_profile, write_shard
from tests.hf32.test_hqq import (
    FREEZE_SHA256,
    bits,
    check_a4500,
    check_native_case,
    check_native_refusal,
    dependency_files,
    dependency_root,
    gate_run,
    golden_cases,
    golden_hqq4,
    golden_rows,
)

REPO = Path(__file__).resolve().parents[2]
ARTIFACTS = Path(os.environ.get("QUANTLAB_ARTIFACTS_ROOT") or REPO / "artifacts")
MODEL_FILE = ARTIFACTS / "original" / "model.safetensors"
# One real 0.6B projection tensor. Its source SHA-256 is the per-tensor value in the archived
# HQQ4 manifest artifacts/runs/comparison-20261015-02/packages/hqq4/manifest.json
# (sha256 7c257eed...), which also records the Windows HQQ4 decoded digest (reported only).
REAL_TENSOR = "model.layers.0.self_attn.k_proj.weight"
REAL_TENSOR_SHA256 = "68dd761a149b0ff707ad0c1ac6d61dfed75d6fedfbbdbfedde4889f5ca0706f4"
ARCHIVED_HQQ4_DECODED_SHA256 = "8b4fe5d37b672de54813db58317c9d54abbe25bfd2d19dcc5ee70826aae5bdb9"
# The HQQ4 decoded digest of that tensor that P3 measured in WSL on the RTX A4500 (RU-A review 1,
# F16): scratchpad/P3/gate-final-wsl.txt line 366 prints "hqq4 decoded digest equals the archived
# Windows digest: True" for the WSL gate run at ac845ec, so the WSL value is the archived value
# above (P3 saw the same on Windows, scratchpad/P3/step3-dev-win.txt line 7). It is asserted; the
# comparison with the archive stays a report line (PLAN.md, one HQQ digest policy).
WSL_A4500_HQQ4_DECODED_SHA256 = "8b4fe5d37b672de54813db58317c9d54abbe25bfd2d19dcc5ee70826aae5bdb9"
WIDTHS = (4, 8)
DecoderError = hf32_hqq_decoder.C.HF32Error


@pytest.fixture
def require_a4500() -> str:
    """``test_hqq.require_a4500``: the gate run fails without the RTX A4500, others skip."""
    return check_a4500()


def refused(call: Callable[[], object], error_type: type[Exception], code: ErrorCode,
            check: Check) -> None:
    """Run ``call``; require exactly ``error_type`` with this message, code and check.

    The decoder raises the HF32Error class of its own hash-loaded contract copy.
    """
    with pytest.raises(error_type) as caught:
        call()
    error = caught.value
    assert type(error) is error_type
    assert str(error) == code.value
    detail = cast(Any, error)
    assert (detail.code.value, detail.check.value) == (code.value, check.value)


def analytic_bits(nbits: int) -> Fraction:
    """Bits per target weight of HQQ at ``nbits``: the codes plus one FP16 scale and one FP16
    zero per 128-weight group, ``nbits + 2 * 16 / 128``."""
    return Fraction(nbits) + Fraction(2 * 16, 128)


def metadata(nbits: int, shape: tuple[int, int] = (4, 128), **changes: object) -> dict[str, Any]:
    return {
        "nbits": nbits,
        "group_size": 128,
        "shape": list(shape),
        "scale": "float16",
        "zero": "float16",
        "axis": 1,
        "packing": hf32_hqq_decoder.PACKING[nbits],
        "unpack_view_dtype": "uint8",
        "view_as_float": False,
        "compute_dtype": "float32",
    } | changes


def arrays(rows: int, groups: int) -> dict[str, torch.Tensor]:
    return {
        "packed": torch.zeros((rows, 128), dtype=torch.uint8),
        "scale": torch.ones((groups, 1), dtype=torch.float16),
        "zero": torch.zeros((groups, 1), dtype=torch.float16),
    }


# --- constants and the nbits argument -------------------------------------------------------


@pytest.mark.requires_real
def test_packing_names_follow_the_contract_and_the_vendored_hqq() -> None:
    assert hf32_hqq_decoder.PACKING == {4: "4bit_u8", 8: "8bit_u8"}
    assert set(hf32_hqq_decoder.PACKING) == set(HQQ_NBITS.values())
    assert {hf32_hqq.hqq_arm(nbits) for nbits in WIDTHS} == {Arm.HQQ4, Arm.HQQ8}
    assert [PACKAGE_FORMATS[hf32_hqq.hqq_arm(n)] for n in WIDTHS] == [
        "cloud32-hqq4-v1", "cloud32-hqq8-v1"
    ]
    with hf32_hqq.native_runtime(dependency_root(), dependency_files()) as native:
        table = native.Quantizer.bit_to_packing
        assert {nbits: table[nbits] for nbits in WIDTHS} == hf32_hqq_decoder.PACKING
        assert native.Quantizer.unpack_view_dtype["8bit_u8"] is torch.uint8
    assert [hf32_hqq_decoder.packed_count(1024, nbits) for nbits in WIDTHS] == [512, 1024]
    # The decoder takes the width from the manifest arm; a non-HQQ arm is refused.
    arms = hf32_hqq_decoder.C.Arm
    for arm, nbits in ((arms.HQQ4, 4), (arms.HQQ8, 8)):
        assert hf32_hqq_decoder.manifest_nbits(cast(Any, dataclasses.make_dataclass(
            "Labelled", ["arm"])(arm))) == nbits
    for arm in (arms.ORIGINAL, arms.MAGNITUDE):
        labelled = cast(Any, dataclasses.make_dataclass("Labelled", ["arm"])(arm))
        refused(partial(hf32_hqq_decoder.manifest_nbits, labelled),
                DecoderError, ErrorCode.INTEGRITY, Check.PACKAGE)


@pytest.mark.parametrize("nbits", [3, 2, 16, 0, True, 8.0, "8", None])
def test_unsupported_bit_width_is_refused_before_any_work(
    tmp_path: Path, nbits: Any
) -> None:
    config = (HF32Error, ErrorCode.CONFIG, Check.PAYLOAD)
    tensor = torch.zeros((2, 128), dtype=torch.bfloat16)
    refused(lambda: hf32_hqq.hqq_arm(nbits), *config)
    refused(lambda: hf32_hqq.target_payload_bound(256, nbits), *config)
    refused(lambda: hf32_hqq.native_quantize(tensor, tmp_path / "absent", (), nbits=nbits),
            *config)
    refused(lambda: hf32_hqq.package_bounds(qwen32_tensor_specs(), 73, nbits=nbits), *config)
    descriptor = SourceTensor(tmp_path / "absent", "a.weight", (2, 128), "mlp.up_proj", 0, 512,
                              "a" * 64)
    refused(lambda: hf32_hqq.read_target(descriptor, nbits=nbits), *config)
    source = SourceManifest(tmp_path / "source", "1" * 40, (), (), "2" * 64)
    refused(lambda: hf32_hqq.encode_hqq(
        source, tmp_path / "package", tmp_path / "deps", dependency_files=(),
        source_pin="1" * 40, scratch=tmp_path / "scratch", profile=QWEN3_32B, nbits=nbits,
    ), *config)
    refused(lambda: hf32_hqq.validate_hqq(
        source, tmp_path / "package", tmp_path / "deps", dependency_files=(),
        source_pin="1" * 40, expected_manifest_sha256="3" * 64, profile=QWEN3_32B,
        nbits=nbits,
    ), *config)
    assert not any((tmp_path / name).exists() for name in ("package", "scratch"))
    payload = (DecoderError, ErrorCode.INTEGRITY, Check.PAYLOAD)
    refused(lambda: hf32_hqq_decoder.packed_count(256, nbits), *payload)
    refused(lambda: hf32_hqq_decoder.validate_metadata(
        canonical_json(metadata(4)), (4, 128), nbits=nbits), *payload)
    refused(lambda: hf32_hqq_decoder.validate_arrays(arrays(2, 4), (4, 128), nbits=nbits),
            *payload)


# --- stream lengths and bounds at both widths -----------------------------------------------


@pytest.mark.parametrize("nbits", WIDTHS)
def test_native_arrays_follow_the_width(nbits: int) -> None:
    rows = hf32_hqq_decoder.packed_count(4, nbits)
    assert rows == {4: 2, 8: 4}[nbits]
    hf32_hqq_decoder.validate_arrays(arrays(rows, 4), (4, 128), nbits=nbits)
    hf32_hqq_decoder.validate_metadata(canonical_json(metadata(nbits)), (4, 128), nbits=nbits)


@pytest.mark.parametrize("nbits", WIDTHS)
@pytest.mark.parametrize(
    "case", ["truncated", "over-long", "other-width", "odd-group-count", "odd-numel"]
)
def test_stream_length_mutations_are_refused(nbits: int, case: str) -> None:
    """Truncated and over-long streams, the other width's stream length (a 4-bit stream with
    ``numel`` bytes, an 8-bit stream with ``numel // 2``) and odd sizes fail at both widths."""
    shape, groups = (4, 128), 4
    rows = hf32_hqq_decoder.packed_count(groups, nbits)
    if case == "truncated":
        data = arrays(rows - 1, groups)
    elif case == "over-long":
        data = arrays(rows + 1, groups)
    elif case == "other-width":
        data = arrays(hf32_hqq_decoder.packed_count(groups, 12 - nbits), groups)
    elif case == "odd-group-count":
        shape, groups = (3, 128), 3
        data = arrays(max(1, hf32_hqq_decoder.packed_count(groups, nbits)), groups)
    else:
        shape = (1, 129)
        data = arrays(1, 1)
    refused(lambda: hf32_hqq_decoder.validate_arrays(data, shape, nbits=nbits),
            DecoderError, ErrorCode.INTEGRITY, Check.PAYLOAD)
    if case in {"odd-group-count", "odd-numel"}:
        refused(lambda: hf32_hqq_decoder.validate_metadata(
            canonical_json(metadata(nbits, shape)), shape, nbits=nbits),
            DecoderError, ErrorCode.INTEGRITY, Check.PAYLOAD)


@pytest.mark.parametrize("nbits", WIDTHS)
@pytest.mark.parametrize("rows", ["expected", "truncated", "over-long", "other-width"])
def test_payload_header_stream_span_follows_the_width(
    tmp_path: Path, nbits: int, rows: str
) -> None:
    """The on-disk packed span must be the width's length before Safetensors allocates."""
    count = {
        "expected": hf32_hqq_decoder.packed_count(4, nbits),
        "truncated": hf32_hqq_decoder.packed_count(4, nbits) - 1,
        "over-long": hf32_hqq_decoder.packed_count(4, nbits) + 1,
        "other-width": hf32_hqq_decoder.packed_count(4, 12 - nbits),
    }[rows]
    meta = canonical_json(metadata(nbits))
    path = tmp_path / "payload.safetensors"
    save_file(arrays(count, 4), str(path), metadata={"hqq_meta": meta.decode()})
    checksum = hashlib.sha256(meta).hexdigest()

    def read() -> object:
        return hf32_hqq_decoder.payload_header(
            path, shape=(4, 128), meta_sha256=checksum, nbits=nbits
        )

    if rows == "expected":
        assert read() == json.loads(meta)
    else:
        refused(read, DecoderError, ErrorCode.INTEGRITY, Check.PAYLOAD)
    refused(lambda: hf32_hqq_decoder.payload_header(path, shape=(4, 128), meta_sha256=checksum),
            DecoderError, ErrorCode.INTEGRITY, Check.PAYLOAD)


def test_package_bounds_follow_the_width() -> None:
    """Metadata-only bounds: the 32B list fits at both widths, 8 bits needing ``numel`` more
    packed bytes per tensor; a tensor that fits at 4 bits can exceed the cap at 8."""
    specs = qwen32_tensor_specs()
    bounds = {nbits: hf32_hqq.package_bounds(specs, 73, nbits=nbits) for nbits in WIDTHS}
    largest = max(spec.numel for spec in specs.values() if spec.role is not None)
    assert largest == 25600 * 5120
    assert bounds[8]["largest_target_payload"] - bounds[4]["largest_target_payload"] == (
        largest - largest // 2
    )
    assert {key: value for key, value in bounds[8].items() if key != "largest_target_payload"} == {
        key: value for key, value in bounds[4].items() if key != "largest_target_payload"
    }
    assert bounds[8]["largest_target_payload"] < MAX_TARGET_PAYLOAD_BYTES
    wide = {"a.weight": TensorSpec((2**22, 128), "mlp.up_proj"), "z.weight": TensorSpec((3,), None)}
    numel = 2**22 * 128
    assert hf32_hqq.target_payload_bound(numel, 4) <= MAX_TARGET_PAYLOAD_BYTES
    assert hf32_hqq.target_payload_bound(numel, 8) > MAX_TARGET_PAYLOAD_BYTES
    assert hf32_hqq.package_bounds(wide, 73, nbits=4)["largest_target_payload"] == (
        hf32_hqq.target_payload_bound(numel, 4)
    )
    refused(lambda: hf32_hqq.package_bounds(wide, 73, nbits=8),
            HF32Error, ErrorCode.RESOURCE_CAP, Check.PACKAGE)
    descriptor = SourceTensor(Path("does-not-exist"), "a.weight", (2**22, 128), "mlp.up_proj", 0,
                              2 * numel, "a" * 64)
    refused(lambda: hf32_hqq.read_target(descriptor, nbits=8),
            HF32Error, ErrorCode.RESOURCE_CAP, Check.PAYLOAD)


# --- package plumbing without a GPU (RU-A review 1, F21) ----------------------------------------
# A stand-in for native_quantize writes arrays of the right width and layout on the CPU, so the
# manifest stream lengths, the verify_package length check and validate_hqq's arm check and
# width bound are tested without the A4500 or the frozen dependency files.


def cpu_native(tensor: torch.Tensor, dependencies: Path, dependency_files: object, *,
               nbits: int) -> tuple[dict[str, torch.Tensor], dict[str, Any], torch.Tensor]:
    """Deterministic CPU stand-in for ``native_quantize`` at ``nbits``."""
    hf32_hqq.hqq_arm(nbits)
    groups = tensor.numel() // 128
    rows = hf32_hqq_decoder.packed_count(groups, nbits)
    packed = (torch.arange(rows * 128) % 256).to(torch.uint8).reshape(rows, 128)
    data = {"packed": packed, "scale": torch.ones((groups, 1), dtype=torch.float16),
            "zero": torch.zeros((groups, 1), dtype=torch.float16)}
    return data, metadata(nbits, cast(tuple[int, int], tuple(tensor.shape))), tensor.clone()


@dataclasses.dataclass(frozen=True)
class CpuPackage:
    source: SourceManifest
    profile: SyntheticProfile
    root: Path
    manifest_sha256: str


def cpu_package(root: Path, nbits: int) -> CpuPackage:
    """A two-tensor ``hqq4`` or ``hqq8`` package written as ``encode_hqq`` writes it, with
    ``cpu_native`` for the target (no vendor files: ``verify_package`` reads none)."""
    words = torch.linspace(-1.0, 1.0, 512).to(torch.bfloat16).view(torch.uint8)
    rows: list[GH.Row] = [("a.weight", (4, 128), "mlp.up_proj", words.numpy().tobytes()),
                          ("z.weight", (3,), None, bytes.fromhex("0080803f0000"))]
    source = cast(SourceManifest, GH.build_source(
        root / "source", rows, hf32_contract, hf32_source, write_shard))
    package = root / f"hqq{nbits}"
    (package / "tensors").mkdir(parents=True)
    for name in ("hf32_hqq_decoder.py", "hf32_contract.py"):
        shutil.copyfile(Path(hf32_hqq.__file__).with_name(name), package / name)
    entries = []
    for index, tensor in enumerate(source.tensors):
        relative = f"tensors/{index:04d}.safetensors"
        if tensor.role is None:
            hf32_hqq._write_untouched(tensor, package / relative)
            entries.append(hf32_hqq.tensor_wire(tensor, relative, tensor.sha256))
            continue
        data, meta, decoded = cpu_native(hf32_hqq.read_target(tensor, nbits=nbits), root, (),
                                         nbits=nbits)
        save_file(data, str(package / relative),
                  metadata={"hqq_meta": canonical_json(meta).decode("utf-8")})
        entries.append(hf32_hqq.tensor_wire(tensor, relative,
                                            hf32_hqq_decoder.raw_hash(decoded), metadata=meta))
    files = hf32_contract.inventory_regular_files(package)
    raw = canonical_json(hf32_hqq.manifest_wire(source, source.revision, f"hqq{nbits}", "4" * 64,
                                                files, entries))
    (package / "manifest.json").write_bytes(raw)
    return CpuPackage(source, source_profile(source), package, hashlib.sha256(raw).hexdigest())


@pytest.mark.parametrize("nbits", WIDTHS)
def test_tensor_wire_packed_length_follows_the_width(nbits: int) -> None:
    """Kills M7 (tensor_wire keeps the 4-bit packed length) without a GPU."""
    descriptor = SourceTensor(Path("unused"), "a.weight", (8, 256), "mlp.up_proj", 0, 4096,
                              "a" * 64)
    entry = hf32_hqq.tensor_wire(descriptor, "tensors/0000.safetensors", "b" * 64,
                                 metadata=metadata(nbits, (8, 256)))
    assert entry["stream_lengths"] == {"packed": {4: 1024, 8: 2048}[nbits], "scale": 16,
                                       "zero": 16}
    assert entry["nbits"] == nbits


@pytest.mark.parametrize("nbits", WIDTHS)
def test_manifest_packed_length_is_checked_without_a_gpu(tmp_path: Path, nbits: int) -> None:
    """Kills M5 (verify_package keeps the 4-bit packed length) and M7 without a GPU: the
    written package verifies, and the other width's packed length is refused."""
    package = cpu_package(tmp_path, nbits)
    wire = json.loads((package.root / "manifest.json").read_bytes())
    assert wire["tensors"][0]["stream_lengths"]["packed"] == {4: 256, 8: 512}[nbits]

    def verify(sha: str) -> object:
        return hf32_hqq_decoder.verify_package(
            package.root, expected_source_pin=package.source.revision,
            expected_manifest_sha256=sha, profile=package.profile)

    manifest = cast(hf32_contract.PackageManifest, verify(package.manifest_sha256))
    assert manifest.arm.value == hf32_hqq.hqq_arm(nbits).value
    wire["tensors"][0]["stream_lengths"]["packed"] = {4: 512, 8: 256}[nbits]
    raw = canonical_json(wire)
    (package.root / "manifest.json").write_bytes(raw)
    refused(lambda: verify(hashlib.sha256(raw).hexdigest()),
            DecoderError, ErrorCode.INTEGRITY, Check.PACKAGE)


@pytest.mark.parametrize("width", WIDTHS)
def test_validate_hqq_checks_the_arm_without_a_gpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, width: int
) -> None:
    """Kills M6 (validate_hqq skips the arm check) without a GPU: a package replays at its own
    width and is refused at the other one before any target is read."""
    package = cpu_package(tmp_path, width)
    monkeypatch.setattr(hf32_hqq, "native_quantize", cpu_native)

    def validate(nbits: int) -> object:
        return hf32_hqq.validate_hqq(
            package.source, package.root, tmp_path / "unused-deps", dependency_files=(),
            source_pin=package.source.revision, expected_manifest_sha256=package.manifest_sha256,
            profile=package.profile, nbits=nbits)

    assert validate(width) == {"targets": 1, "untouched": 1, "per_tensor_validated": True}
    reads: list[str] = []
    real_read = hf32_hqq.read_target

    def tracked_read(tensor: SourceTensor, *, nbits: int) -> torch.Tensor:
        reads.append(tensor.name)
        return real_read(tensor, nbits=nbits)

    monkeypatch.setattr(hf32_hqq, "read_target", tracked_read)
    refused(lambda: validate(12 - width), HF32Error, ErrorCode.INTEGRITY, Check.PACKAGE)
    assert reads == []


def test_validate_hqq_reads_targets_under_the_width_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """validate_hqq reads each target under the bound of its own width: with a cap that fits
    the 4-bit payload but not the 8-bit one, the 8-bit replay is refused at the read."""
    package = cpu_package(tmp_path, 8)
    monkeypatch.setattr(hf32_hqq, "native_quantize", cpu_native)
    monkeypatch.setattr(hf32_hqq, "MAX_TARGET_PAYLOAD_BYTES",
                        hf32_hqq.target_payload_bound(512, 4))
    with pytest.raises(HF32Error) as caught:
        hf32_hqq.validate_hqq(
            package.source, package.root, tmp_path / "unused-deps", dependency_files=(),
            source_pin=package.source.revision, expected_manifest_sha256=package.manifest_sha256,
            profile=package.profile, nbits=8)
    error = caught.value
    assert type(error) is HF32Error and str(error) == ErrorCode.RESOURCE_CAP.value
    assert (error.code, error.check, error.tensor_name) == (
        ErrorCode.RESOURCE_CAP, Check.PAYLOAD, "a.weight")


# --- label mismatch ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "label,meta",
    [
        (8, metadata(4)),
        (4, metadata(8)),
        (8, metadata(8, packing="4bit_u8")),
        (4, metadata(4, packing="8bit_u8")),
        (8, metadata(4, packing="8bit_u8")),
        (4, metadata(8, packing="4bit_u8")),
    ],
    ids=["hqq8-on-4bit", "hqq4-on-8bit", "hqq8-on-4bit-packing", "hqq4-on-8bit-packing",
         "hqq8-on-4bit-nbits", "hqq4-on-8bit-nbits"],
)
def test_metadata_under_the_other_label_is_refused(label: int, meta: dict[str, Any]) -> None:
    """An ``hqq8`` label on 4-bit metadata and the reverse, and mixed nbits and packing."""
    raw = canonical_json(meta)
    refused(lambda: hf32_hqq_decoder.validate_metadata(raw, (4, 128), nbits=label),
            DecoderError, ErrorCode.INTEGRITY, Check.PAYLOAD)
    rows = hf32_hqq_decoder.packed_count(4, label)
    refused(lambda: hf32_hqq_decoder.decode_native(
        arrays(rows, 4), meta, cast(Any, None), nbits=label),
        DecoderError, ErrorCode.INTEGRITY, Check.PAYLOAD)


# --- golden HQQ8 (RU-A review 1, F2) ----------------------------------------------------------
# tests/hf32/golden/hqq8-* were written by scripts/build_golden_hqq4.py in the same clean 276daef
# run as the HQQ4 golden: 276daef native_quantize and decode_native with only the six width
# lines patched, in a separate copy of the export (two runs in WSL on the A4500, byte-equal).

GOLDEN_HQQ8 = Path(__file__).with_name("golden") / GH.HQQ8_JSON_NAME
GOLDEN_HQQ8_DATA = Path(__file__).with_name("golden") / GH.HQQ8_DATA_NAME
# The 276daef lines that tie the width to 4 bits, checked against `git show 276daef:<file>`.
WIDTH_PATCHES = [
    {"file": "quantlab/hf32_hqq.py", "line": 301,
     "before": "        tensor.numel() // 2 + tensor.numel() // 128 * 8 + 8 + MAX_PAYLOAD_HEADER_BYTES",
     "after": "        tensor.numel() + tensor.numel() // 128 * 8 + 8 + MAX_PAYLOAD_HEADER_BYTES"},
    {"file": "quantlab/hf32_hqq.py", "line": 312,
     "before": "            nbits=4,", "after": "            nbits=8,"},
    {"file": "quantlab/hf32_hqq_decoder.py", "line": 82,
     "before": '    for key, value in (("nbits", 4), ("group_size", 128), ("axis", 1)):',
     "after": '    for key, value in (("nbits", 8), ("group_size", 128), ("axis", 1)):'},
    {"file": "quantlab/hf32_hqq_decoder.py", "line": 97,
     "before": '        ("packing", "4bit_u8"),', "after": '        ("packing", "8bit_u8"),'},
    {"file": "quantlab/hf32_hqq_decoder.py", "line": 116,
     "before": "        or count // 2 + count // 128 * 8 + 8 + C.MAX_PAYLOAD_HEADER_BYTES",
     "after": "        or count + count // 128 * 8 + 8 + C.MAX_PAYLOAD_HEADER_BYTES"},
    {"file": "quantlab/hf32_hqq_decoder.py", "line": 122,
     "before": '        ("packed", torch.uint8, (groups // 2, 128)),',
     "after": '        ("packed", torch.uint8, (groups, 128)),'},
]
# The AST difference between the export and the patched copy: one node on each listed line.
PATCH_AST_DIFFERENCE = [
    ("quantlab/hf32_hqq.py", 301, "tensor.numel() // 2", "tensor.numel()"),
    ("quantlab/hf32_hqq.py", 312, "nbits=4", "nbits=8"),
    ("quantlab/hf32_hqq_decoder.py", 82, "4", "8"),
    ("quantlab/hf32_hqq_decoder.py", 97, "'4bit_u8'", "'8bit_u8'"),
    ("quantlab/hf32_hqq_decoder.py", 116, "count // 2", "count"),
    ("quantlab/hf32_hqq_decoder.py", 122, "groups // 2", "groups"),
]


def golden_hqq8() -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    """The 276daef HQQ8 golden document and its arrays, bound by the recorded data hash."""
    from safetensors.torch import load_file

    document = cast(dict[str, Any], json.loads(GOLDEN_HQQ8.read_bytes()))
    assert document["native"]["data_file"] == GH.HQQ8_DATA_NAME
    assert hashlib.sha256(GOLDEN_HQQ8_DATA.read_bytes()).hexdigest() == (
        document["native"]["data_sha256"])
    return document, load_file(str(GOLDEN_HQQ8_DATA))


def test_golden_hqq8_provenance_and_patch_set() -> None:
    """The HQQ8 golden comes from the 276daef run with exactly the six width patches, on the
    HQQ4 golden's seeded inputs; nothing is masked."""
    document, data = golden_hqq8()
    hqq4, data4 = golden_hqq4()
    generator = document["generator"]
    assert (generator["script"], generator["source_commit"], generator["source_tree"]) == (
        "scripts/build_golden_hqq4.py", GH.GOLDEN_COMMIT, GH.GOLDEN_TREE)
    assert generator["export_method"] == GH.EXPORT_METHOD
    assert "A4500" in generator["device"] and generator["platform"].startswith("Linux-")
    assert (generator["python_major_minor"], generator["torch"]) == ("3.11", "2.8.0+cu128")
    assert generator["dependencies"]["freeze_sha256"] == FREEZE_SHA256
    assert {key: generator[key] for key in ("seed", "magnitude_seed", "script_sha256")} == {
        key: cast(dict[str, Any], hqq4["generator"])[key]
        for key in ("seed", "magnitude_seed", "script_sha256")}
    assert document["width_patches"] == WIDTH_PATCHES
    assert [dict(zip(("file", "line", "before", "after"), row, strict=True))
            for row in PATCH_AST_DIFFERENCE] == [
        {key: row[key] for key in ("file", "line", "before", "after")}
        for row in document["patch_ast_difference"]]
    assert all(row["line"] == row["end_line"] for row in document["patch_ast_difference"])
    assert document["masked_paths"] == []
    cases, refusals = document["native"]["cases"], document["native"]["refusals"]
    magnitude = cast(dict[str, Any], hqq4["native"])["magnitude"]
    names4 = [case["name"] for case in cast(dict[str, Any], hqq4["native"])["cases"]]
    assert [case["name"] for case in cases] == names4 + [c["name"] for c in magnitude["cases"]]
    assert refusals == magnitude["refusals"]
    assert set(data) == ({f"{case['name']}/{key}" for case in cases for key in (
        "input", "packed", "scale", "zero", "decoded", "decode_native")}
        | {f"{case['name']}/input" for case in refusals})
    for case in [*cases, *refusals]:
        name = case["name"]
        assert torch.equal(bits(data[f"{name}/input"]), bits(data4[f"{name}/input"])), name
    for case in cases:
        assert (case["metadata"]["nbits"], case["metadata"]["packing"]) == (8, "8bit_u8")
        groups = math.prod(case["shape"]) // 128
        assert case["arrays"]["packed"]["shape"] == [groups, 128]


@pytest.mark.requires_real
def test_native_quantize_matches_golden_hqq8(require_a4500: str) -> None:
    """The new code at 8 bits equals the patched 276daef code on every seeded and magnitude
    case: native arrays, metadata, the encoder's decoded tensor and ``decode_native``'s output;
    the case 276daef refuses at 8 bits is refused the same way."""
    document, data = golden_hqq8()
    for case in document["native"]["cases"]:
        check_native_case(case, data, nbits=8)
    for refusal in document["native"]["refusals"]:
        check_native_refusal(refusal, data, nbits=8)


def test_width_patch_constants_match_the_generator() -> None:
    """The test's six width lines and AST nodes agree with the immutable generator."""
    assert WIDTH_PATCHES == [dict(zip(("file", "line", "before", "after"), row, strict=True))
                             for row in GH.WIDTH_PATCHES]
    # The generator derives these AST nodes rather than declaring a second literal list.
    # Give its six line fragments the minimum syntax context for its real comparator.
    def fragment(text: str) -> ast.Module:
        text = text.strip()
        if text.startswith("or "):
            text = text[3:]
        if text.startswith("nbits="):
            text = f"quantize({text})"
        if text.startswith("for "):
            text += "\n    pass"
        return ast.parse(text)

    difference = []
    for module, line, before, after in GH.WIDTH_PATCHES:
        changed = GH.differences(fragment(before), fragment(after), "patch")
        assert len(changed) == 1
        _, old, new = changed[0]
        difference.append((module, line, GH.node_text(old), GH.node_text(new)))
    assert PATCH_AST_DIFFERENCE == difference


@pytest.mark.requires_real
def test_hqq8_package_matches_native_golden(tmp_path: Path, require_a4500: str) -> None:
    """The package input path, arrays, metadata and decoded hashes match the native oracle."""
    document4, data4 = golden_hqq4()
    document8, data8 = golden_hqq8()
    cases = {case["name"]: case for case in document8["native"]["cases"]}
    seeded = golden_cases(document4)
    assert len(seeded) == 8
    for case in seeded:
        name = cast(str, case["name"])
        assert cases[name]["input_sha256"] == case["input_sha256"], name
        assert torch.equal(bits(data4[f"{name}/input"]), bits(data8[f"{name}/input"])), name
    source = cast(SourceManifest, GH.build_source(
        tmp_path / "source", golden_rows(document4, data4), hf32_contract, hf32_source, write_shard))
    package = tmp_path / "package"
    manifest = hf32_hqq.encode_hqq(
        source, package, dependency_root(), dependency_files=dependency_files(),
        source_pin=source.revision, scratch=tmp_path / "scratch", profile=source_profile(source),
        nbits=8)
    entries = {entry.name: entry for entry in manifest.tensors if entry.role is not None}
    assert set(entries) == {case["name"] for case in seeded}
    for name, entry in entries.items():
        case8 = cases[name]
        meta = check_hqq8_package_payload(package / entry.payloads[0], name, case8, data8,
                                          entry.decoded_sha256)
        with hf32_hqq.native_runtime(dependency_root(), dependency_files()) as native:
            from safetensors.torch import load_file

            decoded = hf32_hqq_decoder.decode_native(
                load_file(str(package / entry.payloads[0])), meta, native.Quantizer, nbits=8)
        check_hqq8_decoded_sha(decoded, name, case8)


def check_hqq8_package_payload(
    path: Path, name: str, case: dict[str, Any], data: dict[str, torch.Tensor], decoded_sha: str,
) -> dict[str, Any]:
    """Compare the serialized package target against the independent native golden."""
    with cast(Any, safe_open)(path, framework="pt", device="cpu") as handle:
        assert set(handle.keys()) == {"packed", "scale", "zero"}, name
        for key in ("packed", "scale", "zero"):
            actual, expected = handle.get_tensor(key), data[f"{name}/{key}"]
            if not (actual.dtype == expected.dtype and actual.shape == expected.shape
                    and torch.equal(bits(actual), bits(expected))):
                raise AssertionError(f"{name}: {key} differs from the HQQ8 golden")
        meta = json.loads(cast(dict[str, str], handle.metadata())["hqq_meta"])
    if meta != case["metadata"]:
        raise AssertionError(f"{name}: metadata differs from the HQQ8 golden")
    if decoded_sha != case["decoded_sha256"]:
        raise AssertionError(f"{name}: decoded sha256 differs from the HQQ8 golden")
    return cast(dict[str, Any], meta)


def check_hqq8_decoded_sha(decoded: torch.Tensor, name: str, case: dict[str, Any]) -> None:
    if hf32_hqq_decoder.raw_hash(decoded) != case["decoded_sha256"]:
        raise AssertionError(f"{name}: decoded output differs from the HQQ8 golden")


@pytest.mark.parametrize("part", ["packed", "scale", "zero", "dtype", "shape", "metadata",
                                  "decoded sha256", "decoded output"])
def test_hqq8_package_payload_guard_rejects_changes(tmp_path: Path, part: str) -> None:
    document, data = golden_hqq8()
    case = document["native"]["cases"][0]
    name = case["name"]
    arrays = {key: data[f"{name}/{key}"].clone() for key in ("packed", "scale", "zero")}
    meta = dict(case["metadata"])
    sha = case["decoded_sha256"]
    if part in arrays:
        arrays[part] = arrays[part] + 1
    elif part == "dtype":
        arrays["packed"] = arrays["packed"].view(torch.int8)
    elif part == "shape":
        arrays["packed"] = arrays["packed"].reshape(-1)
    elif part == "metadata":
        meta["axis"] = 0
    elif part == "decoded sha256":
        sha = "0" * 64
    payload = tmp_path / "payload.safetensors"
    save_file(arrays, str(payload), metadata={"hqq_meta": canonical_json(meta).decode("utf-8")})
    with pytest.raises(AssertionError) as caught:
        if part == "decoded output":
            check_hqq8_decoded_sha(data[f"{name}/decoded"] * 2, name, case)
        else:
            check_hqq8_package_payload(payload, name, case, data, sha)
    compared = "packed" if part in ("dtype", "shape") else part
    assert str(caught.value) == f"{name}: {compared} differs from the HQQ8 golden"


# --- HQQ8 on one real 0.6B projection tensor ----------------------------------------------------


def real_tensor() -> torch.Tensor:
    if not ARTIFACTS.is_dir():
        if gate_run():
            pytest.fail(f"artifacts root absent ({ARTIFACTS}), and this gate run requires the "
                        "real 0.6B tensor")
        pytest.skip("artifacts root absent")
    assert MODEL_FILE.is_file(), f"missing {MODEL_FILE}"
    with safe_open(str(MODEL_FILE), framework="pt") as handle:  # type: ignore[no-untyped-call]
        tensor = cast(torch.Tensor, handle.get_tensor(REAL_TENSOR))
    raw = tensor.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
    assert hashlib.sha256(raw).hexdigest() == REAL_TENSOR_SHA256, "unauthenticated source tensor"
    assert tensor.dtype == torch.bfloat16 and tuple(tensor.shape) == (1024, 1024)
    return tensor


@pytest.mark.requires_real
def test_hqq8_on_a_real_06b_tensor_decodes_like_hqq_dequantize(require_a4500: str) -> None:
    """The decoder's output equals hqq's own ``dequantize`` of the same quantized tensor, and
    its maximum error against the source is below HQQ4's on that tensor."""
    source = real_tensor()
    deps, files = dependency_root(), dependency_files()
    encoded = {nbits: hf32_hqq.native_quantize(source, deps, files, nbits=nbits)
               for nbits in WIDTHS}
    again = hf32_hqq.native_quantize(source, deps, files, nbits=8)
    arrays8, meta8, encoder_decoded8 = encoded[8]
    arrays4, meta4, encoder_decoded4 = encoded[4]
    assert meta8 == dict(meta4, nbits=8, packing="8bit_u8")
    groups = source.numel() // 128
    assert {key: (value.dtype, tuple(value.shape)) for key, value in arrays8.items()} == {
        "packed": (torch.uint8, (groups, 128)),
        "scale": (torch.float16, (groups, 1)),
        "zero": (torch.float16, (groups, 1)),
    }
    assert tuple(arrays4["packed"].shape) == (groups // 2, 128)
    # The 8-bit codes use the 8-bit range (RU-A review 1, F35): above the 4-bit maximum 15 and
    # near 0..255 (measured on this tensor: 0..255, all 256 codes), while the unpacked 4-bit
    # codes stay within 0..15.
    codes8 = arrays8["packed"]
    codes4 = torch.cat([arrays4["packed"] >> 4, arrays4["packed"] & 15])
    distinct = {nbits: int((torch.bincount(codes.reshape(-1).long(), minlength=256) > 0).sum())
                for nbits, codes in ((8, codes8), (4, codes4))}
    print(f"hqq8 codes {int(codes8.min())}..{int(codes8.max())}, {distinct[8]} distinct; "
          f"hqq4 codes {int(codes4.min())}..{int(codes4.max())}, {distinct[4]} distinct")
    assert int(codes8.max()) > 15
    assert int(codes8.min()) <= 2 and int(codes8.max()) >= 253 and distinct[8] >= 240
    assert int(codes4.max()) <= 15 and distinct[4] == 16
    # Same-device self-determinism of the HQQ8 encode.
    assert all(torch.equal(bits(again[0][key]), bits(arrays8[key])) for key in arrays8)
    assert again[1] == meta8 and torch.equal(bits(again[2]), bits(encoder_decoded8))
    with hf32_hqq.native_runtime(deps, files) as native:
        decoded8 = hf32_hqq_decoder.decode_native(arrays8, meta8, native.Quantizer, nbits=8)
        decoded4 = hf32_hqq_decoder.decode_native(arrays4, meta4, native.Quantizer, nbits=4)
        hydrated = dict(
            meta8,
            scale=arrays8["scale"].to("cuda:0"),
            zero=arrays8["zero"].to("cuda:0"),
            compute_dtype=torch.float32,
            unpack_view_dtype=torch.uint8,
        )
        reference = native.Quantizer.dequantize(arrays8["packed"].to("cuda:0"), hydrated)
        assert reference.dtype == torch.float32
        reference8 = reference.to(device="cpu", dtype=torch.bfloat16)
        # The HQQ formula, written out: 8bit_u8 unpacking is a cast, then (W - zero) * scale.
        formula = (
            (arrays8["packed"].to("cuda:0", torch.float32) - arrays8["zero"].to("cuda:0"))
            * arrays8["scale"].to("cuda:0")
        ).reshape(source.shape).to(device="cpu", dtype=torch.bfloat16)
    as_words = [value.view(torch.int16) for value in (decoded8, reference8, formula)]
    assert torch.equal(as_words[0], as_words[1]) and torch.equal(as_words[0], as_words[2])
    assert torch.equal(decoded8.view(torch.int16), encoder_decoded8.view(torch.int16))
    assert torch.equal(decoded4.view(torch.int16), encoder_decoded4.view(torch.int16))
    error = {nbits: (value.float() - source.float()).abs().max().item()
             for nbits, value in ((8, decoded8), (4, decoded4))}
    assert 0 < error[8] < error[4]
    stream_bits = {
        nbits: Fraction(8 * sum(v.numel() * v.element_size() for v in encoded[nbits][0].values()),
                        source.numel())
        for nbits in WIDTHS
    }
    assert stream_bits == {nbits: analytic_bits(nbits) for nbits in WIDTHS}
    digest4 = hf32_hqq_decoder.raw_hash(decoded4)
    print(f"{REAL_TENSOR}: max |decoded - source| hqq8 {error[8]!r} < hqq4 {error[4]!r}; "
          f"bits per target weight hqq4 {float(stream_bits[4])} hqq8 {float(stream_bits[8])}; "
          f"hqq4 decoded digest {digest4}; equals the archived Windows digest: "
          f"{digest4 == ARCHIVED_HQQ4_DECODED_SHA256} (reported only)")
    assert digest4 == WSL_A4500_HQQ4_DECODED_SHA256


# --- package round trip, bits per target weight and package-level labels ---------------------


@dataclasses.dataclass(frozen=True)
class Package:
    root: Path
    manifest: hf32_contract.PackageManifest
    raw: bytes

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.raw).hexdigest()


@dataclasses.dataclass(frozen=True)
class Packages:
    source: SourceManifest
    profile: SyntheticProfile
    by_width: dict[int, Package]


@pytest.fixture(scope="module")
def hqq_packages(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Packages]:
    """The golden HQQ4 source (seeded targets plus untouched tensors) encoded at both widths."""
    check_a4500()
    root = tmp_path_factory.mktemp("hqq-packages")
    document, data = golden_hqq4()
    source = cast(SourceManifest, GH.build_source(
        root / "source", golden_rows(document, data), hf32_contract, hf32_source, write_shard
    ))
    profile = source_profile(source)
    by_width = {}
    for nbits in WIDTHS:
        package = root / f"hqq{nbits}"
        manifest = hf32_hqq.encode_hqq(
            source, package, dependency_root(), dependency_files=dependency_files(),
            source_pin=source.revision, scratch=root / f"scratch{nbits}", profile=profile,
            nbits=nbits,
        )
        by_width[nbits] = Package(package, manifest, (package / "manifest.json").read_bytes())
    yield Packages(source, profile, by_width)


def targets(packages: Packages) -> list[SourceTensor]:
    return [tensor for tensor in packages.source.tensors if tensor.role is not None]


@pytest.mark.requires_real
def test_hqq8_package_round_trip(
    hqq_packages: Packages, require_a4500: str, tmp_path: Path
) -> None:
    source, profile = hqq_packages.source, hqq_packages.profile
    hqq4, hqq8 = hqq_packages.by_width[4], hqq_packages.by_width[8]
    wire = json.loads(hqq8.raw)
    assert (wire["arm"], wire["format"]) == ("hqq8", "cloud32-hqq8-v1")
    assert hqq8.manifest.arm is Arm.HQQ8 and hqq4.manifest.arm is Arm.HQQ4
    by_name = {tensor.name: tensor for tensor in source.tensors}
    for entry in wire["tensors"]:
        numel = math.prod(entry["shape"])
        if entry["role"] is None:
            assert "nbits" not in entry and entry["stream_lengths"] == {"words": numel}
            continue
        assert entry["nbits"] == 8
        assert entry["stream_lengths"] == {"packed": numel, "scale": numel // 128,
                                           "zero": numel // 128}
        streams = GH.payload_streams(hqq8.root / entry["payloads"][0])
        assert {key: (row["dtype"], row["shape"], row["nbytes"])
                for key, row in cast(dict[str, dict[str, Any]], streams["streams"]).items()} == {
            "packed": ("U8", [numel // 128, 128], numel),
            "scale": ("F16", [numel // 128, 1], 2 * numel // 128),
            "zero": ("F16", [numel // 128, 1], 2 * numel // 128),
        }
        assert entry["source_sha256"] == by_name[entry["name"]].sha256
    # Same source anchor; untouched payloads, assets and vendor files are byte-identical.
    assert hqq8.manifest.source_anchor == hqq4.manifest.source_anchor == source.state_anchor
    assert hqq8.manifest.decoded_anchor != hqq4.manifest.decoded_anchor
    target_paths = {entry.payloads[0] for entry in hqq8.manifest.tensors if entry.role is not None}
    shared = {row.path: row for row in hqq8.manifest.files if row.path not in target_paths}
    assert shared == {row.path: row for row in hqq4.manifest.files if row.path not in target_paths}
    replay = hf32_hqq.validate_hqq(
        source, hqq8.root, dependency_root(), dependency_files=dependency_files(),
        source_pin=source.revision, expected_manifest_sha256=hqq8.sha256, profile=profile,
        nbits=8,
    )
    assert replay == {"targets": 8, "untouched": GH.PACKAGE_TENSORS - 8,
                      "per_tensor_validated": True}
    decoded = hf32_hqq_decoder.decode(
        hqq8.root, tmp_path / "dense", hqq8.manifest.decoded_anchor,
        expected_source_pin=source.revision, expected_manifest_sha256=hqq8.sha256,
        profile=profile,
    )
    assert decoded == {"state_anchor": hqq8.manifest.decoded_anchor,
                       "files": GH.PACKAGE_TENSORS}


@pytest.mark.requires_real
def test_bits_per_target_weight_from_package_bytes(
    hqq_packages: Packages, require_a4500: str
) -> None:
    """8 x target stream bytes (packed codes, scales, zeros) / target elements, read from the
    encoded payload files, equals ``nbits + 2 * 16 / 128``: 4.25 and 8.25."""
    elements = sum(math.prod(tensor.shape) for tensor in targets(hqq_packages))
    measured = {}
    for nbits, package in hqq_packages.by_width.items():
        stream_bytes = file_bytes = 0
        for entry in package.manifest.tensors:
            if entry.role is None:
                continue
            read = GH.payload_streams(package.root / entry.payloads[0])
            streams = cast(dict[str, dict[str, int]], read["streams"])
            assert set(streams) == {"packed", "scale", "zero"}
            stream_bytes += sum(row["nbytes"] for row in streams.values())
            file_bytes += cast(int, read["file_bytes"])
            assert read["file_bytes"] == (package.root / entry.payloads[0]).stat().st_size
        measured[nbits] = Fraction(8 * stream_bytes, elements)
        print(f"hqq{nbits}: bits per target weight = 8 x {stream_bytes} stream bytes / "
              f"{elements} target elements = {float(measured[nbits])}; with Safetensors "
              f"headers and metadata 8 x {file_bytes} / {elements} = "
              f"{8 * file_bytes / elements:.4f}")
    assert measured == {4: Fraction(17, 4), 8: Fraction(33, 4)}
    assert measured == {nbits: analytic_bits(nbits) for nbits in WIDTHS}


def relabel(package: Package, destination: Path, arm: str, *, lengths: bool) -> str:
    """Copy ``package`` with its manifest relabelled as ``arm`` (format and target ``nbits``;
    with ``lengths`` also the packed stream lengths). Returns the new manifest SHA-256."""
    shutil.copytree(package.root, destination)
    wire = json.loads(package.raw)
    nbits = HQQ_NBITS[Arm(arm)]
    wire["arm"], wire["format"] = arm, PACKAGE_FORMATS[Arm(arm)]
    for entry in wire["tensors"]:
        if entry["role"] is not None:
            entry["nbits"] = nbits
            if lengths:
                entry["stream_lengths"]["packed"] = hf32_hqq_decoder.packed_count(
                    math.prod(entry["shape"]), nbits)
    raw = canonical_json(wire)
    (destination / "manifest.json").write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


@pytest.mark.requires_real
@pytest.mark.parametrize("width,label", [(4, "hqq8"), (8, "hqq4")])
def test_package_under_the_other_label_is_refused(
    hqq_packages: Packages, require_a4500: str, tmp_path: Path, width: int, label: str
) -> None:
    """An ``hqq8`` label on a 4-bit package and the reverse: the payload metadata (bit width
    and packing, bound by ``hqq_meta_sha256``) refuses it, whether or not the manifest's packed
    stream lengths were changed to match the label."""
    source, profile = hqq_packages.source, hqq_packages.profile
    package = hqq_packages.by_width[width]

    def verify(root: Path, sha: str) -> object:
        return hf32_hqq_decoder.verify_package(
            root, expected_source_pin=source.revision, expected_manifest_sha256=sha,
            profile=profile,
        )

    payload_sha = relabel(package, tmp_path / "payload", label, lengths=True)
    refused(lambda: verify(tmp_path / "payload", payload_sha),
            DecoderError, ErrorCode.INTEGRITY, Check.PAYLOAD)
    lengths_sha = relabel(package, tmp_path / "lengths", label, lengths=False)
    refused(lambda: verify(tmp_path / "lengths", lengths_sha),
            DecoderError, ErrorCode.INTEGRITY, Check.PAYLOAD)
    refused(lambda: hf32_hqq_decoder.decode(
        tmp_path / "payload", tmp_path / "dense", package.manifest.decoded_anchor,
        expected_source_pin=source.revision, expected_manifest_sha256=payload_sha,
        profile=profile,
    ), DecoderError, ErrorCode.INTEGRITY, Check.PAYLOAD)
    assert not (tmp_path / "dense").exists()
    # The unmodified package replayed at the other width: the arm does not match nbits.
    refused(lambda: hf32_hqq.validate_hqq(
        source, package.root, dependency_root(), dependency_files=dependency_files(),
        source_pin=source.revision, expected_manifest_sha256=package.sha256, profile=profile,
        nbits=12 - width,
    ), HF32Error, ErrorCode.INTEGRITY, Check.PACKAGE)
    verify(package.root, package.sha256)


@pytest.mark.requires_real
@pytest.mark.parametrize("width", WIDTHS)
def test_manifest_stream_length_of_the_other_width_is_refused(
    hqq_packages: Packages, require_a4500: str, tmp_path: Path, width: int
) -> None:
    """A self-consistent manifest whose packed length is the other width's (``numel`` for a
    4-bit package, ``numel // 2`` for an 8-bit one) fails the package check."""
    package = hqq_packages.by_width[width]
    shutil.copytree(package.root, tmp_path / "package")
    wire = json.loads(package.raw)
    entry = next(row for row in wire["tensors"] if row["role"] is not None)
    entry["stream_lengths"]["packed"] = hf32_hqq_decoder.packed_count(
        math.prod(entry["shape"]), 12 - width)
    raw = canonical_json(wire)
    (tmp_path / "package" / "manifest.json").write_bytes(raw)
    refused(lambda: hf32_hqq_decoder.verify_package(
        tmp_path / "package", expected_source_pin=hqq_packages.source.revision,
        expected_manifest_sha256=hashlib.sha256(raw).hexdigest(), profile=hqq_packages.profile,
    ), DecoderError, ErrorCode.INTEGRITY, Check.PACKAGE)
