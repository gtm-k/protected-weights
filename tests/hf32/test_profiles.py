"""cloud32-v2 P2a: source profiles, the 32B golden equivalence and the 0.6B archive checks.

The 32B equivalence compares the profile code with ``tests/hf32/golden/qwen32-specs.json``,
which ``scripts/build_golden_hf32.py`` wrote from a clean ``276daef`` worktree; it never
compares the new code with itself. Tests that read the real archive find it through
``QUANTLAB_ARTIFACTS_ROOT`` (default ``<repo>/artifacts``) and skip only when it is absent.
Every refusal asserts the exact exception type, message, code and check.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any, cast

import pytest

from quantlab import hf32_codec, hf32_decoder, hf32_hqq, hf32_hqq_decoder, hf32_load, state_digest
from quantlab import hf32_source as S
from quantlab.hf32_contract import (
    HQQ_NBITS,
    PACKAGE_FORMATS,
    PROFILES,
    QWEN3_06B,
    QWEN3_32B,
    Arm,
    Check,
    ErrorCode,
    HF32Error,
    Profile,
    TensorSpec,
    canonical_json,
    parse_package_manifest,
    parse_tensor_entry,
    profile_named,
    qwen32_tensor_specs,
    streamed_state_anchor,
)
from scripts import build_golden_hf32 as G
from scripts import build_golden_hqq4 as GH
from scripts import build_q06b_pins as Q
from scripts.prepare_inputs import INVENTORY_SHA256
from tests.hf32.support import (
    SyntheticProfile,
    package_manifest,
    synthetic_profile,
    write_shard,
)
from tests.hf32.test_hqq import gate_run

REPO = Path(__file__).resolve().parents[2]
GOLDEN = Path(__file__).with_name("golden") / "qwen32-specs.json"
ARTIFACTS = Path(os.environ.get("QUANTLAB_ARTIFACTS_ROOT") or REPO / "artifacts")
needs_artifacts = pytest.mark.skipif(not ARTIFACTS.is_dir(), reason="artifacts root absent")
MODEL_FILE = ARTIFACTS / "original" / "model.safetensors"
# The archived whole-source digest of Qwen3-0.6B (both archived manifests, P4 oracle).
ARCHIVED_SOURCE_DIGEST = "f721eb5889dbc0af8be196a5129a7c33920c1cfb3f95441f35b4219f915af7eb"
Json = dict[str, object]


def _golden() -> Json:
    return cast(Json, json.loads(GOLDEN.read_bytes()))


def _refused(call: Callable[[], object], code: ErrorCode, check: Check,
             tensor: str | None = None, *, error_type: type[Exception] = HF32Error) -> HF32Error:
    """Run ``call``; require exactly ``error_type`` with this message, code and check.

    A standalone decoder raises the HF32Error class of its own hash-loaded contract copy.
    """
    with pytest.raises(error_type) as caught:
        call()
    error = cast(HF32Error, caught.value)
    assert type(error) is error_type
    assert str(error) == code.value
    assert (error.code.value, error.check.value) == (code.value, check.value)
    if tensor is not None:
        assert error.tensor_name == tensor
    return error


def _spec_rows(specs: dict[str, TensorSpec]) -> list[Json]:
    return [{"name": name, "shape": list(spec.shape), "role": spec.role}
            for name, spec in specs.items()]


# --- profile registry and constants -----------------------------------------------------


def test_profile_registry_offers_exactly_the_two_model_profiles() -> None:
    assert list(PROFILES) == ["qwen3-32b", "qwen3-0.6b"]
    assert profile_named("qwen3-32b") is QWEN3_32B
    assert profile_named("qwen3-0.6b") is QWEN3_06B
    with pytest.raises(TypeError):
        PROFILES["test-synthetic"] = QWEN3_32B  # type: ignore[index]
    test_only = synthetic_profile({"a.weight": TensorSpec((1,), None)})
    assert isinstance(test_only, SyntheticProfile) and test_only.name not in PROFILES
    for name in (test_only.name, "qwen3-32B", "", None):
        _refused(partial(profile_named, name), ErrorCode.CONFIG, Check.SOURCE_CONFIG)


def test_qwen3_32b_profile_keeps_todays_values() -> None:
    assert dataclasses.asdict(QWEN3_32B) == {
        "name": "qwen3-32b", "model_id": "Qwen/Qwen3-32B",
        "revision": "9216db5781bf21249d130ec9da846c4624c16137",
        "pins_file": "hf32-input-pins.json",
        "pins_sha256": "bdabac6358b710f9bef50c7c9bc333f695fa90e047c37a8fd4c4cc708620c3f1",
        "shard_count": 17, "single_file": None, "tie_word_embeddings": False,
        "num_hidden_layers": 64, "hidden_size": 5120, "intermediate_size": 25600,
        "num_attention_heads": 64, "num_key_value_heads": 8, "head_dim": 128,
        "vocab_size": 151936,
    }
    assert QWEN3_32B.tied_groups() == []
    raw = (REPO / "configs" / "hf32-input-pins.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == QWEN3_32B.pins_sha256
    assert S.pins_path(QWEN3_32B) == REPO / "configs" / "hf32-input-pins.json"
    assert S.derive_tensor_specs(S.load_input_pins(QWEN3_32B), QWEN3_32B) == (
        QWEN3_32B.tensor_specs())


def test_qwen3_06b_profile_values_and_pins() -> None:
    raw = (REPO / "configs" / "q06b-input-pins.json").read_bytes()
    assert dataclasses.asdict(QWEN3_06B) == {
        "name": "qwen3-0.6b", "model_id": "Qwen/Qwen3-0.6B",
        "revision": "c1899de289a04d12100db370d81485cdf75e47ca",
        "pins_file": "q06b-input-pins.json",
        "pins_sha256": hashlib.sha256(raw).hexdigest(),
        "shard_count": 1, "single_file": "model.safetensors", "tie_word_embeddings": True,
        "num_hidden_layers": 28, "hidden_size": 1024, "intermediate_size": 3072,
        "num_attention_heads": 16, "num_key_value_heads": 8, "head_dim": 128,
        "vocab_size": 151936,
    }
    assert QWEN3_06B.tied_groups() == [["lm_head.weight", "model.embed_tokens.weight"]]
    pins = S.load_input_pins(QWEN3_06B)
    assert canonical_json(pins) == raw
    assert S.derive_tensor_specs(pins, QWEN3_06B) == QWEN3_06B.tensor_specs()
    assert pins["total_tensor_bytes"] == 1_503_264_768
    assert pins["single_file"] == "model.safetensors" and "weight_map" not in pins
    specs = QWEN3_06B.tensor_specs()
    assert len(specs) == 311 and sum(spec.role is not None for spec in specs.values()) == 196


@pytest.mark.parametrize("change,code", [
    ({"name": "Qwen3-32B"}, ErrorCode.CONFIG),
    ({"single_file": "model.safetensors"}, ErrorCode.CONFIG),
    ({"num_hidden_layers": 0}, ErrorCode.CONFIG),
    ({"tie_word_embeddings": 0}, ErrorCode.CONFIG),
    ({"revision": "g" * 40}, ErrorCode.INTEGRITY),
    ({"pins_sha256": "0" * 63}, ErrorCode.INTEGRITY),
    ({"pins_file": "../pins.json"}, ErrorCode.INTEGRITY),
], ids=["name", "single-file-shards", "zero-layers", "tie-type", "revision", "pins-hash",
        "pins-path"])
def test_malformed_profile_values_are_refused(change: dict[str, Any], code: ErrorCode) -> None:
    check = Check.SOURCE_CONFIG if code is ErrorCode.CONFIG else Check.SCHEMA
    _refused(lambda: dataclasses.replace(QWEN3_32B, **change), code, check)


def test_contract_names_the_hqq8_arm_bit_widths_and_formats() -> None:
    assert [arm.value for arm in Arm] == ["original", "hqq4", "hqq8", "magnitude"]
    assert dict(HQQ_NBITS) == {Arm.HQQ4: 4, Arm.HQQ8: 8}
    assert dict(PACKAGE_FORMATS) == {
        Arm.ORIGINAL: "cloud32-original-v1", Arm.HQQ4: "cloud32-hqq4-v1",
        Arm.HQQ8: "cloud32-hqq8-v1", Arm.MAGNITUDE: "cloud32-magnitude-v1",
    }


@pytest.mark.parametrize("arm", ["hqq4", "hqq8"])
def test_hqq_package_entries_carry_their_bit_width(arm: str) -> None:
    row = package_manifest(arm)
    parsed = parse_package_manifest(canonical_json(row), expected_contract_sha256="2" * 64,
                                    expected_source_pin=QWEN3_32B.revision, profile=QWEN3_32B)
    assert parsed.arm is Arm(arm)
    assert {entry.nbits for entry in parsed.tensors if entry.role is not None} == {
        HQQ_NBITS[Arm(arm)]}
    assert {entry.nbits for entry in parsed.tensors if entry.role is None} == {None}


@pytest.mark.parametrize("case", [
    "hqq8-label-on-4", "hqq4-label-on-8", "bool-width", "missing-width", "magnitude-width",
    "untouched-width",
])
def test_hqq_bit_width_field_is_exact(case: str) -> None:
    arm = "hqq8" if case in {"hqq4-label-on-8", "untouched-width"} else "hqq4"
    if case == "magnitude-width":
        arm = "magnitude"
    row = package_manifest(arm)
    tensors = row["tensors"]
    target = next(item for item in tensors if item["role"] is not None)
    untouched = next(item for item in tensors if item["role"] is None)
    label = {"hqq8-label-on-4": Arm.HQQ8, "hqq4-label-on-8": Arm.HQQ4}.get(case, Arm(arm))
    if case == "hqq8-label-on-4":
        target["nbits"] = 4
    elif case == "hqq4-label-on-8":
        target["nbits"] = 8
    elif case == "bool-width":
        target["nbits"] = True
    elif case == "missing-width":
        del target["nbits"]
    elif case == "magnitude-width":
        target["nbits"] = 4
    else:
        untouched["nbits"] = 8
    entry = target if case != "untouched-width" else untouched
    files = {cast(list[str], entry["payloads"])[0]}
    _refused(lambda: parse_tensor_entry(entry, arm=label, files=files), ErrorCode.INTEGRITY,
             Check.SCHEMA)


# --- 32B equivalence against the 276daef golden file ------------------------------------


# Every masked field of the P2a golden (RU-A review 1, F12); list items are named by path.
P2A_MASKED_PATHS = [
    f"/synthetic/magnitude/{part}" for part in (
        "encode/files/hf32_contract.py/nbytes", "encode/files/hf32_contract.py/sha256",
        "encode/files/hf32_decoder.py/nbytes", "encode/files/hf32_decoder.py/sha256",
        "encode/files/manifest.json/sha256", "encode/manifest_sha256", "encode/package_bytes",
        "manifest/contract_sha256",
        "manifest/files/hf32_contract.py/nbytes", "manifest/files/hf32_contract.py/sha256",
        "manifest/files/hf32_decoder.py/nbytes", "manifest/files/hf32_decoder.py/sha256",
        "manifest/format",
        "validate/files/hf32_contract.py/nbytes", "validate/files/hf32_contract.py/sha256",
        "validate/files/hf32_decoder.py/nbytes", "validate/files/hf32_decoder.py/sha256",
        "validate/files/manifest.json/sha256", "validate/manifest_sha256",
        "validate/package_bytes")
] + ["/synthetic/original/manifest/contract_sha256"]


def test_golden_masks_exactly_the_p2a_permitted_fields() -> None:
    """The committed P2a golden masks only the permitted fields, so a golden written with a
    wider mask fails; the working-tree mask helper holds the same rule (RU-A review 1, F12)."""
    assert GH.masked_paths(_golden(), marker=G.MASK) == P2A_MASKED_PATHS
    assert (G.MASK, G.MASKED_TOP_LEVEL, G.EMBEDDED_CODE) == (
        "<masked>", ("contract_sha256", "format", "nbits"),
        ("hf32_contract.py", "hf32_decoder.py", "hf32_hqq_decoder.py"))


def test_golden_file_names_its_generator() -> None:
    generator = cast(Json, _golden()["generator"])
    assert generator["source_commit"] == G.GOLDEN_COMMIT
    assert generator["script"] == "scripts/build_golden_hf32.py"
    assert generator["python_major_minor"] == "3.11"
    assert generator["python"] == "3.11.5"


def test_qwen3_32b_spec_list_equals_golden() -> None:
    expected = _golden()["specs"]
    assert len(cast(list[object], expected)) == 707
    assert _spec_rows(QWEN3_32B.tensor_specs()) == expected
    assert _spec_rows(qwen32_tensor_specs()) == expected


def test_anchor_framing_equals_golden() -> None:
    framing = cast(Json, _golden()["framing"])
    assert set(framing) == {label for label, _ in G.FRAMING}
    for label, rows in G.FRAMING:
        assert streamed_state_anchor(G.framing_records(rows)) == framing[label], label


@dataclasses.dataclass(frozen=True)
class GoldenRun:
    root: Path
    pins: Json
    profile: SyntheticProfile
    source: S.SourceManifest
    package: Path
    manifest_raw: bytes
    encoded: Json
    replayed: Json
    decoded: str


@pytest.fixture(scope="module")
def golden_run(tmp_path_factory: pytest.TempPathFactory) -> GoldenRun:
    """The P2a code on the golden synthetic source, under its 32B-identity test profile."""
    root = tmp_path_factory.mktemp("golden-run")
    golden = cast(Json, _golden()["synthetic"])
    pairs = [(cast(str, row["name"]), cast(str | None, row["role"]))
             for row in cast(list[Json], _golden()["specs"])]
    pins, specs = G.build_snapshot(root / "snapshot", S.load_input_pins(QWEN3_32B),
                                   write_shard, pairs)
    assert specs == golden["specs"]
    profile = synthetic_profile(
        {cast(str, row["name"]): TensorSpec(tuple(cast(list[int], row["shape"])),
                                            cast(str | None, row["role"])) for row in specs},
        name="test-golden-32b", pins=pins)
    source = S.build_source_manifest(root / "snapshot", pins, profile=profile)
    package = root / "magnitude"
    encoded = hf32_codec.encode_magnitude(source, package, workers=1, profile=profile)
    replayed = hf32_codec.validate_magnitude(source, package, workers=1, profile=profile)
    decoded = hf32_decoder.decode(package, root / "dense", cast(str, encoded["state_anchor"]),
                                  profile=profile)
    return GoldenRun(root, pins, profile, source, package,
                     (package / "manifest.json").read_bytes(), encoded, replayed, decoded)


def test_golden_profile_is_the_32b_identity_with_small_shapes(golden_run: GoldenRun) -> None:
    profile = golden_run.profile
    for field in dataclasses.fields(Profile):
        if field.name not in {"name", "pins_sha256"}:
            assert getattr(profile, field.name) == getattr(QWEN3_32B, field.name), field.name
    assert list(profile.tensor_specs()) == list(QWEN3_32B.tensor_specs())
    assert [spec.role for spec in profile.tensor_specs().values()] == [
        spec.role for spec in QWEN3_32B.tensor_specs().values()]


def test_synthetic_source_manifest_equals_golden(golden_run: GoldenRun) -> None:
    import torch

    golden = cast(Json, _golden()["synthetic"])
    expected = cast(Json, golden["source"])
    source = golden_run.source
    assert hashlib.sha256(canonical_json(golden_run.pins)).hexdigest() == golden["pins_sha256"]
    assert golden_run.pins["files"] == golden["files"]
    assert source.revision == expected["revision"] == QWEN3_32B.revision
    assert G.jsonable(source.files) == expected["files"]
    assert [{"name": t.name, "shape": list(t.shape), "role": t.role, "shard_id": t.shard_id,
             "offset": t.offset, "nbytes": t.nbytes, "sha256": t.sha256}
            for t in source.tensors] == expected["tensors"]
    assert source.state_anchor == expected["state_anchor"] == expected["state_digest"]
    state = {t.name: torch.frombuffer(bytearray(b"".join(t.blocks())),
                                      dtype=torch.bfloat16).reshape(t.shape)
             for t in source.tensors}
    assert state_digest(state) == expected["state_digest"]


def test_magnitude_package_equals_golden_with_permitted_fields_masked(
    golden_run: GoldenRun,
) -> None:
    golden = cast(Json, cast(Json, _golden()["synthetic"])["magnitude"])
    manifest = cast(Json, json.loads(golden_run.manifest_raw))
    assert G.mask_manifest(manifest) == golden["manifest"]
    assert G.mask_summary(golden_run.encoded) == golden["encode"]
    assert G.mask_summary(golden_run.replayed) == golden["validate"]
    assert golden_run.decoded == golden["decode_anchor"] == golden_run.encoded["state_anchor"]
    # The masked fields hold the P2a values.
    assert manifest["format"] == "cloud32-magnitude-v1"
    assert manifest["contract_sha256"] == hf32_decoder.CONTRACT_SHA256
    assert "nbits" not in manifest
    assert all("nbits" not in cast(Json, row) for row in cast(list[object], manifest["tensors"]))


def test_original_manifest_equals_golden_with_permitted_fields_masked(
    golden_run: GoldenRun,
) -> None:
    golden = cast(Json, cast(Json, _golden()["synthetic"])["original"])
    manifest = hf32_hqq.build_original_manifest(
        golden_run.source, source_pin=golden_run.source.revision, profile=golden_run.profile)
    assert G.mask_manifest(cast(Json, G.jsonable(manifest))) == golden["manifest"]
    assert all(entry.nbits is None for entry in manifest.tensors)
    assert hf32_hqq.original_inventory(golden_run.source) == golden["inventory"]


# --- profile fixtures that must fail ----------------------------------------------------


@pytest.mark.parametrize("change", [
    {"tie_word_embeddings": True},
    {"num_hidden_layers": 63},
    {"intermediate_size": 25601},
    {"intermediate_size": 25599},
    {"revision": "0" * 40},
    {"model_id": "Qwen/Qwen3-14B"},
], ids=["tie-flipped", "layers-63", "intermediate-plus-one", "intermediate-minus-one",
        "wrong-revision", "wrong-model"])
def test_changed_32b_profile_is_refused_by_the_real_pins(change: dict[str, Any]) -> None:
    profile = dataclasses.replace(QWEN3_32B, **change)
    pins = S.load_input_pins(QWEN3_32B)
    _refused(lambda: S.derive_tensor_specs(pins, profile), ErrorCode.CONFIG,
             Check.SOURCE_CONFIG)


def test_profile_pins_hash_and_layout_are_bound() -> None:
    pins32 = S.load_input_pins(QWEN3_32B)
    _refused(lambda: S.derive_tensor_specs(pins32, QWEN3_06B), ErrorCode.CONFIG,
             Check.SOURCE_CONFIG)
    _refused(lambda: S.load_input_pins(QWEN3_06B, S.pins_path(QWEN3_32B)),
             ErrorCode.FREEZE_MISMATCH, Check.SOURCE_CONFIG)
    single = dataclasses.replace(QWEN3_32B, shard_count=1, single_file="model.safetensors")
    _refused(lambda: S.derive_tensor_specs(pins32, single), ErrorCode.INTEGRITY,
             Check.SOURCE_INDEX)
    sharded = dataclasses.replace(QWEN3_06B, single_file=None)
    pins06 = S.load_input_pins(QWEN3_06B)
    _refused(lambda: S.derive_tensor_specs(pins06, sharded), ErrorCode.INTEGRITY,
             Check.SOURCE_INDEX)


def _tied_snapshot(root: Path, *, lm_head: bytes | None, tie: bool) -> tuple[Json, Profile]:
    """A tiny single-file snapshot under a 0.6B-like (tied) or 32B-like (untied) identity.

    ``lm_head=None`` leaves the head out of the file while the profile still lists it.
    """
    root.mkdir()
    rows: list[tuple[str, tuple[int, ...], bytes]] = [
        ("model.embed_tokens.weight", (2, 2), bytes.fromhex("0000803f0080bf3f")),
        ("model.layers.0.mlp.up_proj.weight", (1, 128), b"\x80\x3f" * 128),
    ]
    if lm_head is not None:
        rows.insert(0, ("lm_head.weight", (2, 2), lm_head))
    write_shard(root / "model.safetensors", rows)
    base = QWEN3_06B if tie else QWEN3_32B
    config = dict(base.config_fields(), attention_bias=False)
    config_raw = canonical_json(config)
    (root / "config.json").write_bytes(config_raw)
    files = [G._file_row(path) for path in sorted(root.iterdir())]
    pins: Json = {"schema_version": 1, "model_id": "test/tied", "revision": "1" * 40,
                  "config": config, "config_sha256": hashlib.sha256(config_raw).hexdigest(),
                  "files": files, "single_file": "model.safetensors",
                  "total_tensor_bytes": 8 + 8 + 256}
    specs = {"lm_head.weight": TensorSpec((2, 2), None),
             "model.embed_tokens.weight": TensorSpec((2, 2), None),
             "model.layers.0.mlp.up_proj.weight": TensorSpec((1, 128), "mlp.up_proj")}
    profile = synthetic_profile(specs, base=base, name="test-tied", pins=pins,
                                model_id="test/tied", revision="1" * 40, shard_count=1,
                                single_file="model.safetensors")
    return pins, profile


def test_tied_profile_accepts_an_aliased_lm_head(tmp_path: Path) -> None:
    pins, profile = _tied_snapshot(tmp_path / "s", lm_head=bytes.fromhex("0000803f0080bf3f"),
                                   tie=True)
    assert profile.tied_groups() == [["lm_head.weight", "model.embed_tokens.weight"]]
    source = S.build_source_manifest(tmp_path / "s", pins, profile=profile)
    digests = {t.name: t.sha256 for t in source.tensors}
    assert digests["lm_head.weight"] == digests["model.embed_tokens.weight"]


def test_tied_profile_with_a_differing_lm_head_is_refused(tmp_path: Path) -> None:
    pins, profile = _tied_snapshot(tmp_path / "s", lm_head=bytes.fromhex("0000803f0080c03f"),
                                   tie=True)
    _refused(lambda: S.build_source_manifest(tmp_path / "s", pins, profile=profile),
             ErrorCode.INTEGRITY, Check.SOURCE_TENSOR, "lm_head.weight")


def test_untied_profile_missing_lm_head_is_refused(tmp_path: Path) -> None:
    pins, profile = _tied_snapshot(tmp_path / "s", lm_head=None, tie=False)
    assert profile.tied_groups() == []
    error = _refused(lambda: S.build_source_manifest(tmp_path / "s", pins, profile=profile),
                     ErrorCode.INTEGRITY, Check.SOURCE_HEADER)
    assert error.shard_id == "model.safetensors"
    wire = package_manifest("magnitude")
    wire["tensors"] = [row for row in wire["tensors"] if row["name"] != "lm_head.weight"]
    _refused(lambda: parse_package_manifest(
        canonical_json(wire), expected_contract_sha256="2" * 64,
        expected_source_pin=QWEN3_32B.revision, profile=QWEN3_32B),
        ErrorCode.INTEGRITY, Check.SCHEMA)


def test_tied_alias_is_checked_by_each_threaded_function(golden_run: GoldenRun) -> None:
    """A tied variant of the golden profile meets the synthetic, untied lm_head words."""
    tied = dataclasses.replace(golden_run.profile, tie_word_embeddings=True)
    source = golden_run.source
    digests = {t.name: t.sha256 for t in source.tensors}
    assert digests["lm_head.weight"] != digests["model.embed_tokens.weight"]
    head = "lm_head.weight"
    _refused(lambda: hf32_codec._source(source, 1, tied), ErrorCode.INTEGRITY,
             Check.SOURCE_TENSOR, head)
    _refused(lambda: hf32_hqq._check_source(source, tied), ErrorCode.INTEGRITY,
             Check.SOURCE_TENSOR, head)
    _refused(lambda: hf32_load.load_sharded_model(
        source, golden_run.root, "cpu", expected_config_sha256="0" * 64, profile=tied),
        ErrorCode.INTEGRITY, Check.LOAD, head)
    _refused(lambda: parse_package_manifest(
        golden_run.manifest_raw, expected_contract_sha256=hf32_decoder.CONTRACT_SHA256,
        expected_source_pin=QWEN3_32B.revision, profile=tied),
        ErrorCode.INTEGRITY, Check.PACKAGE, head)
    wire = package_manifest("magnitude")
    for row in wire["tensors"]:
        if row["name"] == head:
            row["source_sha256"] = row["decoded_sha256"] = "e" * 64
    tied32 = dataclasses.replace(QWEN3_32B, tie_word_embeddings=True)
    _refused(lambda: parse_package_manifest(
        canonical_json(wire), expected_contract_sha256="2" * 64,
        expected_source_pin=QWEN3_32B.revision, profile=tied32),
        ErrorCode.INTEGRITY, Check.PACKAGE, head)


def test_profile_mismatch_is_refused_by_each_threaded_function(
    golden_run: GoldenRun, tmp_path: Path,
) -> None:
    """The golden 32B-identity source and package against the 0.6B profile, and against
    the real 32B profile (same revision, different shapes)."""
    source, package, wrong = golden_run.source, golden_run.package, QWEN3_06B
    anchor = cast(str, golden_run.encoded["state_anchor"])
    manifest_sha = hashlib.sha256(golden_run.manifest_raw).hexdigest()
    _refused(lambda: S.build_source_manifest(golden_run.root / "snapshot", golden_run.pins,
                                             profile=wrong), ErrorCode.CONFIG,
             Check.SOURCE_CONFIG)
    _refused(lambda: parse_package_manifest(
        golden_run.manifest_raw, expected_contract_sha256=hf32_decoder.CONTRACT_SHA256,
        expected_source_pin=QWEN3_32B.revision, profile=wrong),
        ErrorCode.FREEZE_MISMATCH, Check.PACKAGE)
    _refused(lambda: hf32_codec._source(source, 1, wrong), ErrorCode.CONFIG,
             Check.SOURCE_CONFIG)
    _refused(lambda: hf32_codec._manifest(package, source, wrong), ErrorCode.FREEZE_MISMATCH,
             Check.PACKAGE)
    _refused(lambda: hf32_codec.encode_magnitude(source, tmp_path / "package", profile=wrong),
             ErrorCode.CONFIG, Check.SOURCE_CONFIG)
    assert not (tmp_path / "package").exists()
    _refused(lambda: hf32_codec.validate_magnitude(source, package, profile=wrong),
             ErrorCode.CONFIG, Check.SOURCE_CONFIG)
    _refused(lambda: hf32_hqq._check_source(source, wrong), ErrorCode.INTEGRITY,
             Check.SOURCE_TENSOR)
    _refused(lambda: hf32_hqq.build_original_manifest(source, source_pin=source.revision,
                                                      profile=wrong),
             ErrorCode.INTEGRITY, Check.SOURCE_TENSOR)
    magnitude_error, hqq_error = hf32_decoder.ContractError, hf32_hqq_decoder.C.HF32Error
    _refused(lambda: hf32_decoder.package_manifest(package, profile=wrong),
             ErrorCode.FREEZE_MISMATCH, Check.PACKAGE, error_type=magnitude_error)
    _refused(lambda: hf32_decoder.decode(package, tmp_path / "dense", anchor, profile=wrong),
             ErrorCode.FREEZE_MISMATCH, Check.PACKAGE, error_type=magnitude_error)
    assert not (tmp_path / "dense").exists()
    _refused(lambda: hf32_hqq_decoder.verify_package(
        package, expected_source_pin=QWEN3_32B.revision, expected_manifest_sha256=manifest_sha,
        profile=wrong), ErrorCode.FREEZE_MISMATCH, Check.PACKAGE, error_type=hqq_error)
    _refused(lambda: hf32_load.load_sharded_model(
        source, golden_run.root, "cpu", expected_config_sha256="0" * 64, profile=wrong),
        ErrorCode.CONFIG, Check.LOAD)
    # Same revision, real 32B shapes: the spec lists differ.
    real = QWEN3_32B
    first = source.tensors[0].name
    _refused(lambda: hf32_codec._source(source, 1, real), ErrorCode.INTEGRITY,
             Check.SOURCE_TENSOR, first)
    _refused(lambda: hf32_hqq._check_source(source, real), ErrorCode.INTEGRITY,
             Check.SOURCE_TENSOR)
    _refused(lambda: parse_package_manifest(
        golden_run.manifest_raw, expected_contract_sha256=hf32_decoder.CONTRACT_SHA256,
        expected_source_pin=QWEN3_32B.revision, profile=real),
        ErrorCode.INTEGRITY, Check.SCHEMA)
    _refused(lambda: hf32_load.load_sharded_model(
        source, golden_run.root, "cpu", expected_config_sha256="0" * 64, profile=real),
        ErrorCode.CONFIG, Check.LOAD)


def test_standalone_decoder_command_takes_a_named_profile(golden_run: GoldenRun,
                                                          tmp_path: Path) -> None:
    """The decoder CLI resolves only named profiles; a test-only name is a coded refusal."""
    import subprocess
    import sys

    child = subprocess.run(
        [sys.executable, "-I", "-B", str(REPO / "quantlab/hf32_decoder.py"),
         str(golden_run.package), str(tmp_path / "dense"),
         cast(str, golden_run.encoded["state_anchor"]), golden_run.profile.name],
        cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert child.returncode == 1 and child.stderr == ""
    assert json.loads(child.stdout) == {
        "code": "CONFIG", "stage": None, "check_id": "source_config", "tensor_name": None,
        "shard_id": None, "chunk_range": None,
    }
    assert not (tmp_path / "dense").exists()


# --- 0.6B against the archive -------------------------------------------------------------


@pytest.mark.requires_real
@needs_artifacts
def test_q06b_profile_tensors_equal_the_archived_inventory_and_manifests() -> None:
    raw = (ARTIFACTS / "environment" / "source-inventory.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == INVENTORY_SHA256
    inventory = cast(Json, json.loads(raw))
    expected: list[tuple[object, tuple[int, ...], object]] = [
        (row["name"], tuple(cast(list[int], row["shape"])), row["target"])
        for row in cast(list[Json], inventory["tensors"])]
    specs = QWEN3_06B.tensor_specs()
    actual = [(name, spec.shape, spec.role is not None) for name, spec in specs.items()]
    assert actual == expected
    assert (len(actual), sum(target for *_, target in actual)) == (311, 196)
    assert len(actual) - 196 == 115
    rows = {cast(str, row["name"]): row for row in cast(list[Json], inventory["tensors"])}
    assert rows["lm_head.weight"]["sha256"] == rows["model.embed_tokens.weight"]["sha256"]
    for relative in Q.ARCHIVED_MANIFESTS:
        manifest = cast(Json, json.loads((ARTIFACTS / relative).read_bytes()))
        assert manifest["source_sha256"] == ARCHIVED_SOURCE_DIGEST
        tensors = cast(dict[str, Json], manifest["tensors"])
        assert [(name, tuple(cast(list[int], row["shape"])), row["target"])
                for name, row in tensors.items()] == expected, relative
        assert {name: row["source_sha256"] for name, row in tensors.items()} == {
            name: row["sha256"] for name, row in rows.items()}, relative


@pytest.mark.requires_real
@needs_artifacts
def test_q06b_pins_rebuild_from_the_archive() -> None:
    """In a gate run the pins must come from the real model file, not from the constants that
    ``build_q06b_pins`` falls back on when the file is absent (RU-A review 1, F28)."""
    raw, notes = Q.build(ARTIFACTS)
    if notes and gate_run():
        pytest.fail("a gate run requires the pins rebuilt from the real files: " + "; ".join(notes))
    assert raw == (REPO / "configs" / "q06b-input-pins.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == QWEN3_06B.pins_sha256


@pytest.mark.requires_real
@needs_artifacts
@pytest.mark.skipif(not MODEL_FILE.is_file(), reason=(
    "artifacts/original/model.safetensors absent (deleted after the 2026-10-16 archive "
    "upload); restore it to run the real 0.6B source-manifest check"))
def test_q06b_real_source_manifest_reproduces_the_archive() -> None:
    report = Q.verify_source(ARTIFACTS)
    assert report["state_anchor"] == ARCHIVED_SOURCE_DIGEST
    assert report["inventory_tensor_matches"] == report["tensors"] == 311
    for relative in Q.ARCHIVED_MANIFESTS:
        row = cast(Json, report[relative])
        assert row["source_sha256_matches"] is True
        assert row["tensor_matches"] == row["tensors"] == 311
