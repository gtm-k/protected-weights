"""Synthetic packages; production authority is never replaced by fixture input."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import cast

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from quantlab import PilotError
from quantlab.decoder import FixtureAuthority
from tests.test_numerics import golden


def api(name: str) -> ModuleType:
    assert importlib.util.find_spec("quantlab." + name) is not None, name + " API missing"
    return importlib.import_module("quantlab." + name)


def fixture(
    tmp_path: Path, words: list[list[int]], *, duplicate: bool = False
) -> tuple[Path, FixtureAuthority]:
    from scripts.prepare_inputs import build_source_inventory

    source = tmp_path / "source"
    source.mkdir()
    tensor = torch.from_numpy(np.array(words, dtype=np.uint16).view(np.int16)).view(torch.bfloat16)
    name = "model.layers.0.self_attn.q_proj.weight"
    state = {name: tensor, "physical_head": torch.tensor([-0.0, 1.0], dtype=torch.bfloat16)}
    if duplicate:
        state["model.layers.0.self_attn.k_proj.weight"] = tensor.clone()
    save_file(state, str(source / "model.safetensors"))
    for asset in api("decoder").ASSETS:
        (source / asset).write_bytes(b"synthetic asset")
    inv = build_source_inventory(source / "model.safetensors")
    raw = (json.dumps(inv, indent=2, allow_nan=False) + "\n").encode()
    authority = api("decoder").FixtureAuthority(raw, hashlib.sha256(raw).hexdigest())
    return source, authority


def encode(
    tmp_path: Path,
    words: list[list[int]],
    selector: str = "prime",
    *,
    chunk_rows: int = 256,
    duplicate: bool = False,
) -> tuple[Path, Path, FixtureAuthority, dict[str, object]]:
    source, authority = fixture(tmp_path, words, duplicate=duplicate)
    package = tmp_path / "package"
    result = api("codec")._encode_fixture(
        source, package, selector, authority, chunk_rows=chunk_rows
    )
    return source, package, authority, cast(dict[str, object], result)


def test_payload_external_golden_and_return_contract(tmp_path: Path) -> None:
    source, package, authority, result = encode(tmp_path, [[0x3F80, 0x3F00, 0]])
    assert (package / "payload.bin").read_bytes().hex() == "01803f1c0000003f"
    assert set(result) == {
        "schema_version",
        "selector",
        "source_sha256",
        "package_files",
        "complete_bytes",
        "checkpoint_bytes",
        "target_numel",
        "protected_count",
        "eligible_count",
        "diagnostics",
        "payload_bytes",
        "target_record_json_bytes",
    }
    checked = api("validation")._validate_fixture(source, package, authority)
    assert checked["valid"] and checked["weights_checked"] == 3
    assert checked["verified_diagnostics"] == result["diagnostics"]
    assert api("decoder")._decode_fixture(package, authority)["physical_head"].view(
        torch.int16
    ).tolist() == [-32768, 16256]


def test_two_tensor_absolute_offsets_external_golden(tmp_path: Path) -> None:
    _, package, _, _ = encode(tmp_path, [[0x3F80, 0x3F00, 0]], duplicate=True)
    assert (package / "payload.bin").read_bytes().hex() == "01803f1c0000003f" * 2
    manifest = json.loads((package / "manifest.json").read_bytes())
    assert [r["mask"]["offset"] for r in manifest["tensors"]] == [0, 8]


def test_chunk_size_independent_streams_and_manifest(tmp_path: Path) -> None:
    words = [[0x3F80, 0x3F00, 0x3C00, 0, 0x8000, 0x3F33, 0x3D90, 0x3E80, 0x3E00]] * 7
    outputs = []
    for size in (1, 2, 3, 256):
        directory = tmp_path / str(size)
        directory.mkdir()
        _, package, _, result = encode(directory, words, chunk_rows=size)
        outputs.append(
            (
                (package / "payload.bin").read_bytes(),
                (package / "manifest.json").read_bytes(),
                result["diagnostics"],
            )
        )
    assert all(item == outputs[0] for item in outputs)


@pytest.mark.parametrize(
    "case", cast(list[dict[str, object]], golden()["group_cases"]), ids=lambda x: str(x["id"])
)
def test_all_group_packages_independent_validation(tmp_path: Path, case: dict[str, object]) -> None:
    words = [[int(str(x), 16) for x in cast(list[str], case["source_bf16"])]]
    source, package, authority, result = encode(tmp_path, words, str(case["selector"]))
    verified = api("validation")._validate_fixture(source, package, authority)
    assert verified["verified_diagnostics"] == result["diagnostics"]
    state = api("decoder")._decode_fixture(package, authority)
    target = (
        state["model.layers.0.self_attn.q_proj.weight"].view(torch.int16).numpy().view(np.uint16)
    )
    assert target.reshape(-1).tolist() == [
        int(str(x), 16) for x in cast(list[str], case["decoded_bf16"])
    ]


def test_existing_package_refused_and_failed_attempt_retained(tmp_path: Path) -> None:
    source, package, authority, _ = encode(tmp_path, [[0x3F80, 0]])
    with pytest.raises(PilotError):
        api("codec")._encode_fixture(source, package, "prime", authority)
    bad = tmp_path / "bad"
    with pytest.raises(PilotError):
        api("codec")._encode_fixture(source, bad, "bad-selector", authority)
    assert not bad.exists()
    assert list(tmp_path.glob("bad.attempt-*"))


def test_public_encoder_rejects_fixture_authority(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, authority = fixture(tmp_path, [[0x3F80]])
    path = tmp_path / "inventory.json"
    path.write_bytes(authority.raw)

    def forbidden(*args: object, **kwargs: object) -> object:
        raise AssertionError("public encoder passed untrusted inventory authority")

    # If the trust pin is bypassed, the valid fixture reaches this source guard.
    # A later public-validator rejection cannot hide that boundary regression.
    monkeypatch.setattr(api("codec"), "safetensor_spans", forbidden)
    with pytest.raises(PilotError) as caught:
        api("codec").encode_checkpoint(source, tmp_path / "out", "prime", path)
    assert isinstance(caught.value.__cause__, api("decoder").DecodeError)
    assert getattr(caught.value.__cause__, "reason", None) == "inventory hash"


@pytest.mark.parametrize("length", range(18))
def test_continuous_lsb_code_vectors(length: int) -> None:
    symbols = [i % 7 for i in range(length)]
    golden_hex = ['', '00', '08', '8800', '8806', '8846', '88c602', '88c61a', '88c61a', '88c61a01', '88c61a11', '88c61ad100', '88c61ad108', '88c61ad158', '88c61ad15803', '88c61ad15803', '88c61ad15823', '88c61ad1582302']
    expected = bytes.fromhex(golden_hex[length])
    writer = api("codec").BitWriter(3)
    for start in range(0, length, 2):
        writer.extend(np.array(symbols[start : start + 2], dtype=np.uint8))
    assert writer.finish() == expected
    assert api("decoder").unpack_bits(expected, length, 3).tolist() == symbols


def test_fixed_pack_byte_goldens() -> None:
    writer = api("codec").BitWriter(3)
    writer.extend(np.array([0, 3, 6], dtype=np.uint8))
    assert writer.finish().hex() == "9801"
    writer = api("codec").BitWriter(3)
    writer.extend(np.array([3] * 8, dtype=np.uint8))
    assert writer.finish().hex() == "dbb66d"


def test_full_diagnostics_literals_and_scalar_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, package, authority, result = encode(tmp_path, [[0x3F80, 0x3F00, 0x8000]] * 3)
    diag = cast(dict[str, object], result["diagnostics"])
    levels = cast(list[dict[str, object]], diag["levels"])
    matrices = cast(list[dict[str, object]], diag["matrices"])
    assert diag["groups"] == 3
    assert diag["chosen_p_counts"] == {"2": 3, "3": 0, "5": 0, "7": 0}
    assert diag["eligible_zero_count"] == 3 and diag["negative_zero_to_positive_count"] == 3
    assert levels[0]["source_count"] == 3
    assert levels[64]["eligible_count"] == 3
    assert levels[127]["protected_count"] == 3
    assert levels[127]["counterfactual_avoided_sse"] == 0.0
    assert matrices[0]["sse"] == 0.0
    validator = api("validation")
    assert validator._sample_indices(3) == [0, 1, 2]
    calls: list[object] = []
    original = validator._scalar_group

    def checked_scalar(words: object, selector: str) -> object:
        calls.append(words)
        return original(words, selector)

    monkeypatch.setattr(validator, "_scalar_group", checked_scalar)
    checked = validator._validate_fixture(source, package, authority)
    assert checked["valid"] and len(calls) == 3


def test_validator_independent_from_encoder_helpers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, package, authority, _ = encode(tmp_path, [[0x3F80, 0x3F00, 0]])

    def forbidden(*args: object, **kwargs: object) -> object:
        raise AssertionError("encoder numerical path was called")

    monkeypatch.setattr(api("numerics"), "quantize_rows", forbidden)
    monkeypatch.setattr(api("numerics"), "magnitude_levels", forbidden)
    assert api("validation")._validate_fixture(source, package, authority)["valid"]



def test_no_search_and_counterfactual_exclusion_literals(tmp_path: Path) -> None:
    first = tmp_path / 'protected'
    first.mkdir()
    _, _, _, result = encode(first, [[0x3f80]])
    diag = cast(dict[str, object], result['diagnostics'])
    levels = cast(list[dict[str, object]], diag['levels'])
    assert diag['no_eligible_groups'] == 1
    assert diag['all_zero_groups'] == 0 and diag['scale_tie_groups'] == 0
    assert diag['chosen_p_counts'] == {'2': 0, '3': 0, '5': 0, '7': 0}
    assert levels[127]['counterfactual_avoided_sse'] is None
    assert levels[127]['counterfactual_excluded_count'] == 1
    second = tmp_path / 'zeros'
    second.mkdir()
    _, _, _, result = encode(second, [[0x8000, 0]])
    diag = cast(dict[str, object], result['diagnostics'])
    matrix = cast(list[dict[str, object]], diag['matrices'])[0]
    assert diag['all_zero_groups'] == 1 and diag['no_eligible_groups'] == 0
    assert diag['all_eligible_zero_groups'] == 1 and diag['eligible_zero_count'] == 2
    assert diag['new_zero_count'] == 0 and diag['negative_zero_to_positive_count'] == 1
    assert matrix['relative_frobenius_error'] is None
    assert matrix['relative_frobenius_reason'] == 'ZERO_DENOMINATOR'


def test_literal_level_counterfactual_from_protected_one(tmp_path: Path) -> None:
    # Fib protects level1, but lacks max127; chosen p2 turns protected1/128 into0.
    _, _, _, result = encode(tmp_path, [[0x3f80, 0x3c00]], 'fibonacci')
    diag = cast(dict[str, object], result['diagnostics'])
    levels = cast(list[dict[str, object]], diag['levels'])
    assert levels[1]['protected_count'] == 1
    assert levels[1]['counterfactual_avoided_sse'] == 1 / 16384
    assert levels[1]['counterfactual_excluded_count'] == 0
    assert diag['max_level_protected_groups'] == 0


def test_matrix_multigroup_and_chunk_bit_identical(tmp_path: Path) -> None:
    words = [[0x3f80] + [0x3d90] * 127 + [0x3f80, 0x8000, 0x3e00]] * 5
    outputs = []
    for size in (1, 2, 3, 256):
        root = tmp_path / str(size)
        root.mkdir()
        _, package, _, result = encode(root, words, 'union', chunk_rows=size)
        outputs.append(((package / 'manifest.json').read_bytes(), (package / 'payload.bin').read_bytes(), result['diagnostics']))
    assert all(value == outputs[0] for value in outputs)



@pytest.mark.parametrize('word,p,clipped,sse', [(0x3eaa, 3, 0, 127 / 262144), (0x3e12, 7, 1, (1 - 0.427734375) ** 2)])
def test_clipping_counts_preclamp_magnitude_not_symbol_three(tmp_path: Path, word: int, p: int, clipped: int, sse: float) -> None:
    import struct
    _, _, _, result = encode(tmp_path, [[0x3f80] + [word] * 127], 'fibonacci')
    diag = cast(dict[str, object], result['diagnostics'])
    by_p = cast(dict[str, dict[str, int]], diag['by_p'])
    matrices = cast(list[dict[str, object]], diag['matrices'])
    assert diag['clipped_count'] == clipped and diag['clipped_max_count'] == clipped
    assert by_p[str(p)] == {'groups': 1, 'eligible_count': 128, 'eligible_zero_count': 0, 'clipped_count': clipped}
    assert matrices[0]['sse'] == sse
    if clipped:
        scale = cast(float, struct.unpack('<f', struct.pack('<f', 1 / 7))[0])
        assert diag['max_clipped_ratio'] == 1 / scale
    else:
        assert diag['max_clipped_ratio'] is None


def test_public_package_inspection_has_no_fixture_authority_override(tmp_path: Path) -> None:
    _, package, authority, _ = encode(tmp_path, [[0x3F80]])
    with pytest.raises(TypeError):
        api("decoder").inspect_package(package, authority)
    with pytest.raises(api("decoder").DecodeError, match="inventory hash"):
        api("decoder").inspect_package(package)
    assert api("decoder")._inspect_fixture(package, authority).inventory.sha256 == authority.sha256


def test_encoder_diagnostic_mismatch_has_local_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, authority = fixture(tmp_path, [[0x3F80, 0x3F00, 0]])
    validation = api("validation")
    original = validation._validate

    def drift(*args: object, **kwargs: object) -> dict[str, object]:
        result = cast(dict[str, object], original(*args, **kwargs))
        diagnostics = cast(dict[str, object], result["verified_diagnostics"])
        diagnostics["groups"] = 99
        return result

    monkeypatch.setattr(validation, "_validate", drift)
    with pytest.raises(PilotError) as caught:
        api("codec")._encode_fixture(source, tmp_path / "out", "prime", authority)
    assert "stream=diagnostics" in " ".join(caught.value.__notes__)
    assert "diagnostic mismatch" in " ".join(caught.value.__notes__)
    from quantlab import safe_error_summary
    assert safe_error_summary(caught.value) == "INTEGRITY PilotError codec"


@pytest.mark.parametrize("selector", ["prime", "fibonacci", "union"])
def test_tensor_progress_package_parity(selector: str, tmp_path: Path) -> None:
    import inspect
    source, authority = fixture(tmp_path, [[0x3F80, 0x3F00, 0]], duplicate=True)
    events: list[tuple[int, int, str]] = []
    first, second = tmp_path / "plain", tmp_path / "progress"
    plain = api("codec")._encode_fixture(source, first, selector, authority)
    observed = api("codec")._encode_fixture(source, second, selector, authority, progress=lambda a, b, c: events.append((a, b, c)))
    assert events == [(1, 3, "codec"), (2, 3, "codec"), (3, 3, "codec")]
    assert observed == plain
    assert {p.name: p.read_bytes() for p in first.iterdir()} == {p.name: p.read_bytes() for p in second.iterdir()}
    assert inspect.signature(api("codec").encode_checkpoint).parameters["progress"].kind == inspect.Parameter.KEYWORD_ONLY
    checks: list[tuple[int, int, str]] = []
    validator = api("validation")
    expected = validator._validate_fixture(source, first, authority)
    actual = validator._validate_fixture(source, second, authority, progress=lambda a, b, c: checks.append((a, b, c)))
    assert actual == expected
    assert checks == [(1, 3, "validation"), (2, 3, "validation"), (3, 3, "validation")]
    assert inspect.signature(validator.validate_checkpoint).parameters["progress"].kind == inspect.Parameter.KEYWORD_ONLY


def test_tensor_progress_failure_retains_attempt_without_package(tmp_path: Path) -> None:
    source, authority = fixture(tmp_path, [[0x3F80, 0x3F00, 0]], duplicate=True)
    output = tmp_path / "never-finished"
    events: list[int] = []
    def fail(a: int, b: int, section: str) -> None:
        events.append(a)
        raise RuntimeError("synthetic callback stop")
    with pytest.raises(RuntimeError, match="synthetic callback stop"):
        api("codec")._encode_fixture(source, output, "prime", authority, progress=fail)
    assert events == [1]
    assert not output.exists()
    assert len(list(tmp_path.glob("never-finished.attempt-*"))) == 1
    package = tmp_path / "valid"
    api("codec")._encode_fixture(source, package, "prime", authority)
    events.clear()
    with pytest.raises(RuntimeError, match="synthetic callback stop"):
        api("validation")._validate_fixture(source, package, authority, progress=fail)
    assert events == [1]
    assert api("validation")._validate_fixture(source, package, authority)["valid"] is True
