"""Synthetic package, exhaustive validation and fresh standalone decoder boundaries."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import cast

import numpy as np
import pytest
import torch
from safetensors.torch import load_file, save_file

from quantlab import state_digest

ARMS = ("uniform3-fit10", "golden3-fit10", "prime-uniform3-fit10", "prime-golden3-fit10")


ASSETS = ("config.json", "generation_config.json", "merges.txt",
          "tokenizer_config.json", "tokenizer.json", "vocab.json")


@pytest.fixture
def assets(tmp_path: Path) -> Path:
    root = tmp_path / "assets"
    root.mkdir()
    for name in ASSETS:
        (root / name).write_text(
            "# synthetic merges\n" if name == "merges.txt" else '{"synthetic":true}\n',
            encoding="utf-8")
    return root


def fixture() -> dict[str, torch.Tensor]:
    state = {"z": torch.linspace(-1.7, 2.1, 4 * 256).reshape(4, 256).bfloat16(),
             "a": torch.tensor([-0.0, 1.0, -2.0], dtype=torch.bfloat16)}
    state["z"][0, :] = 0
    state["z"][0, 1] = -0.0
    state["z"][1, :128] = 1
    return state


def refresh_inventory(package: Path) -> None:
    from quantlab.codebook_decoder import canonical, inventory_files

    path = package / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["files"] = inventory_files(package, manifest=False)
    path.write_bytes(canonical(manifest))


@pytest.mark.parametrize("arm", ARMS)
def test_four_arm_reopen_and_fresh_offline_decode(tmp_path: Path, assets: Path, arm: str) -> None:
    from quantlab.codebook import build_package, package_size, validate_package
    from quantlab.codebook_decoder import inventory_files

    source = fixture()
    anchor = state_digest(source)
    package = tmp_path / arm
    built = build_package(source, {"z"}, package, arm, chunk_rows=1, assets=assets)
    verified = validate_package(source, {"z"}, package, chunk_rows=3, assets=assets)
    assert built["state_sha256"] == verified["expected_state_sha256"]
    assert built["diagnostics"] == verified["diagnostics"]
    assert state_digest(source) == anchor
    assert verified["target_elements"] == 1024
    assert verified["untouched_elements"] == 3
    diagnostics = cast(dict[str, object], verified["diagnostics"])
    assert diagnostics["groups"] == 8
    assert sum(cast(list[int], diagnostics["first_best_step_histogram"])) == (
        8 - cast(int, diagnostics["no_eligible_groups"])
        - cast(int, diagnostics["all_zero_eligible_groups"]))
    before = inventory_files(package)
    output, evidence = tmp_path / "decoded.safetensors", tmp_path / "evidence.json"
    proc = subprocess.run([sys.executable, "-I", "-B", str(package / "codebook_decoder.py"),
                           str(package), str(output), str(evidence),
                           str(verified["expected_state_sha256"])],
                          capture_output=True, text=True, timeout=60,
                          cwd=tmp_path, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    assert proc.returncode == 0, proc.stderr
    decoded = load_file(str(output))
    assert state_digest(decoded) == verified["expected_state_sha256"]
    assert torch.equal(decoded["a"].view(torch.int16), source["a"].view(torch.int16))
    result = json.loads(evidence.read_text())
    assert result["forbidden_modules"] == []
    assert result["package_unchanged"] is True
    assert inventory_files(package) == before
    sizes = package_size(package)
    assert sizes["target_payload_bytes"] == (package / "targets.safetensors").stat().st_size
    assert sizes["untouched_payload_bytes"] == (package / "untouched.safetensors").stat().st_size
    assert sizes["complete_bytes"] == sum(p.stat().st_size for p in package.rglob("*")
                                           if p.is_file())
    assert cast(int, sizes["complete_bytes"]) == cast(int, sizes["payload_bytes"]) + cast(
        int, sizes["nonpayload_bytes"])
    counted_files = cast(dict[str, dict[str, object]], sizes["files"])
    roles = cast(dict[str, str], built["file_roles"])
    for name in ASSETS:
        assert (package / name).read_bytes() == (assets / name).read_bytes()
        assert counted_files[name]["bytes"] == (assets / name).stat().st_size
        assert roles[name] == "nonpayload"
    payload = load_file(str(package / "targets.safetensors"))
    if not arm.startswith("prime-"):
        assert not any(key.endswith((".mask", ".exact")) for key in payload)
    else:
        assert {"t0000.mask", "t0000.exact"} <= payload.keys()


def test_chunk_order_schema_and_prime_masks_are_invariant(tmp_path: Path, assets: Path) -> None:
    from quantlab.codebook import build_package, validate_package
    from quantlab.codebook_decoder import inventory_files

    state = fixture()
    for arm in ARMS:
        a, b = tmp_path / (arm + "a"), tmp_path / (arm + "b")
        build_package(state, {"z"}, a, arm, chunk_rows=1, assets=assets)
        build_package(dict(reversed(list(state.items()))), {"z"}, b, arm, chunk_rows=3, assets=assets)
        assert inventory_files(a) == inventory_files(b)
        validate_package(state, {"z"}, a, chunk_rows=2, assets=assets)
    for first, second in [(ARMS[0], ARMS[1]), (ARMS[2], ARMS[3])]:
        first_payload = load_file(str(tmp_path / (first + "a") / "targets.safetensors"))
        second_payload = load_file(str(tmp_path / (second + "a") / "targets.safetensors"))
        assert {k: (v.dtype, v.shape) for k, v in first_payload.items()} == {
            k: (v.dtype, v.shape) for k, v in second_payload.items()}
        if first.startswith("prime-"):
            assert torch.equal(first_payload["t0000.mask"], second_payload["t0000.mask"])
            assert torch.equal(first_payload["t0000.exact"], second_payload["t0000.exact"])


def test_verifier_runs_without_any_fitter_or_assignment_entrypoint(
    tmp_path: Path, assets: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from quantlab import codebook_numerics
    from quantlab.codebook import build_package, validate_package

    source, package = fixture(), tmp_path / "p"
    build_package(source, {"z"}, package, ARMS[3], assets=assets)
    def forbidden(*args: object, **kwargs: object) -> object:
        raise AssertionError("fitter used during independent validation")
    monkeypatch.setattr(codebook_numerics, "fit_groups", forbidden)
    monkeypatch.setattr(codebook_numerics, "assign_codes", forbidden)
    result = validate_package(source, {"z"}, package, assets=assets)
    assert result["expected_state_sha256"]


@pytest.mark.parametrize("corruption", ["codes", "scale", "codebook", "mask", "exact"])
def test_reopened_validator_rejects_semantic_payload_corruption(
    tmp_path: Path, assets: Path, corruption: str,
) -> None:
    from quantlab.codebook import build_package, validate_package

    source, package = fixture(), tmp_path / "p"
    build_package(source, {"z"}, package, ARMS[3], assets=assets)
    path = package / "targets.safetensors"
    tensors = {name: value.clone() for name, value in load_file(str(path)).items()}
    if corruption == "codes":
        tensors["t0000.codes"][100] ^= 1
    elif corruption == "scale":
        tensors["t0000.scales"][-1] *= 0.99
    elif corruption == "codebook":
        tensors["codebook"][4] = np.nextafter(float(tensors["codebook"][4]), 1.0)
    elif corruption == "mask":
        tensors["t0000.mask"][0] ^= 1
    else:
        tensors["t0000.exact"][0] ^= 1
    save_file(tensors, str(path))
    refresh_inventory(package)
    with pytest.raises(ValueError):
        validate_package(source, {"z"}, package, assets=assets)


def test_stream_reserved_padding_hash_file_set_and_scale_checks(tmp_path: Path, assets: Path) -> None:
    from quantlab.codebook import build_package
    from quantlab.codebook_decoder import decode_package, unpack

    with pytest.raises(ValueError, match="reserved"):
        unpack(np.array([7], dtype=np.uint8), 1, 3)
    with pytest.raises(ValueError, match="padding"):
        unpack(np.array([128], dtype=np.uint8), 1, 1)
    source, package = fixture(), tmp_path / "p"
    build_package(source, {"z"}, package, ARMS[0], assets=assets)
    (package / "extra").write_bytes(b"x")
    with pytest.raises(ValueError, match="inventory"):
        decode_package(package)
    (package / "extra").unlink()
    payload = package / "targets.safetensors"
    tensors = {name: value.clone() for name, value in load_file(str(payload)).items()}
    tensors["t0000.scales"][0] = float("nan")
    save_file(tensors, str(payload))
    with pytest.raises(ValueError, match="inventory"):
        decode_package(package)
    refresh_inventory(package)
    with pytest.raises(ValueError, match="scale"):
        decode_package(package)


@pytest.mark.parametrize("arm,mutation", [
    (ARMS[0], "zero"), (ARMS[3], "value"), (ARMS[3], "ordering"),
])
def test_actual_eligible_only_decoder_corruption_fails_expected_anchor(
    tmp_path: Path, assets: Path, arm: str, mutation: str,
) -> None:
    from quantlab.codebook import build_package, validate_package
    from quantlab.codebook_decoder import obj, raw_hash, read_package, target_decode, unpack

    source, package = fixture(), tmp_path / "p"
    build_package(source, {"z"}, package, arm, assets=assets)
    checked = validate_package(source, {"z"}, package, assets=assets)
    manifest, payload, untouched = read_package(package)
    prime = arm.startswith("prime-")
    original = target_decode(payload, "t0000", (4, 256), prime, payload["codebook"].numpy())
    words = original.view(torch.uint16).numpy().reshape(-1)
    mask = (unpack(payload["t0000.mask"].numpy(), len(words), 1).astype(np.bool_) if prime
            else np.zeros(len(words), dtype=np.bool_))
    if prime:
        assert mask.any() and (~mask).any()
        assert torch.equal(original.view(torch.int16).reshape(-1)[torch.from_numpy(mask)],
                           source["z"].view(torch.int16).reshape(-1)[torch.from_numpy(mask)])
    injection = "    eligible = np.flatnonzero(~mask)\n"
    if mutation == "zero":
        injection += "    output[~mask] = 0\n"
    elif mutation == "value":
        injection += "    output[eligible[0]] ^= np.uint16(1)\n"
    else:
        injection += (
            "    first = eligible[0]\n"
            "    second = eligible[np.flatnonzero(output[eligible] != output[first])[0]]\n"
            "    output[first], output[second] = output[second], output[first]\n")
    decoder = package / "codebook_decoder.py"
    text = decoder.read_text()
    needle = "    result = torch.from_numpy(output.reshape(shape)).view(torch.bfloat16)"
    assert needle in text
    # Run the exact injected target decoder locally to prove the mutation's scope.
    namespace: dict[str, object] = {}
    exec(compile(text.replace(needle, injection + needle), str(decoder), "exec"), namespace)
    mutated_decode = namespace["target_decode"]
    assert callable(mutated_decode)
    changed = mutated_decode(payload, "t0000", (4, 256), prime, payload["codebook"].numpy())
    changed_words = changed.view(torch.uint16).numpy().reshape(-1)
    assert np.array_equal(changed_words[mask], words[mask])
    changed_count = int(np.count_nonzero(changed_words != words))
    if mutation in ("value", "ordering"):
        assert changed_count == (1 if mutation == "value" else 2)
    assert all(raw_hash(value) == obj(obj(manifest["tensors"])[name])["source_sha256"]
               for name, value in untouched.items())
    decoder.write_text(text.replace(needle, injection + needle).replace(
        ' or raw_hash(tensor) != row["decoded_sha256"]', ""), encoding="utf-8")
    refresh_inventory(package)
    output, evidence = tmp_path / "bad.safetensors", tmp_path / "bad.json"
    result = subprocess.run([sys.executable, "-I", "-B", str(decoder), str(package),
                             str(output), str(evidence), str(checked["expected_state_sha256"])],
                            cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert result.returncode != 0
    assert not output.exists() and not evidence.exists()
    (tmp_path / "mutation-result.json").write_text(json.dumps({
        "arm": arm, "mutation": mutation, "changed_eligible_words": changed_count,
        "protected_words_unchanged": True, "untouched_tensors_unchanged": True,
        "returncode": result.returncode, "stderr": result.stderr,
        "expected_state_sha256": checked["expected_state_sha256"]}), encoding="utf-8")
    assert "state anchor" in result.stderr


def test_all_protected_null_eligible_mse_and_finite_precondition(tmp_path: Path, assets: Path) -> None:
    from quantlab.codebook import build_package, validate_package

    source = {"w": torch.ones((1, 128), dtype=torch.bfloat16)}
    built = build_package(source, {"w"}, tmp_path / "p", ARMS[2], assets=assets)
    stats = cast(dict[str, object], built["diagnostics"])
    assert stats["no_eligible_groups"] == 1
    assert stats["eligible_mse"] is None
    assert stats["all_target_mse"] == 0
    assert stats["protected_elements"] == 128
    validate_package(source, {"w"}, tmp_path / "p", assets=assets)
    with pytest.raises(FileExistsError):
        build_package(source, {"w"}, tmp_path / "p", ARMS[2], assets=assets)
    source["w"][0, 0] = float("inf")
    with pytest.raises(ValueError, match="finite"):
        build_package(source, {"w"}, tmp_path / "nonfinite", ARMS[3], assets=assets)
    assert not (tmp_path / "nonfinite").exists()



def test_valid_nearest_assignment_at_wrong_trajectory_scale_is_rejected(tmp_path: Path, assets: Path) -> None:
    from quantlab.codebook import build_package, validate_package
    from quantlab.codebook_decoder import canonical, obj, raw_hash, target_decode, unpack
    from quantlab.codebook_numerics import assign_codes, coefficients
    from quantlab.codec import BitWriter

    source, package = fixture(), tmp_path / "p"
    build_package(source, {"z"}, package, ARMS[0], assets=assets)
    path = package / "targets.safetensors"
    payload = {name: value.clone() for name, value in load_file(str(path)).items()}
    codes = unpack(payload["t0000.codes"].numpy(), source["z"].numel(), 3)
    group = 3
    initial = float(np.max(np.abs(source["z"].float().numpy().reshape(-1, 128)[group])))
    assert initial != float(payload["t0000.scales"][group])
    values = source["z"].double().numpy().reshape(-1, 128)[group:group + 1]
    assigned, _ = assign_codes(values, np.ones((1, 128), dtype=np.bool_),
                               np.array([initial], dtype=np.float32), coefficients("uniform"))
    codes[group * 128:(group + 1) * 128] = assigned[0]
    writer = BitWriter(3)
    writer.extend(codes)
    payload["t0000.codes"] = torch.from_numpy(np.frombuffer(writer.finish(), dtype=np.uint8).copy())
    payload["t0000.scales"][group] = initial
    save_file(payload, str(path))
    # Make all decoder-level hashes consistent with this valid-but-unselected scale.
    decoded = target_decode(payload, "t0000", (4, 256), False, coefficients("uniform"))
    manifest_path = package / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    obj(obj(manifest["tensors"])["z"])["decoded_sha256"] = raw_hash(decoded)
    manifest["state_sha256"] = state_digest({"a": source["a"], "z": decoded})
    manifest_path.write_bytes(canonical(manifest))
    refresh_inventory(package)
    with pytest.raises(ValueError, match="selected-fit"):
        validate_package(source, {"z"}, package, assets=assets)


def test_exact_diagnostics_include_repeat_group_and_exclude_degeneracies(tmp_path: Path, assets: Path) -> None:
    from quantlab.codebook import build_package, validate_package

    words = np.array([[0x7F7F] + [0x7F4C] * 127, [0] * 128,
                      [0x3F80] * 128], dtype=np.uint16)
    source = {"w": torch.from_numpy(words).view(torch.bfloat16)}
    for arm in ARMS[:2]:
        package = tmp_path / arm
        manifest = build_package(source, {"w"}, package, arm, chunk_rows=1, assets=assets)
        stats = cast(dict[str, object], manifest["diagnostics"])
        assert stats["groups"] == 3
        assert stats["no_eligible_groups"] == 0
        assert stats["all_zero_eligible_groups"] == 1
        assert stats["invalid_repeat_groups"] == 1
        assert stats["first_best_step_histogram"] == [2] + [0] * 10
        assert stats["eligible_elements"] == 384
        validate_package(source, {"w"}, package, chunk_rows=2, assets=assets)


@pytest.mark.parametrize("alias", [False, True])
def test_standalone_rejects_equal_resolved_outputs_before_writing(
    tmp_path: Path, assets: Path, alias: bool,
) -> None:
    from quantlab.codebook import build_package

    package = tmp_path / "p"
    manifest = build_package(fixture(), {"z"}, package, ARMS[0], assets=assets)
    output = tmp_path / "collision"
    evidence = Path("p") / ".." / "collision" if alias else output
    result = subprocess.run(
        [sys.executable, "-I", "-B", str(package / "codebook_decoder.py"), str(package),
         str(output), str(evidence), str(manifest["state_sha256"])],
        cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert result.returncode != 0, "equal resolved outputs must be rejected"
    assert not output.exists()
    assert not (tmp_path / evidence).exists()
    assert "distinct" in result.stderr


@pytest.mark.parametrize("missing", ASSETS)
def test_builder_rejects_missing_assets_before_package_creation(
    tmp_path: Path, assets: Path, missing: str,
) -> None:
    from quantlab.codebook import build_package

    (assets / missing).unlink()
    package = tmp_path / "p"
    with pytest.raises(ValueError, match="required config/tokenizer asset"):
        build_package(fixture(), {"z"}, package, ARMS[0], assets=assets)
    assert not package.exists()


@pytest.mark.parametrize("missing", ASSETS)
def test_required_asset_deletion_cannot_hide_behind_refreshed_inventory(
    tmp_path: Path, assets: Path, missing: str,
) -> None:
    from quantlab.codebook import build_package, package_size, validate_package
    from quantlab.codebook_decoder import canonical, read_package

    source, package = fixture(), tmp_path / "p"
    manifest = build_package(source, {"z"}, package, ARMS[3], assets=assets)
    (package / missing).unlink()
    path = package / "manifest.json"
    manifest = json.loads(path.read_text())
    del manifest["file_roles"][missing]
    path.write_bytes(canonical(manifest))
    refresh_inventory(package)
    for action in (lambda: read_package(package), lambda: package_size(package),
                   lambda: validate_package(source, {"z"}, package, assets=assets)):
        with pytest.raises(ValueError, match="required config/tokenizer assets"):
            action()
    output, evidence = tmp_path / "bad.safetensors", tmp_path / "bad.json"
    result = subprocess.run(
        [sys.executable, "-I", "-B", str(package / "codebook_decoder.py"), str(package),
         str(output), str(evidence), str(manifest["state_sha256"])],
        cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert result.returncode != 0
    assert "required config/tokenizer assets" in result.stderr
    assert not output.exists() and not evidence.exists()


@pytest.mark.parametrize("changed", ASSETS)
def test_validator_compares_assets_to_expected_source_bytes(
    tmp_path: Path, assets: Path, changed: str,
) -> None:
    from quantlab.codebook import build_package, validate_package

    source, package = fixture(), tmp_path / "p"
    build_package(source, {"z"}, package, ARMS[3], assets=assets)
    path = package / changed
    original = path.read_bytes()
    # Equal length defeats a comparison that checks only physical byte counts.
    path.write_bytes(original.replace(b"synthetic", b"alternate"))
    assert path.stat().st_size == len(original)
    assert path.read_bytes() != (assets / changed).read_bytes()
    refresh_inventory(package)
    with pytest.raises(ValueError, match="config/tokenizer asset mismatch"):
        validate_package(source, {"z"}, package, assets=assets)
