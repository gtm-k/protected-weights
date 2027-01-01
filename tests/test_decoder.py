"""Strict preallocation checks on synthetic packages, including repaired hashes."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import cast

import pytest
import torch

from tests.test_codec import api, encode


def rewrite(package: Path, manifest: dict[str, object], *, hash_payload: bool = True) -> None:
    if hash_payload:
        for entry in cast(list[dict[str, object]], manifest["files"]):
            if entry["path"] not in api("decoder").PACKAGE_FILES:
                continue
            raw = (package / str(entry["path"])).read_bytes()
            entry["nbytes"] = len(raw)
            entry["sha256"] = hashlib.sha256(raw).hexdigest()
    (package / "manifest.json").write_bytes(
        (json.dumps(manifest, sort_keys=True, separators=(",", ":")) + "\n").encode()
    )


@pytest.mark.parametrize(
    "mutation",
    [
        "count",
        "shape",
        "name",
        "dtype",
        "schema",
        "overlap",
        "truncated",
        "extra",
        "mask_count",
        "scale_nan",
        "scale_inf",
        "scale_zero",
        "reserved",
        "mask_padding",
        "code_padding",
        "path",
        "untouched",
    ],
)
@pytest.mark.parametrize("repair_hash", [False, True])
def test_structural_corruption_and_hash_drift(
    tmp_path: Path, mutation: str, repair_hash: bool
) -> None:
    _, package, authority, _ = encode(tmp_path, [[0x3F80, 0x3F00, 0]])
    manifest = json.loads((package / "manifest.json").read_bytes())
    rec = manifest["tensors"][0]
    payload = bytearray((package / "payload.bin").read_bytes())
    if mutation == "count":
        rec["eligible_count"] += 1
    elif mutation == "shape":
        rec["shape"] = [2**50, 2**50]
    elif mutation == "name":
        rec["name"] = "unexpected"
    elif mutation == "dtype":
        rec["dtype"] = "F32"
    elif mutation == "schema":
        manifest["extra"] = 1
    elif mutation == "overlap":
        rec["codes"]["offset"] = 0
    elif mutation == "truncated":
        payload.pop()
    elif mutation == "extra":
        payload.append(0)
    elif mutation == "mask_count":
        payload[0] = 0
    elif mutation == "scale_nan":
        payload[-4:] = bytes.fromhex("0000c07f")
    elif mutation == "scale_inf":
        payload[-4:] = bytes.fromhex("0000807f")
    elif mutation == "scale_zero":
        payload[-4:] = b"\0" * 4
    elif mutation == "reserved":
        payload[3] = 7
    elif mutation == "mask_padding":
        payload[0] |= 128
    elif mutation == "code_padding":
        payload[3] |= 128
    elif mutation == "path":
        manifest["files"][0]["path"] = "../bad"
    elif mutation == "untouched":
        raw = bytearray((package / "untouched.safetensors").read_bytes())
        raw[-1] ^= 1
        (package / "untouched.safetensors").write_bytes(raw)
    (package / "payload.bin").write_bytes(payload)
    rewrite(package, manifest, hash_payload=repair_hash)
    with pytest.raises(api("decoder").DecodeError) as caught:
        api("decoder")._decode_fixture(package, authority)
    assert caught.value.code == "INTEGRITY"
    assert caught.value.reason
    payload_changes = {
        "truncated",
        "extra",
        "mask_count",
        "scale_nan",
        "scale_inf",
        "scale_zero",
        "reserved",
        "mask_padding",
        "code_padding",
        "untouched",
    }
    if mutation in payload_changes:
        assert ("file hash/length" in caught.value.reason) == (not repair_hash)


def test_huge_shape_fails_before_tensor_allocation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, package, authority, _ = encode(tmp_path, [[0x3F80, 0]])
    manifest = json.loads((package / "manifest.json").read_bytes())
    manifest["tensors"][0]["shape"] = [2**60, 2**60]
    rewrite(package, manifest)

    def forbidden(*args: object, **kwargs: object) -> torch.Tensor:
        raise AssertionError("allocation before validation")

    monkeypatch.setattr(torch, "empty", forbidden)
    monkeypatch.setattr(torch, "from_numpy", forbidden)
    with pytest.raises(api("decoder").DecodeError):
        api("decoder")._decode_fixture(package, authority)


def test_extra_file_duplicate_json_and_noncanonical_dummy(tmp_path: Path) -> None:
    _, package, authority, _ = encode(tmp_path, [[0x3F80]])
    extra = package / "extra"
    extra.write_bytes(b"x")
    with pytest.raises(api("decoder").DecodeError):
        api("decoder")._decode_fixture(package, authority)
    extra.unlink()
    payload = bytearray((package / "payload.bin").read_bytes())
    payload[-4:] = bytes.fromhex("00000040")
    (package / "payload.bin").write_bytes(payload)
    manifest = json.loads((package / "manifest.json").read_bytes())
    rewrite(package, manifest)
    with pytest.raises(api("decoder").DecodeError):
        api("decoder")._decode_fixture(package, authority)
    (package / "manifest.json").write_bytes(b'{"schema_version":1,"schema_version":1}')
    with pytest.raises(api("decoder").DecodeError):
        api("decoder")._decode_fixture(package, authority)


def test_public_decode_does_not_accept_fixture_inventory(tmp_path: Path) -> None:
    _, package, _, _ = encode(tmp_path, [[0x3F80]])
    with pytest.raises(api("decoder").DecodeError):
        api("decoder").decode_checkpoint(package)


@pytest.mark.parametrize("shape", [[True, 3], [1, True]])
def test_boolean_dimensions_are_not_integers(tmp_path: Path, shape: list[object]) -> None:
    _, package, authority, _ = encode(tmp_path, [[0x3F80, 0x3F00, 0]])
    manifest = json.loads((package / "manifest.json").read_bytes())
    manifest["tensors"][0]["shape"] = shape
    rewrite(package, manifest)
    with pytest.raises(api("decoder").DecodeError):
        api("decoder")._decode_fixture(package, authority)


def test_actual_symlink_is_rejected(tmp_path: Path) -> None:
    _, package, authority, _ = encode(tmp_path, [[0x3F80, 0]])
    payload = package / "payload.bin"
    target = tmp_path / "saved-payload.bin"
    payload.rename(target)
    try:
        payload.symlink_to(target)
    except OSError as error:
        if getattr(error, "winerror", None) != 1314:
            raise
        target.rename(payload)
        linked = tmp_path / "linked-package"
        subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(linked), str(package)],
            check=True,
            capture_output=True,
        )
        package = linked
    with pytest.raises(api("decoder").DecodeError) as caught:
        api("decoder")._decode_fixture(package, authority)
    assert "symlink" in caught.value.reason or "link" in caught.value.reason


def test_nonfinite_reconstruction_fails_before_tensor_creation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, package, authority, _ = encode(tmp_path, [[0x3F80, 0x3F00, 0]])
    manifest = json.loads((package / "manifest.json").read_bytes())
    payload = bytearray((package / "payload.bin").read_bytes())
    payload[3] = 6 | (3 << 3)
    payload[-4:] = bytes.fromhex("ffff7f7f")
    (package / "payload.bin").write_bytes(payload)
    rewrite(package, manifest)

    def forbidden(*args: object, **kwargs: object) -> torch.Tensor:
        raise AssertionError("tensor created before reconstruction validation")

    monkeypatch.setattr(torch, "from_numpy", forbidden)
    with pytest.raises(api("decoder").DecodeError) as caught:
        api("decoder")._decode_fixture(package, authority)
    assert "nonfinite reconstruction" in caught.value.reason



def test_invalid_basename_fails_before_file_hash_access(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _, package, authority, _ = encode(tmp_path, [[0x3f80, 0]])
    manifest = json.loads((package / 'manifest.json').read_bytes())
    manifest['files'][0]['path'] = '../outside.bin'
    (tmp_path / 'outside.bin').write_bytes(b'synthetic asset')
    rewrite(package, manifest, hash_payload=False)
    def forbidden(path: Path) -> str:
        raise AssertionError('file hash access before invalid basename rejection')
    monkeypatch.setattr(api('decoder'), 'sha256_file', forbidden)
    with pytest.raises(api('decoder').DecodeError) as caught:
        api('decoder')._decode_fixture(package, authority)
    assert caught.value.reason == 'basename allowlist path'
