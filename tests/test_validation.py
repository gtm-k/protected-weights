"""Synthetic setup fixtures only; no model or sealed dataset inspection."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import io
import json
import os
import struct
import sys
import threading
from collections.abc import Iterator, Mapping
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import ModuleType
from typing import BinaryIO

import pytest
import torch


def root_api() -> ModuleType:
    assert importlib.util.find_spec("quantlab") is not None, "root API is missing"
    return importlib.import_module("quantlab")


def input_api() -> ModuleType:
    assert Path("scripts/prepare_inputs.py").is_file(), "input preparation is missing"
    return importlib.import_module("scripts.prepare_inputs")


def download_scratch(tmp_path: Path) -> Path:
    return tmp_path.parent / f"{tmp_path.name}-partials"


def test_state_digest_literal_bf16_stream() -> None:
    # Detect omitted framing, different dtype spelling, or converted FP32 storage.
    state = {"x": torch.tensor([1.0, 0.0], dtype=torch.bfloat16)}
    assert root_api().state_digest(state) == (
        "2d05fb2ec4a85fc46432dffa78728efcec2107bc094c8eaf0c8a58166461ae2e"
    )


def test_state_digest_lexical_names_and_raw_negative_zero() -> None:
    # Hand-framed scalar streams: layers.10 before layers.2, not natural sorting.
    first = bytes.fromhex(
        "090000006c61796572732e313004000000424631360000000002000000000000000080"
    )
    second = bytes.fromhex(
        "080000006c61796572732e320400000042463136000000000200000000000000803f"
    )
    state = {
        "layers.2": torch.tensor(1.0, dtype=torch.bfloat16),
        "layers.10": torch.tensor(-0.0, dtype=torch.bfloat16),
    }
    assert root_api().state_digest(state) == hashlib.sha256(first + second).hexdigest()
    positive = dict(state)
    positive["layers.10"] = torch.tensor(0.0, dtype=torch.bfloat16)
    assert root_api().state_digest(positive) != root_api().state_digest(state)


def test_state_digest_row_major_noncontiguous_storage() -> None:
    matrix = torch.tensor([[1, 2], [3, 4]], dtype=torch.bfloat16).T
    assert not matrix.is_contiguous()
    assert root_api().state_digest({"x": matrix}) == root_api().state_digest(
        {"x": matrix.contiguous()}
    )
    assert root_api().state_digest({"x": matrix}) != root_api().state_digest(
        {"x": matrix.T}
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.int16])
def test_state_digest_rejects_invented_dtype_tokens(dtype: torch.dtype) -> None:
    api = root_api()
    with pytest.raises(api.PilotError) as caught:
        api.state_digest({"x": torch.tensor([1], dtype=dtype)})
    assert caught.value.code == api.ErrorCode.INTEGRITY


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_state_digest_rejects_nonfinite_bf16(value: float) -> None:
    api = root_api()
    with pytest.raises(api.PilotError) as caught:
        api.state_digest({"x": torch.tensor([value], dtype=torch.bfloat16)})
    assert caught.value.code == api.ErrorCode.NONFINITE


def test_error_summary_never_reads_message_or_dynamic_tokens() -> None:
    api = root_api()

    class DatasetError(Exception):
        def __str__(self) -> str:
            raise AssertionError("exception message was read")

    message = "秘密 C:/Users/private name/file.txt dataset text"
    summary = api.safe_error_summary(
        DatasetError(message), code="INTEGRITY", section=message, indices=(1, 23)
    )
    assert summary == "INTEGRITY Error unknown indices=1,23"
    assert message not in summary
    assert "DatasetError" not in summary


def test_typed_error_and_summary_use_bounded_safe_fields() -> None:
    api = root_api()
    error = api.PilotError(api.ErrorCode.COUNT, api.ErrorSection.ARC, indices=(3,))
    assert api.safe_error_summary(error) == "COUNT PilotError arc indices=3"
    assert api.safe_error_summary(ValueError("private"), code="private") == (
        "WORKER_EXIT ValueError unknown"
    )
    summary = api.safe_error_summary(
        error, indices=tuple([18446744073709551615] * 20)
    )
    assert len(summary) <= 160
    assert summary.endswith("18446744073709551615")


class CredentialsForbidden(Mapping[str, str]):
    """Fail if the builder reads a value outside its OS allowlist."""

    def __getitem__(self, key: str) -> str:
        if key not in {"pAtH", "SystemRoot", "TEMP"}:
            raise AssertionError(f"forbidden environment value read: {key}")
        return {"pAtH": "synthetic-path", "SystemRoot": "C:/Windows", "TEMP": "tmp"}[key]

    def __iter__(self) -> Iterator[str]:
        return iter(["pAtH", "SystemRoot", "TEMP", "HF_TOKEN", "HTTPS_PROXY", "PIP_INDEX_URL"])

    def __len__(self) -> int:
        return 6


def test_child_environment_is_empty_allowlist_without_credential_reads(tmp_path: Path) -> None:
    env = input_api().build_child_environment(tmp_path, inherited=CredentialsForbidden())
    assert env["PATH"] == "synthetic-path"
    assert env["SystemRoot"] == "C:/Windows"
    assert not ({"HF_TOKEN", "HTTPS_PROXY", "PIP_INDEX_URL"} & env.keys())
    assert env["HF_HUB_DISABLE_IMPLICIT_TOKEN"] == "1"
    assert env["HF_ENDPOINT"] == "https://huggingface.co"
    assert env["PIP_CONFIG_FILE"] == ("nul" if sys.platform == "win32" else "/dev/null")
    assert env["PIP_KEYRING_PROVIDER"] == "disabled"
    assert Path(env["NETRC"]).read_bytes() == b""
    assert Path(env["HF_HOME"]).is_dir()
    assert env["PYTHONUTF8"] == "1"
    assert env["PYTHONIOENCODING"] == "utf-8"


def test_clean_child_http_has_no_credentials_or_proxy_headers(tmp_path: Path) -> None:
    headers: list[dict[str, str]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            headers.append(dict(self.headers.items()))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"public fixture")

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}/fixture"
    fake_netrc = tmp_path / "credential-file"
    fake_netrc.write_text("machine 127.0.0.1 login fixture password fixture\n", encoding="utf-8")
    inherited = {key: os.environ[key] for key in input_api().SYSTEM_ENV_KEYS if key in os.environ}
    inherited.update({
        "HF_TOKEN": "synthetic", "NETRC": str(fake_netrc),
        "HTTP_PROXY": "http://synthetic:synthetic@127.0.0.1:1",
        "HTTPS_PROXY": "http://synthetic:synthetic@127.0.0.1:1",
        "ALL_PROXY": "http://synthetic:synthetic@127.0.0.1:1",
        "COOKIE": "synthetic", "PIP_INDEX_URL": "http://synthetic:synthetic@invalid",
    })
    output = tmp_path / "download.bin"
    script = (
        "from pathlib import Path; from scripts.prepare_inputs import download_http; "
        f"download_http({url!r}, Path({str(output)!r}), "
        f"scratch_dir=Path({str(download_scratch(tmp_path))!r}))"
    )
    try:
        input_api().run_clean_child(
            [sys.executable, "-c", script], tmp_path / "clean", inherited=inherited
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
    assert output.read_bytes() == b"public fixture"
    assert len(headers) == 1
    assert not {"authorization", "proxy-authorization", "cookie"} & {
        key.lower() for key in headers[0]
    }


def test_http_rejects_url_userinfo_before_request(tmp_path: Path) -> None:
    api = input_api()
    with pytest.raises(root_api().PilotError):
        api.download_http("http://synthetic:synthetic@127.0.0.1:1/", tmp_path / "x",
                          scratch_dir=download_scratch(tmp_path))
    assert not (tmp_path / "x").exists()


def test_hf_download_is_pinned_anonymous_and_verified_before_publish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import huggingface_hub

    api = input_api()
    assert callable(getattr(api, "download_hf", None)), "verified pinned downloader is missing"
    content = b"synthetic public bytes"
    cached = tmp_path / "cache.bin"
    cached.write_bytes(content)

    def public_download(**kwargs: object) -> str:
        assert kwargs == {
            "repo_id": "synthetic/public", "filename": "validation.parquet",
            "revision": "1" * 40, "repo_type": "dataset", "token": False,
            "endpoint": "https://huggingface.co",
        }
        return str(cached)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", public_download)
    item = api.PublicInput("validation.bin", "synthetic/public", "1" * 40,
                           "validation.parquet", "dataset", hashlib.sha256(content).hexdigest())
    output = tmp_path / "output.bin"
    api.download_hf(item, output, scratch_dir=download_scratch(tmp_path))
    assert output.read_bytes() == content
    bad_item = api.PublicInput("bad.bin", "synthetic/public", "1" * 40,
                               "validation.parquet", "dataset", "0" * 64)
    with pytest.raises(root_api().PilotError):
        api.download_hf(bad_item, tmp_path / "bad.bin", scratch_dir=download_scratch(tmp_path))
    assert not (tmp_path / "bad.bin").exists()
    output.write_bytes(b"changed")
    with pytest.raises(root_api().PilotError):
        api.download_hf(item, output, scratch_dir=download_scratch(tmp_path))
    assert output.read_bytes() == b"changed"


@pytest.mark.parametrize("filename", ["config.json", "wikitext-2-raw-v1/validation-00000-of-00001.parquet"])
@pytest.mark.parametrize("valid", [False, True])
def test_existing_unknown_hash_hf_requires_fresh_pinned_comparison(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, filename: str, valid: bool
) -> None:
    import huggingface_hub

    api = input_api()
    item = next(item for item in api.public_inputs() if item.filename == filename)
    assert item.sha256 is None
    pinned = b"synthetic pinned bytes"
    cached = tmp_path / "fresh-public.bin"
    cached.write_bytes(pinned)
    output = tmp_path / item.path
    output.parent.mkdir(parents=True)
    original = pinned if valid else b"synthetic stale bytes"
    output.write_bytes(original)
    mtime = output.stat().st_mtime_ns
    assert not (tmp_path / "artifacts/environment/input-files.json").exists()

    def public_download(**kwargs: object) -> str:
        assert kwargs == {
            "repo_id": item.repository, "filename": item.filename, "revision": item.revision,
            "repo_type": item.repo_type, "token": False, "endpoint": "https://huggingface.co",
            "force_download": True,
        }
        return str(cached)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", public_download)
    if valid:
        api.download_hf(item, output, scratch_dir=download_scratch(tmp_path))
    else:
        with pytest.raises(root_api().PilotError) as caught:
            api.download_hf(item, output, scratch_dir=download_scratch(tmp_path))
        assert caught.value.code == root_api().ErrorCode.INTEGRITY
    assert output.read_bytes() == original
    assert output.stat().st_mtime_ns == mtime
    assert not (tmp_path / "artifacts/environment/input-files.json").exists()


@pytest.mark.parametrize("valid", [False, True])
def test_existing_reference_requires_fresh_pinned_comparison_without_registry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, valid: bool
) -> None:
    api = input_api()
    url = (
        "https://raw.githubusercontent.com/EleutherAI/lm-evaluation-harness/"
        "d6de81643928d653435c431bae19945d41d32520/lm_eval/api/model.py"
    )
    pinned = b"synthetic pinned reference"
    output = tmp_path / "artifacts/reference/model.py"
    output.parent.mkdir(parents=True)
    original = pinned if valid else b"synthetic stale reference"
    output.write_bytes(original)
    mtime = output.stat().st_mtime_ns
    assert not (tmp_path / "artifacts/environment/input-files.json").exists()

    class PublicOpener:
        def open(self, actual_url: str, timeout: int) -> io.BytesIO:
            assert actual_url == url
            assert timeout == 60
            return io.BytesIO(pinned)

    monkeypatch.setattr(api.urllib.request, "build_opener", lambda *args: PublicOpener())
    if valid:
        api.download_http(url, output, scratch_dir=download_scratch(tmp_path))
    else:
        with pytest.raises(root_api().PilotError) as caught:
            api.download_http(url, output, scratch_dir=download_scratch(tmp_path))
        assert caught.value.code == root_api().ErrorCode.INTEGRITY
    assert output.read_bytes() == original
    assert output.stat().st_mtime_ns == mtime
    assert not (tmp_path / "artifacts/environment/input-files.json").exists()


@pytest.mark.parametrize("transport", ["hf", "http"])
def test_interrupted_copy_retry_retains_private_bytes_and_exact_input_sets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, transport: str
) -> None:
    import huggingface_hub

    api = input_api()
    original_dir = tmp_path / "artifacts/original"
    reference_dir = tmp_path / "artifacts/reference"
    original_dir.mkdir(parents=True)
    reference_dir.mkdir(parents=True)
    config_bytes = b"synthetic pinned config"
    reference_bytes = b"synthetic pinned reference"
    reference_names = ("model.py", "task.py", "huggingface.py", "arc_easy.yaml")
    for name in api.MODEL_FILES:
        if name == "config.json" and transport == "hf":
            continue
        (original_dir / name).write_bytes(config_bytes if name == "config.json" else b"fixture")
    for name in reference_names:
        if name == "model.py" and transport == "http":
            continue
        (reference_dir / name).write_bytes(reference_bytes)
    cached = tmp_path / "fresh-config.bin"
    cached.write_bytes(config_bytes)
    item = api.PublicInput("artifacts/original/config.json", "Qwen/Qwen3-0.6B",
                           "c1899de289a04d12100db370d81485cdf75e47ca", "config.json")
    monkeypatch.setattr(api, "public_inputs", lambda: (item,))

    def public_download(**kwargs: object) -> str:
        assert kwargs == {
            "repo_id": item.repository, "filename": "config.json", "revision": item.revision,
            "repo_type": "model", "token": False, "endpoint": "https://huggingface.co",
            "force_download": True,
        }
        return str(cached)

    class PublicOpener:
        def open(self, url: str, timeout: int) -> io.BytesIO:
            assert "/d6de81643928d653435c431bae19945d41d32520/lm_eval/" in url
            assert timeout == 60
            return io.BytesIO(reference_bytes)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", public_download)
    monkeypatch.setattr(api.urllib.request, "build_opener", lambda *args: PublicOpener())

    def interrupted_copy(source: BinaryIO, destination: BinaryIO, length: int) -> None:
        destination.write(source.read(5))
        raise OSError("synthetic interrupted copy")

    with monkeypatch.context() as interrupted:
        interrupted.setattr(api.shutil, "copyfileobj", interrupted_copy)
        with pytest.raises(OSError, match="synthetic interrupted copy"):
            api._download_inputs(tmp_path)
    private = tmp_path / ".review/four-version-pilot/scratch/prepare-inputs/partials"
    failed_bytes = {path: path.read_bytes() for path in private.rglob("*") if path.is_file()}
    api._download_inputs(tmp_path)
    assert {path.name for path in original_dir.iterdir()} == set(api.MODEL_FILES)
    assert {path.name for path in reference_dir.iterdir()} == set(reference_names)
    assert failed_bytes
    assert all(content == b"synth" for content in failed_bytes.values())
    assert {path: path.read_bytes() for path in failed_bytes} == failed_bytes
    assert (original_dir / "config.json").read_bytes() == config_bytes
    assert (reference_dir / "model.py").read_bytes() == reference_bytes


def make_safetensors(path: Path, header: dict[str, object], payload: bytes) -> bytes:
    encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
    data = struct.pack("<Q", len(encoded)) + encoded + payload
    path.write_bytes(data)
    return data


def test_inventory_canonical_json_and_raw_bf16_bits(tmp_path: Path) -> None:
    # Reordered header + signed zero detect value-conversion or header-order hashes.
    path = tmp_path / "model.safetensors"
    data = make_safetensors(path, {
        "z": {"dtype": "BF16", "shape": [2], "data_offsets": [0, 4]},
        "model.layers.0.self_attn.q_proj.weight": {
            "dtype": "BF16", "shape": [1, 1], "data_offsets": [4, 6]
        },
    }, bytes.fromhex("803f00800040"))
    inventory = input_api().build_source_inventory(path)
    expected = {
        "schema_version": 1, "model_id": "Qwen/Qwen3-0.6B",
        "revision": "c1899de289a04d12100db370d81485cdf75e47ca",
        "source_file": "model.safetensors", "source_sha256": hashlib.sha256(data).hexdigest(),
        "source_bytes": len(data), "tensors": [
            {"name": "model.layers.0.self_attn.q_proj.weight", "shape": [1, 1],
             "dtype": "BF16", "numel": 1, "nbytes": 2,
             "sha256": hashlib.sha256(b"\x00\x40").hexdigest(), "target": True},
            {"name": "z", "shape": [2], "dtype": "BF16", "numel": 2, "nbytes": 4,
             "sha256": hashlib.sha256(b"\x80\x3f\x00\x80").hexdigest(), "target": False},
        ],
    }
    assert inventory == expected
    output = tmp_path / "inventory.json"
    input_api().write_inventory(inventory, output)
    assert output.read_bytes() == (json.dumps(expected, indent=2, allow_nan=False) + "\n").encode()
    input_api().write_inventory(inventory, output)
    output.write_bytes(b"changed")
    with pytest.raises(root_api().PilotError):
        input_api().write_inventory(inventory, output)
    assert output.read_bytes() == b"changed"


@pytest.mark.parametrize("entry,payload", [
    ({"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}, b"\0" * 4),
    ({"dtype": "BF16", "shape": [2], "data_offsets": [0, 2]}, b"\0" * 2),
    ({"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]}, b"\0"),
    ({"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]}, b"\x80\x7f"),
])
def test_inventory_rejects_dtype_length_truncation_and_nonfinite(
    tmp_path: Path, entry: dict[str, object], payload: bytes
) -> None:
    path = tmp_path / "model.safetensors"
    make_safetensors(path, {"x": entry}, payload)
    with pytest.raises(root_api().PilotError):
        input_api().build_source_inventory(path)


def test_inventory_rejects_duplicate_names_and_extra_storage(tmp_path: Path) -> None:
    path = tmp_path / "model.safetensors"
    header = b'{"x":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]},"x":{}}'
    path.write_bytes(struct.pack("<Q", len(header)) + header + b"\0\0")
    with pytest.raises(root_api().PilotError):
        input_api().build_source_inventory(path)
    make_safetensors(path, {"x": {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]}}, b"\0\0\0")
    with pytest.raises(root_api().PilotError):
        input_api().build_source_inventory(path)


@pytest.mark.parametrize('field', ['mask', 'codes', 'scales', 'exact'])
def test_independent_validator_rejects_rehashed_numerical_drift(tmp_path: Path, field: str) -> None:
    from tests.test_codec import api, encode
    from tests.test_decoder import rewrite
    source, package, authority, _ = encode(tmp_path, [[0x3f80, 0x3f00, 0]])
    manifest = json.loads((package / 'manifest.json').read_bytes())
    payload = bytearray((package / 'payload.bin').read_bytes())
    if field == 'mask':
        payload[0] = 2  # same count, wrong protected position
    elif field == 'codes':
        payload[3] = 5 | (3 << 3)  # legal symbol, wrong reconstruction
    elif field == 'scales':
        payload[-4:] = bytes.fromhex('0000003e')  # finite/positive but wrong winner
    else:
        payload[1:3] = bytes.fromhex('003f')  # finite protected word changed
    (package / 'payload.bin').write_bytes(payload)
    rewrite(package, manifest)
    api('decoder')._decode_fixture(package, authority)
    with pytest.raises(root_api().PilotError) as caught:
        api('validation')._validate_fixture(source, package, authority)
    assert caught.value.code == root_api().ErrorCode.INTEGRITY


def test_validator_public_trust_and_exact_return_contract(tmp_path: Path) -> None:
    from tests.test_codec import api, encode
    source, package, authority, _ = encode(tmp_path, [[0x3f80, 0]])
    checked = api('validation')._validate_fixture(source, package, authority)
    assert set(checked) == {'schema_version', 'selector', 'source_sha256', 'groups_checked', 'weights_checked',
        'protected_checked', 'eligible_checked', 'untouched_checked', 'negative_zero_changes', 'valid',
        'error_code', 'verified_diagnostics', 'decoded_state_sha256'}
    with pytest.raises(root_api().PilotError):
        api('validation').validate_checkpoint(source, package)


def _digest_fixture(tmp_path: Path, *, positive_zero: bool, duplicate: bool) -> tuple[Path, object]:
    import numpy as np
    from safetensors.torch import save_file

    from tests.test_codec import api

    source = tmp_path / "source"
    source.mkdir()
    target = torch.from_numpy(np.array([[0x3F80, 0x3F00, 0x8000]], dtype=np.uint16).view(np.int16)).view(torch.bfloat16)
    physical = torch.from_numpy(np.array([[0 if positive_zero else 0x8000, 0x3F80]], dtype=np.uint16).view(np.int16)).view(torch.bfloat16)
    state = {
        "model.layers.2.self_attn.q_proj.weight": target.clone(),
        "model.layers.10.self_attn.q_proj.weight": target.clone(),
        "model.embed_tokens.weight": physical.clone(),
    }
    if duplicate:
        state["lm_head.weight"] = physical.clone()
    save_file(state, str(source / "model.safetensors"))
    for name in api("decoder").ASSETS:
        (source / name).write_bytes(b"synthetic digest asset")
    inventory = input_api().build_source_inventory(source / "model.safetensors")
    raw = (json.dumps(inventory, indent=2, allow_nan=False) + "\n").encode()
    return source, api("decoder").FixtureAuthority(raw, hashlib.sha256(raw).hexdigest())


@pytest.mark.parametrize("positive_zero,duplicate,expected", [(False, True, '4254efdc82d04bb69c17a90ea8ef704aa3fe2474a56dca00cfb24bb7470f97ca'), (True, True, '82eef331cc9b3e5c8561361d8a582b9e5ea625053cccb6f395ad7d4edccf6d68'), (False, False, 'ee811c8b8a55e63c46c5a739aee6d02c760f50ca42ebbe74d0d7e6ad92dc147d')])
def test_validator_digest_literal_physical_order_duplicates_and_signed_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, positive_zero: bool, duplicate: bool, expected: str
) -> None:
    from tests.test_codec import api
    source, authority = _digest_fixture(tmp_path, positive_zero=positive_zero, duplicate=duplicate)
    package = tmp_path / "package"
    api("codec")._encode_fixture(source, package, "prime", authority)

    def forbidden(*args: object, **kwargs: object) -> object:
        raise AssertionError("decoder reconstruction cannot supply the validator state anchor")

    for name in ("_decode_checked", "_decode_fixture", "decode_checkpoint"):
        monkeypatch.setattr(api("decoder"), name, forbidden)
    checked = api("validation")._validate_fixture(source, package, authority)
    assert checked["decoded_state_sha256"] == expected
    assert checked["negative_zero_changes"] == 2


def _forbidden_validator_imports(source: str) -> list[str]:
    import ast
    forbidden = {"codec", "numerics"}
    found: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            found.extend(alias.name for alias in node.names if alias.name.split(".")[:2] in (["quantlab", "codec"], ["quantlab", "numerics"]))
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if module.split(".")[:2] in (["quantlab", "codec"], ["quantlab", "numerics"]) or (node.level and module.split(".")[0] in forbidden):
                found.append(module)
            elif module == "quantlab" or (node.level and not module):
                found.extend(alias.name for alias in node.names if alias.name in forbidden or alias.name == "*")
    return found


@pytest.mark.parametrize("source", [
    "import quantlab.codec as c", "import quantlab.numerics",
    "from quantlab.codec import BitWriter", "from quantlab.numerics import quantize_rows",
    "from quantlab import codec", "from quantlab import numerics as n",
    "from .codec import BitWriter", "from . import numerics", "from quantlab import *",
])
def test_validator_import_guard_recognizes_forbidden_forms(source: str) -> None:
    assert _forbidden_validator_imports(source)


def test_validator_has_no_encoder_helper_imports() -> None:
    from tests.test_codec import api
    filename = api("validation").__file__
    assert filename is not None
    path = Path(filename)
    assert not _forbidden_validator_imports(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("row", [0, 256])
@pytest.mark.parametrize("field,reason", [("mask", "mask mismatch"), ("codes", "code mismatch"), ("scales", "scale mismatch"), ("exact", "protected word mismatch")])
def test_validator_stream_reason_identifies_actual_tensor_and_group(
    tmp_path: Path, field: str, reason: str, row: int
) -> None:
    from tests.test_codec import api, encode
    from tests.test_decoder import rewrite
    # Group1 within a row, then group513 after the256-row boundary: neither is a row index.
    source, package, authority, _ = encode(tmp_path, [[0x3F80, 0x3F00] + [0] * 126 + [0x3F80, 0x3F00, 0]] * (row + 1))
    manifest = json.loads((package / "manifest.json").read_bytes())
    record = manifest["tensors"][0]
    payload = bytearray((package / "payload.bin").read_bytes())
    if field == "mask":
        position = row * 131 + 128
        payload[position // 8] &= ~(1 << (position % 8))
        payload[(position + 1) // 8] |= 1 << ((position + 1) % 8)
    elif field == "codes":
        # First eligible in group1 follows127 eligible values, bit offset381.
        bit = (row * 129 + 127) * 3
        offset = record["codes"]["offset"] + bit // 8
        payload[offset] ^= 1 << (bit % 8)
    elif field == "scales":
        offset = record["scales"]["offset"] + (row * 2 + 1) * 4
        payload[offset:offset + 4] = bytes.fromhex("0000003e")
    else:
        offset = record["exact"]["offset"] + (row * 2 + 1) * 2
        payload[offset:offset + 2] = bytes.fromhex("003f")
    (package / "payload.bin").write_bytes(payload)
    rewrite(package, manifest)
    api("decoder")._decode_fixture(package, authority)
    with pytest.raises(root_api().PilotError) as caught:
        api("validation")._validate_fixture(source, package, authority)
    group = row * 2 + 1
    assert caught.value.indices == (group,)
    notes = " ".join(caught.value.__notes__)
    assert reason in notes and f"stream={field}" in notes
    assert "tensor=model.layers.0.self_attn.q_proj.weight" in notes
    assert f"group={group}" in notes
    assert root_api().safe_error_summary(caught.value) == f"INTEGRITY PilotError validation indices={group}"
    assert "tensor=" not in root_api().safe_error_summary(caught.value)


def test_validator_reconstruction_mismatch_has_distinct_local_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import numpy as np

    from tests.test_codec import api, encode
    source, package, authority, _ = encode(tmp_path, [[0x3F80, 0x3F00, 0]])
    validation = api("validation")
    original = validation._round_words
    calls = 0

    def reconstruction_drift(values: object) -> object:
        nonlocal calls
        calls += 1
        result = original(values)
        if calls == 5:  # Four independent search candidates, then payload reconstruction.
            result = result.copy()
            result[0, 1] ^= np.uint16(1)
        return result

    monkeypatch.setattr(validation, "_round_words", reconstruction_drift)
    with pytest.raises(root_api().PilotError) as caught:
        validation._validate_fixture(source, package, authority)
    assert caught.value.indices == (0,)
    assert "stream=reconstruction" in " ".join(caught.value.__notes__)


@pytest.mark.parametrize("asset", ["config.json", "generation_config.json", "merges.txt", "tokenizer_config.json", "tokenizer.json", "vocab.json"])
def test_independent_validator_rejects_source_asset_drift(tmp_path: Path, asset: str) -> None:
    from tests.test_codec import api, encode
    source, package, authority, _ = encode(tmp_path, [[0x3F80, 0x3F00, 0]])
    (source / asset).write_bytes(b"independent source asset drift")
    with pytest.raises(root_api().PilotError) as caught:
        api("validation")._validate_fixture(source, package, authority)
    notes = " ".join(caught.value.__notes__)
    assert "source asset mismatch" in notes and f"stream={asset}" in notes


def test_independent_validator_rejects_source_checkpoint_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.test_codec import api, encode
    source, package, authority, _ = encode(tmp_path, [[0x3F80, 0x3F00, 0]])
    checkpoint = source / "model.safetensors"
    raw = bytearray(checkpoint.read_bytes())
    raw[-1] ^= 1
    checkpoint.write_bytes(raw)

    def forbidden(*args: object, **kwargs: object) -> object:
        raise AssertionError("source checkpoint drift reached downstream tensor inspection")

    monkeypatch.setattr(api("validation"), "safetensor_spans", forbidden)
    with pytest.raises(root_api().PilotError) as caught:
        api("validation")._validate_fixture(source, package, authority)
    assert "source checkpoint hash/length" in " ".join(caught.value.__notes__)


def test_independent_validator_source_tensor_hash_guard_isolated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.test_codec import api, encode
    source, package, authority, _ = encode(tmp_path, [[0x3F80, 0x3F00, 0]])
    decoder, validation = api("decoder"), api("validation")
    checked = decoder._inspect_fixture(package, authority)
    checkpoint = source / "model.safetensors"
    spans = decoder.safetensor_spans(checkpoint, checked.inventory.tensors, check_hash=True)
    name = "model.layers.0.self_attn.q_proj.weight"
    raw = bytearray(checkpoint.read_bytes())
    raw[spans[name][0]] ^= 1
    checkpoint.write_bytes(raw)
    original_hash = validation.sha256_file

    def synthetic_checkpoint_hash(path: Path) -> str:
        # Isolate the per-tensor check from the earlier full-checkpoint hash guard.
        return checked.inventory.source_sha256 if path == checkpoint else str(original_hash(path))

    def forbidden(*args: object, **kwargs: object) -> object:
        raise AssertionError("source tensor drift reached downstream numerical oracle")

    monkeypatch.setattr(validation, "sha256_file", synthetic_checkpoint_hash)
    monkeypatch.setattr(validation, "_independent", forbidden)
    with pytest.raises(root_api().PilotError) as caught:
        validation._validate_fixture(source, package, authority)
    assert isinstance(caught.value.__cause__, decoder.DecodeError)
    assert name in caught.value.__cause__.reason and "tensor hash" in caught.value.__cause__.reason


@pytest.mark.parametrize("isolate_validator", [False, True])
def test_independent_validator_rejects_rehashed_untouched_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, isolate_validator: bool
) -> None:
    from tests.test_codec import api, encode
    from tests.test_decoder import rewrite
    source, package, authority, _ = encode(tmp_path, [[0x3F80, 0x3F00, 0]])
    validation, decoder = api("validation"), api("decoder")
    checked = decoder._inspect_fixture(package, authority)
    untouched = package / "untouched.safetensors"
    raw = bytearray(untouched.read_bytes())
    raw[checked.untouched["physical_head"][0]] ^= 1
    untouched.write_bytes(raw)
    rewrite(package, json.loads((package / "manifest.json").read_bytes()))
    if isolate_validator:
        # Explicit synthetic pre-inspected descriptor isolates the validator's raw
        # compare from the redundant decoder inventory tensor-hash rejection.
        monkeypatch.setattr(validation, "_inspect_fixture", lambda *args: checked)

        def forbidden(*args: object, **kwargs: object) -> object:
            raise AssertionError("untouched drift reached downstream target validation")

        monkeypatch.setattr(validation, "_independent", forbidden)
    with pytest.raises(root_api().PilotError) as caught:
        validation._validate_fixture(source, package, authority)
    if isolate_validator:
        assert "untouched word mismatch" in " ".join(caught.value.__notes__)
        assert "tensor=physical_head" in " ".join(caught.value.__notes__)
    else:
        assert isinstance(caught.value.__cause__, decoder.DecodeError)
        assert "untouched tensor hash physical_head" in caught.value.__cause__.reason


def _hash_memory_hand_framed_stream() -> bytes:
    # Independent physical BF16 words, including both entries of an alias.
    rows = (
        ("alias-a", (2,), (0x8000, 0x3F80)),
        ("alias-b", (2,), (0x8000, 0x3F80)),
        ("empty", (0, 2), ()),
        ("z", (2, 2), (0x3F80, 0x4000, 0, 0xBF80)),
        ("é", (), (0x8000,)),
    )
    stream = bytearray()
    for name, shape, words in rows:
        encoded_name = name.encode("utf-8")
        stream.extend(struct.pack("<I", len(encoded_name)))
        stream.extend(encoded_name)
        stream.extend(struct.pack("<I", 4) + b"BF16")
        stream.extend(struct.pack("<I", len(shape)))
        for dimension in shape:
            stream.extend(struct.pack("<Q", dimension))
        stream.extend(struct.pack("<Q", 2 * len(words)))
        for word in words:
            stream.extend(struct.pack("<H", word))
    return bytes(stream)


@pytest.mark.parametrize("allocation_guard", [False, True])
def test_state_digest_buffer_matches_hand_framed_stream_without_tobytes(
    allocation_guard: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np

    golden = "93d8a8772d42b78e4a7768b4d76a5d2726fa77305f7edd6b7ff514e4c78df16d"
    assert hashlib.sha256(_hash_memory_hand_framed_stream()).hexdigest() == golden
    alias = torch.tensor([-0.0, 1.0], dtype=torch.bfloat16)
    matrix = torch.tensor([[1.0, 0.0], [2.0, -1.0]], dtype=torch.bfloat16).T
    state = {"é": alias[0], "z": matrix, "empty": alias[:0].reshape(0, 2),
             "alias-b": alias, "alias-a": alias}
    assert state["alias-a"] is state["alias-b"]
    assert not matrix.is_contiguous()
    original_numpy = torch.Tensor.numpy
    observed_bytes: list[int] = []

    class NoBytes(np.ndarray[tuple[int, ...], np.dtype[np.generic]]):
        def tobytes(self, *args: object, **kwargs: object) -> bytes:
            raise AssertionError("canonical hash materialized ndarray.tobytes")

    def numpy_buffer(tensor: torch.Tensor) -> NoBytes:
        array = original_numpy(tensor).view(NoBytes)
        assert isinstance(array, NoBytes)
        observed_bytes.append(array.nbytes)
        return array

    if allocation_guard:
        monkeypatch.setattr(torch.Tensor, "numpy", numpy_buffer)
    assert root_api().state_digest(state) == golden
    if allocation_guard:
        assert observed_bytes == [4, 4, 0, 8, 2]
