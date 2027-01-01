"""Native HQQ packaging, corruption rejection and standalone isolation checks."""

from __future__ import annotations

import ast
import hashlib
import importlib
import json
import marshal
import os
import struct
import subprocess
import sys
import weakref
from pathlib import Path, PureWindowsPath
from typing import Any, cast

import pytest
import torch
from safetensors.torch import load_file, save_file

from quantlab.hf32_contract import (
    QWEN3_32B,
    FileRecord,
    HF32Error,
    TensorSpec,
    canonical_json,
    relative_path,
)
from quantlab.hf32_source import SourceManifest, SourceTensor, inspect_safetensor
from scripts import build_golden_hf32 as G
from scripts import build_golden_hqq4 as GH
from tests.hf32.conftest import gate_run as gate_run
from tests.hf32.support import source_profile, write_shard

FREEZE_SHA256 ="fc47999b735df5e9e808317ba11e289db597764f7ab8e4d28bc966543db5f7c3"
HISTORY_MANIFEST_SHA256 = "cbd61ea33e55878a89e7544c5dece158d934f531c64bdf56894a87ec4fcd8ddd"
DEFAULT_DEPS = "C:/Users/gowth/Documents/quantization/artifacts/environment/comparison-deps"
DEFAULT_FREEZE = (
    "C:/Users/gowth/Documents/quantization/artifacts/runs/comparison-20261015-02/freeze.json"
)
DEFAULT_HISTORY = (
    "C:/Users/gowth/Documents/quantization/.review/cloud32-pilot/execution/control/historical-c32"
)


def required_fixture_path(setting: str, default: str | Path, *, directory: bool = False) -> Path:
    """Resolve external inputs only when a test actually needs native coverage."""
    path = Path(os.environ.get(setting, str(default)))
    present = path.is_dir() if directory else path.is_file()
    assert present, f"Required real CUDA/HQQ coverage unavailable: missing {setting} at {path}"
    return path


def dependency_root() -> Path:
    return required_fixture_path("HF32_HQQ_DEPS_DIR", DEFAULT_DEPS, directory=True)


def freeze_path() -> Path:
    return required_fixture_path("HF32_HQQ_FREEZE_JSON", DEFAULT_FREEZE)


def history_root() -> Path:
    return required_fixture_path("HF32_HQQ_HISTORY_DIR", DEFAULT_HISTORY, directory=True)


def history_manifest_path() -> Path:
    return required_fixture_path("HF32_HQQ_HISTORY_MANIFEST", history_root().parent / "manifest.json")


def authenticated_json(path: Path, expected_sha256: str) -> dict[str, object]:
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == expected_sha256, (
        f"Required real CUDA/HQQ coverage unavailable: unauthenticated control {path}"
    )
    return cast(dict[str, object], json.loads(raw))


def dependency_files() -> tuple[FileRecord, ...]:
    root = dependency_root()
    freeze = authenticated_json(freeze_path(), FREEZE_SHA256)
    recorded_root = PureWindowsPath(cast(str, freeze["dependency_root"]))
    values = cast(dict[str, str], freeze["dependency_hashes"])
    records = []
    for name, sha in values.items():
        relative = PureWindowsPath(name).relative_to(recorded_root).as_posix()
        relative_path(relative)
        raw = (root / relative).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == sha, (
            f"Required real CUDA/HQQ coverage unavailable: unauthenticated dependency {relative}"
        )
        records.append(FileRecord(relative, len(raw), sha))
    return tuple(sorted(records, key=lambda row: row.path))



# Canonical FileRecord wire list for the already-approved 70 public vendor files
# plus three runtime METADATA files; verified against freeze fc47999b locally.
PUBLIC_CPU_RECORDS_SHA256 = "25b9523672c57eae7dd8270752e085d3de36129fe96e436d5b9c458b37a5055d"


def cpu_dependency_fixture(destination: Path) -> tuple[Path, tuple[FileRecord, ...]]:
    """Authenticate public source bytes without shipping the private native freeze."""
    from quantlab.hf32_contract import inventory_regular_files
    from quantlab.hf32_hqq import verify_dependencies

    public = os.environ.get("HF32_HQQ_PUBLIC_ROOT")
    if public is None:
        return dependency_root(), dependency_files()
    source = Path(public)
    records = []
    sources = {}
    for directory in ("vendor", "runtime-distributions"):
        base = source / directory
        for row in inventory_regular_files(base):
            records.append(row)
            assert row.path not in sources, "unauthenticated public CPU fixture"
            sources[row.path] = base / row.path
    files = tuple(sorted(records, key=lambda row: row.path))
    wire = [{"path": row.path, "nbytes": row.nbytes, "sha256": row.sha256} for row in files]
    assert hashlib.sha256(canonical_json(wire)).hexdigest() == PUBLIC_CPU_RECORDS_SHA256, (
        "unauthenticated public CPU fixture"
    )
    destination.mkdir()
    for row in files:
        raw = sources[row.path].read_bytes()
        assert len(raw) == row.nbytes and hashlib.sha256(raw).hexdigest() == row.sha256, (
            "unauthenticated public CPU fixture"
        )
        target = destination / row.path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
    verify_dependencies(destination, files)
    return destination, files


def copy_frozen_dependencies(root: Path) -> None:
    source = dependency_root()
    for row in dependency_files():
        raw = (source / row.path).read_bytes()
        assert len(raw) == row.nbytes and hashlib.sha256(raw).hexdigest() == row.sha256
        target = root / row.path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)


def copy_frozen_history(root: Path) -> None:
    source = history_root()
    control = authenticated_json(history_manifest_path(), HISTORY_MANIFEST_SHA256)
    records = cast(dict[str, dict[str, object]], control["historical_files"])
    for relative, record in records.items():
        relative_path(relative)
        raw = (source / relative).read_bytes()
        assert len(raw) == record["bytes"] and hashlib.sha256(raw).hexdigest() == record["sha256"], (
            f"Required real CUDA/HQQ coverage unavailable: unauthenticated historical file {relative}"
        )
        destination = root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(raw)


def tiny_source(root: Path, target_count: int = 1, untouched_count: int = 1) -> SourceManifest:
    from quantlab.hf32_contract import streamed_state_anchor

    root.mkdir()
    values = (torch.arange(512, dtype=torch.float32).reshape(4, 128) - 255) / 97
    source = values.to(torch.bfloat16)
    untouched = torch.tensor([0x8000, 0x3F80, 0], dtype=torch.uint16).view(torch.bfloat16)
    path = root / "source.safetensors"
    targets = {f"{chr(97 + i)}.weight": source.clone() for i in range(target_count)}
    others = {
        ("z.weight" if i == 0 else f"z{i:04d}.weight"): untouched.clone()
        for i in range(untouched_count)
    }
    save_file(dict(targets, **others), str(path))
    specs = {name: TensorSpec((4, 128), "mlp.up_proj") for name in targets}
    specs.update({name: TensorSpec((3,), None) for name in others})
    tensors = inspect_safetensor(path, specs)
    (root / "config.json").write_bytes(b"{}\n")
    files = tuple(
        FileRecord(p.name, p.stat().st_size, hashlib.sha256(p.read_bytes()).hexdigest())
        for p in sorted(root.iterdir())
    )
    anchor = streamed_state_anchor((t.name, t.shape, t.blocks()) for t in tensors)
    return SourceManifest(root, "9216db5781bf21249d130ec9da846c4624c16137", files, tensors, anchor)


@pytest.mark.requires_real
def test_native_cuda_matches_isolated_historical_wrapper(tmp_path: Path) -> None:
    """Wrong preset, dtype, native array or extra BF16 rounding must differ."""
    module = importlib.import_module("quantlab.hf32_hqq")
    assert torch.cuda.is_available(), "Required real CUDA/HQQ coverage unavailable"
    source = (torch.arange(512, dtype=torch.float32).reshape(4, 128) / 97 - 2).bfloat16()
    source.view(torch.uint16)[0, 0] = 0x8000
    save_file({"source": source}, str(tmp_path / "input.safetensors"))
    oracle_deps = tmp_path / "oracle-deps"
    copy_frozen_dependencies(oracle_deps)
    oracle_history = tmp_path / "oracle-history"
    copy_frozen_history(oracle_history)
    script = tmp_path / "oracle.py"
    script.write_text(
        "import sys\nfrom pathlib import Path\nimport torch\n"
        "from safetensors.torch import load_file,save_file\n"
        f"sys.path.insert(0,{str(oracle_history)!r})\n"
        "from quantlab.comparison import hqq_quantize\n"
        f"a,m,d=hqq_quantize(load_file({str(tmp_path / 'input.safetensors')!r})['source'],4,Path({str(oracle_deps)!r}))\n"
        f"assert all(Path(str(v.__file__)).resolve().is_relative_to(Path({str(oracle_deps)!r})) for n,v in sys.modules.items() if n.split('.')[0] in {{'hqq','einops','termcolor'}} and getattr(v,'__file__',None))\n"
        f"save_file(dict(a,decoded=d),{str(tmp_path / 'oracle.safetensors')!r})\n"
        f"Path({str(tmp_path / 'oracle.json')!r}).write_text(__import__('json').dumps(m,sort_keys=True))\n",
        encoding="utf-8",
    )
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    result = subprocess.run(
        [sys.executable, "-I", str(script)], env=env, capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stdout + result.stderr
    arrays, metadata, decoded = module.native_quantize(
        source, dependency_root(), dependency_files(), nbits=4
    )
    oracle = load_file(str(tmp_path / "oracle.safetensors"))
    assert metadata == json.loads((tmp_path / "oracle.json").read_text())
    assert metadata["scale"] == "float16" and metadata["zero"] == "float16"
    for key in ("packed", "scale", "zero"):
        assert arrays[key].dtype == oracle[key].dtype
        assert torch.equal(arrays[key], oracle[key])
    assert torch.equal(decoded.view(torch.uint16), oracle["decoded"].view(torch.uint16))
    (tmp_path / "native-evidence.json").write_bytes(
        canonical_json(
            {
                "device": torch.cuda.get_device_name(),
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "metadata": metadata,
                "array_sha256": {key: module.raw_hash(value) for key, value in arrays.items()},
                "decoded_sha256": module.raw_hash(decoded),
                "exact_historical_equality": True,
            }
        )
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("nbits", True),
        ("axis", True),
        ("group_size", 128.0),
        ("shape", [True, 128]),
        ("scale", "float32"),
        ("packing", "3bit_32"),
        ("view_as_float", 0),
        ("extra", 1),
    ],
)
def test_metadata_rejects_typed_mutations(field: str, value: object) -> None:
    decoder = importlib.import_module("quantlab.hf32_hqq_decoder")
    metadata: dict[str, object] = {
        "nbits": 4,
        "group_size": 128,
        "shape": [4, 128],
        "scale": "float16",
        "zero": "float16",
        "axis": 1,
        "packing": "4bit_u8",
        "unpack_view_dtype": "uint8",
        "view_as_float": False,
        "compute_dtype": "float32",
    }
    metadata[field] = value
    with pytest.raises(decoder.C.HF32Error):
        decoder.validate_metadata(canonical_json(metadata), (4, 128), nbits=4)


def test_metadata_duplicate_keys_and_noncanonical_rejected() -> None:
    decoder = importlib.import_module("quantlab.hf32_hqq_decoder")
    with pytest.raises(decoder.C.HF32Error):
        decoder.validate_metadata(b'{"nbits":4,"nbits":4}\n', (4, 128), nbits=4)


def test_native_header_schema_and_exact_packed_length(tmp_path: Path) -> None:
    decoder = importlib.import_module("quantlab.hf32_hqq_decoder")
    arrays = {
        "packed": torch.zeros((2, 128), dtype=torch.uint8),
        "scale": torch.ones((4, 1), dtype=torch.float16),
        "zero": torch.zeros((4, 1), dtype=torch.float16),
    }
    meta = canonical_json(
        {
            "nbits": 4,
            "group_size": 128,
            "shape": [4, 128],
            "scale": "float16",
            "zero": "float16",
            "axis": 1,
            "packing": "4bit_u8",
            "unpack_view_dtype": "uint8",
            "view_as_float": False,
            "compute_dtype": "float32",
        }
    )
    path = tmp_path / "payload.safetensors"
    save_file(arrays, str(path), metadata={"hqq_meta": meta.decode()})
    checksum = hashlib.sha256(meta).hexdigest()
    assert decoder.payload_header(
        path, shape=(4, 128), meta_sha256=checksum, nbits=4
    ) == json.loads(meta)
    original = path.read_bytes()
    length = struct.unpack("<Q", original[:8])[0]
    header = json.loads(original[8 : 8 + length])
    for mutation in ("extra", "duplicate", "offset", "trailing", "bomb"):
        if mutation == "extra":
            changed = dict(header, __metadata__={"hqq_meta": meta.decode(), "extra": "x"})
            encoded = canonical_json(changed)
        elif mutation == "duplicate":
            encoded = (
                original[8 : 8 + length].rstrip()[:-1]
                + b',"packed":'
                + canonical_json(header["packed"]).rstrip()
                + b"}"
            )
        elif mutation == "offset":
            changed = json.loads(json.dumps(header))
            changed["packed"]["data_offsets"][1] -= 1
            encoded = canonical_json(changed)
        elif mutation == "bomb":
            path.write_bytes(struct.pack("<Q", 65537))
            with pytest.raises(decoder.C.HF32Error):
                decoder.payload_header(path, shape=(4, 128), meta_sha256=checksum, nbits=4)
            continue
        else:
            path.write_bytes(original + b"x")
            with pytest.raises(decoder.C.HF32Error):
                decoder.payload_header(path, shape=(4, 128), meta_sha256=checksum, nbits=4)
            continue
        encoded += b" " * (-len(encoded) % 8)
        path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + original[8 + length :])
        with pytest.raises(decoder.C.HF32Error):
            decoder.payload_header(path, shape=(4, 128), meta_sha256=checksum, nbits=4)


def test_full_32b_metadata_bounds_without_weight_allocation() -> None:
    module = importlib.import_module("quantlab.hf32_hqq")
    from quantlab.hf32_contract import qwen32_tensor_specs

    bounds = module.package_bounds(qwen32_tensor_specs(), 73, nbits=4)
    assert bounds["target_files"] == 448
    assert bounds["untouched_files"] == 259
    assert bounds["files"] < 1024
    assert bounds["largest_target_payload"] < 384 * 1024**2
    assert bounds["largest_untouched_payload"] < 2 * 1024**3


def test_original_counts_actual_source_files_without_copy(tmp_path: Path) -> None:
    module = importlib.import_module("quantlab.hf32_hqq")
    source = tiny_source(tmp_path / "source")
    counted = module.original_inventory(source)
    assert counted["complete_bytes"] == sum(p.stat().st_size for p in source.snapshot.iterdir())
    assert counted["file_count"] == 2
    assert list(tmp_path.iterdir()) == [source.snapshot]
    (source.snapshot / "config.json").write_bytes(b"changed")
    with pytest.raises(HF32Error):
        module.original_inventory(source)


def test_original_actual_24_file_inventory(tmp_path: Path) -> None:
    module = importlib.import_module("quantlab.hf32_hqq")
    for i in range(24):
        (tmp_path / f"source-{i:02d}").write_bytes(bytes([i]) * (i + 1))
    files = tuple(
        FileRecord(p.name, p.stat().st_size, hashlib.sha256(p.read_bytes()).hexdigest())
        for p in sorted(tmp_path.iterdir())
    )
    source = SourceManifest(tmp_path, "1" * 40, files, (), "2" * 64)
    result = module.original_inventory(source)
    assert result["file_count"] == 24
    assert result["complete_bytes"] == 300


# D9 (owner, 2026-11-01): a Hub mount also holds three repository files that the pins do not list.
def test_a_hub_mount_files_pass_and_count_for_nothing(tmp_path: Path) -> None:
    module = importlib.import_module("quantlab.hf32_hqq")
    source = tiny_source(tmp_path / "source")
    plain = module.original_inventory(source)
    for name in (".gitattributes", "LICENSE", "README.md"):
        (source.snapshot / name).write_bytes(b"repository file")
    assert module.original_inventory(source) == plain


def test_the_hub_file_permit_is_exactly_these_names_and_this_cap() -> None:
    """Literals on purpose: the other tests read the cap from the module, so a larger one passes them."""
    module = importlib.import_module("quantlab.hf32_hqq")
    assert module.HUB_ONLY_FILES == {".gitattributes", "LICENSE", "README.md"}
    assert module.HUB_ONLY_MAX_BYTES == 1048576


def test_the_real_mount_listing_differs_from_the_pins_only_by_the_hub_files() -> None:
    # The model listing of the real rtx-pro-6000 plumbing job of 2026-11-01, unchanged.
    module = importlib.import_module("quantlab.hf32_hqq")
    raw = Path(__file__).parents[1] / "cloudrun/launcher/fixtures/plumbing-gpu-real.json"
    entries = json.loads(raw.read_bytes())["checks"]["mounts"]["listings"]["model"]["entries"]
    names = {row["path"] for row in entries}
    assert names - module.HUB_ONLY_FILES == {*module.ASSETS, "model.safetensors"}
    assert module.HUB_ONLY_FILES <= names
    assert all(row["nbytes"] <= module.HUB_ONLY_MAX_BYTES
               for row in entries if row["path"] in module.HUB_ONLY_FILES)


@pytest.mark.parametrize("name", [".gitattributes", "LICENSE", "README.md"])
def test_a_hub_file_large_enough_to_hold_weights_is_refused(tmp_path: Path, name: str) -> None:
    module = importlib.import_module("quantlab.hf32_hqq")
    source = tiny_source(tmp_path / "source")
    (source.snapshot / name).write_bytes(b"x" * module.HUB_ONLY_MAX_BYTES)
    module.original_inventory(source)
    (source.snapshot / name).write_bytes(b"x" * (module.HUB_ONLY_MAX_BYTES + 1))
    with pytest.raises(HF32Error):
        module.original_inventory(source)


@pytest.mark.parametrize(
    "path", ["docs/README.md", "LICENSE.txt", "readme.md", "README.md.bin", "weights.safetensors"]
)
def test_only_the_exact_top_level_hub_names_pass(tmp_path: Path, path: str) -> None:
    module = importlib.import_module("quantlab.hf32_hqq")
    source = tiny_source(tmp_path / "source")
    target = source.snapshot / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"not free storage")
    with pytest.raises(HF32Error):
        module.original_inventory(source)


def test_a_pinned_file_is_never_dropped_as_a_hub_file(tmp_path: Path) -> None:
    module = importlib.import_module("quantlab.hf32_hqq")
    source = tiny_source(tmp_path / "source")
    readme = source.snapshot / "README.md"
    readme.write_bytes(b"pinned")
    row = FileRecord("README.md", 6, hashlib.sha256(b"pinned").hexdigest())
    pinned = SourceManifest(source.snapshot, source.revision, tuple(sorted(
        (*source.files, row), key=lambda item: item.path.encode())), source.tensors, source.state_anchor)
    result = module.original_inventory(pinned)
    assert result["file_count"] == len(source.files) + 1
    readme.write_bytes(b"changed")
    with pytest.raises(HF32Error):
        module.original_inventory(pinned)
    readme.unlink()
    with pytest.raises(HF32Error):
        module.original_inventory(pinned)


@pytest.mark.requires_real
def test_tiny_package_roundtrip_and_corruptions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = importlib.import_module("quantlab.hf32_hqq")
    decoder = importlib.import_module("quantlab.hf32_hqq_decoder")
    source = tiny_source(tmp_path / "source", target_count=2, untouched_count=705)
    specs = {t.name: TensorSpec(t.shape, t.role) for t in source.tensors}
    profile = source_profile(source)
    pin = source.revision
    live: list[weakref.ReferenceType[torch.Tensor]] = []
    reads: list[str] = []
    gpu_baselines: list[int] = []
    real_read, real_native = module.read_target, module.native_quantize

    def tracked_read(tensor: SourceTensor, *, nbits: int) -> torch.Tensor:
        assert all(reference() is None for reference in live), "prior matrix survived"
        assert torch.cuda.memory_allocated() == 0, "prior CUDA allocation survived"
        live.clear()
        reads.append(tensor.name)
        value = cast(torch.Tensor, real_read(tensor, nbits=nbits))
        live.append(weakref.ref(value))
        return value

    def tracked_native(
        tensor: torch.Tensor, dependencies: Path, files: tuple[FileRecord, ...], *, nbits: int
    ) -> tuple[dict[str, torch.Tensor], dict[str, object], torch.Tensor]:
        arrays, metadata, decoded = real_native(tensor, dependencies, files, nbits=nbits)
        live.extend(weakref.ref(value) for value in (*arrays.values(), decoded))
        gpu_baselines.append(torch.cuda.memory_allocated())
        return arrays, metadata, decoded

    monkeypatch.setattr(module, "read_target", tracked_read)
    monkeypatch.setattr(module, "native_quantize", tracked_native)
    package = tmp_path / "package"
    completed: list[tuple[int, int, str]] = []

    def closed_progress(done: int, total: int, name: str) -> None:
        assert name in specs, "callback must identify a known completed tensor"
        assert name == source.tensors[done - 1].name and total == 707
        payload = package / f"tensors/{done - 1:04d}.safetensors"
        spool = tmp_path / "scratch" / payload.name
        assert payload.is_file() and spool.is_file()
        # Reopening the completed payload is allowed before the next tensor.
        with payload.open("rb") as handle:
            assert len(handle.read(8)) == 8
        moved = payload.with_suffix(".closed-check")
        payload.rename(moved)
        moved.rename(payload)
        completed.append((done, total, name))

    torch.cuda.reset_peak_memory_stats()
    manifest = module.encode_hqq(
        source,
        package,
        dependency_root(),
        dependency_files=dependency_files(),
        source_pin=pin,
        scratch=tmp_path / "scratch",
        progress=closed_progress,
        profile=profile,
        nbits=4,
    )
    assert completed == [(i + 1, 707, tensor.name) for i, tensor in enumerate(source.tensors)]
    assert reads == ["a.weight", "b.weight"]
    assert gpu_baselines == [0, 0]
    assert all(reference() is None for reference in live)
    assert 0 < torch.cuda.max_memory_allocated() < 2 * 1024**2
    from quantlab.hf32_contract import DigestReceipt, Stage, inventory_regular_files

    receipt = DigestReceipt(
        "tiny-phase3",
        Stage.B,
        "1" * 40,
        "2" * 64,
        "3" * 64,
        hashlib.sha256((package / "manifest.json").read_bytes()).hexdigest(),
        manifest.decoded_anchor,
        inventory_regular_files(package),
    )
    assert len(manifest.tensors) == 707
    assert sum(row.nbytes for row in receipt.files) == sum(
        p.stat().st_size for p in package.rglob("*") if p.is_file()
    )
    assert sum(row.nbytes for row in receipt.files) > sum(row.nbytes for row in manifest.files)
    assert {row.path for row in receipt.files} == {
        p.relative_to(package).as_posix() for p in package.rglob("*") if p.is_file()
    }
    assert len(list(package.glob("tensors/*.safetensors"))) == 707
    assert set(package.rglob("*.json")) == {package / "manifest.json", package / "config.json"}
    # A fresh process imports only the bundled decoder/vendor. The tiny fixture
    # substitutes the architecture guard, never the native quantizer/decoder.
    specs_wire = {name: (list(spec.shape), spec.role) for name, spec in specs.items()}
    script = tmp_path / "standalone.py"
    script.write_text(
        "import importlib.util,importlib.abc,sys,json,weakref\nfrom pathlib import Path\nfrom contextlib import contextmanager\n"
        "class NoEncoder(importlib.abc.MetaPathFinder):\n"
        " def find_spec(self,fullname,path=None,target=None):\n"
        "  if fullname=='quantlab' or fullname.startswith('quantlab.'): raise ImportError('encoder unavailable')\n"
        "sys.meta_path.insert(0,NoEncoder())\n"
        f"p=Path({str(package / 'hf32_hqq_decoder.py')!r})\n"
        "s=importlib.util.spec_from_file_location('standalone',p)\n"
        "m=importlib.util.module_from_spec(s);exec(compile(p.read_bytes(),str(p),'exec'),m.__dict__)\n"
        "import dataclasses\n"
        f"S={{n:m.C.TensorSpec(tuple(v[0]),v[1]) for n,v in {specs_wire!r}.items()}}\n"
        "P=type('TinyProfile',(m.C.Profile,),{'tensor_specs':lambda self:S})\n"
        "prof=P(**dict({f.name:getattr(m.C.QWEN3_32B,f.name) for f in dataclasses.fields(m.C.Profile)},name='test-tiny'))\n"
        "real_vendor=m.vendor_quantizer; imported=[]; live=[]; calls=[]; real_decode=m.decode_native\n"
        "def no_encode(*args,**kwargs): raise RuntimeError('encoder called by standalone decoder')\n"
        "@contextmanager\n"
        "def checked_vendor(root):\n"
        " with real_vendor(root) as quantizer:\n"
        "  for name,value in sys.modules.items():\n"
        "   if name.split('.')[0] in {'hqq','termcolor','einops'} and getattr(value,'__file__',None):\n"
        "    origin=Path(value.__file__).resolve(); assert origin.is_relative_to((root/'vendor').resolve()); imported.append(name)\n"
        "  quantizer.quantize=no_encode; yield quantizer\n"
        "def checked_decode(data,meta,quantizer,*,nbits):\n"
        " assert all(ref() is None for ref in live);live.clear()\n"
        " assert m.torch.cuda.memory_allocated()==0\n"
        " assert nbits==4\n"
        " output=real_decode(data,meta,quantizer,nbits=nbits);calls.append(meta['shape']);live.extend(weakref.ref(v) for v in (*data.values(),output));return output\n"
        "m.vendor_quantizer=checked_vendor;m.decode_native=checked_decode\n"
        f"r=m.decode(p.parent,Path({str(tmp_path / 'dense')!r}),{manifest.decoded_anchor!r},expected_source_pin={pin!r},expected_manifest_sha256={receipt.manifest_sha256!r},profile=prof)\n"
        "assert not any(n=='quantlab' or n.startswith('quantlab.') for n in sys.modules)\n"
        "assert {'hqq','hqq.core.quantize','termcolor','einops'}<=set(imported)\n"
        "assert len(calls)==2 and all(ref() is None for ref in live)\n"
        "r['verified_vendor_imports']=len(imported);r['native_decodes']=len(calls)\n"
        "print(json.dumps(r))\n",
        encoding="utf-8",
    )
    result = subprocess.run(
        [sys.executable, "-I", str(script)], capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stdout + result.stderr
    decode_receipt = json.loads(result.stdout.splitlines()[-1])
    assert decode_receipt["native_decodes"] == 2
    assert decode_receipt["verified_vendor_imports"] >= 4
    assert decode_receipt["state_anchor"] == manifest.decoded_anchor
    (tmp_path / "standalone-evidence.json").write_bytes(canonical_json(decode_receipt))
    completed.clear()
    replay = module.validate_hqq(
        source,
        package,
        dependency_root(),
        dependency_files=dependency_files(),
        source_pin=pin,
        expected_manifest_sha256=receipt.manifest_sha256,
        progress=closed_progress,
        profile=profile,
        nbits=4,
    )
    assert replay == {"targets": 2, "untouched": 705, "per_tensor_validated": True}
    assert completed == [(i + 1, 707, tensor.name) for i, tensor in enumerate(source.tensors)]
    dense = load_file(str(tmp_path / "dense/0002.safetensors"))["z.weight"]
    assert torch.equal(
        dense.view(torch.uint16), torch.tensor([0x8000, 0x3F80, 0], dtype=torch.uint16)
    )
    before = {p: p.read_bytes() for p in package.rglob("*") if p.is_file()}
    for path in [
        package / "hf32_hqq_decoder.py",
        package / "vendor/hqq/core/bitpack.py",
        package / "tensors/0002.safetensors",
    ]:
        old = path.read_bytes()
        path.write_bytes(old + b"x")
        with pytest.raises(decoder.C.HF32Error):
            decoder.verify_package(
                package,
                expected_source_pin=pin,
                expected_manifest_sha256=receipt.manifest_sha256,
                profile=profile,
            )
        path.write_bytes(old)
    assert before == {p: p.read_bytes() for p in before}
    vendor_path = package / "vendor/hqq/core/bitpack.py"
    vendor_path.write_bytes(before[vendor_path] + b"\n# unauthenticated replacement\n")
    manifest_path = package / "manifest.json"
    changed = json.loads(before[manifest_path])
    for row in changed["files"]:
        if row["path"] == "vendor/hqq/core/bitpack.py":
            row["sha256"] = hashlib.sha256(vendor_path.read_bytes()).hexdigest()
            row["nbytes"] = vendor_path.stat().st_size
    manifest_path.write_bytes(canonical_json(changed))
    with pytest.raises(decoder.C.HF32Error):
        decoder.verify_package(
            package, expected_source_pin=pin, expected_manifest_sha256=receipt.manifest_sha256,
            profile=profile,
        )
    manifest_path.write_bytes(before[manifest_path])
    vendor_path.write_bytes(before[vendor_path])
    # Even a self-consistent file inventory must not make malformed native shapes valid.
    data = load_file(str(package / "tensors/0000.safetensors"))
    data["packed"] = data["packed"][:-1]
    with pytest.raises(decoder.C.HF32Error):
        decoder.validate_arrays(data, (4, 128), nbits=4)


def test_native_rejects_oversized_descriptor_before_source_read(tmp_path: Path) -> None:
    module = importlib.import_module("quantlab.hf32_hqq")
    from quantlab.hf32_source import SourceTensor

    descriptor = SourceTensor(
        tmp_path / "does-not-exist", "a.weight", (2**30, 128), "mlp.up_proj", 0, 2**38, "a" * 64
    )
    with pytest.raises(HF32Error) as caught:
        module.read_target(descriptor, nbits=4)
    assert getattr(caught.value, "code", None) == "RESOURCE_CAP"


@pytest.mark.parametrize("case", ["source-package", "source-scratch", "nested-scratch"])
def test_output_paths_cannot_write_inputs_or_package_scratch(tmp_path: Path, case: str) -> None:
    module = importlib.import_module("quantlab.hf32_hqq")
    source = tmp_path / "source"
    source.mkdir()
    package = source / "package" if case == "source-package" else tmp_path / "package"
    scratch = (
        source / "scratch"
        if case == "source-scratch"
        else package / "scratch"
        if case == "nested-scratch"
        else tmp_path / "scratch"
    )
    with pytest.raises(HF32Error):
        module.check_output_paths(source, package, scratch)


def plant_poisoned_cache(source: Path, message: str) -> list[Path]:
    """Write a valid pyc of ``source`` that raises ``message`` wherever an import may read it:
    the ``__pycache__`` folder beside the source (``python -I`` ignores PYTHONPYCACHEPREFIX)
    and, when a prefix is set, the prefix tree this process reads (RU-A review 1, F17)."""
    code = compile(f"raise RuntimeError({message!r})", str(source), "exec")
    raw = (importlib.util.MAGIC_NUMBER
           + struct.pack("<III", 0, int(source.stat().st_mtime), source.stat().st_size)
           + marshal.dumps(code))
    beside = source.parent / "__pycache__" / f"{source.stem}.{sys.implementation.cache_tag}.pyc"
    paths = list(dict.fromkeys([beside, Path(importlib.util.cache_from_source(str(source)))]))
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    return paths


@pytest.mark.requires_real
def test_native_ignores_unfrozen_executable_cache_by_verified_copy(tmp_path: Path) -> None:
    """Matching source hashes must never authenticate an existing poisoned pyc."""
    module = importlib.import_module("quantlab.hf32_hqq")
    root = tmp_path / "dependencies"
    frozen = dependency_files()
    copy_frozen_dependencies(root)
    plant_poisoned_cache(root / "hqq/__init__.py", "UNFROZEN_CACHE_EXECUTED")
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    probe = subprocess.run(
        [sys.executable, "-I", "-c", f"import sys;sys.path.insert(0,{str(root)!r});import hqq"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert probe.returncode != 0 and "UNFROZEN_CACHE_EXECUTED" in probe.stderr
    _, _, decoded = module.native_quantize(
        torch.arange(512).reshape(4, 128).bfloat16(), root, frozen, nbits=4
    )
    assert decoded.shape == (4, 128)
    assert before == {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    assert not any(n.split(".")[0] in {"hqq", "termcolor", "einops"} for n in sys.modules)


def test_decoder_rejects_unpinned_manifest_before_vendor_import(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    decoder = importlib.import_module("quantlab.hf32_hqq_decoder")
    package = tmp_path / "package"
    package.mkdir()
    (package / "manifest.json").write_bytes(b"{}\n")
    imported = []
    monkeypatch.setattr(decoder, "vendor_quantizer", lambda root: imported.append(root))
    with pytest.raises(decoder.C.HF32Error):
        decoder.decode(
            package,
            tmp_path / "dense",
            "a" * 64,
            expected_source_pin="1" * 40,
            expected_manifest_sha256="b" * 64,
            profile=QWEN3_32B,
        )
    assert not imported
    assert not (tmp_path / "dense").exists()


def test_original_rejects_unlisted_physical_bytes(tmp_path: Path) -> None:
    module = importlib.import_module("quantlab.hf32_hqq")
    source = tiny_source(tmp_path / "source")
    (source.snapshot / "unlisted.bin").write_bytes(b"not free storage")
    with pytest.raises(HF32Error):
        module.original_inventory(source)


@pytest.mark.parametrize(
    "key,kind",
    [
        ("packed", "dtype"),
        ("scale", "dtype"),
        ("zero", "dtype"),
        ("scale", "nan"),
        ("zero", "inf"),
        ("scale", "nonpositive"),
    ],
)
def test_native_arrays_reject_dtype_and_finite_mutations(key: str, kind: str) -> None:
    decoder = importlib.import_module("quantlab.hf32_hqq_decoder")
    arrays = {
        "packed": torch.zeros((2, 128), dtype=torch.uint8),
        "scale": torch.ones((4, 1), dtype=torch.float16),
        "zero": torch.zeros((4, 1), dtype=torch.float16),
    }
    if kind == "dtype":
        arrays[key] = arrays[key].float()
    else:
        arrays[key][0, 0] = {"nan": float("nan"), "inf": float("inf"), "nonpositive": 0.0}[kind]
    with pytest.raises(decoder.C.HF32Error):
        decoder.validate_arrays(arrays, (4, 128), nbits=4)


@pytest.mark.requires_real
def test_dependency_rejects_unfrozen_code_and_changed_frozen_file(tmp_path: Path) -> None:
    module = importlib.import_module("quantlab.hf32_hqq")
    root = tmp_path / "dependencies"
    copy_frozen_dependencies(root)
    extra = root / "hqq/unfrozen.py"
    extra.write_bytes(b"raise RuntimeError('unfrozen source')\n")
    with pytest.raises(HF32Error):
        module.verify_dependencies(root, dependency_files())
    extra.unlink()
    (root / "hqq/core/bitpack.py").write_bytes(b"changed frozen bytes")
    with pytest.raises(HF32Error):
        module.verify_dependencies(root, dependency_files())


def test_contract_executes_hash_checked_source_without_existing_pyc(tmp_path: Path) -> None:
    decoder = importlib.import_module("quantlab.hf32_hqq_decoder")
    source = tmp_path / "hf32_contract.py"
    source.write_bytes(Path(decoder.C.__file__).read_bytes())
    assert plant_poisoned_cache(source, "UNFROZEN_CONTRACT_CACHE")
    contract = decoder.load_contract(source, decoder.CONTRACT_SHA256)
    assert contract.digest("a" * 64) == "a" * 64


@pytest.mark.parametrize("output", ["package", "scratch"])
def test_encode_protects_dependency_input_before_source_io(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, output: str
) -> None:
    module = importlib.import_module("quantlab.hf32_hqq")
    source_root, dependencies = tmp_path / "source", tmp_path / "dependencies"
    source_root.mkdir()
    dependencies.mkdir()
    source = SourceManifest(source_root, "1" * 40, (), (), "2" * 64)
    package = dependencies / "new-package" if output == "package" else tmp_path / "package"
    scratch = dependencies / "new-scratch" if output == "scratch" else tmp_path / "scratch"

    def forbidden_source_io(*args: object) -> None:
        raise AssertionError("output safety must precede source IO")

    monkeypatch.setattr(module, "_check_source", forbidden_source_io)
    with pytest.raises(HF32Error):
        module.encode_hqq(
            source, package, dependencies, dependency_files=(), source_pin="1" * 40,
            scratch=scratch, profile=QWEN3_32B, nbits=4,
        )
    assert not package.exists() and not scratch.exists()



@pytest.mark.requires_real
@pytest.mark.parametrize("kind", ["asset", "vendor"])
@pytest.mark.parametrize("mutation", ["hash", "size"])
def test_copied_inputs_remain_bound_to_frozen_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str, mutation: str
) -> None:
    """Newly inventoried bytes must still match the original frozen inputs."""
    module = importlib.import_module("quantlab.hf32_hqq")
    source = tiny_source(tmp_path / "source", untouched_count=706)
    package = tmp_path / "package"
    boundary = package / ("config.json" if kind == "asset" else "vendor/hqq/core/bitpack.py")
    real_copy = module.shutil.copyfile
    changed: list[Path] = []

    def mutate_copy(src: Path, dst: Path) -> str:
        result = real_copy(src, dst)
        if Path(dst) == boundary:
            raw = Path(dst).read_bytes()
            replacement = bytes([raw[0] ^ 1]) + raw[1:] if mutation == "hash" else raw + b"x"
            Path(dst).write_bytes(replacement)
            changed.append(Path(dst))
        return str(result)

    monkeypatch.setattr(module.shutil, "copyfile", mutate_copy)
    with pytest.raises(HF32Error):
        module.encode_hqq(
            source, package, dependency_root(), dependency_files=dependency_files(),
            source_pin=source.revision, scratch=tmp_path / "scratch",
            profile=source_profile(source), nbits=4,
        )
    assert changed == [boundary]
    assert not (package / "manifest.json").exists()



@pytest.mark.requires_real
def test_fixture_inputs_follow_active_roots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Windows freeze authenticates bytes staged under a different active root."""
    expected = dependency_files()
    original = (dependency_root(), freeze_path(), history_root(), history_manifest_path())
    relocated = tmp_path / "bundle"
    dependencies = relocated / "dependencies"
    copy_frozen_dependencies(dependencies)
    freeze = relocated / "freeze.json"
    freeze.write_bytes(freeze_path().read_bytes())
    manifest = relocated / "manifest.json"
    manifest.write_bytes(history_manifest_path().read_bytes())
    history = relocated / "history"
    copy_frozen_history(history)
    monkeypatch.setenv("HF32_HQQ_DEPS_DIR", str(dependencies))
    monkeypatch.setenv("HF32_HQQ_FREEZE_JSON", str(freeze))
    monkeypatch.setenv("HF32_HQQ_HISTORY_DIR", str(history))
    monkeypatch.setenv("HF32_HQQ_HISTORY_MANIFEST", str(manifest))
    real_read, real_stat = Path.read_bytes, Path.stat

    def check_active(path: Path) -> None:
        assert not any(path == root or path.is_relative_to(root) for root in original), path

    def active_read(path: Path) -> bytes:
        check_active(path)
        return real_read(path)

    def active_stat(path: Path, *, follow_symlinks: bool = True) -> os.stat_result:
        check_active(path)
        return real_stat(path, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(Path, "read_bytes", active_read)
    monkeypatch.setattr(Path, "stat", active_stat)
    assert dependency_files() == expected
    copy_frozen_dependencies(relocated / "copied-again")
    copy_frozen_history(relocated / "copied-history")
    (dependencies / "hqq/core/bitpack.py").write_bytes(b"changed dependency")
    with pytest.raises(AssertionError, match="unauthenticated dependency"):
        dependency_files()
    (history / "quantlab/comparison.py").write_bytes(b"changed historical code")
    with pytest.raises(AssertionError, match="unauthenticated historical file"):
        copy_frozen_history(relocated / "rejected-history")
    freeze.write_bytes(freeze.read_bytes() + b"\n")
    with pytest.raises(AssertionError, match="unauthenticated control"):
        dependency_files()
    manifest.write_bytes(manifest.read_bytes() + b"\n")
    with pytest.raises(AssertionError, match="unauthenticated control"):
        copy_frozen_history(relocated / "rejected-control")


@pytest.mark.parametrize("kind", ["dependencies", "freeze", "history", "history-manifest"])
def test_missing_native_fixture_inputs_fail_explicitly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    settings = {
        "dependencies": ("HF32_HQQ_DEPS_DIR", dependency_root),
        "freeze": ("HF32_HQQ_FREEZE_JSON", freeze_path),
        "history": ("HF32_HQQ_HISTORY_DIR", history_root),
        "history-manifest": ("HF32_HQQ_HISTORY_MANIFEST", history_manifest_path),
    }
    setting, resolve = settings[kind]
    monkeypatch.setenv(setting, str(tmp_path / "missing"))
    with pytest.raises(AssertionError, match="Required real CUDA/HQQ coverage unavailable"):
        resolve()


@pytest.fixture
def public_cpu_source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Use only the same public bytes in native-local or source-only environments."""
    import shutil

    from quantlab.hf32_hqq import vendor_paths
    from tests.hf32.support import ENCODER_METADATA

    source = tmp_path / "public-source"
    public = os.environ.get("HF32_HQQ_PUBLIC_ROOT")
    if public is not None:
        for name in ("vendor", "runtime-distributions"):
            shutil.copytree(Path(public) / name, source / name)
    else:
        dependencies = dependency_root()
        vendor = vendor_paths(dependencies, dependency_files())
        for directory, names in (
            ("vendor", vendor),
            ("runtime-distributions", tuple(row[0] for row in ENCODER_METADATA)),
        ):
            for name in names:
                target = source / directory / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(dependencies / name, target)
    monkeypatch.setenv("HF32_HQQ_PUBLIC_ROOT", str(source))
    monkeypatch.setenv("HF32_HQQ_FREEZE_JSON", str(tmp_path / "absent-private-freeze.json"))
    return source


@pytest.mark.requires_real
@pytest.mark.parametrize("case", ["vendor", "metadata", "extra", "hardlink"])
def test_public_cpu_fixture_rejects_self_attested_substitution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, public_cpu_source: Path, case: str
) -> None:
    # Dropping fixed-record authentication would accept the attacker's new hashes.
    from quantlab.hf32_contract import inventory_regular_files

    destination = tmp_path / "rejected"
    vendor = public_cpu_source / "vendor/hqq/core/bitpack.py"
    if case == "vendor":
        vendor.write_bytes(vendor.read_bytes() + b"# substituted public code\n")
    elif case == "metadata":
        metadata = public_cpu_source / "runtime-distributions/hqq-0.2.8.post1.dist-info/METADATA"
        metadata.write_bytes(metadata.read_bytes() + b"X-Substituted: yes\n")
    elif case == "extra":
        (public_cpu_source / "vendor/hqq/unfrozen.py").write_text("raise RuntimeError('unfrozen')\n")
    else:
        (tmp_path / "alias.py").hardlink_to(vendor)
        with pytest.raises(HF32Error):
            cpu_dependency_fixture(destination)
        assert not destination.exists()
        return
    forged = sorted(
        ({"path": row.path, "nbytes": row.nbytes, "sha256": row.sha256}
         for name in ("vendor", "runtime-distributions")
         for row in inventory_regular_files(public_cpu_source / name)),
        key=lambda row: str(row["path"]),
    )
    wire = canonical_json(forged)
    (public_cpu_source / "fixture-index.json").write_bytes(wire)
    monkeypatch.setenv("HF32_HQQ_PUBLIC_RECORDS_SHA256", hashlib.sha256(wire).hexdigest())
    with pytest.raises(AssertionError, match="unauthenticated public CPU fixture"):
        cpu_dependency_fixture(destination)
    assert not destination.exists()


@pytest.mark.requires_real
def test_public_cpu_fixture_authenticates_without_private_control(
    tmp_path: Path, public_cpu_source: Path
) -> None:
    from quantlab.hf32_hqq import verify_dependencies

    assert public_cpu_source.is_dir()
    assert not Path(os.environ["HF32_HQQ_FREEZE_JSON"]).exists()
    dependencies, records = cpu_dependency_fixture(tmp_path / "accepted")
    verify_dependencies(dependencies, records)
    assert len(records) == 73
    metadata = next(row for row in records if row.path == "hqq-0.2.8.post1.dist-info/METADATA")
    assert (metadata.nbytes, metadata.sha256) == (
        597, "45c1ba7b6c98fa2bba77b5dec49a0cf1d3d1bed129d0316e5b1d9dbc0eabd3f3"
    )


# --- golden HQQ4 (cloud32-v2 P3) ----------------------------------------------------------
# tests/hf32/golden/hqq4-* were written by scripts/build_golden_hqq4.py from a clean 276daef
# export in WSL on the RTX A4500 (two runs, byte-equal). The tests below compare the code under
# test with those 276daef values; they never compare the new code with itself.

GOLDEN_HQQ4 = Path(__file__).with_name("golden") / GH.JSON_NAME
GOLDEN_HQQ4_DATA = Path(__file__).with_name("golden") / GH.DATA_NAME
REQUIRE_A4500 = "CLOUDRUN_REQUIRE_A4500"


@pytest.fixture
def require_a4500() -> str:
    """The RTX A4500 as ``cuda:0`` (P5's convention). In the gate run
    (``CLOUDRUN_REQUIRE_A4500=1``) its absence fails the test; elsewhere it skips. The device
    name is printed for the gate output."""
    return check_a4500()


def check_a4500() -> str:
    """``require_a4500`` as a plain call, for fixtures of a wider scope."""
    required = gate_run()
    if not torch.cuda.is_available():
        if required:
            pytest.fail("CUDA is not available, and this gate run requires the RTX A4500")
        pytest.skip("CUDA is not available")
    name = torch.cuda.get_device_name(0)
    if "A4500" not in name:
        if required:
            pytest.fail(f"this gate run requires the RTX A4500, found {name}")
        pytest.skip(f"the HQQ golden values are bound to the RTX A4500, found {name}")
    print(f"CUDA device: {name}; torch {torch.__version__}; CUDA {torch.version.cuda}; "
          f"platform {sys.platform}")
    return "cuda:0"


# --- the real-input gate (tests/hf32/conftest.py; RU-A review 1, F5, F20, F28) ------------------
# Each case runs pytest in a new process on a temporary folder holding a copy of the conftest
# (with its own REQUIRED_REAL) and a planted test file.

PLANTED_TESTS = '''\
import pytest


@pytest.mark.requires_real
def test_planted_skip():
    pytest.skip("planted: the RTX A4500 is absent")


@pytest.mark.requires_real
def test_required():
    pass


def test_unmarked_skip():
    pytest.skip("an unmarked skip stays a skip")


@pytest.mark.requires_real
@pytest.mark.skipif(True, reason="planted: the model file is absent")
def test_planted_skipif():
    pass
'''


def inner_pytest(root: Path, flag: str | None, required: tuple[str, ...],
                 *arguments: str) -> subprocess.CompletedProcess[str]:
    root.mkdir()
    conftest = Path(__file__).with_name("conftest.py").read_text(encoding="utf-8")
    (root / "conftest.py").write_text(conftest + f"\nREQUIRED_REAL = {required!r}\n",
                                      encoding="utf-8")
    (root / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    (root / "test_planted.py").write_text(PLANTED_TESTS, encoding="utf-8")
    env = {key: value for key, value in os.environ.items() if key != REQUIRE_A4500}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if flag is not None:
        env[REQUIRE_A4500] = flag
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q", "-rA",
         "--basetemp", str(root.with_name(f"{root.name}-basetemp")), *arguments],
        cwd=root, env=env, capture_output=True, text=True, timeout=120)


PLANTED_NODES = ("test_planted.py::test_planted_skip", "test_planted.py::test_required",
                 "test_planted.py::test_planted_skipif")


@pytest.mark.parametrize("flag", [None, "0", "1"])
def test_gate_flag_turns_a_planted_skip_into_a_failure(tmp_path: Path, flag: str | None) -> None:
    run = inner_pytest(tmp_path / "inner", flag, PLANTED_NODES)
    output = run.stdout
    assert "SKIPPED [1] test_planted.py:15: an unmarked skip stays a skip" in output, output
    assert "PASSED test_planted.py::test_required" in output, output
    if flag == "1":
        assert run.returncode == 1, output
        assert "FAILED test_planted.py::test_planted_skip" in output, output
        assert ("test_planted.py::test_planted_skip: skipped in a gate run "
                "(CLOUDRUN_REQUIRE_A4500=1): Skipped: planted: the RTX A4500 is absent"
                in output), output
        # A skipif mark skips at setup; that report becomes a setup error.
        assert "ERROR test_planted.py::test_planted_skipif" in output, output
        assert ("test_planted.py::test_planted_skipif: skipped in a gate run "
                "(CLOUDRUN_REQUIRE_A4500=1): Skipped: planted: the model file is absent"
                in output), output
        assert "1 failed, 1 passed, 1 skipped, 1 error" in output, output
    else:
        assert run.returncode == 0, output
        assert "SKIPPED [1] test_planted.py:6: planted: the RTX A4500 is absent" in output, output
        assert "SKIPPED [1] test_planted.py:18: planted: the model file is absent" in output, output
        assert "1 passed, 3 skipped" in output, output


def test_gate_flag_refuses_any_other_value(tmp_path: Path) -> None:
    run = inner_pytest(tmp_path / "inner", "true", PLANTED_NODES)
    assert run.returncode == pytest.ExitCode.USAGE_ERROR, run.stdout + run.stderr
    assert "ERROR: CLOUDRUN_REQUIRE_A4500 must be unset, 0 or 1, not 'true'" in run.stderr


@pytest.mark.parametrize("flag", [None, "1"])
def test_gate_run_requires_every_listed_node_to_pass(tmp_path: Path, flag: str | None) -> None:
    """A deselected, missing or renamed required node fails a gate run; elsewhere it does not."""
    required = (*PLANTED_NODES, "test_planted.py::test_renamed")
    run = inner_pytest(tmp_path / "inner", flag, required, "-k", "test_unmarked")
    output = run.stdout
    if flag is None:
        assert run.returncode == 0, output
        assert "real-input gate" not in output, output
        return
    assert run.returncode == 1, output
    for node in required:
        assert (f"{node}: required in a gate run (CLOUDRUN_REQUIRE_A4500=1) but did not run and "
                "pass (deselected, missing, renamed or failed)") in output, output


def test_marked_tests_must_be_listed(tmp_path: Path) -> None:
    run = inner_pytest(tmp_path / "inner", "0", ("test_planted.py::test_required",))
    assert run.returncode == 1, run.stdout
    assert ("test_planted.py::test_planted_skip: marked requires_real but not in REQUIRED_REAL"
            in run.stdout), run.stdout


def gate_fixture_run(
    root: Path, *, files: dict[str, str], required: tuple[str, ...] = (),
    linux: tuple[str, ...] = (), windows: tuple[str, ...] = (), platform: str = "linux",
    waive: str = "", arguments: tuple[str, ...] = (), worker: bool = False,
    workers: int = 0, flag: str = "1",
) -> subprocess.CompletedProcess[str]:
    """Exercise the real conftest in isolation, including host rules on either host."""
    root.mkdir()
    suite = root / "tests" / "hf32"
    suite.mkdir(parents=True)
    source = Path(__file__).with_name("conftest.py").read_text(encoding="utf-8")
    overrides = (f"\nREQUIRED_REAL = {required!r}\nREQUIRED_LINUX = {linux!r}\n"
                 f"REQUIRED_WINDOWS = {windows!r}\nGATE_PLATFORM = {platform!r}\n")
    (suite / "conftest.py").write_text(source + overrides, encoding="utf-8")
    (root / "pytest.ini").write_text(
        f"[pytest]\npythonpath = {Path(__file__).resolve().parents[2].as_posix()}\n",
        encoding="utf-8")
    if workers:
        (root / "conftest.py").write_text(
            "def pytest_addoption(parser):\n"
            f"    parser.addoption('--planted-workers', dest='numprocesses', default={workers})\n",
            encoding="utf-8")
    for name, text in files.items():
        (suite / name).write_text(text, encoding="utf-8")
    env = {key: value for key, value in os.environ.items()
           if key not in ("CLOUDRUN_GATE_WAIVE", "PYTEST_XDIST_WORKER")}
    env.update(CLOUDRUN_REQUIRE_A4500=flag, CLOUDRUN_GATE_WAIVE=waive,
               PYTHONDONTWRITEBYTECODE="1")
    if worker:
        env["PYTEST_XDIST_WORKER"] = "gw0"
    terminal_arguments = [] if "no:terminal" in arguments else ["-q", "-rA"]
    return subprocess.run(
        [sys.executable, "-m", "pytest", *terminal_arguments, "-p", "no:cacheprovider",
         "--basetemp", str(root / "temp"), *arguments], cwd=root, env=env,
        capture_output=True, text=True, timeout=120)


GATE_REAL = "tests/hf32/test_real.py::test_real"
GATE_LINUX = tuple(f"tests/hf32/test_host.py::test_process{n}" for n in (16, 32))
GATE_WINDOWS = ("tests/hf32/test_windows.py::test_default",)
GATE_FILES = {
    "test_real.py": "import pytest\n@pytest.mark.requires_real\ndef test_real(): pass\n",
    "test_host.py": "def test_process16(): pass\ndef test_process32(): pass\n",
    "test_windows.py": "def test_default(): pass\n",
}


@pytest.mark.parametrize("omission", ["ignore", "importorskip"])
def test_gate_requires_whole_files(tmp_path: Path, omission: str) -> None:
    files = dict(GATE_FILES)
    arguments: tuple[str, ...] = ()
    if omission == "ignore":
        arguments = ("--ignore=tests/hf32/test_real.py",)
    else:
        files["test_real.py"] = "import pytest\npytest.importorskip('planted_missing_module')\n"
    run = gate_fixture_run(tmp_path / "inner", files=files, required=(GATE_REAL,),
                           arguments=arguments)
    assert run.returncode == 1, run.stdout + run.stderr
    assert "tests/hf32/test_real.py: required file not collected" in run.stdout, run.stdout
    assert "targeted runs use CLOUDRUN_REQUIRE_A4500=0" in run.stdout, run.stdout


@pytest.mark.parametrize("platform,nodes", [("linux", GATE_LINUX), ("win32", GATE_WINDOWS)])
@pytest.mark.parametrize("waived", [False, True])
def test_gate_requires_platform_nodes_or_prints_waiver(
    tmp_path: Path, platform: str, nodes: tuple[str, ...], waived: bool,
) -> None:
    node = nodes[-1]
    run = gate_fixture_run(
        tmp_path / "inner", files=GATE_FILES, required=(GATE_REAL,), linux=GATE_LINUX,
        windows=GATE_WINDOWS, platform=platform, waive=node if waived else "",
        arguments=("--deselect", node))
    assert run.returncode == (0 if waived else 1), run.stdout + run.stderr
    if waived:
        assert f"WAIVED {node}" in run.stdout, run.stdout
        assert f"waived: {node}" in run.stdout, run.stdout
    else:
        assert f"{node}: required in a gate run" in run.stdout, run.stdout
        assert "targeted runs use CLOUDRUN_REQUIRE_A4500=0" in run.stdout, run.stdout


@pytest.mark.parametrize("waiver", [GATE_REAL, "tests/hf32/test_unknown.py::test_unknown"])
def test_gate_rejects_nonplatform_waivers(tmp_path: Path, waiver: str) -> None:
    run = gate_fixture_run(tmp_path / "inner", files=GATE_FILES, required=(GATE_REAL,),
                           linux=GATE_LINUX, windows=GATE_WINDOWS, waive=waiver)
    assert run.returncode == pytest.ExitCode.USAGE_ERROR, run.stdout + run.stderr
    assert f"CLOUDRUN_GATE_WAIVE may name only platform-list nodes: {waiver}" in run.stderr
    assert "targeted runs use CLOUDRUN_REQUIRE_A4500=0" in run.stderr


@pytest.mark.parametrize("fixture", ["require_a4500", "check_a4500", "successor"])
def test_gate_rejects_unmarked_a4500_fixture(tmp_path: Path, fixture: str) -> None:
    source = ("import pytest\n@pytest.fixture\ndef require_a4500(): return 'cuda:0'\n"
              "@pytest.fixture\ndef check_a4500(): return 'cuda:0'\n"
              "@pytest.fixture\ndef successor(require_a4500): return require_a4500\n"
              f"def test_unmarked({fixture}): pass\n")
    run = gate_fixture_run(tmp_path / "inner", files={"test_unmarked.py": source})
    assert run.returncode != 0, run.stdout + run.stderr
    assert "test_unmarked.py::test_unmarked: uses A4500 fixture without requires_real" in (
        run.stdout + run.stderr)
    assert "targeted runs use CLOUDRUN_REQUIRE_A4500=0" in run.stdout + run.stderr


def test_unmarked_a4500_fixture_is_refused_outside_a_gate(tmp_path: Path) -> None:
    source = ("import pytest\n@pytest.fixture\ndef require_a4500(): return 'cuda:0'\n"
              "def test_unmarked(require_a4500): pass\n")
    run = gate_fixture_run(tmp_path / "inner", files={"test_unmarked.py": source}, flag="0")
    assert run.returncode != 0, run.stdout + run.stderr
    assert "uses A4500 fixture without requires_real" in run.stdout + run.stderr


def test_invalid_waiver_is_a_usage_error_outside_a_gate(tmp_path: Path) -> None:
    run = gate_fixture_run(tmp_path / "inner", files=GATE_FILES, required=(GATE_REAL,),
                           flag="0", waive=GATE_REAL)
    assert run.returncode == pytest.ExitCode.USAGE_ERROR, run.stdout + run.stderr
    assert f"CLOUDRUN_GATE_WAIVE may name only platform-list nodes: {GATE_REAL}" in run.stderr


@pytest.mark.parametrize("platform", ["linux", "win32"])
def test_gate_refuses_unlisted_host_skip(tmp_path: Path, platform: str) -> None:
    source = ("import pytest\n@pytest.mark.skipif(True, reason='planted host limit')\n"
              "def test_host_skip(): pass\n")
    run = gate_fixture_run(tmp_path / "inner", files={"test_skip.py": source}, platform=platform)
    assert run.returncode == 1, run.stdout + run.stderr
    assert "tests/hf32/test_skip.py::test_host_skip: skipped in a gate run" in run.stdout
    assert "planted host limit" in run.stdout
    assert "targeted runs use CLOUDRUN_REQUIRE_A4500=0" in run.stdout


@pytest.mark.parametrize("platform", ["linux", "win32"])
def test_gate_allows_only_named_other_platform_skips(tmp_path: Path, platform: str) -> None:
    files = dict(GATE_FILES)
    nodes = GATE_WINDOWS if platform == "linux" else GATE_LINUX
    for node in nodes:
        path, name = node.split("::")
        files[Path(path).name] = files[Path(path).name].replace(
            f"def {name}(): pass", "import pytest\n@pytest.mark.skipif(True, "
            f"reason='planted other-platform limit')\ndef {name}(): pass")
    run = gate_fixture_run(tmp_path / "inner", files=files, required=(GATE_REAL,),
                           linux=GATE_LINUX, windows=GATE_WINDOWS, platform=platform)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "planted other-platform limit" in run.stdout
    assert f"real-input gate: required {1 + len(GATE_LINUX if platform == 'linux' else GATE_WINDOWS)}/" in run.stdout


def test_gate_always_prints_clean_summary(tmp_path: Path) -> None:
    run = gate_fixture_run(tmp_path / "inner", files=GATE_FILES, required=(GATE_REAL,),
                           linux=GATE_LINUX, windows=GATE_WINDOWS)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "real-input gate: required 3/3 passed; waived: none" in run.stdout, run.stdout


def test_gate_cannot_hide_skip_by_lowering_flag_in_process(tmp_path: Path) -> None:
    files = dict(GATE_FILES)
    files["test_skip.py"] = (
        "import pytest\n@pytest.fixture\ndef lower_flag(monkeypatch):\n"
        "    monkeypatch.setenv('CLOUDRUN_REQUIRE_A4500', '0')\n"
        "def test_hidden_skip(lower_flag):\n    pytest.skip('planted flag change')\n")
    run = gate_fixture_run(tmp_path / "inner", files=files, required=(GATE_REAL,),
                           linux=GATE_LINUX, windows=GATE_WINDOWS)
    assert run.returncode == 1, "lowering the gate flag must not hide a skip: " + run.stdout + run.stderr
    assert "test_hidden_skip: skipped in a gate run" in run.stdout, run.stdout
    assert "real-input gate: required 3/3 passed; waived: none" in run.stdout, run.stdout


def test_gate_keeps_completion_and_summary_after_flag_change(tmp_path: Path) -> None:
    files = dict(GATE_FILES)
    files["test_real.py"] = (
        "import os,pytest\n@pytest.mark.requires_real\ndef test_real():\n"
        "    os.environ['CLOUDRUN_REQUIRE_A4500'] = '0'\n")
    run = gate_fixture_run(tmp_path / "inner", files=files, required=(GATE_REAL,),
                           linux=GATE_LINUX, windows=GATE_WINDOWS,
                           arguments=("--deselect", GATE_LINUX[-1]))
    assert run.returncode == 1, "the initial gate mode must enforce completion: " + run.stdout + run.stderr
    assert f"{GATE_LINUX[-1]}: required in a gate run" in run.stdout, run.stdout
    assert "real-input gate: required 2/3 passed; waived: none" in run.stdout, run.stdout


def test_gate_keeps_initial_waivers_after_environment_change(tmp_path: Path) -> None:
    files = dict(GATE_FILES)
    files["test_real.py"] = (
        "import os,pytest\n@pytest.mark.requires_real\ndef test_real():\n"
        f"    os.environ['CLOUDRUN_GATE_WAIVE'] = {GATE_LINUX[0]!r}\n")
    run = gate_fixture_run(tmp_path / "inner", files=files, required=(GATE_REAL,),
                           linux=GATE_LINUX, windows=GATE_WINDOWS, waive=GATE_LINUX[-1],
                           arguments=("--deselect", GATE_LINUX[-1]))
    assert run.returncode == 0, "the waiver list must stay latched: " + run.stdout + run.stderr
    assert f"WAIVED {GATE_LINUX[-1]}" in run.stdout, run.stdout
    assert f"real-input gate: required 2/2 passed; waived: {GATE_LINUX[-1]}" in run.stdout


@pytest.mark.parametrize("arguments", [
    ("--no-summary",), ("-p", "no:terminal"), ("-p", "no:terminalreporter"),
], ids=["no-summary", "no-terminal", "no-terminalreporter"])
def test_gate_refuses_suppressed_terminal_evidence(tmp_path: Path, arguments: tuple[str, ...]) -> None:
    run = gate_fixture_run(tmp_path / "inner", files=GATE_FILES, required=(GATE_REAL,),
                           linux=GATE_LINUX, windows=GATE_WINDOWS, arguments=arguments)
    assert run.returncode == pytest.ExitCode.USAGE_ERROR, (
        "gate runs must refuse options that suppress terminal evidence: " + run.stdout + run.stderr)
    assert "so gate evidence is printed" in run.stdout + run.stderr


def test_gate_reports_requested_waivers_when_the_node_runs(tmp_path: Path) -> None:
    run = gate_fixture_run(tmp_path / "inner", files=GATE_FILES, required=(GATE_REAL,),
                           linux=GATE_LINUX, windows=GATE_WINDOWS, waive=GATE_LINUX[-1])
    assert run.returncode == 0, run.stdout + run.stderr
    assert f"real-input gate: required 2/2 passed; waived: {GATE_LINUX[-1]}" in run.stdout
    assert f"WAIVED {GATE_LINUX[-1]}" not in run.stdout


def test_collect_only_is_not_a_gate_run(tmp_path: Path) -> None:
    run = gate_fixture_run(tmp_path / "inner", files=GATE_FILES,
                           required=(GATE_REAL, "tests/hf32/test_absent.py::test_missing"),
                           arguments=("--collect-only",))
    assert run.returncode == 0, run.stdout + run.stderr
    assert "required file not collected" not in run.stdout
    assert "but did not run and pass" not in run.stdout


@pytest.mark.parametrize("worker,workers", [(True, 0), (False, 2)])
def test_gate_refuses_xdist_worker(tmp_path: Path, worker: bool, workers: int) -> None:
    run = gate_fixture_run(tmp_path / "inner", files=GATE_FILES, worker=worker, workers=workers)
    assert run.returncode == pytest.ExitCode.USAGE_ERROR, run.stdout + run.stderr
    assert "real-input gate requires one process; xdist is not permitted" in run.stdout + run.stderr
    assert "targeted runs use CLOUDRUN_REQUIRE_A4500=0" in run.stdout + run.stderr


def test_gate_refuses_unlisted_collection_skip(tmp_path: Path) -> None:
    run = gate_fixture_run(tmp_path / "inner", files={"test_skip.py":
        "import pytest\npytest.importorskip('planted_missing_module')\n",
        "test_control.py": "def test_control(): pass\n"})
    assert run.returncode == 1, run.stdout + run.stderr
    assert "tests/hf32/test_skip.py: skipped collection in a gate run" in run.stdout
    assert "targeted runs use CLOUDRUN_REQUIRE_A4500=0" in run.stdout


def test_gate_platform_lists_are_literal() -> None:
    from tests.hf32 import conftest

    assert conftest.REQUIRED_LINUX == (
        "tests/hf32/test_codec.py::test_package_bytes_do_not_depend_on_workers_or_executor[process-16]",
        "tests/hf32/test_codec.py::test_package_bytes_do_not_depend_on_workers_or_executor[process-32]",
    )
    assert conftest.REQUIRED_WINDOWS == (
        "tests/hf32/test_evaluate.py::test_frozen_default_reference_equals_the_explicit_root",
    )


@pytest.mark.parametrize("flag", ["0", "1"])
def test_absent_reference_files_skip_and_fail_only_at_the_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flag: str,
) -> None:
    monkeypatch.setenv("QUANTLAB_ARTIFACTS_ROOT", str(tmp_path / "missing-artifacts"))
    name = "test_explicit_reference_root_reaches_audit_score_and_smoke"
    node = f"tests/hf32/test_evaluate.py::{name}"
    from tests.hf32.conftest import REQUIRED_REAL

    required = tuple(item for item in REQUIRED_REAL if item.startswith("tests/hf32/test_evaluate.py::"))
    source = Path(__file__).with_name("test_evaluate.py").read_text(encoding="utf-8")
    run = gate_fixture_run(tmp_path / "inner", files={"test_evaluate.py": source},
                           required=required, flag=flag, arguments=("-k", name))
    assert run.returncode == (0 if flag == "0" else 1), run.stdout + run.stderr
    assert "reference files absent at" in run.stdout, run.stdout
    if flag == "1":
        assert f"{node}: skipped in a gate run" in run.stdout
    else:
        assert "1 skipped" in run.stdout


TORCH_FLAGS = '''\
import importlib, json, sys
import torch
sys.path.insert(0, sys.argv[1])
for name in sys.argv[2:]:
    importlib.import_module(name)
print(json.dumps({
    "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
    "cudnn_tf32": torch.backends.cudnn.allow_tf32,
    "cudnn_deterministic": torch.backends.cudnn.deterministic,
    "cudnn_benchmark": torch.backends.cudnn.benchmark,
    "float32_matmul_precision": torch.get_float32_matmul_precision(),
    "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
    "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
}, sort_keys=True))
'''


def isolated_torch_flags(root: Path, *modules: str) -> dict[str, object]:
    run = subprocess.run([sys.executable, "-I", "-B", "-c", TORCH_FLAGS, str(root), *modules],
                         cwd=root, capture_output=True, text=True, timeout=120, check=False)
    assert run.returncode == 0, run.stdout + run.stderr
    return cast(dict[str, object], json.loads(run.stdout.strip().splitlines()[-1]))


def check_import_flags(root: Path, *modules: str) -> None:
    baseline = isolated_torch_flags(root)
    assert set(baseline) == {"matmul_tf32", "cudnn_tf32", "cudnn_deterministic",
                             "cudnn_benchmark", "float32_matmul_precision",
                             "deterministic_algorithms", "deterministic_warn_only"}
    observed = isolated_torch_flags(root, *modules)
    assert observed == baseline, f"torch import flags changed: {baseline!r} -> {observed!r}"


def test_hqq_and_codec_imports_preserve_torch_flags() -> None:
    check_import_flags(Path(__file__).resolve().parents[2], "quantlab.hf32_hqq",
                       "quantlab.hf32_codec")


def test_import_flag_change_is_refused(tmp_path: Path) -> None:
    (tmp_path / "flag_mutant.py").write_text(
        "import torch\ntorch.backends.cudnn.benchmark = not torch.backends.cudnn.benchmark\n",
        encoding="utf-8")
    with pytest.raises(AssertionError, match="^torch import flags changed:") as caught:
        check_import_flags(tmp_path, "flag_mutant")
    assert "'cudnn_benchmark': False" in str(caught.value)
    assert "'cudnn_benchmark': True" in str(caught.value)


def test_gate_run_uses_the_strict_shared_helper(monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.hf32 import conftest

    assert gate_run is conftest.gate_run
    monkeypatch.setenv("CLOUDRUN_REQUIRE_A4500", "invalid")
    with pytest.raises(pytest.UsageError, match="must be unset, 0 or 1"):
        gate_run()


def golden_hqq4() -> tuple[dict[str, object], dict[str, torch.Tensor]]:
    """The 276daef golden document and its arrays, bound by the recorded data-file hash."""
    document = cast(dict[str, object], json.loads(GOLDEN_HQQ4.read_bytes()))
    native = cast(dict[str, object], document["native"])
    assert native["data_file"] == GH.DATA_NAME
    assert hashlib.sha256(GOLDEN_HQQ4_DATA.read_bytes()).hexdigest() == native["data_sha256"]
    return document, load_file(str(GOLDEN_HQQ4_DATA))


def golden_cases(document: dict[str, object]) -> list[dict[str, object]]:
    return cast(list[dict[str, object]], cast(dict[str, object], document["native"])["cases"])


def bits(tensor: torch.Tensor) -> torch.Tensor:
    """Raw bytes, so that -0 and +0 (and every NaN payload) compare as different values."""
    return tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8)


def golden_rows(document: dict[str, object], data: dict[str, torch.Tensor]) -> list[GH.Row]:
    """The golden package source rows: the seeded targets, then the untouched tensors."""
    rows: list[GH.Row] = []
    for case in golden_cases(document):
        name = cast(str, case["name"])
        raw = bytes(bits(data[f"{name}/input"]).numpy())
        assert hashlib.sha256(raw).hexdigest() == case["input_sha256"]
        rows.append((name, tuple(cast(list[int], case["shape"])), cast(str, case["role"]), raw))
    package = cast(dict[str, object], document["package"])
    return rows + GH.untouched_rows(cast(int, package["untouched"]))


def test_golden_hqq4_provenance_and_inputs() -> None:
    """The golden files say where they came from, and the seeded inputs are the stated ones."""
    document, data = golden_hqq4()
    generator = cast(dict[str, object], document["generator"])
    assert generator["script"] == "scripts/build_golden_hqq4.py"
    assert (generator["source_commit"], generator["source_tree"]) == (
        GH.GOLDEN_COMMIT, GH.GOLDEN_TREE
    )
    assert generator["export_method"] == GH.EXPORT_METHOD
    assert "A4500" in cast(str, generator["device"])
    assert cast(str, generator["platform"]).startswith("Linux-")
    assert generator["python_major_minor"] == "3.11"
    assert generator["torch"] == "2.8.0+cu128"
    dependencies = cast(dict[str, object], generator["dependencies"])
    assert dependencies["freeze_sha256"] == FREEZE_SHA256
    cases = golden_cases(document)
    assert [case["name"] for case in cases] == sorted(cast(str, case["name"]) for case in cases)
    expected = {f"{case['name']}/{key}" for case in cases
                for key in ("input", "packed", "scale", "zero", "decoded")}
    magnitude = cast(dict[str, list[dict[str, object]]],
                     cast(dict[str, object], document["native"])["magnitude"])
    expected |= {f"{case['name']}/{key}" for case in magnitude["cases"]
                 for key in ("input", "packed", "scale", "zero", "decoded", "decode_native")}
    expected |= {f"{case['name']}/input" for case in magnitude["refusals"]}
    assert set(data) == expected
    rows = golden_rows(document, data)
    assert len(rows) == GH.PACKAGE_TENSORS
    assert {"t1.outliers.weight", "t2.constant.weight"} <= {row[0] for row in rows}
    constant = data["t2.constant.weight/input"].view(torch.int16).reshape(-1, 128)
    assert all(bool((group == group[0]).all()) for group in constant[[0, 1, 3, 4, 5, 6]])
    # The inputs are the generator's seeded cases, bit for bit.
    import numpy as np

    seeded = (GH.make_cases(np.random.default_rng(GH.SEED))
              + GH.magnitude_cases(np.random.default_rng(GH.MAGNITUDE_SEED)))
    assert generator["seed"] == GH.SEED and generator["magnitude_seed"] == GH.MAGNITUDE_SEED
    for name, shape, _role, raw in seeded:
        assert bytes(bits(data[f"{name}/input"]).numpy()) == raw, name
        assert list(data[f"{name}/input"].shape) == list(shape), name
    assert magnitude["refusals"] == [{
        "name": "w5.above-fp16.weight", "role": "mlp.down_proj", "shape": [2, 128],
        "input_sha256": hashlib.sha256(seeded[-1][3]).hexdigest(),
        "error": {"type": "HF32Error", "module": "quantlab.hf32_contract",
                  "message": "INTEGRITY", "code": "INTEGRITY", "check": "reconstruction",
                  "stage": None, "shard_id": None, "tensor_name": None, "chunk_range": None},
    }]


# --- golden files pinned out of band (RU-A review 1, F3 and F12) -------------------------------
# A golden regenerated from changed code would carry its own new digests; these constants pin
# the reviewed files. qwen32-specs.json is P2a's (unchanged); the HQQ files were regenerated in
# RU-A repair 1 (scratchpad RU-A-repair1-B/golden-final2.log: two WSL runs, byte-equal).

GOLDEN_DIR = Path(__file__).with_name("golden")
GOLDEN_SHA256 = {
    "qwen32-specs.json": "44da702debb8b81be1837d47200526fd8214f54fd7ea3d86c0c032bcc6554395",
    GH.JSON_NAME: "6d6fe3ce44c5a53f6098c3404e94330f62059dc3dd676e845e93c54e3565c5b9",
    GH.DATA_NAME: "5bb78a5bbd2f4a1fb36c229b30fec9dd71cf33f1be6132db75aea4cf3729712f",
    GH.HQQ8_JSON_NAME: "9fab2c37b16e5723f3309b0ab6f5a680c8ab39b6bf40b234a1d66c3446209e8c",
    GH.HQQ8_DATA_NAME: "7a76b946c8c6cbfae84291ab50f71babe11aa09ba74a7d374e0344c1e6b04343",
    GH.AST_NAME: "e7976dac3e840ab2e1995e5ad04e0dadc5da9076762df533a7cb0725de80adde",
}
GENERATOR = Path(__file__).resolve().parents[2] / "scripts" / "build_golden_hqq4.py"
HQQ4_MASKED_PATHS = [
    "/package/manifest/contract_sha256",
    "/package/manifest/files/hf32_contract.py/nbytes",
    "/package/manifest/files/hf32_contract.py/sha256",
    "/package/manifest/files/hf32_hqq_decoder.py/nbytes",
    "/package/manifest/files/hf32_hqq_decoder.py/sha256",
    "/package/manifest/format",
]


def test_golden_files_match_their_pinned_digests() -> None:
    assert sorted(path.name for path in GOLDEN_DIR.iterdir()) == sorted(GOLDEN_SHA256)
    for name, expected in GOLDEN_SHA256.items():
        assert hashlib.sha256((GOLDEN_DIR / name).read_bytes()).hexdigest() == expected, name


def test_hqq_goldens_record_the_committed_generator() -> None:
    """Each HQQ golden records the SHA-256 of the generator that wrote it, which must be the
    committed scripts/build_golden_hqq4.py (F12)."""
    script = hashlib.sha256(GENERATOR.read_bytes()).hexdigest()
    for name in (GH.JSON_NAME, GH.HQQ8_JSON_NAME, GH.AST_NAME):
        generator = cast(dict[str, Any], json.loads((GOLDEN_DIR / name).read_bytes()))["generator"]
        assert (generator["script"], generator["script_sha256"]) == (
            "scripts/build_golden_hqq4.py", script), name


def test_hqq_goldens_record_their_mask() -> None:
    """The HQQ4 golden stores the P2a mask it applied and the paths it masked, so a widened mask
    fails (F12); the HQQ8 golden masks nothing."""
    document, _ = golden_hqq4()
    mask = cast(dict[str, Any], document["mask"])
    assert mask == {"marker": "<masked>", "top_level": ["contract_sha256", "format", "nbits"],
                    "embedded_code": ["hf32_contract.py", "hf32_decoder.py",
                                      "hf32_hqq_decoder.py"],
                    "tensor_keys_removed": ["nbits"], "paths": HQQ4_MASKED_PATHS}
    manifest = cast(dict[str, Any], document["package"])["manifest"]
    assert GH.masked_paths(manifest, "/package/manifest", G.MASK) == HQQ4_MASKED_PATHS
    assert all("nbits" not in row for row in manifest["tensors"])
    assert (G.MASK, list(G.MASKED_TOP_LEVEL), list(G.EMBEDDED_CODE)) == (
        mask["marker"], mask["top_level"], mask["embedded_code"])
    helper = GENERATOR.with_name("build_golden_hf32.py")
    assert cast(dict[str, Any], document["generator"])["mask_helper_sha256"] == (
        hashlib.sha256(helper.read_bytes()).hexdigest())
    hqq8 = cast(dict[str, Any], json.loads((GOLDEN_DIR / GH.HQQ8_JSON_NAME).read_bytes()))
    assert hqq8["masked_paths"] == []


def _input(case: dict[str, object], data: dict[str, torch.Tensor]) -> torch.Tensor:
    source = data[f"{case['name']}/input"]
    assert hashlib.sha256(bytes(bits(source).numpy())).hexdigest() == case["input_sha256"]
    assert list(source.shape) == case["shape"]
    return source


def check_native_case(case: dict[str, object], data: dict[str, torch.Tensor], *,
                      nbits: int) -> None:
    """The current ``native_quantize`` at ``nbits`` equals the 276daef golden case: native
    arrays, metadata and its SHA-256, and the decoded tensor; and, where the golden holds the
    276daef ``decode_native`` output, the current ``decode_native`` of the arrays equals it."""
    module = importlib.import_module("quantlab.hf32_hqq")
    decoder = importlib.import_module("quantlab.hf32_hqq_decoder")
    name = cast(str, case["name"])
    arrays, metadata, decoded = module.native_quantize(
        _input(case, data), dependency_root(), dependency_files(), nbits=nbits
    )
    assert metadata == case["metadata"], name
    assert hashlib.sha256(canonical_json(metadata)).hexdigest() == case["metadata_sha256"]
    golden_arrays = cast(dict[str, dict[str, object]], case["arrays"])
    assert set(arrays) == set(golden_arrays)
    for key, value in arrays.items():
        recorded = golden_arrays[key]
        assert str(value.dtype).removeprefix("torch.") == recorded["dtype"], (name, key)
        assert list(value.shape) == recorded["shape"], (name, key)
        assert value.numel() * value.element_size() == recorded["nbytes"], (name, key)
        assert module.raw_hash(value) == recorded["sha256"], (name, key)
        assert torch.equal(bits(value), bits(data[f"{name}/{key}"])), (name, key)
    assert module.raw_hash(decoded) == case["decoded_sha256"], name
    assert torch.equal(bits(decoded), bits(data[f"{name}/decoded"])), name
    if "decode_native_sha256" in case:
        with module.native_runtime(dependency_root(), dependency_files()) as native:
            output = decoder.decode_native(arrays, metadata, native.Quantizer, nbits=nbits)
        assert module.raw_hash(output) == case["decode_native_sha256"], name
        assert torch.equal(bits(output), bits(data[f"{name}/decode_native"])), name


def check_native_refusal(refusal: dict[str, object], data: dict[str, torch.Tensor], *,
                         nbits: int) -> None:
    """The current ``native_quantize`` refuses the case exactly as 276daef did: the same
    exception type from the same contract module, message, code, check and fields."""
    module = importlib.import_module("quantlab.hf32_hqq")
    decoder = importlib.import_module("quantlab.hf32_hqq_decoder")
    expected = cast(dict[str, object], refusal["error"])
    error_type = {"quantlab.hf32_contract": HF32Error,
                  decoder.C.__name__: decoder.C.HF32Error}[cast(str, expected["module"])]
    with pytest.raises(error_type) as caught:
        module.native_quantize(_input(refusal, data), dependency_root(), dependency_files(),
                               nbits=nbits)
    error = caught.value
    assert (type(error).__name__, type(error).__module__) == (expected["type"],
                                                              expected["module"])
    assert str(error) == expected["message"]
    for key in GH.ERROR_FIELDS:
        value = getattr(error, key)
        assert (None if value is None else getattr(value, "value", value)) == expected[key], key


@pytest.mark.requires_real
def test_native_quantize_matches_golden_hqq4(require_a4500: str) -> None:
    """Native arrays, metadata and its SHA-256, and the decoded tensor equal 276daef's."""
    document, data = golden_hqq4()
    for case in golden_cases(document):
        check_native_case(case, data, nbits=4)


@pytest.mark.requires_real
def test_native_quantize_matches_golden_hqq4_magnitudes(require_a4500: str) -> None:
    """The magnitude cases (RU-A F2): arrays, metadata, decoded and ``decode_native`` output
    equal 276daef's at 4 bits, and the case 276daef refuses is refused the same way."""
    document, data = golden_hqq4()
    magnitude = cast(dict[str, list[dict[str, object]]],
                     cast(dict[str, object], document["native"])["magnitude"])
    assert [case["name"] for case in magnitude["cases"]] == [
        "w0.magnitudes.weight", "w1.fp16-range.weight", "w2.offsets.weight",
        "w3.ulp-spread.weight", "w4.zero-limit.weight"]
    assert [case["name"] for case in magnitude["refusals"]] == ["w5.above-fp16.weight"]
    for case in magnitude["cases"]:
        check_native_case(case, data, nbits=4)
    for refusal in magnitude["refusals"]:
        check_native_refusal(refusal, data, nbits=4)


@pytest.mark.requires_real
def test_hqq4_package_matches_golden(tmp_path: Path, require_a4500: str) -> None:
    """Encode, replay and standalone decode of the golden source equal 276daef's package.

    The manifest is compared with only the P2a permitted fields masked; every payload's
    per-stream byte lengths and hashes are compared unmasked.
    """
    from quantlab import hf32_contract, hf32_source

    module = importlib.import_module("quantlab.hf32_hqq")
    decoder = importlib.import_module("quantlab.hf32_hqq_decoder")
    document, data = golden_hqq4()
    golden = cast(dict[str, Any], document["package"])
    source = cast(SourceManifest, GH.build_source(
        tmp_path / "source", golden_rows(document, data), hf32_contract, hf32_source, write_shard
    ))
    assert source.revision == golden["source_revision"]
    assert source.state_anchor == golden["source"]["state_anchor"]
    assert [module.file_wire(row) for row in source.files] == golden["source"]["files"]
    profile = source_profile(source)
    package = tmp_path / "package"
    manifest = module.encode_hqq(
        source, package, dependency_root(), dependency_files=dependency_files(),
        source_pin=source.revision, scratch=tmp_path / "scratch", profile=profile, nbits=4,
    )
    raw = (package / "manifest.json").read_bytes()
    assert G.mask_manifest(json.loads(raw)) == golden["manifest"]
    assert {"source_anchor": manifest.source_anchor,
            "decoded_anchor": manifest.decoded_anchor} == golden["encode"]
    payloads = cast(list[dict[str, object]], golden["payloads"])
    assert len(payloads) == len(golden_cases(document))
    for payload in payloads:
        observed = GH.payload_streams(package / cast(str, payload["path"]))
        assert {"name": payload["name"], "path": payload["path"], **observed} == payload
    manifest_sha256 = hashlib.sha256(raw).hexdigest()
    replay = module.validate_hqq(
        source, package, dependency_root(), dependency_files=dependency_files(),
        source_pin=source.revision, expected_manifest_sha256=manifest_sha256, profile=profile,
        nbits=4,
    )
    assert replay == golden["validate"]
    decoded = decoder.decode(
        package, tmp_path / "dense", manifest.decoded_anchor,
        expected_source_pin=source.revision, expected_manifest_sha256=manifest_sha256,
        profile=profile,
    )
    assert decoded == golden["decode"]


# --- preset equality (cloud32-v2 P3; PLAN.md A1 "guarded by behavior"; RU-A review 1, F2) ---
# hqq-276daef-ast.json holds the 276daef ASTs (``ast.dump`` without positions) of every
# top-level node of both HQQ modules, from the clean export (GH.ast_reference). check_preset
# compares the current modules with it:
# * the non-definition module statements of both modules (imports, assignments, expression
#   statements such as a global torch flag), in order;
# * the whole AST of every definition that the test-owned COMPARED_ROOTS (read_target, encode_hqq,
#   validate_hqq, native_quantize,
#   native_runtime, decode_native, decode, vendor_quantizer) reach in the two modules,
#   transitively (GH.reach: names used in reached definitions and in the values of reached
#   assignments, and decoder names imported by hf32_hqq).
# The differences (GH.differences: the smallest differing nodes, a parameter list, keyword or
# import counting as one node) must equal PERMITTED exactly: an unlisted difference fails with
# the scope and its first such node, and a listed difference that is absent fails too. A
# reached definition with no 276daef twin must equal its pinned literal (NEW_DEFINITIONS). An
# unreached definition must run no code at import (no decorator, constant defaults only), every
# class must be reached, no top-level name may be bound twice, and neither module may hold a
# global or nonlocal statement. Docstrings are compared like any other node.

AST_GOLDEN = Path(__file__).with_name("golden") / GH.AST_NAME
HQQ_SOURCE = Path(__file__).resolve().parents[2] / "quantlab" / "hf32_hqq.py"
DECODER_SOURCE = HQQ_SOURCE.with_name("hf32_hqq_decoder.py")
HQQ, DECODER = GH.HQQ_FILE, GH.DECODER_FILE
# Test-owned roots: do not extend the immutable generator or its recorded root list.
COMPARED_ROOTS = (
    (HQQ, "native_quantize"), (HQQ, "native_runtime"),
    (DECODER, "decode_native"), (DECODER, "decode"), (DECODER, "vendor_quantizer"),
    (HQQ, "read_target"), (HQQ, "encode_hqq"), (HQQ, "validate_hqq"),
)

PRESET_KEYWORDS = {
    "nbits", "channel_wise", "group_size", "axis", "optimize", "round_zero", "bitpack",
    "view_as_float", "compute_dtype", "device",
}
# (module, scope, path, 276daef node, current node, reason); scope "<module>" is the list of
# non-definition module statements. "<absent>" marks an insertion or a removal.
Permit = tuple[str, str, str, str, str, str]
PERMITTED: tuple[Permit, ...] = (
    (HQQ, '<module>', 'body[0].value',
     "'Tensor-at-a-time native HQQ4 packages and actual Original inventory.'",
     ("'Tensor-at-a-time native HQQ packages (4 or 8 bits) and actual Original "
      "inventory.'"),
     'P3: the module docstring names both widths'),
    (HQQ, '<module>', 'body[19]',
     ('from quantlab.hf32_contract import MAX_PACKAGE_FILES, MAX_PAYLOAD_HEADER_BYTES, '
      'MAX_TARGET_PAYLOAD_BYTES, MAX_UNTOUCHED_PAYLOAD_BYTES, Check, ErrorCode, '
      'FileRecord, HF32Error, PackageManifest, TensorSpec, canonical_json, digest, '
      'inventory_regular_files, parse_package_manifest, qwen32_tensor_specs, '
      'relative_path, streamed_state_anchor'),
     ('from quantlab.hf32_contract import HQQ_NBITS, MAX_PACKAGE_FILES, '
      'MAX_PAYLOAD_HEADER_BYTES, MAX_TARGET_PAYLOAD_BYTES, MAX_UNTOUCHED_PAYLOAD_BYTES, '
      'Arm, Check, ErrorCode, FileRecord, HF32Error, PackageManifest, Profile, '
      'TensorSpec, canonical_json, check_tied_alias, digest, inventory_regular_files, '
      'parse_package_manifest, relative_path, streamed_state_anchor'),
     'P2a profile threading and P3 widths: contract imports'),
    (HQQ, '<module>', 'body[20]',
     ('from quantlab.hf32_hqq_decoder import CONTRACT_SHA256, dense_blocks, '
      'payload_header, raw_hash, validate_arrays, validate_metadata'),
     ('from quantlab.hf32_hqq_decoder import CONTRACT_SHA256, dense_blocks, packed_count, '
      'payload_header, raw_hash, validate_arrays, validate_metadata'),
     'P3: packed_count'),
    (HQQ, '<module>', 'body[21]',
     ('from quantlab.hf32_source import MODEL_REVISION, SourceManifest, SourceTensor, '
      'file_digests, iter_source_tensors'),
     ('from quantlab.hf32_source import SourceManifest, SourceTensor, file_digests, '
      'iter_source_tensors'),
     'P2a: the revision comes from the profile'),
    (DECODER, '<module>', 'body[0].value',
     ("'Counted standalone HQQ4 decoder; run by file path with the pinned "
      'sidecar.\\n\\nThe common torch/NumPy/Safetensors runtime is external. HQQ and its '
      'Python\\ndependencies must come from the hash-verified package vendor '
      "directory.\\n'"),
     ("'Counted standalone HQQ decoder (4 or 8 bits); run by file path with the pinned "
      'sidecar.\\n\\nThe common torch/NumPy/Safetensors runtime is external. HQQ and its '
      'Python\\ndependencies must come from the hash-verified package vendor directory. '
      'The bit\\nwidth comes from the arm of the hash-bound manifest (``hqq4`` or '
      "``hqq8``).\\n'"),
     'P3: the module docstring names both widths'),
    (DECODER, '<module>', 'body[17].body[0]',
     'from quantlab.hf32_contract import PackageManifest',
     'from quantlab.hf32_contract import PackageManifest, Profile',
     'P2a: the Profile type'),
    (DECODER, '<module>', 'body[18].value',
     "'4bbe11d66545e541f0bd9955c2a74d616439e423a7761b01aebcb52513d77f7e'",
     "'74f667085250a19d6a3066f972fea3c2caee544685e01e31e238eec48d2c8ce0'",
     'P2a: the one contract re-pin'),
    (DECODER, '<module>', 'body[+20]',
     '<absent>',
     "PACKING = {4: '4bit_u8', 8: '8bit_u8'}",
     'P3: packing per width (no 276daef twin)'),
    (HQQ, 'native_quantize', 'native_quantize.args',
     'tensor: torch.Tensor, dependencies: Path, dependency_files: tuple[FileRecord, ...]',
     ('tensor: torch.Tensor, dependencies: Path, dependency_files: tuple[FileRecord, '
      '...], *, nbits: int'),
     'P3: the nbits parameter'),
    (HQQ, 'native_quantize', 'native_quantize.body[-0]',
     "'Exact historical FP32 CUDA preset; never a CPU arithmetic fallback.'",
     '<absent>',
     'P3: docstring replaced'),
    (HQQ, 'native_quantize', 'native_quantize.body[+0]',
     '<absent>',
     ('"Exact historical FP32 CUDA preset at ``nbits`` (4 or 8); never a CPU '
      'fallback.\\n\\n    Only ``nbits`` varies; every other preset literal and the '
      "dequantization lines are\\n    276daef's (the P3 preset-equality test compares "
      'them with the golden file).\\n    "'),
     'P3: docstring replaced'),
    (HQQ, 'native_quantize', 'native_quantize.body[+1]',
     '<absent>',
     'hqq_arm(nbits)',
     'P3: other widths refused first'),
    (HQQ, 'native_quantize', 'native_quantize.body[2].test.left',
     'tensor.numel() // 2 + tensor.numel() // 128 * 8 + 8 + MAX_PAYLOAD_HEADER_BYTES',
     'target_payload_bound(tensor.numel(), nbits)',
     'P3: the payload bound follows the width'),
    (HQQ, 'native_quantize', 'native_quantize.body[3].body[3].value.keywords[0]',
     'nbits=4',
     'nbits=nbits',
     'P3: the one preset change, nbits=4 -> nbits=nbits'),
    (HQQ, 'native_quantize', 'native_quantize.body[3].body[11].value.keywords[+0]',
     '<absent>',
     'nbits=nbits',
     'P3: validate_metadata at the width'),
    (HQQ, 'native_quantize', 'native_quantize.body[3].body[12].value.keywords[+0]',
     '<absent>',
     'nbits=nbits',
     'P3: validate_arrays at the width'),
    (DECODER, 'decode', 'decode.args',
     ('root: Path, dense: Path, expected_anchor: str, *, expected_source_pin: str, '
      'expected_manifest_sha256: str'),
     ('root: Path, dense: Path, expected_anchor: str, *, expected_source_pin: str, '
      'expected_manifest_sha256: str, profile: Profile'),
     'P2a: profile threading'),
    (DECODER, 'decode', 'decode.body[0].value.keywords[+2]',
     '<absent>',
     'profile=profile',
     'P2a: profile threading'),
    (DECODER, 'decode', 'decode.body[+2]',
     '<absent>',
     'nbits = manifest_nbits(manifest)',
     'P3: the width from the hash-bound manifest arm'),
    (DECODER, 'decode', 'decode.body[5].body[0].body[2].orelse[0].value.keywords[+2]',
     '<absent>',
     'nbits=nbits',
     'P3: payload_header at the width'),
    (DECODER, 'decode', 'decode.body[5].body[0].body[2].orelse[3].value.keywords[+0]',
     '<absent>',
     'nbits=nbits',
     'P3: decode_native at the width'),
    (DECODER, 'decode', 'decode.body[8].value.keywords[+2]',
     '<absent>',
     'profile=profile',
     'P2a: profile threading'),
    (DECODER, 'decode_native', 'decode_native.args',
     'data: dict[str, torch.Tensor], metadata: dict[str, object], quantizer: Dequantizer',
     ('data: dict[str, torch.Tensor], metadata: dict[str, object], quantizer: '
      'Dequantizer, *, nbits: int'),
     'P3: the nbits parameter'),
    (DECODER, 'decode_native', 'decode_native.body[1].value.keywords[+0]',
     '<absent>',
     'nbits=nbits',
     'P3: validate_metadata at the width'),
    (DECODER, 'decode_native', 'decode_native.body[2].value.keywords[+0]',
     '<absent>',
     'nbits=nbits',
     'P3: validate_arrays at the width'),
    (DECODER, 'payload_header', 'payload_header.args',
     ('path: Path, *, shape: tuple[int, ...], name: str | None=None, meta_sha256: str | '
      'None=None'),
     ('path: Path, *, shape: tuple[int, ...], name: str | None=None, meta_sha256: str | '
      'None=None, nbits: int | None=None'),
     'P3: the nbits parameter'),
    (DECODER, 'payload_header', 'payload_header.body[0].value',
     "'Check native layouts and byte spans before Safetensors allocates arrays.'",
     ("'Check native layouts and byte spans before Safetensors allocates arrays.\\n\\n    "
      'A target payload (``name`` is None) needs its bit width ``nbits``; an untouched '
      "one\\n    (``name`` given) has none.\\n    '"),
     'P3: docstring'),
    (DECODER, 'payload_header', 'payload_header.body[4].body[+4]',
     '<absent>',
     'width = cast(int, nbits)',
     'P3: the width a target payload needs'),
    (DECODER, 'payload_header', 'payload_header.body[4].body[4].value.keywords[+0]',
     '<absent>',
     'nbits=width',
     'P3: target metadata checked at the width'),
    (DECODER, 'payload_header', 'payload_header.body[4].body[6].value.values[0].elts[1].elts[0]',
     'groups // 2',
     'packed_count(groups, width)',
     'P3: packed span at the width'),
    (DECODER, 'validate_arrays', 'validate_arrays.args',
     'data: dict[str, torch.Tensor], shape: tuple[int, ...]',
     'data: dict[str, torch.Tensor], shape: tuple[int, ...], *, nbits: int',
     'P3: the nbits parameter'),
    (DECODER, 'validate_arrays', 'validate_arrays.body[2].test.values[3].left.left.left.left',
     'count // 2',
     'packed_count(count, nbits)',
     'P3: payload bound at the width'),
    (DECODER, 'validate_arrays', 'validate_arrays.body[4].iter.elts[0].elts[2].elts[0]',
     'groups // 2',
     'packed_count(groups, nbits)',
     'P3: packed shape at the width'),
    (DECODER, 'validate_metadata', 'validate_metadata.args',
     'raw: bytes, shape: tuple[int, ...]',
     'raw: bytes, shape: tuple[int, ...], *, nbits: int',
     'P3: the nbits parameter'),
    (DECODER, 'validate_metadata', 'validate_metadata.body[+0]',
     '<absent>',
     "'Native HQQ metadata of one target at the expected bit width ``nbits`` (4 or 8).'",
     'P3: docstring'),
    (DECODER, 'validate_metadata', 'validate_metadata.body[+1]',
     '<absent>',
     'packing = packing_name(nbits)',
     'P3: packing name of the width'),
    (DECODER, 'validate_metadata', 'validate_metadata.body[2].iter.elts[0].elts[1]',
     '4',
     'nbits',
     'P3: metadata nbits is the width'),
    (DECODER, 'validate_metadata', 'validate_metadata.body[4].iter.elts[2].elts[1]',
     "'4bit_u8'",
     'packing',
     'P3: metadata packing of the width'),
    (DECODER, 'verify_package', 'verify_package.args',
     'root: Path, *, expected_source_pin: str, expected_manifest_sha256: str',
     ('root: Path, *, expected_source_pin: str, expected_manifest_sha256: str, profile: '
      'Profile'),
     'P2a: profile threading'),
    (DECODER, 'verify_package', 'verify_package.body[5].value.args[1].keywords[+2]',
     '<absent>',
     'profile=profile',
     'P2a: profile threading'),
    (DECODER, 'verify_package', 'verify_package.body[6]',
     "if manifest.arm.value != 'hqq4':\n    fail('package')",
     'nbits = manifest_nbits(manifest)',
     'P3: hqq4 or hqq8 arm; the width from the arm'),
    (DECODER, 'verify_package', 'verify_package.body[12].body[0].value.keywords[+3]',
     '<absent>',
     'nbits=None if tensor.role is None else nbits',
     'P3: payload_header at the width'),
    (DECODER, 'verify_package', 'verify_package.body[12].body[1].value.orelse.values[0]',
     'math.prod(tensor.shape) // 2',
     'packed_count(math.prod(tensor.shape), nbits)',
     'P3: manifest packed length at the width'),
)
PERMITTED += (
    ('quantlab/hf32_hqq.py',
     '_check_source',
     '_check_source.args',
     'source: SourceManifest',
     'source: SourceManifest, profile: Profile',
     'P2a profile threading: source profile parameter'),
    ('quantlab/hf32_hqq.py',
     '_check_source',
     '_check_source.body[0].value.func',
     'qwen32_tensor_specs',
     'profile.tensor_specs',
     'P2a profile threading: profile tensor specs'),
    ('quantlab/hf32_hqq.py',
     '_check_source',
     '_check_source.body[1].test.values[0].comparators[0]',
     'MODEL_REVISION',
     'profile.revision',
     'P2a profile threading: profile revision'),
    ('quantlab/hf32_hqq.py',
     '_check_source',
     '_check_source.body[+2]',
     '<absent>',
     'check_tied_alias(profile, {t.name: t.sha256 for t in source.tensors}, '
     'check=Check.SOURCE_TENSOR)',
     'P2a profile threading: tied-alias check added by P2a (absent at 276daef)'),
    ('quantlab/hf32_hqq.py',
     'encode_hqq',
     'encode_hqq.args',
     'source: SourceManifest, package: Path, dependencies: Path, *, dependency_files: '
     'tuple[FileRecord, ...], source_pin: str, scratch: Path, progress: Progress | None=None',
     'source: SourceManifest, package: Path, dependencies: Path, *, dependency_files: '
     'tuple[FileRecord, ...], source_pin: str, scratch: Path, progress: Progress | None=None, '
     'profile: Profile, nbits: int',
     'P2a profile threading and P3 nbits threading: package parameters'),
    ('quantlab/hf32_hqq.py',
     'encode_hqq',
     'encode_hqq.body[+0]',
     '<absent>',
     "'Write the ``hqq4`` or ``hqq8`` package of ``source``, as ``nbits`` selects.'",
     'docstrings: package encoder names both widths'),
    ('quantlab/hf32_hqq.py',
     'encode_hqq',
     'encode_hqq.body[+1]',
     '<absent>',
     'arm = hqq_arm(nbits)',
     'P3 nbits threading: select arm from width'),
    ('quantlab/hf32_hqq.py',
     'encode_hqq',
     'encode_hqq.body[2].value.args[+1]',
     '<absent>',
     'profile',
     'P2a profile threading: source check'),
    ('quantlab/hf32_hqq.py',
     'encode_hqq',
     'encode_hqq.body[6].value.args[0].func',
     'qwen32_tensor_specs',
     'profile.tensor_specs',
     'P2a profile threading: package-bound specs'),
    ('quantlab/hf32_hqq.py',
     'encode_hqq',
     'encode_hqq.body[6].value.keywords[+0]',
     '<absent>',
     'nbits=nbits',
     'P3 nbits threading: package bounds'),
    ('quantlab/hf32_hqq.py',
     'encode_hqq',
     'encode_hqq.body[16].body[3].orelse[0].value.keywords[+0]',
     '<absent>',
     'nbits=nbits',
     'P3 nbits threading: package input read'),
    ('quantlab/hf32_hqq.py',
     'encode_hqq',
     'encode_hqq.body[16].body[3].orelse[1].value.keywords[+0]',
     '<absent>',
     'nbits=nbits',
     'P3 nbits threading: native encoder call'),
    ('quantlab/hf32_hqq.py',
     'encode_hqq',
     'encode_hqq.body[16].body[3].orelse[6].value.keywords[+2]',
     '<absent>',
     'nbits=nbits',
     'P3 nbits threading: payload header'),
    ('quantlab/hf32_hqq.py',
     'encode_hqq',
     'encode_hqq.body[19].value.args[0].args[2]',
     "'hqq4'",
     'arm.value',
     'arm label: hqq4 or hqq8 from the selected width'),
    ('quantlab/hf32_hqq.py',
     'encode_hqq',
     'encode_hqq.body[20].value.keywords[+2]',
     '<absent>',
     'profile=profile',
     'P2a profile threading: manifest parsing'),
    ('quantlab/hf32_hqq.py',
     'package_bounds',
     'package_bounds.args',
     'specs: Mapping[str, TensorSpec], vendor_files: int',
     'specs: Mapping[str, TensorSpec], vendor_files: int, *, nbits: int',
     'P3 nbits threading: bounds parameter'),
    ('quantlab/hf32_hqq.py',
     'package_bounds',
     'package_bounds.body[0].value',
     "'Metadata-only bounds; called before any target allocation or package writes.'",
     "'Metadata-only bounds at bit width ``nbits``; called before any allocation or write.'",
     'docstrings: bounds at the selected width'),
    ('quantlab/hf32_hqq.py',
     'package_bounds',
     'package_bounds.body[+1]',
     '<absent>',
     'hqq_arm(nbits)',
     'P3 nbits threading: supported-width check'),
    ('quantlab/hf32_hqq.py',
     'package_bounds',
     'package_bounds.body[4].value.args[0].elt',
     'spec.numel // 2 + spec.numel // 128 * 8 + 8 + MAX_PAYLOAD_HEADER_BYTES',
     'target_payload_bound(spec.numel, nbits)',
     'P3 nbits threading: target payload bound'),
    ('quantlab/hf32_hqq.py',
     'read_target',
     'read_target.args',
     'tensor: SourceTensor',
     'tensor: SourceTensor, *, nbits: int',
     'P3 nbits threading: input-read parameter'),
    ('quantlab/hf32_hqq.py',
     'read_target',
     'read_target.body[+1]',
     '<absent>',
     'hqq_arm(nbits)',
     'P3 nbits threading: supported input width'),
    ('quantlab/hf32_hqq.py',
     'read_target',
     'read_target.body[1].test.values[3].left',
     'spec.numel // 2 + spec.numel // 128 * 8 + 8 + MAX_PAYLOAD_HEADER_BYTES',
     'target_payload_bound(spec.numel, nbits)',
     'P3 nbits threading: input-read payload bound'),
    ('quantlab/hf32_hqq.py',
     'tensor_wire',
     'tensor_wire.body[1].value',
     "{'name': tensor.name, 'dtype': 'BF16', 'shape': list(tensor.shape), 'role': tensor.role, "
     "'source_sha256': tensor.sha256, 'decoded_sha256': decoded_sha, 'payloads': [relative], "
     "'group_count': 0 if metadata is None else count // 128, 'protected_count': 0, "
     "'stream_lengths': {'words': count} if metadata is None else {'packed': count // 2, "
     "'scale': count // 128, 'zero': count // 128}, 'hqq_meta_sha256': None if metadata is "
     'None else hashlib.sha256(canonical_json(metadata)).hexdigest()}',
     "{'name': tensor.name, 'dtype': 'BF16', 'shape': list(tensor.shape), 'role': tensor.role, "
     "'source_sha256': tensor.sha256, 'decoded_sha256': decoded_sha, 'payloads': [relative], "
     "'group_count': 0 if metadata is None else count // 128, 'protected_count': 0, "
     "'stream_lengths': {'words': count} if metadata is None else {'packed': "
     "packed_count(count, cast(int, metadata['nbits'])), 'scale': count // 128, 'zero': count "
     "// 128}, 'hqq_meta_sha256': None if metadata is None else "
     'hashlib.sha256(canonical_json(metadata)).hexdigest()} | ({} if metadata is None else '
     "{'nbits': metadata['nbits']})",
     'P3 nbits threading: width-dependent packed length and target nbits field'),
    ('quantlab/hf32_hqq.py',
     'validate_hqq',
     'validate_hqq.args',
     'source: SourceManifest, package: Path, dependencies: Path, *, dependency_files: '
     'tuple[FileRecord, ...], source_pin: str, expected_manifest_sha256: str, progress: '
     'Progress | None=None',
     'source: SourceManifest, package: Path, dependencies: Path, *, dependency_files: '
     'tuple[FileRecord, ...], source_pin: str, expected_manifest_sha256: str, progress: '
     'Progress | None=None, profile: Profile, nbits: int',
     'P2a profile threading and P3 nbits threading: validation parameters'),
    ('quantlab/hf32_hqq.py',
     'validate_hqq',
     'validate_hqq.body[0].value',
     "'Replay every source target through native HQQ and compare serialized arrays.'",
     '"Replay every source target through native HQQ and compare serialized arrays.\\n\\n    '
     'The package\'s arm must be the one ``nbits`` selects (``hqq4`` or ``hqq8``).\\n    "',
     'docstrings: package validation names both widths'),
    ('quantlab/hf32_hqq.py',
     'validate_hqq',
     'validate_hqq.body[+2]',
     '<absent>',
     'arm = hqq_arm(nbits)',
     'P3 nbits threading: select validation arm from width'),
    ('quantlab/hf32_hqq.py',
     'validate_hqq',
     'validate_hqq.body[2].value.args[+1]',
     '<absent>',
     'profile',
     'P2a profile threading: replay source check'),
    ('quantlab/hf32_hqq.py',
     'validate_hqq',
     'validate_hqq.body[3].value.keywords[+2]',
     '<absent>',
     'profile=profile',
     'P2a profile threading: package verification'),
    ('quantlab/hf32_hqq.py',
     'validate_hqq',
     'validate_hqq.body[+5]',
     '<absent>',
     'if manifest.arm.value != arm.value:\n    raise HF32Error(check=Check.PACKAGE)',
     'arm label: replay requires the selected hqq4 or hqq8 arm'),
    ('quantlab/hf32_hqq.py',
     'validate_hqq',
     'validate_hqq.body[5].body[2].orelse[0].value.keywords[+0]',
     '<absent>',
     'nbits=nbits',
     'P3 nbits threading: replay input read'),
    ('quantlab/hf32_hqq.py',
     'validate_hqq',
     'validate_hqq.body[5].body[2].orelse[1].value.keywords[+0]',
     '<absent>',
     'nbits=nbits',
     'P3 nbits threading: replay native encoder'),
    ('quantlab/hf32_hqq.py',
     'validate_hqq',
     'validate_hqq.body[5].body[2].orelse[4].value.keywords[+2]',
     '<absent>',
     'nbits=nbits',
     'P3 nbits threading: replay payload header'),
    ('quantlab/hf32_hqq.py',
     'validate_hqq',
     'validate_hqq.body[6].value.keywords[+2]',
     '<absent>',
     'profile=profile',
     'P2a profile threading: final package verification'),
)
# A sixth permit category, by the owner's decision D9 of 2026-11-01 (PLAN.md decision log): the
# source inventory ignores three small Hub repo files. No encoded byte or storage count changes.
PERMITTED += (
    ('quantlab/hf32_hqq.py',
     '<module>',
     'body[+24]',
     '<absent>',
     "HUB_ONLY_FILES = frozenset({'.gitattributes', 'LICENSE', 'README.md'})",
     'D9 Hub repo files: the three names'),
    ('quantlab/hf32_hqq.py',
     '<module>',
     'body[+25]',
     '<absent>',
     'HUB_ONLY_MAX_BYTES = 1 << 20',
     'D9 Hub repo files: the size cap'),
    ('quantlab/hf32_hqq.py',
     'original_inventory',
     'original_inventory.body[+1]',
     '<absent>',
     'listed = {row.path for row in source.files}',
     'D9 Hub repo files: a pinned path is never ignored'),
    ('quantlab/hf32_hqq.py',
     'original_inventory',
     'original_inventory.body[+2]',
     '<absent>',
     'actual = tuple((row for row in inventory_regular_files(source.snapshot) if row.path in listed '
     'or row.path not in HUB_ONLY_FILES or row.nbytes > HUB_ONLY_MAX_BYTES))',
     'D9 Hub repo files: the inventory without those files'),
    ('quantlab/hf32_hqq.py',
     'original_inventory',
     'original_inventory.body[1].test.left',
     'inventory_regular_files(source.snapshot)',
     'actual',
     'D9 Hub repo files: compare that inventory with the pins'),
)

NEW_DEFINITIONS: dict[tuple[str, str], str] = {
    (HQQ, 'hqq_arm'): '''\
def hqq_arm(nbits: int) -> Arm:
    """The HQQ arm of a bit width (``HQQ_NBITS``: 4 -> hqq4, 8 -> hqq8); any other fails."""
    for arm, width in HQQ_NBITS.items():
        if type(nbits) is int and nbits == width:
            return arm
    raise HF32Error(ErrorCode.CONFIG, check=Check.PAYLOAD)
''',
    (HQQ, 'target_payload_bound'): '''\
def target_payload_bound(numel: int, nbits: int) -> int:
    """Upper bound of one target payload file: packed codes, scale and zero, and header."""
    hqq_arm(nbits)
    return packed_count(numel, nbits) + numel // 128 * 8 + 8 + MAX_PAYLOAD_HEADER_BYTES
''',
    (DECODER, 'packing_name'): '''\
def packing_name(nbits: int) -> str:
    """The native packing of a supported bit width; any other value fails."""
    if type(nbits) is not int or nbits not in PACKING:
        fail()
    return PACKING[nbits]
''',
    (DECODER, 'packed_count'): '''\
def packed_count(count: int, nbits: int) -> int:
    """Packed uint8 elements for ``count`` codes: ``count // 2`` at 4 bits, ``count`` at 8."""
    packing_name(nbits)
    return count // 2 if nbits == 4 else count
''',
    (DECODER, 'manifest_nbits'): '''\
def manifest_nbits(manifest: PackageManifest) -> int:
    """The bit width of a parsed HQQ manifest's arm; any other arm fails."""
    nbits = C.HQQ_NBITS.get(manifest.arm)
    if nbits is None:
        fail("package")
    return cast(int, nbits)
''',
}


class PresetMismatch(AssertionError):
    """The HQQ modules differ from 276daef beyond the permitted changes."""


def _single(source: str) -> ast.stmt:
    body = ast.parse(source).body
    assert len(body) == 1, "one top-level node expected"
    return body[0]


def ast_reference(path: Path = AST_GOLDEN) -> tuple[
    dict[str, list[ast.stmt]], dict[str, dict[str, ast.stmt]], set[tuple[str, str]]
]:
    """The 276daef module statements, definitions and reached names of the AST golden; each
    stored source must parse back to its stored dump."""
    document = cast(dict[str, Any], json.loads(path.read_bytes()))

    def parsed(record: dict[str, str]) -> ast.stmt:
        node = _single(record["source"])
        assert ast.dump(node) == record["dump"], "the AST golden source and dump disagree"
        return node

    statements = {module: [parsed(row) for row in record["statements"]]
                  for module, record in document["modules"].items()}
    definitions = {module: {name: parsed(row) for name, row in record["definitions"].items()}
                   for module, record in document["modules"].items()}
    trees = {module: ast.Module(body=[*statements[module], *definitions[module].values()],
                                type_ignores=[]) for module in statements}
    return statements, definitions, set(GH.reach(trees, COMPARED_ROOTS))


def _definition(tree: ast.Module, name: str) -> ast.stmt | None:
    """The last top-level definition of ``name`` (the one bound at run time)."""
    found = [node for node in tree.body if isinstance(node, GH.DEFINITIONS) and node.name == name]
    return found[-1] if found else None


def _structure_errors(current: dict[str, ast.Module]) -> list[str]:
    """Definitions that run code at import, unreached classes, names bound twice, globals."""
    reached = set(GH.reach(current, COMPARED_ROOTS))
    errors = []
    for module, tree in current.items():
        names: list[str] = []
        for node in tree.body:
            if isinstance(node, GH.DEFINITIONS):
                names.append(node.name)
            elif isinstance(node, ast.ImportFrom):
                names += [alias.asname or alias.name for alias in node.names]
            elif isinstance(node, ast.Assign | ast.AnnAssign | ast.AugAssign):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                names += [item.id for target in targets for item in ast.walk(target)
                          if isinstance(item, ast.Name)]
        twice = sorted({name for name in names if names.count(name) > 1})
        if twice:
            errors.append(f"{module}: top-level names bound more than once: {', '.join(twice)}")
        for item in ast.walk(tree):
            if isinstance(item, ast.Global | ast.Nonlocal):
                errors.append(f"{module}: a global or nonlocal statement: {ast.unparse(item)}")
        for node in tree.body:
            if not isinstance(node, GH.DEFINITIONS) or (module, node.name) in reached:
                continue
            if isinstance(node, ast.ClassDef):
                errors.append(f"{module} {node.name}: an unreached class runs its body at import")
                continue
            defaults = [*node.args.defaults, *(d for d in node.args.kw_defaults if d is not None)]
            if node.decorator_list or not all(isinstance(d, ast.Constant) for d in defaults):
                errors.append(f"{module} {node.name}: an unreached definition runs code at "
                              "import (a decorator or a non-constant default)")
    return errors


def _literal_errors(module: str, name: str, node: ast.stmt) -> list[str]:
    literal = NEW_DEFINITIONS.get((module, name))
    if literal is None:
        return [f"{module} {name}: reached, with no 276daef twin and no pinned literal"]
    found = GH.differences(_single(literal), node, name)
    if not found:
        return []
    path, old, new = found[0]
    return [f"{module} {name}: differs from its pinned literal at {path}: "
            f"{GH.node_text(old)} -> {GH.node_text(new)}"]


def _permit_errors(found: list[tuple[str, str, str, str, str]]) -> list[str]:
    """The first unlisted difference of each scope, then every absent permitted change."""
    permitted = {entry[:5] for entry in PERMITTED}
    errors, scopes = [], set()
    for module, scope, path, old, new in found:
        if (module, scope, path, old, new) not in permitted and (module, scope) not in scopes:
            scopes.add((module, scope))
            errors.append(f"{module} {scope}: not a permitted change from 276daef at {path}: "
                          f"{old} -> {new}")
    present = set(found)
    errors += [f"{module} {scope}: permitted change absent at {path}: {old} -> {new}"
               for module, scope, path, old, new, _ in PERMITTED
               if (module, scope, path, old, new) not in present]
    return errors


def check_preset(hqq_path: Path, decoder_path: Path, golden: Path = AST_GOLDEN) -> None:
    """Raise ``PresetMismatch`` naming every scope that differs from 276daef beyond PERMITTED."""
    statements, definitions, reached = ast_reference(golden)
    current = {HQQ: ast.parse(hqq_path.read_text(encoding="utf-8")),
               DECODER: ast.parse(decoder_path.read_text(encoding="utf-8"))}
    errors = _structure_errors(current)
    found: list[tuple[str, str, str, str, str]] = []
    for module, tree in current.items():
        body = [node for node in tree.body if not isinstance(node, GH.DEFINITIONS)]
        found += [(module, "<module>", path, GH.node_text(old), GH.node_text(new))
                  for path, old, new in GH.list_differences(statements[module], body, "body")]
    for module, name in sorted(reached | set(GH.reach(current, COMPARED_ROOTS))):
        node, twin = _definition(current[module], name), definitions[module].get(name)
        if node is None and twin is not None:
            errors.append(f"{module} {name}: the 276daef definition is missing")
        elif node is not None and twin is None:
            errors += _literal_errors(module, name, node)
        elif node is not None and twin is not None:
            found += [(module, name, path, GH.node_text(old), GH.node_text(new))
                      for path, old, new in GH.differences(twin, node, name)]
    errors += _permit_errors(found)
    if errors:
        raise PresetMismatch("\n".join(errors))


def test_hqq_code_equals_276daef_except_the_permitted_changes() -> None:
    """The real modules pass; the AST golden is the 276daef record the guard expects."""
    document = cast(dict[str, Any], json.loads(AST_GOLDEN.read_bytes()))
    assert document["roots"] == [
        ["quantlab/hf32_hqq.py", "native_quantize"],
        ["quantlab/hf32_hqq.py", "native_runtime"],
        ["quantlab/hf32_hqq_decoder.py", "decode_native"],
        ["quantlab/hf32_hqq_decoder.py", "decode"],
        ["quantlab/hf32_hqq_decoder.py", "vendor_quantizer"],
    ]
    assert COMPARED_ROOTS == (
        ("quantlab/hf32_hqq.py", "native_quantize"),
        ("quantlab/hf32_hqq.py", "native_runtime"),
        ("quantlab/hf32_hqq_decoder.py", "decode_native"),
        ("quantlab/hf32_hqq_decoder.py", "decode"),
        ("quantlab/hf32_hqq_decoder.py", "vendor_quantizer"),
        ("quantlab/hf32_hqq.py", "read_target"),
        ("quantlab/hf32_hqq.py", "encode_hqq"),
        ("quantlab/hf32_hqq.py", "validate_hqq"),
    )
    assert document["generator"]["source_commit"] == GH.GOLDEN_COMMIT
    assert document["generator"]["source_tree"] == GH.GOLDEN_TREE
    assert document["generator"]["python_major_minor"] == "3.11"
    assert {(HQQ, "native_quantize"), (HQQ, "verify_dependencies"), (DECODER, "decode_native"),
            (DECODER, "validate_metadata"), (DECODER, "validate_arrays"),
            (DECODER, "payload_header"), (DECODER, "load_contract"),
            (DECODER, "C")} <= {tuple(item) for item in document["reached"]}
    assert len({entry[:3] for entry in PERMITTED}) == len(PERMITTED) == 81
    assert (HQQ, "native_quantize", "native_quantize.body[3].body[3].value.keywords[0]",
            "nbits=4", "nbits=nbits") in {entry[:5] for entry in PERMITTED}
    check_preset(HQQ_SOURCE, DECODER_SOURCE)


def test_preset_record_agrees_with_the_ast_golden() -> None:
    """P3's preset record (hqq4-golden.json) is the preset of the 276daef ASTs."""
    document, _ = golden_hqq4()
    golden = cast(dict[str, Any], document["preset"])
    _, definitions, _ = ast_reference()
    for module, function in GH.PRESET_FUNCTIONS:
        source = ast.unparse(definitions[module][function])
        assert GH.preset_reference(source, function) == golden[function], function
    reference = golden["native_quantize"]
    assert set(reference["quantize"]["keywords"]) == PRESET_KEYWORDS
    assert reference["quantize"]["keywords"]["nbits"] == "4"
    assert reference["quantize"]["args"] == ["source"]
    assert golden["decode_native"]["quantize"] is None


def test_ast_golden_disagreeing_with_its_dump_is_refused(tmp_path: Path) -> None:
    document = cast(dict[str, Any], json.loads(AST_GOLDEN.read_bytes()))
    record = document["modules"][HQQ]["definitions"]["native_quantize"]
    record["source"] = record["source"].replace("nbits=4", "nbits=8", 1)
    changed = tmp_path / GH.AST_NAME
    changed.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(AssertionError, match="^the AST golden source and dump disagree"):
        check_preset(HQQ_SOURCE, DECODER_SOURCE, changed)


@pytest.mark.parametrize("function", [
    "read_target", "encode_hqq", "validate_hqq", "_check_source", "_copy_frozen_file",
    "_write_untouched", "check_output_paths", "file_wire", "manifest_wire",
    "original_inventory", "package_bounds", "tensor_wire", "vendor_paths",
])
def test_package_path_closure_rejects_changes(tmp_path: Path, function: str) -> None:
    """Each newly compared package function is guarded, including unchanged helpers."""
    tree = ast.parse(HQQ_SOURCE.read_text(encoding="utf-8"))
    target = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                  and node.name == function)
    target.body.append(ast.parse("raise RuntimeError('planted package-path change')").body[0])
    changed = tmp_path / "hf32_hqq.py"
    changed.write_text(ast.unparse(ast.fix_missing_locations(tree)), encoding="utf-8")
    with pytest.raises(PresetMismatch) as caught:
        check_preset(changed, DECODER_SOURCE)
    assert str(caught.value).startswith(
        f"{HQQ} {function}: not a permitted change from 276daef at {function}.body[+")
    assert str(caught.value).endswith("<absent> -> raise RuntimeError('planted package-path change')")


QUANTIZE_SOURCE = '        source = tensor.to(dtype=torch.float32, device="cuda:0")\n'
DECODED_RETURN = '    return result.to(device="cpu", dtype=torch.bfloat16)\n'
PRESET_ADAPTER = '''\
class PresetAdapter:
    """Forces optimize=False on every quantize call."""

    def __init__(self, quantizer: object) -> None:
        self.quantizer = quantizer

    def quantize(self, tensor: torch.Tensor, **options: object) -> object:
        return self.quantizer.quantize(tensor, **dict(options, optimize=False))

    def dequantize(self, packed: torch.Tensor, meta: dict[str, object]) -> object:
        return self.quantizer.dequantize(packed, meta)


def native_quantize(
'''
ADJUST_CODES = '''\
def adjust_codes(data: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return dict(data, packed=data["packed"].roll(1))


def decode_native(
'''
# (id, module, ((old, new), ...)): each old text occurs once and is replaced in a temp copy.
PRESET_MUTATIONS: list[tuple[str, str, tuple[tuple[str, str], ...]]] = [
    ("codex-r2-read-target-8-bit", HQQ, (("    return output\n",
        "    return output * 2 if nbits == 8 else output\n"),)),
    ("encode-only-8-bit", HQQ, ((
        "            arrays, meta, decoded = native_quantize(\n                original,",
        "            arrays, meta, decoded = native_quantize(\n"
        "                original * 2 if nbits == 8 else original,"),)),
    ("shared-helper-8-bit", HQQ, ((
        "        meta[\"compute_dtype\"] = torch.float32\n",
        "        if nbits == 8:\n            meta[\"zero\"].add_(1)\n"
        "        meta[\"compute_dtype\"] = torch.float32\n"),)),
    # P3's 16 fixtures: the plan's seven preset fields, view_as_float, device, a literal nbits,
    # an extra keyword and five dequantization-line changes.
    ("group_size", HQQ, (("group_size=128,", "group_size=64,"),)),
    ("axis", HQQ, (("axis=1,", "axis=0,"),)),
    ("optimize", HQQ, (("optimize=True,", "optimize=False,"),)),
    ("round_zero", HQQ, (("round_zero=False,", "round_zero=True,"),)),
    ("compute_dtype", HQQ, (("compute_dtype=torch.float32,", "compute_dtype=torch.float16,"),)),
    ("bitpack", HQQ, (("bitpack=True,", "bitpack=False,"),)),
    ("channel_wise", HQQ, (("channel_wise=True,", "channel_wise=False,"),)),
    ("view_as_float", HQQ, (("view_as_float=False,", "view_as_float=True,"),)),
    ("device", HQQ, (('device="cuda:0",\n', 'device="cuda:1",\n'),)),
    ("nbits-literal", HQQ, (("nbits=nbits,\n            channel_wise=True,",
                             "nbits=4,\n            channel_wise=True,"),)),
    ("extra-keyword", HQQ, (("round_zero=False,", "round_zero=False, quant_scale=True,"),)),
    ("encoder-meta-compute-dtype", HQQ, (('meta["compute_dtype"] = torch.float32',
                                          'meta["compute_dtype"] = torch.float16'),)),
    ("encoder-dequantize-call", HQQ, (("quantizer.dequantize(packed, meta)",
                                       "quantizer.dequantize(packed.flip(0), meta)"),)),
    ("encoder-fp32-input", HQQ, (('tensor.to(dtype=torch.float32, device="cuda:0")',
                                  'tensor.to(dtype=torch.float16, device="cuda:0")'),)),
    ("decoder-compute-dtype", DECODER, (("compute_dtype=torch.float32,",
                                         "compute_dtype=torch.float16,"),)),
    ("decoder-dequantize-call", DECODER, (('quantizer.dequantize(data["packed"].to("cuda:0"), meta)',
                                           'quantizer.dequantize(data["zero"].to("cuda:0"), meta)'),)),
    # Codex RU-A review 1, findings 2-5: the four bypasses of P3's statement-subset check.
    ("codex2-input-scaled-at-8-bits", HQQ, ((QUANTIZE_SOURCE, QUANTIZE_SOURCE
                                              + "        if nbits == 8:\n"
                                              + "            source.mul_(0.999)\n"),)),
    ("codex3-preset-adapter", HQQ, (("def native_quantize(\n", PRESET_ADAPTER),
                                    ("        quantizer = native.Quantizer\n",
                                     "        quantizer = PresetAdapter(native.Quantizer)\n"))),
    ("codex4-decoded-result-scaled", DECODER, ((DECODED_RETURN, "    result.mul_(0.999)\n"
                                                + DECODED_RETURN),)),
    ("codex5-rolled-codes-helper", DECODER, (("def decode_native(\n", ADJUST_CODES),
                                             ('    shape = tuple(cast(list[int], metadata["shape"]))\n'
                                              '    validate_metadata(',
                                              '    data = adjust_codes(data)\n'
                                              '    shape = tuple(cast(list[int], metadata["shape"]))\n'
                                              '    validate_metadata('))),
    # The lens examples (RU-A review 1 F2).
    ("rebound-nbits", HQQ, (("    hqq_arm(nbits)\n    if (\n        tensor.dtype",
                             "    hqq_arm(nbits)\n    nbits = 4\n    if (\n        tensor.dtype"),)),
    ("source-changed-in-place", HQQ, ((QUANTIZE_SOURCE, QUANTIZE_SOURCE
                                       + "        source.clamp_(-1.0, 1.0)\n"),)),
    ("module-tf32-flag", HQQ, (("from safetensors.torch import load_file, save_file\n",
                                "from safetensors.torch import load_file, save_file\n\n"
                                "torch.backends.cuda.matmul.allow_tf32 = True\n"),)),
    ("quantizer-binding", HQQ, (("        quantizer = native.Quantizer\n",
                                 '        quantizer = importlib.import_module("hqq.core.quantize")'
                                 ".Quantizer\n"),)),
    ("decode-quantizer-binding", DECODER, (("    with vendor_quantizer(root) as quantizer:",
                                            "    with vendor_quantizer(root.resolve()) as "
                                            "quantizer:"),)),
    ("arrays-dict", HQQ, (('"zero": meta["zero"].detach().cpu().contiguous(),',
                           '"zero": meta["zero"].detach().cpu().contiguous().round(),'),)),
    ("meta-update", HQQ, (("        del source\n",
                           '        del source\n        meta.update(zero=meta["zero"].round())\n'),)),
    # The other guard rules.
    ("validator-changed", DECODER, (('if not torch.all(data["scale"] > 0):',
                                     'if not torch.all(data["scale"] >= 0):'),)),
    ("new-definition-changed", HQQ, (("        if type(nbits) is int and nbits == width:",
                                      "        if nbits == width:"),)),
    ("contract-hash", DECODER, (('CONTRACT_SHA256 = "74f6', 'CONTRACT_SHA256 = "84f6'),)),
    ("unreached-class", HQQ, (("def file_wire(row: FileRecord)",
                               "class Flags:\n    torch.backends.cuda.matmul.allow_tf32 = True"
                               "\n\n\ndef file_wire(row: FileRecord)"),)),
    ("unreached-decorator", HQQ, (("def file_wire(row: FileRecord)",
                                   "@functools.cache\ndef file_wire(row: FileRecord)"),)),
    ("global-statement", HQQ, (("def file_wire(row: FileRecord) -> dict[str, object]:\n",
                                "def file_wire(row: FileRecord) -> dict[str, object]:\n"
                                "    global ASSETS\n"),)),
]
PRESET_MESSAGES = {
    'codex-r2-read-target-8-bit': 'quantlab/hf32_hqq.py read_target: not a permitted change from 276daef at read_target.body[7].value: output -> output * 2 if nbits == 8 else output',
    'encode-only-8-bit': 'quantlab/hf32_hqq.py encode_hqq: not a permitted change from 276daef at encode_hqq.body[16].body[3].orelse[1].value.args[0]: original -> original * 2 if nbits == 8 else original',
    'shared-helper-8-bit': "quantlab/hf32_hqq.py native_quantize: not a permitted change from 276daef at native_quantize.body[3].body[+5]: <absent> -> if nbits == 8:\n    meta['zero'].add_(1)",
    'group_size': ('quantlab/hf32_hqq.py native_quantize: not a permitted change from 276daef '
        'at native_quantize.body[3].body[3].value.keywords[2]: group_size=128 -> '
        'group_size=64'),
    'axis': ('quantlab/hf32_hqq.py native_quantize: not a permitted change from 276daef '
        'at native_quantize.body[3].body[3].value.keywords[3]: axis=1 -> axis=0'),
    'optimize': ('quantlab/hf32_hqq.py native_quantize: not a permitted change from 276daef '
        'at native_quantize.body[3].body[3].value.keywords[4]: optimize=True -> '
        'optimize=False'),
    'round_zero': ('quantlab/hf32_hqq.py native_quantize: not a permitted change from 276daef '
        'at native_quantize.body[3].body[3].value.keywords[5]: round_zero=False -> '
        'round_zero=True'),
    'compute_dtype': ('quantlab/hf32_hqq.py native_quantize: not a permitted change from 276daef '
        'at native_quantize.body[3].body[3].value.keywords[8]: '
        'compute_dtype=torch.float32 -> compute_dtype=torch.float16'),
    'bitpack': ('quantlab/hf32_hqq.py native_quantize: not a permitted change from 276daef '
        'at native_quantize.body[3].body[3].value.keywords[6]: bitpack=True -> '
        'bitpack=False'),
    'channel_wise': ('quantlab/hf32_hqq.py native_quantize: not a permitted change from 276daef '
        'at native_quantize.body[3].body[3].value.keywords[1]: channel_wise=True '
        '-> channel_wise=False'),
    'view_as_float': ('quantlab/hf32_hqq.py native_quantize: not a permitted change from 276daef '
        'at native_quantize.body[3].body[3].value.keywords[7]: view_as_float=False '
        '-> view_as_float=True'),
    'device': ('quantlab/hf32_hqq.py native_quantize: not a permitted change from 276daef '
        "at native_quantize.body[3].body[3].value.keywords[9]: device='cuda:0' -> "
        "device='cuda:1'"),
    'nbits-literal': ('quantlab/hf32_hqq.py native_quantize: permitted change absent at '
        'native_quantize.body[3].body[3].value.keywords[0]: nbits=4 -> nbits=nbits'),
    'extra-keyword': ('quantlab/hf32_hqq.py native_quantize: not a permitted change from 276daef '
        'at native_quantize.body[3].body[3].value.keywords[+6]: <absent> -> '
        'quant_scale=True'),
    'encoder-meta-compute-dtype': ('quantlab/hf32_hqq.py native_quantize: not a permitted change from 276daef '
        'at native_quantize.body[3].body[5].value: torch.float32 -> torch.float16'),
    'encoder-dequantize-call': ('quantlab/hf32_hqq.py native_quantize: not a permitted change from 276daef '
        'at native_quantize.body[3].body[6].value.args[1].args[0]: packed -> '
        'packed.flip(0)'),
    'encoder-fp32-input': ('quantlab/hf32_hqq.py native_quantize: not a permitted change from 276daef '
        'at native_quantize.body[3].body[2].value.keywords[0]: dtype=torch.float32 '
        '-> dtype=torch.float16'),
    'decoder-compute-dtype': ('quantlab/hf32_hqq_decoder.py decode_native: not a permitted change from '
        '276daef at decode_native.body[4].value.keywords[2]: '
        'compute_dtype=torch.float32 -> compute_dtype=torch.float16'),
    'decoder-dequantize-call': ('quantlab/hf32_hqq_decoder.py decode_native: not a permitted change from '
        "276daef at decode_native.body[5].value.args[0].func.value.slice: 'packed' "
        "-> 'zero'"),
    'codex2-input-scaled-at-8-bits': ('quantlab/hf32_hqq.py native_quantize: not a permitted change from 276daef '
        'at native_quantize.body[3].body[+3]: <absent> -> if nbits == 8:\n'
        '    source.mul_(0.999)'),
    'codex3-preset-adapter': ('quantlab/hf32_hqq.py PresetAdapter: reached, with no 276daef twin and no '
        'pinned literal\n'
        'quantlab/hf32_hqq.py native_quantize: not a permitted change from 276daef '
        'at native_quantize.body[3].body[0].value: native.Quantizer -> '
        'PresetAdapter(native.Quantizer)'),
    'codex4-decoded-result-scaled': ('quantlab/hf32_hqq_decoder.py decode_native: not a permitted change from '
        '276daef at decode_native.body[+7]: <absent> -> result.mul_(0.999)'),
    'codex5-rolled-codes-helper': ('quantlab/hf32_hqq_decoder.py adjust_codes: reached, with no 276daef twin '
        'and no pinned literal\n'
        'quantlab/hf32_hqq_decoder.py decode_native: not a permitted change from '
        '276daef at decode_native.body[+0]: <absent> -> data = adjust_codes(data)'),
    'rebound-nbits': ('quantlab/hf32_hqq.py native_quantize: not a permitted change from 276daef '
        'at native_quantize.body[+2]: <absent> -> nbits = 4'),
    'source-changed-in-place': ('quantlab/hf32_hqq.py native_quantize: not a permitted change from 276daef '
        'at native_quantize.body[3].body[+3]: <absent> -> source.clamp_(-1.0, 1.0)'),
    # The planted line moves the [+j] index of the two D9 lines after it, so they report as absent too.
    'module-tf32-flag': ('quantlab/hf32_hqq.py <module>: not a permitted change from 276daef at '
        'body[+19]: <absent> -> torch.backends.cuda.matmul.allow_tf32 = True\n'
        'quantlab/hf32_hqq.py <module>: permitted change absent at body[+24]: <absent> -> '
        "HUB_ONLY_FILES = frozenset({'.gitattributes', 'LICENSE', 'README.md'})\n"
        'quantlab/hf32_hqq.py <module>: permitted change absent at body[+25]: <absent> -> '
        'HUB_ONLY_MAX_BYTES = 1 << 20'),
    'quantizer-binding': ('quantlab/hf32_hqq.py native_quantize: not a permitted change from 276daef '
        'at native_quantize.body[3].body[0].value.value: native -> '
        "importlib.import_module('hqq.core.quantize')"),
    'decode-quantizer-binding': ('quantlab/hf32_hqq_decoder.py decode: not a permitted change from 276daef '
        'at decode.body[5].items[0].context_expr.args[0]: root -> root.resolve()'),
    'arrays-dict': ('quantlab/hf32_hqq.py native_quantize: not a permitted change from 276daef '
        'at native_quantize.body[3].body[10].value.values[2].func: '
        "meta['zero'].detach().cpu().contiguous -> "
        "meta['zero'].detach().cpu().contiguous().round"),
    'meta-update': ('quantlab/hf32_hqq.py native_quantize: not a permitted change from 276daef '
        'at native_quantize.body[3].body[+5]: <absent> -> '
        "meta.update(zero=meta['zero'].round())"),
    'validator-changed': ('quantlab/hf32_hqq_decoder.py validate_arrays: not a permitted change from '
        '276daef at validate_arrays.body[5].test.operand.args[0].ops[0]: Gt -> GtE'),
    'new-definition-changed': ('quantlab/hf32_hqq.py hqq_arm: differs from its pinned literal at '
        'hqq_arm.body[1].body[0].test: type(nbits) is int and nbits == width -> '
        'nbits == width'),
    'contract-hash': ('quantlab/hf32_hqq_decoder.py <module>: not a permitted change from '
        '276daef at body[18].value: '
        "'4bbe11d66545e541f0bd9955c2a74d616439e423a7761b01aebcb52513d77f7e' -> "
        "'84f667085250a19d6a3066f972fea3c2caee544685e01e31e238eec48d2c8ce0'\n"
        'quantlab/hf32_hqq_decoder.py <module>: permitted change absent at '
        'body[18].value: '
        "'4bbe11d66545e541f0bd9955c2a74d616439e423a7761b01aebcb52513d77f7e' -> "
        "'74f667085250a19d6a3066f972fea3c2caee544685e01e31e238eec48d2c8ce0'"),
    'unreached-class': 'quantlab/hf32_hqq.py Flags: an unreached class runs its body at import',
    'unreached-decorator': ('quantlab/hf32_hqq.py file_wire: not a permitted change from 276daef at file_wire.decorator_list[+0]: <absent> -> functools.cache'),
    'global-statement': 'quantlab/hf32_hqq.py: a global or nonlocal statement: global ASSETS\nquantlab/hf32_hqq.py file_wire: not a permitted change from 276daef at file_wire.body[+0]: <absent> -> global ASSETS',
}


@pytest.mark.parametrize("case", [row[0] for row in PRESET_MUTATIONS])
def test_preset_change_is_refused(tmp_path: Path, case: str) -> None:
    """One planted change per case turns the check red with the exact message."""
    _, target, changes = next(row for row in PRESET_MUTATIONS if row[0] == case)
    paths = {HQQ: HQQ_SOURCE, DECODER: DECODER_SOURCE}
    text = paths[target].read_text(encoding="utf-8")
    for old, new in changes:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    mutated = tmp_path / paths[target].name
    mutated.write_text(text, encoding="utf-8")
    arguments = dict(paths, **{target: mutated})
    with pytest.raises(PresetMismatch) as caught:
        check_preset(arguments[HQQ], arguments[DECODER])
    assert type(caught.value) is PresetMismatch
    assert str(caught.value) == PRESET_MESSAGES[case]
