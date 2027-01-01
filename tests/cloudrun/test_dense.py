"""``cloudrun.dense.dense_source`` against the ``276daef`` function it replaces.

The retired method ``ProductionStages.dense_source`` (``quantlab/hf32_run.py`` at ``276daef``,
blob ``8382b9c5...``, lines 1441-1486) is held below as its exact source text. Its AST hash is
pinned; a git-backed test re-derives that hash, and the AST of every helper the method calls, from
commit ``276daef``. That test needs git to read the commit, so it skips where git cannot read this
checkout (a Windows worktree seen from WSL); the Windows gate runs it.

The equivalence runs both functions on 32B-shaped synthetic dense folders: the 707 tensor names
and roles of the ``qwen3-32b`` profile with tiny shapes (a test-only profile under the 32B
revision), in both decoder layouts. Results must be equal, and every corruption both functions
can see must fail both with the same error code and check. The places where the new function is
stricter (the profile's tensor set and shapes) are tested on their own.
"""

from __future__ import annotations

import ast
import hashlib
import json
import struct
import subprocess
import textwrap
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from cloudrun.dense import dense_source
from quantlab import hf32_contract
from quantlab.hf32_contract import QWEN3_32B, Check, ErrorCode, HF32Error, TensorSpec
from quantlab.hf32_source import SourceManifest, SourceTensor
from tests.cloudrun.support import REPO_ROOT
from tests.hf32.support import SyntheticProfile, synthetic_profile

OLD_COMMIT = "276daef"
OLD_BLOB = "8382b9c50e2c86bbf51683a48e60a994592525b4"
OLD_AST_SHA256 = "efe086e4ed76205945b78f2f47f79cf68008f9c79da8149bf1fc52dfc9be4359"
OLD_DENSE_SOURCE = '''\
def dense_source(self, root: Path, entries: object, anchor: str) -> SourceManifest:
    from quantlab.hf32_contract import TensorSpec
    from quantlab.hf32_source import SourceManifest, inspect_safetensor

    tensors: list[SourceTensor] = []
    known = C.inventory_regular_files(root)
    wanted = {}
    for value in C.sequence(entries, 707):
        entry = C.object_fields(value)
        name = C.relative_path(entry["name"])
        if name in wanted:
            raise C.HF32Error(check=C.Check.PACKAGE)
        wanted[name] = entry
    import struct

    for row in known:
        if not row.path.endswith(".safetensors"):
            continue
        path = root / row.path
        with path.open("rb") as stream:
            length = struct.unpack("<Q", stream.read(8))[0]
            if not 0 < length <= C.MAX_SOURCE_HEADER_BYTES:
                raise C.HF32Error(check=C.Check.SOURCE_HEADER)
            header = C.read_json(stream.read(length), limit=C.MAX_SOURCE_HEADER_BYTES)
        names = set(header) - {"__metadata__"}
        if len(names) != 1 or not names <= set(wanted):
            raise C.HF32Error(check=C.Check.PACKAGE)
        name = names.pop()
        entry = wanted[name]
        shape = tuple(C.uint(item) for item in C.sequence(entry["shape"], 8))
        role = entry["role"]
        if role is not None and type(role) is not str:
            raise C.HF32Error(check=C.Check.PACKAGE)
        found = inspect_safetensor(
            path, {name: TensorSpec(shape, role)}, file_sha256=row.sha256
        )
        if len(found) != 1 or found[0].sha256 != entry["decoded_sha256"]:
            raise C.HF32Error(check=C.Check.RECONSTRUCTION)
        tensors.extend(found)
    if len(tensors) != len(wanted) or len({t.name for t in tensors}) != len(wanted):
        raise C.HF32Error(check=C.Check.PACKAGE)
    tensors.sort(key=lambda tensor: tensor.name.encode())
    actual = C.streamed_state_anchor((t.name, t.shape, t.blocks()) for t in tensors)
    if actual != anchor:
        raise C.HF32Error(check=C.Check.STATE_ANCHOR)
    return SourceManifest(root, MODEL_REVISION, known, tuple(tensors), actual)
'''
# The helpers the old method calls, by module; each must be AST-equal at 276daef and now.
OLD_HELPERS = {
    "quantlab/hf32_contract.py": (
        "inventory_regular_files", "sequence", "object_fields", "relative_path", "read_json",
        "uint", "streamed_state_anchor", "MAX_SOURCE_HEADER_BYTES", "HF32Error", "Check",
        "TensorSpec", "finite_bf16", "FileRecord",
    ),
    "quantlab/hf32_source.py": (
        "inspect_safetensor", "_authenticated_reader", "_stable_reader", "_bf16_span_digest",
        "SourceTensor", "SourceManifest", "file_digests", "checked_regular_file", "_identity",
    ),
}
LAYOUTS = ("magnitude", "hqq")


def old_dense_source() -> Callable[..., SourceManifest]:
    """The 276daef method, executed with the names it reads from its module."""
    namespace: dict[str, Any] = {
        "C": hf32_contract,
        "MODEL_REVISION": QWEN3_32B.revision,
        "Path": Path,
        "SourceManifest": SourceManifest,
        "SourceTensor": SourceTensor,
    }
    exec(compile(OLD_DENSE_SOURCE, "hf32_run.py@276daef", "exec"), namespace)
    method = namespace["dense_source"]
    return lambda *args: cast(SourceManifest, method(None, *args))


def _definitions(text: str) -> dict[str, str]:
    tree = ast.parse(text)
    found = {
        node.name: ast.dump(node)
        for node in tree.body
        if isinstance(node, ast.FunctionDef | ast.ClassDef)
    }
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    found[target.id] = ast.dump(node)
    return found


def _git(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(REPO_ROOT), *args], capture_output=True, text=True, check=False
    )


# --------------------------------------------------------------------------- provenance


def test_old_function_text_is_pinned() -> None:
    [node] = ast.parse(OLD_DENSE_SOURCE).body
    assert hashlib.sha256(ast.dump(node).encode()).hexdigest() == OLD_AST_SHA256


def test_old_function_and_helpers_equal_the_276daef_commit() -> None:
    blob = _git("rev-parse", f"{OLD_COMMIT}:quantlab/hf32_run.py")
    if blob.returncode != 0:
        pytest.skip("git cannot read commit 276daef from this checkout")
    assert blob.stdout.strip() == OLD_BLOB
    old = ast.parse(_git("show", f"{OLD_COMMIT}:quantlab/hf32_run.py").stdout)
    stages = next(n for n in old.body if isinstance(n, ast.ClassDef) and n.name == "ProductionStages")
    method = next(n for n in stages.body if isinstance(n, ast.FunctionDef) and n.name == "dense_source")
    assert hashlib.sha256(ast.dump(method).encode()).hexdigest() == OLD_AST_SHA256
    for path, names in OLD_HELPERS.items():
        then = _definitions(_git("show", f"{OLD_COMMIT}:{path}").stdout)
        now = _definitions((REPO_ROOT / path).read_text(encoding="utf-8"))
        assert [name for name in names if then[name] != now[name]] == []


# --------------------------------------------------------------------------- folders


def thirty_two_b_profile() -> SyntheticProfile:
    """The 707 names and roles of qwen3-32b, tiny shapes, under the 32B revision."""
    specs = {
        name: TensorSpec((2, 128), spec.role) if spec.role is not None
        else TensorSpec((4, 128) if len(spec.shape) == 2 else (8,), None)
        for name, spec in QWEN3_32B.tensor_specs().items()
    }
    return synthetic_profile(specs, base=QWEN3_32B)


def _words(rng: np.random.Generator, shape: tuple[int, ...]) -> bytes:
    values = rng.normal(0.0, 0.05, size=int(np.prod(shape))).astype("<f4")
    return (values.view("<u4") >> 16).astype("<u2").tobytes()


def _write_tensor(path: Path, name: str, shape: tuple[int, ...], raw: bytes,
                  metadata: bool) -> None:
    header: dict[str, object] = {
        name: {"dtype": "BF16", "shape": list(shape), "data_offsets": [0, len(raw)]}
    }
    if metadata:
        header = {"__metadata__": {"format": "pt"}, **header}
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + raw)


class Folder:
    def __init__(self, root: Path, layout: str, profile: SyntheticProfile, seed: int = 707) -> None:
        rng = np.random.default_rng(seed)
        self.root, self.profile = root, profile
        root.mkdir(parents=True)
        self.entries: list[dict[str, object]] = []
        self.raw: dict[str, bytes] = {}
        width = 3 if layout == "magnitude" else 4
        weight_map = {}
        for index, (name, spec) in enumerate(profile.tensor_specs().items()):
            raw = _words(rng, spec.shape)
            self.raw[name] = raw
            file = f"{index:0{width}d}.safetensors"
            _write_tensor(root / file, name, spec.shape, raw, metadata=layout == "hqq")
            weight_map[name] = file
            self.entries.append({
                "name": name, "dtype": "BF16", "shape": list(spec.shape), "role": spec.role,
                "decoded_sha256": hashlib.sha256(raw).hexdigest(),
            })
        if layout == "magnitude":
            index_json = {"metadata": {"total_size": 0}, "weight_map": weight_map}
            (root / "model.safetensors.index.json").write_bytes(
                hf32_contract.canonical_json(index_json))
            (root / "config.json").write_text('{"model_type": "qwen3"}\n', encoding="utf-8")
            (root / "tokenizer.json").write_text("{}\n", encoding="utf-8")
        self.saved: dict[Path, bytes | None] = {}
        self.names = sorted(path.name for path in root.iterdir())
        self.anchor = hf32_contract.streamed_state_anchor(
            (name, profile.tensor_specs()[name].shape, iter([self.raw[name]]))
            for name in sorted(self.raw, key=str.encode)
        )


@pytest.fixture(scope="module")
def folders(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Folder]:
    profile = thirty_two_b_profile()
    root = tmp_path_factory.mktemp("dense")
    return {layout: Folder(root / layout, layout, profile) for layout in LAYOUTS}


@pytest.fixture(params=LAYOUTS)
def folder(request: pytest.FixtureRequest, folders: dict[str, Folder]) -> Iterator[Folder]:
    """Each decoder layout in turn; see ``_view``."""
    yield from _view(folders[request.param])


@pytest.fixture
def magnitude_folder(folders: dict[str, Folder]) -> Iterator[Folder]:
    """The layout with non-tensor files beside the tensors; see ``_view``."""
    yield from _view(folders["magnitude"])


def _view(original: Folder) -> Iterator[Folder]:
    """One shared folder with fresh entries; every file a test touches is restored afterwards
    (copying 707 files per test is slow on Windows)."""
    view: Folder = object.__new__(Folder)
    view.__dict__.update(original.__dict__)
    view.entries = [dict(entry) for entry in original.entries]
    view.saved = {}
    yield view
    for path, raw in view.saved.items():
        if raw is None:
            path.unlink(missing_ok=True)
        else:
            path.write_bytes(raw)
    assert sorted(p.name for p in original.root.iterdir()) == original.names


def touch(folder: Folder, path: Path) -> Path:
    """Record ``path``'s bytes (or absence) so the fixture can restore it."""
    if path not in folder.saved:
        folder.saved[path] = path.read_bytes() if path.exists() else None
    return path


def both(folder: Folder, entries: object | None = None,
         anchor: str | None = None) -> tuple[object, object]:
    """Run old and new on the same inputs; each result is a manifest or ``(code, check)``."""
    values = (folder.root, folder.entries if entries is None else entries,
              folder.anchor if anchor is None else anchor)
    root, wanted, expected_anchor = values

    def new() -> SourceManifest:
        return dense_source(root, wanted, expected_anchor, profile=folder.profile)

    old = old_dense_source()
    return _outcome(lambda: old(root, wanted, expected_anchor)), _outcome(new)


def _outcome(call: Callable[[], SourceManifest]) -> object:
    try:
        return call()
    except HF32Error as error:
        return (error.code, error.check)


# --------------------------------------------------------------------------- equivalence


def test_the_profile_is_thirty_two_b_shaped(folders: dict[str, Folder]) -> None:
    profile = folders["magnitude"].profile
    specs, real = profile.tensor_specs(), QWEN3_32B.tensor_specs()
    assert len(specs) == 707 and list(specs) == list(real)
    assert [spec.role for spec in specs.values()] == [spec.role for spec in real.values()]
    assert profile.revision == QWEN3_32B.revision


def test_new_equals_old_on_the_decoder_layouts(folder: Folder) -> None:
    old, new = both(folder)
    assert isinstance(new, SourceManifest) and new == old
    assert new.revision == QWEN3_32B.revision and new.state_anchor == folder.anchor
    assert [t.name for t in new.tensors] == list(folder.profile.tensor_specs())


def _first_target(folder: Folder) -> int:
    return next(i for i, entry in enumerate(folder.entries) if entry["role"] is not None)


def _file_of(folder: Folder, index: int) -> Path:
    width = 4 if not (folder.root / "model.safetensors.index.json").exists() else 3
    return folder.root / f"{index:0{width}d}.safetensors"


CORRUPTIONS = ("decoded_sha256", "anchor", "tensor_bytes", "extra_file", "missing_file",
               "duplicate_entry", "two_tensors_in_one_file", "header_length")
EXPECTED = {
    "decoded_sha256": Check.RECONSTRUCTION,
    "anchor": Check.STATE_ANCHOR,
    "tensor_bytes": Check.RECONSTRUCTION,
    "extra_file": Check.PACKAGE,
    "missing_file": Check.PACKAGE,
    "duplicate_entry": Check.PACKAGE,
    "two_tensors_in_one_file": Check.PACKAGE,
    "header_length": Check.SOURCE_HEADER,
}


@pytest.mark.parametrize("corruption", CORRUPTIONS)
def test_new_and_old_refuse_the_same_corruptions(magnitude_folder: Folder, corruption: str) -> None:
    folder = magnitude_folder
    index = _first_target(folder)
    entries: list[dict[str, object]] = folder.entries
    anchor = folder.anchor
    name = cast(str, entries[index]["name"])
    path = touch(folder, _file_of(folder, index))
    if corruption == "decoded_sha256":
        entries[index]["decoded_sha256"] = "0" * 64
    elif corruption == "anchor":
        anchor = "0" * 64
    elif corruption == "tensor_bytes":
        raw = bytearray(path.read_bytes())
        raw[-2] ^= 0x01
        path.write_bytes(bytes(raw))
    elif corruption == "extra_file":
        _write_tensor(touch(folder, folder.root / "999x.safetensors"),
                      "model.layers.0.extra.weight", (2, 128),
                      folder.raw[name], metadata=False)
    elif corruption == "missing_file":
        path.unlink()
    elif corruption == "duplicate_entry":
        entries = [*entries[:-1], dict(entries[index])]
    elif corruption == "two_tensors_in_one_file":
        other = cast(str, entries[index + 1]["name"])
        header = {
            name: {"dtype": "BF16", "shape": [2, 128], "data_offsets": [0, 512]},
            other: {"dtype": "BF16", "shape": [2, 128], "data_offsets": [512, 1024]},
        }
        encoded = json.dumps(header, separators=(",", ":")).encode()
        encoded += b" " * (-len(encoded) % 8)
        path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + folder.raw[name] * 2)
    elif corruption == "header_length":
        raw = bytearray(path.read_bytes())
        raw[0:8] = struct.pack("<Q", 0)
        path.write_bytes(bytes(raw))
    old, new = both(folder, entries, anchor)
    assert old == new == (ErrorCode.INTEGRITY, EXPECTED[corruption])


def test_new_refuses_entries_that_miss_a_profile_tensor(folder: Folder) -> None:
    """Stricter than 276daef: without one tensor's file and entry the old function accepts."""
    index = _first_target(folder)
    touch(folder, _file_of(folder, index)).unlink()
    entries = [entry for i, entry in enumerate(folder.entries) if i != index]
    anchor = hf32_contract.streamed_state_anchor(
        (name, folder.profile.tensor_specs()[name].shape, iter([folder.raw[name]]))
        for name in sorted(folder.raw, key=str.encode) if name != folder.entries[index]["name"]
    )
    old, new = both(folder, entries, anchor)
    assert isinstance(old, SourceManifest) and len(old.tensors) == 706
    assert new == (ErrorCode.INTEGRITY, Check.PACKAGE)


def test_new_refuses_a_shape_that_is_not_the_profiles(folder: Folder) -> None:
    """Stricter than 276daef: a consistent entry and file with another shape."""
    index = _first_target(folder)
    name = cast(str, folder.entries[index]["name"])
    raw = folder.raw[name] * 2
    _write_tensor(touch(folder, _file_of(folder, index)), name, (4, 128), raw, metadata=False)
    folder.entries[index]["shape"] = [4, 128]
    folder.entries[index]["decoded_sha256"] = hashlib.sha256(raw).hexdigest()
    with pytest.raises(HF32Error) as caught:
        dense_source(folder.root, folder.entries, folder.anchor, profile=folder.profile)
    assert (caught.value.code, caught.value.check, caught.value.tensor_name) == (
        ErrorCode.INTEGRITY, Check.PACKAGE, name)


def test_the_new_function_reads_the_revision_from_the_profile(folder: Folder) -> None:
    other = synthetic_profile(
        folder.profile.tensor_specs(), base=QWEN3_32B, revision="1" * 40)
    result = dense_source(folder.root, folder.entries, folder.anchor, profile=other)
    assert result.revision == "1" * 40


def test_dense_imports_no_torch_or_transformers() -> None:
    tree = ast.parse((REPO_ROOT / "cloudrun" / "dense.py").read_text(encoding="utf-8"))
    imported = {
        alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names
    } | {node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    assert not {name for name in imported if name.split(".")[0] in {"torch", "transformers"}}
    assert "quantlab.load" not in imported and "quantlab.hf32_load" not in imported


def test_the_old_text_dedents_from_the_method() -> None:
    assert textwrap.dedent(OLD_DENSE_SOURCE) == OLD_DENSE_SOURCE
