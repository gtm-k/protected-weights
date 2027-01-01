"""Frozen-file and protected-hash checks (PLAN.md amendment A1, phase P2b).

The checkers take the file path as an argument. Each failing fixture writes a mutated copy of
the checked files to a temp directory and asserts the exact mismatch message; the expected
digests in those messages are computed here with an independent ``ast.dump`` formula. One
separate test checks the real files against their pins.
"""

from __future__ import annotations

import ast
import hashlib
import importlib
import json
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

import cloudrun
from quantlab import codebook_numerics, hf32_codec
from quantlab import protected as P
from quantlab.protected import ProtectedMismatch

REPO = Path(__file__).resolve().parents[2]
GOLDEN_COMMIT = "276daef59e605a7a8d313bad77fba3ec36acb035"
CODEC = "quantlab/hf32_codec.py"
EVALUATE = "quantlab/evaluate.py"
# A1 plumbing functions (not covered), plus the process-executor plumbing P2b added and RU-A
# repair 1 changed (F1: the pool initializer and the worker's pin checks; F32: fail fast).
PLUMBING = {"_source", "_manifest", "_run", "encode_magnitude", "validate_magnitude"}
P2B_PLUMBING = {"_child_source", "_in_child", "_receive_source", "_pinned_tensors", "_stop",
                "_failure_note", "_wait_workers", "_scratch"}
# Explicit inventory of every unprotected top-level assignment, including type aliases.
PLUMBING_ASSIGNMENTS = {"F64", "U16", "BOOL", "Progress", "MAX_WORKERS", "EXECUTORS",
                        "_CHILD_RECEIVED", "_CHILD_SOURCES", "STOP_JOIN_SECONDS"}
# The A1 coverage, written out so that a dropped or added pin turns this suite red.
EXPECTED_KEYS = {
    "quantlab/__init__.py::state_digest",
    *(f"{CODEC}::{name}" for name in (
        "DIAGNOSTIC", "KERNEL_HASHES", "_Checked", "_Statistics", "_encode_tensor",
        "_file_record", "_fold", "_freeze", "_raw_blocks", "_spool_diagnostics", "_summary",
        "_tensor_entry", "_validate_tensor", "_verify_coefficients", "_verify_expand",
        "_verify_fit", "_verify_round", "_write_payload",
    )),
    *(f"quantlab/hf32_contract.py::{name}" for name in (
        "MAX_PAYLOAD_HEADER_BYTES", "MAX_TARGET_PAYLOAD_BYTES", "MAX_UNTOUCHED_PAYLOAD_BYTES",
    )),
}
EXPECTED_FROZEN = {"quantlab/numerics.py", "quantlab/codebook_numerics.py", "quantlab/codec.py",
                   EVALUATE}


def _ast_digest(path: Path, name: str) -> str:
    """Independent of ``quantlab.protected``: the one top-level node binding ``name``."""
    tree = ast.parse(path.read_bytes())
    nodes = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef | ast.ClassDef) and node.name == name
        or isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == name for t in node.targets)
    ]
    assert len(nodes) == 1, name
    return hashlib.sha256(ast.dump(nodes[0]).encode("utf-8")).hexdigest()


def _file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _copy_tree(root: Path, *, with_cloudrun: bool = False) -> Path:
    labels = [*P.checked_files(), *(["cloudrun/__init__.py"] if with_cloudrun else [])]
    for label in labels:
        target = root / label
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO / label, target)
    return root


def _replace_once(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    assert text.count(old) == 1, old
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text.replace(old, new))


def _append(path: Path, text: str) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def _protected_message(root: Path, label: str, name: str) -> str:
    pinned = P.PROTECTED_HASHES[f"{label}::{name}"]
    actual = _ast_digest(root / label, name)
    assert actual != pinned
    return f"protected {label}::{name}: ast sha256 {actual} != pinned {pinned}"


def _frozen_message(root: Path, label: str) -> str:
    pinned = P.FROZEN_FILES[label]
    actual = _file_digest(root / label)
    assert actual != pinned
    return f"frozen file {label}: sha256 {actual} != pinned {pinned}"


def test_real_files_match_their_pins() -> None:
    P.check_tree(REPO)
    for label, pinned in P.FROZEN_FILES.items():
        assert _file_digest(REPO / label) == pinned, label
    for key, pinned in P.PROTECTED_HASHES.items():
        label, _, name = key.partition("::")
        assert _ast_digest(REPO / label, name) == pinned, key
        P.check_protected_file(REPO / label, label, {name: pinned})
    for label, pinned in P.FROZEN_FILES.items():
        P.check_frozen_file(REPO / label, label, pinned)


def test_pins_hold_the_a1_set_and_the_generator_record() -> None:
    assert set(P.PROTECTED_HASHES) == EXPECTED_KEYS
    assert set(P.FROZEN_FILES) == EXPECTED_FROZEN
    assert P.SOURCE_COMMIT == GOLDEN_COMMIT
    assert P.PYTHON_VERSION.startswith("3.11.")
    # Every hf32_codec definition is either pinned or named plumbing; a new one is visible.
    definitions = {
        node.name for node in ast.parse((REPO / CODEC).read_bytes()).body
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef)
    }
    pinned = {key.partition("::")[2] for key in P.PROTECTED_HASHES if key.startswith(CODEC)}
    assert definitions == (pinned - {"DIAGNOSTIC", "KERNEL_HASHES"}) | PLUMBING | P2B_PLUMBING
    assert P.checked_files() == (
        "quantlab/__init__.py", "quantlab/codebook_numerics.py", "quantlab/codec.py",
        EVALUATE, CODEC, "quantlab/hf32_contract.py", "quantlab/numerics.py",
        "quantlab/protected.py",
    )


def _check_codec_assignments(raw: str) -> None:
    assignments = set()
    for node in ast.parse(raw).body:
        if isinstance(node, ast.Assign | ast.AnnAssign):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                assert isinstance(target, ast.Name), "codec assignment must bind one named value"
                assignments.add(target.id)
    assert assignments == PLUMBING_ASSIGNMENTS | {"DIAGNOSTIC", "KERNEL_HASHES"}, (
        "codec top-level assignment inventory differs", assignments)


def test_codec_top_level_assignments_have_an_explicit_inventory() -> None:
    _check_codec_assignments((REPO / CODEC).read_text(encoding="utf-8"))


@pytest.mark.parametrize("statement", ["RECIPE_SCALE = 2", "RECIPE_SCALE: int = 2"])
def test_unlisted_codec_assignment_is_refused(statement: str) -> None:
    raw = (REPO / CODEC).read_text(encoding="utf-8")
    with pytest.raises(AssertionError, match="codec top-level assignment inventory differs"):
        _check_codec_assignments(raw + "\n" + statement + "\n")


def test_kernel_hashes_and_evaluate_are_one_frozen_set() -> None:
    """``KERNEL_HASHES`` and the frozen set hold one value per kernel file."""
    assert {
        name: P.FROZEN_FILES[f"quantlab/{name}"] for name in hf32_codec.KERNEL_HASHES
    } == hf32_codec.KERNEL_HASHES
    assert set(P.FROZEN_FILES) - {f"quantlab/{name}" for name in hf32_codec.KERNEL_HASHES} == {
        EVALUATE
    }


Mutation = Callable[[Path], None]


def _edit(label: str, old: str, new: str) -> Mutation:
    return lambda root: _replace_once(root / label, old, new)


# (case, mutation, (label, name) of the protected pin or (label, None) of the frozen file)
FAILING: list[tuple[str, Mutation, tuple[str, str | None]]] = [
    ("default-argument", _edit(
        CODEC, "selection: str | None = None) -> _Checked:",
        'selection: str | None = "magnitude") -> _Checked:'), (CODEC, "_verify_fit")),
    ("decorator", _edit(CODEC, "def _raw_blocks(", "@staticmethod\ndef _raw_blocks("),
     (CODEC, "_raw_blocks")),
    ("first-argmax-tie-break", _edit(
        EVALUATE, "return max(range(len(values)), key=values.__getitem__)",
        "return max(reversed(range(len(values))), key=values.__getitem__)"), (EVALUATE, None)),
    ("wikitext-stride", _edit(
        EVALUATE, "for a in range(1, token_count, 512):", "for a in range(1, token_count, 256):"),
     (EVALUATE, None)),
    ("fold-operator", _edit(
        CODEC, "math.prod(tensor.shape) // 128)", "math.prod(tensor.shape) * 128)"),
     (CODEC, "_fold")),
    ("diagnostic-format", _edit(
        CODEC, 'DIAGNOSTIC = struct.Struct("<dbBH")', 'DIAGNOSTIC = struct.Struct("<dbBI")'),
     (CODEC, "DIAGNOSTIC")),
    ("kernel-hashes", _edit(CODEC, '"codec.py": "fcd8', '"codec.py": "0cd8'),
     (CODEC, "KERNEL_HASHES")),
    ("payload-cap", _edit(
        "quantlab/hf32_contract.py", "MAX_TARGET_PAYLOAD_BYTES = 384 * 1024 * 1024",
        "MAX_TARGET_PAYLOAD_BYTES = 512 * 1024 * 1024"),
     ("quantlab/hf32_contract.py", "MAX_TARGET_PAYLOAD_BYTES")),
    ("state-digest", _edit(
        "quantlab/__init__.py", "    digest = hashlib.sha256()\n",
        "    digest = hashlib.sha3_256()\n"), ("quantlab/__init__.py", "state_digest")),
    ("kernel-comment", lambda root: _append(root / "quantlab/numerics.py", "# comment\n"),
     ("quantlab/numerics.py", None)),
]


@pytest.mark.parametrize(("case", "mutation", "pin"), FAILING, ids=[row[0] for row in FAILING])
def test_mutated_copy_fails_with_the_specific_message(
    case: str, mutation: Mutation, pin: tuple[str, str | None], tmp_path: Path,
) -> None:
    root = _copy_tree(tmp_path / "tree")
    P.check_tree(root)
    mutation(root)
    label, name = pin
    message = _frozen_message(root, label) if name is None else _protected_message(
        root, label, name)
    with pytest.raises(ProtectedMismatch) as caught:
        P.check_tree(root)
    assert str(caught.value) == message
    # The per-file checker reports the same mismatch from the file path alone.
    with pytest.raises(ProtectedMismatch) as direct:
        if name is None:
            P.check_frozen_file(root / label, label, P.FROZEN_FILES[label])
        else:
            P.check_protected_file(root / label, label, P.protected_by_file()[label])
    assert str(direct.value) == message


REBINDING: list[tuple[str, str, str]] = [
    ("second-definition", "\n\ndef _fold(source: object, scratch: object) -> None:\n    pass\n",
     f"protected {CODEC}::_fold is bound 2 times at module scope"),
    ("reassignment", "\n_encode_tensor = print\n",
     f"protected {CODEC}::_encode_tensor is bound 2 times at module scope"),
    ("import-alias", "\nfrom os import sep as DIAGNOSTIC\n",
     f"protected {CODEC}::DIAGNOSTIC is bound 2 times at module scope"),
    ("conditional-definition",
     "\nif True:\n    def _verify_fit() -> None:\n        pass\n",
     f"protected {CODEC}::_verify_fit is bound 2 times at module scope"),
    ("global-statement", "\n\ndef _patch() -> None:\n    global _fold\n    _fold = None\n",
     f"protected {CODEC}::_fold is rebound through a global statement"),
    ("star-import", "\nfrom os.path import *\n",
     f"protected {CODEC}: a star import at module scope can rebind protected names"),
]


@pytest.mark.parametrize(("case", "suffix", "message"), REBINDING,
                         ids=[row[0] for row in REBINDING])
def test_rebinding_a_protected_name_fails(
    case: str, suffix: str, message: str, tmp_path: Path,
) -> None:
    """An unchanged body that is shadowed later would pass a hash-only check."""
    root = _copy_tree(tmp_path / "tree")
    _append(root / CODEC, suffix)
    with pytest.raises(ProtectedMismatch) as caught:
        P.check_tree(root)
    assert str(caught.value) == message


# RU-A review 1, F29: the protected bodies resolve these names through hf32_codec's globals at
# call time, and the pins hash the bodies only. Each name must be bound once at module scope,
# by ``from <module> import <name>``, and be that module's object at runtime.
KERNEL_IMPORTS: dict[str, tuple[str, str]] = {
    "BitWriter": ("quantlab.codec", "BitWriter"),
    "C": ("quantlab", "hf32_contract"),
    "D": ("quantlab", "hf32_decoder"),
    "coefficients": ("quantlab.codebook_numerics", "coefficients"),
    "fit_groups": ("quantlab.codebook_numerics", "fit_groups"),
}


def _import_text(name: str) -> str:
    module, attribute = KERNEL_IMPORTS[name]
    return f"from {module} import {attribute}" + ("" if attribute == name else f" as {name}")


def _kernel_binding_errors(source: bytes) -> list[str]:
    """Every way the module text binds a kernel name other than its one expected import."""
    tree = ast.parse(source)
    bindings = P._module_bindings(tree)
    errors = []
    if "*" in bindings:
        errors.append("a star import at module scope can rebind kernel names")
    for node in ast.walk(tree):
        if isinstance(node, ast.Global | ast.Nonlocal):
            errors += [f"kernel name {name} is rebound through a global statement"
                       for name in node.names if name in KERNEL_IMPORTS]
    for name, (module, attribute) in sorted(KERNEL_IMPORTS.items()):
        owners = bindings.get(name, [])
        if len(owners) != 1:
            errors.append(f"kernel name {name} is bound {len(owners)} times at module scope")
            continue
        owner = owners[0]
        if not (isinstance(owner, ast.ImportFrom) and owner.level == 0
                and owner.module == module
                and any(alias.name == attribute and (alias.asname or alias.name) == name
                        for alias in owner.names)):
            errors.append(f"kernel name {name} is not bound by '{_import_text(name)}'")
    return errors


def _runtime_binding_errors(module: object) -> list[str]:
    errors = []
    for name, (source, attribute) in sorted(KERNEL_IMPORTS.items()):
        if getattr(module, name, None) is not getattr(importlib.import_module(source), attribute):
            errors.append(f"hf32_codec.{name} is not {source}.{attribute}")
    return errors


def test_codec_binds_each_kernel_name_once_from_its_module() -> None:
    assert _kernel_binding_errors((REPO / CODEC).read_bytes()) == []
    assert _runtime_binding_errors(hf32_codec) == []


KERNEL_REBINDING: list[tuple[str, Callable[[str], str], list[str]]] = [
    ("wrapper", lambda text: text + "\nfit_groups = functools.partial(fit_groups)\n",
     ["kernel name fit_groups is bound 2 times at module scope"]),
    ("conditional-import", lambda text: text + (
        "\nif True:\n    from quantlab.codebook_numerics import fit_groups\n"),
     ["kernel name fit_groups is bound 2 times at module scope"]),
    ("other-module", lambda text: text.replace(
        "from quantlab.codec import BitWriter", "from quantlab.decoder import BitWriter"),
     ["kernel name BitWriter is not bound by 'from quantlab.codec import BitWriter'"]),
    ("other-alias", lambda text: text.replace(
        "from quantlab import hf32_decoder as D", "from quantlab import hf32_load as D"),
     ["kernel name D is not bound by 'from quantlab import hf32_decoder as D'"]),
    ("plain-import", lambda text: text.replace(
        "from quantlab import hf32_contract as C", "import quantlab.hf32_contract as C"),
     ["kernel name C is not bound by 'from quantlab import hf32_contract as C'"]),
    ("assignment", lambda text: text.replace(
        "from quantlab.codebook_numerics import coefficients, fit_groups",
        "from quantlab import codebook_numerics\nfrom quantlab.codebook_numerics import fit_groups"
        "\ncoefficients = codebook_numerics.coefficients"),
     ["kernel name coefficients is not bound by "
      "'from quantlab.codebook_numerics import coefficients'"]),
    ("global-statement", lambda text: text + (
        "\n\ndef _patch() -> None:\n    global coefficients\n    coefficients = None\n"),
     ["kernel name coefficients is rebound through a global statement"]),
    ("star-import", lambda text: text + "\nfrom os.path import *\n",
     ["a star import at module scope can rebind kernel names"]),
]


@pytest.mark.parametrize(("case", "mutation", "errors"), KERNEL_REBINDING,
                         ids=[row[0] for row in KERNEL_REBINDING])
def test_rebinding_a_kernel_name_fails(
    case: str, mutation: Callable[[str], str], errors: list[str],
) -> None:
    text = (REPO / CODEC).read_text(encoding="utf-8")
    mutated = mutation(text)
    assert mutated != text
    assert _kernel_binding_errors(mutated.encode("utf-8")) == errors


def test_runtime_rebinding_of_a_kernel_name_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    real = codebook_numerics.fit_groups
    monkeypatch.setattr(hf32_codec, "fit_groups", lambda *args, **kwargs: real(*args, **kwargs))
    monkeypatch.setattr(hf32_codec, "C", importlib.import_module("quantlab.hf32_source"))
    assert _runtime_binding_errors(hf32_codec) == [
        "hf32_codec.C is not quantlab.hf32_contract",
        "hf32_codec.fit_groups is not quantlab.codebook_numerics.fit_groups",
    ]


def test_renamed_protected_definition_fails(tmp_path: Path) -> None:
    root = _copy_tree(tmp_path / "tree")
    _replace_once(root / CODEC, "def _summary(", "def _summary_v2(")
    with pytest.raises(ProtectedMismatch) as caught:
        P.check_tree(root)
    assert str(caught.value) == f"protected {CODEC}::_summary is not defined"


@pytest.mark.parametrize(("label", "message"), [
    (EVALUATE, f"frozen file {EVALUATE} is missing"),
    ("quantlab/hf32_contract.py", "protected file quantlab/hf32_contract.py is missing"),
])
def test_missing_checked_file_fails_loudly(label: str, message: str, tmp_path: Path) -> None:
    root = _copy_tree(tmp_path / "tree")
    (root / label).unlink()
    with pytest.raises(ProtectedMismatch) as caught:
        P.check_tree(root)
    assert str(caught.value) == message


def test_positions_comments_and_plumbing_are_not_pinned(tmp_path: Path) -> None:
    """Positive control: ``ast.dump`` drops positions; A1 leaves the plumbing uncovered."""
    root = _copy_tree(tmp_path / "tree")
    codec = root / CODEC
    text = codec.read_text(encoding="utf-8")
    start = text.index("def _verify_round(")
    stop = text.index("@dataclass\nclass _Checked:")
    moved = text[:start] + text[stop:] + "\n\n# moved below\n" + text[start:stop]
    moved = moved.replace("def _run(", "# plumbing note\n\n\ndef _run(")
    moved = moved.replace("    pending: dict[Future[None], int] = {}",
                          "    pending: dict[Future[None], int] = {}\n    assert pending == {}")
    with codec.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(moved)
    assert codec.read_bytes() != (REPO / CODEC).read_bytes()
    P.check_tree(root)


@pytest.mark.parametrize("version", [(3, 12, 0), (3, 10, 14), (4, 11, 0)])
def test_other_python_minor_fails_closed(version: tuple[int, int, int]) -> None:
    with pytest.raises(ProtectedMismatch) as caught:
        P.check_python(version)
    assert str(caught.value) == (
        f"python {version[0]}.{version[1]} differs from the generating python "
        f"{P.PYTHON_VERSION}; major.minor must match"
    )


@pytest.mark.parametrize("version", [(3, 11, 0), (3, 11, 5), (3, 11, 14)])
def test_patch_version_may_differ(version: tuple[int, int, int]) -> None:
    P.check_python(version)


def test_cloudrun_check_reads_files_relative_to_the_given_root(tmp_path: Path) -> None:
    root = _copy_tree(tmp_path / "tree")
    cloudrun.check_protected(root)
    _replace_once(root / EVALUATE, "for a in range(1, token_count, 512):",
                  "for a in range(1, token_count, 511):")
    with pytest.raises(RuntimeError) as caught:
        cloudrun.check_protected(root)
    assert type(caught.value).__name__ == "ProtectedMismatch"
    assert str(caught.value) == _frozen_message(root, EVALUATE)


_IMPORT = (
    "import json, sys\n"
    "sys.path.insert(0, sys.argv[1])\n"
    "import {module}\n"
    "watched = ('quantlab', 'torch', 'numpy')\n"
    "loaded = sorted(n for n in sys.modules if n.split('.')[0] in watched)\n"
    "print('RESULT ' + json.dumps({{'file': {module}.__file__, 'loaded': loaded}}))\n"
)


def _import_in_copy(root: Path, module: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-I", "-B", "-c", _IMPORT.format(module=module), str(root)],
        capture_output=True, text=True, timeout=300, check=False,
    )


def test_import_of_cloudrun_checks_the_tree_without_quantlab_or_torch(tmp_path: Path) -> None:
    root = _copy_tree(tmp_path / "tree", with_cloudrun=True)
    result = _import_in_copy(root, "cloudrun")
    assert result.returncode == 0, result.stderr
    line = next(row for row in result.stdout.splitlines() if row.startswith("RESULT "))
    record = json.loads(line[len("RESULT "):])
    assert Path(record["file"]).resolve() == (root / "cloudrun/__init__.py").resolve()
    assert record["loaded"] == []


@pytest.mark.parametrize("case", ["changed", "missing-file", "missing-checker"])
def test_import_of_cloudrun_fails_loudly(case: str, tmp_path: Path) -> None:
    root = _copy_tree(tmp_path / "tree", with_cloudrun=True)
    if case == "changed":
        _replace_once(root / CODEC, "math.prod(tensor.shape) // 128)",
                      "math.prod(tensor.shape) - 128)")
        expected = "ProtectedMismatch: " + _protected_message(root, CODEC, "_fold")
    elif case == "missing-file":
        (root / EVALUATE).unlink()
        expected = f"ProtectedMismatch: frozen file {EVALUATE} is missing"
    else:
        (root / "quantlab/protected.py").unlink()
        expected = "FileNotFoundError"
    result = _import_in_copy(root, "cloudrun")
    assert result.returncode != 0
    assert expected in result.stderr
    assert "RESULT " not in result.stdout


def test_import_of_hf32_codec_checks_the_tree(tmp_path: Path) -> None:
    root = tmp_path / "tree"
    shutil.copytree(REPO / "quantlab", root / "quantlab",
                    ignore=shutil.ignore_patterns("__pycache__"))
    good = _import_in_copy(root, "quantlab.hf32_codec")
    assert good.returncode == 0, good.stderr
    _replace_once(root / CODEC, 'DIAGNOSTIC = struct.Struct("<dbBH")',
                  'DIAGNOSTIC = struct.Struct("<dBBH")')
    expected = "ProtectedMismatch: " + _protected_message(root, CODEC, "DIAGNOSTIC")
    bad = _import_in_copy(root, "quantlab.hf32_codec")
    assert bad.returncode != 0
    assert expected in bad.stderr
