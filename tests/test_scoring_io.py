"""P1b moves: kept symbols leave ``quantlab.run`` and the retired ``quantlab.hf32_run`` unchanged.

Each moved definition must be AST-identical to its body at ``276daef`` (golden digests below,
re-derived from git by a second test). ``quantlab.scoring_io`` must import and work with
``quantlab.run`` blocked from import. ``quantlab.dense_imports`` must load no transformers, so
``dense_transformers_imports`` can run before transformers does (decision log "P1b host module").
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BASE = "276daef59e605a7a8d313bad77fba3ec36acb035"
SCORING_NAMES = (
    "Record",
    "_WIKI_MATCH",
    "_ARC_MATCH",
    "_fail",
    "_record",
    "match_scored_inputs",
    "_dataset_rows",
    "_local_tokenizer",
)
# name -> (old path at BASE, new path)
MOVES = {
    **{name: ("quantlab/run.py", "quantlab/scoring_io.py") for name in SCORING_NAMES},
    "dense_transformers_imports": ("quantlab/hf32_run.py", "quantlab/dense_imports.py"),
    "ENCODER_METADATA": ("quantlab/hf32_run.py", "tests/hf32/support.py"),
}
# sha256(ast.dump(node)) of each top-level definition at BASE, generated with Python 3.11.
GOLDEN = {
    "Record": "26a486bbafad946831e72eec9ef8155e7f626361e959469a41852a3f20b4169b",
    "_WIKI_MATCH": "2a1e984926560d7477c2c5948ce4bd849d2f8df82370c5922a25ff315deeca21",
    "_ARC_MATCH": "119efc6194fecbf517e67580419662b7152cfa33bd89e0478c04439583008907",
    "_fail": "6a33cc3b5345477ec7e78b3bfeb79a5a7b4fc6bb93da9e00c09e0e6bd6a0e293",
    "_record": "ddf88f48684e3dfded3b39d3b2c7bd5035b8677b271e74fb31468567124d4963",
    "match_scored_inputs": "32aa89c7ed0ee58d1c2f83e796dce5e24b19b0ed73e5365390df4f1f1446c268",
    "_dataset_rows": "d33207e78ff0ecf6c16b12741123ed3cc31045ccb04b10b8ddc1c0a920248c75",
    "_local_tokenizer": "63c0533947b13f9da1157dc3c6352766cb874408cc06d9f0db8901f32c99b68a",
    "dense_transformers_imports": "0c43db2a6646402143111f3317c155272f2157d6e653441bc591b97140c555e4",
    "ENCODER_METADATA": "423f0d26ee4211cc11175d21dea91c18046870c1196784eb90e3e03265f7e2df",
}
GOLDEN_PYTHON = (3, 11)


def _name(node: ast.stmt) -> str | None:
    if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
        return node.name
    if (
        isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
    ):
        return node.targets[0].id
    return None


def _definition(source: str | bytes, name: str) -> ast.stmt:
    found = [node for node in ast.parse(source).body if _name(node) == name]
    assert len(found) == 1, f"{name}: {len(found)} top-level definitions"
    return found[0]


def _digest(node: ast.AST) -> str:
    return hashlib.sha256(ast.dump(node).encode("utf-8")).hexdigest()


def _at_base(path: str) -> bytes:
    result = subprocess.run(
        ["git", "-C", str(ROOT), "show", f"{BASE}:{path}"],
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr.decode("utf-8", "replace")
    return result.stdout


def test_golden_digests_need_the_generating_python() -> None:
    assert sys.version_info[:2] == GOLDEN_PYTHON, (
        f"ast.dump digests were generated on Python {GOLDEN_PYTHON}; running "
        f"{sys.version_info[:2]} cannot compare them"
    )


@pytest.mark.parametrize("name", sorted(MOVES))
def test_moved_definition_is_ast_identical_to_base(name: str) -> None:
    _old, new = MOVES[name]
    assert _digest(_definition((ROOT / new).read_bytes(), name)) == GOLDEN[name]


@pytest.mark.parametrize("name", sorted(MOVES))
def test_golden_digest_is_the_base_definition(name: str) -> None:
    old, _new = MOVES[name]
    assert _digest(_definition(_at_base(old), name)) == GOLDEN[name]


def test_golden_digest_detects_a_changed_body() -> None:
    source = (ROOT / "quantlab/scoring_io.py").read_text(encoding="utf-8")
    changed = source.replace('"merge_events",', '"merge_event",')
    assert changed != source
    assert _digest(_definition(changed, "_ARC_MATCH")) != GOLDEN["_ARC_MATCH"]


def _scoring_imports(module: ast.Module) -> list[ast.ImportFrom]:
    return [
        node
        for node in module.body
        if isinstance(node, ast.ImportFrom) and node.module == "quantlab.scoring_io"
    ]


def test_run_py_changed_only_by_the_move() -> None:
    old = ast.parse(_at_base("quantlab/run.py"))
    new = ast.parse((ROOT / "quantlab/run.py").read_bytes())
    imports = _scoring_imports(new)
    aliases = [alias for node in imports for alias in node.names]
    assert sorted(alias.name for alias in aliases) == sorted(SCORING_NAMES)
    # Explicit re-export: strict mypy needs ``name as name`` for importers of ``quantlab.run``.
    assert all(alias.asname == alias.name for alias in aliases)
    kept_old = [node for node in old.body if _name(node) not in SCORING_NAMES]
    kept_new = [node for node in new.body if node not in imports]
    assert [ast.dump(node) for node in kept_new] == [ast.dump(node) for node in kept_old]


def test_run_reexports_the_moved_objects() -> None:
    from quantlab import run, scoring_io

    for name in SCORING_NAMES:
        assert getattr(run, name) is getattr(scoring_io, name), name


def test_scoring_io_imports_only_the_listed_names() -> None:
    module = ast.parse((ROOT / "quantlab/scoring_io.py").read_bytes())
    top = {
        (node.module, alias.name)
        for node in module.body
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
    }
    assert not [node for node in module.body if isinstance(node, ast.Import)]
    assert top == {
        ("pathlib", "Path"),
        ("typing", "NoReturn"),
        ("typing", "cast"),
        ("quantlab", "ErrorCode"),
        ("quantlab", "ErrorSection"),
        ("quantlab", "PilotError"),
        ("quantlab.evaluate", "Tokenizer"),
    }
    local = {
        function.name: [
            ast.dump(node)
            for node in ast.walk(function)
            if isinstance(node, ast.Import | ast.ImportFrom)
        ]
        for function in module.body
        if isinstance(function, ast.FunctionDef)
    }
    assert local["_dataset_rows"] == [
        ast.dump(ast.Import(names=[ast.alias(name="pyarrow.parquet", asname="parquet")]))
    ]
    assert local["_local_tokenizer"] == [
        ast.dump(ast.ImportFrom(module="transformers", names=[ast.alias(name="AutoTokenizer")],
                                level=0))
    ]
    assert all(not imports for name, imports in local.items()
               if name not in ("_dataset_rows", "_local_tokenizer"))


# A fresh interpreter in which any import of quantlab.run raises.
BLOCKED = """
import importlib.abc
import sys

class BlockRun(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "quantlab.run" or fullname.startswith("quantlab.run."):
            raise ImportError("quantlab.run is blocked")
        return None

sys.meta_path.insert(0, BlockRun())
"""

IMPORT_ONLY = BLOCKED + """
import json
import quantlab.scoring_io
loaded = "quantlab.run" in sys.modules
try:
    import quantlab.run
except ImportError as error:
    blocked = str(error)
else:
    blocked = None
print(json.dumps({"run_loaded": loaded, "blocked": blocked}))
"""

CALLS = BLOCKED + """
import json
from pathlib import Path

from quantlab import ErrorCode, ErrorSection, PilotError
from quantlab.scoring_io import (
    _ARC_MATCH,
    _WIKI_MATCH,
    _dataset_rows,
    _local_tokenizer,
    match_scored_inputs,
)

root = Path(sys.argv[1])
out = {}
rows, items = _dataset_rows(root / "wiki.parquet", root / "arc.parquet")
out["rows"], out["items"] = rows, items
try:
    _dataset_rows(root / "bad-wiki.parquet", root / "arc.parquet")
except PilotError as error:
    out["bad_wiki"] = [error.code.value, error.section.value]
tokenizer = _local_tokenizer(root / "tokenizer")
out["ids"] = tokenizer.encode("alpha beta gamma", add_special_tokens=False)
wiki = {field: "wiki-" + field for field in _WIKI_MATCH}
arc = {field: "arc-" + field for field in _ARC_MATCH}
audits = {"wikitext": dict(wiki, extra="ignored"), "arc": dict(arc)}
match_scored_inputs(wiki, arc, audits)
match_scored_inputs(None, None, audits)
try:
    match_scored_inputs(dict(wiki, token_sha256="c" * 64), arc, audits)
except PilotError as error:
    out["mismatch"] = [error.code.value, error.section.value]
try:
    match_scored_inputs(wiki, {k: v for k, v in arc.items() if k != "merge_events"}, audits)
except PilotError as error:
    out["missing"] = [error.code.value, error.section.value]
out["run_loaded"] = "quantlab.run" in sys.modules
print(json.dumps(out))
"""


def _child(program: str, *args: str) -> dict[str, object]:
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1")
    result = subprocess.run(
        [sys.executable, "-B", "-c", program, *args],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return json.loads(result.stdout.strip().splitlines()[-1])  # type: ignore[no-any-return]


DENSE_IMPORTS = """
import json
import sys

import quantlab.dense_imports as dense

out = {"after_import": sorted(n for n in sys.modules if n.split(".")[0] == "transformers")}
dense.dense_transformers_imports()
from transformers.utils import import_utils

out["hqq_available"] = import_utils._hqq_available
out["cache_utils_after_call"] = "transformers.cache_utils" in sys.modules
import quantlab.load  # control: this module loads transformers.cache_utils at import

out["cache_utils_after_load"] = "transformers.cache_utils" in sys.modules
print(json.dumps(out))
"""


def test_dense_imports_module_loads_no_transformers() -> None:
    module = ast.parse((ROOT / "quantlab/dense_imports.py").read_bytes())
    top = [node for node in module.body if isinstance(node, ast.Import | ast.ImportFrom)]
    assert all(
        (alias.name if isinstance(node, ast.Import) else str(node.module)).split(".")[0]
        in sys.stdlib_module_names
        for node in top
        for alias in node.names
    )
    observed = _child(DENSE_IMPORTS)
    assert observed["after_import"] == []
    assert observed["hqq_available"] is False
    assert observed["cache_utils_after_call"] is False
    assert observed["cache_utils_after_load"] is True


def test_scoring_io_imports_with_quantlab_run_blocked() -> None:
    observed = _child(IMPORT_ONLY)
    assert observed["run_loaded"] is False
    # Control: the blocker is live, so a hidden import of quantlab.run would have failed.
    assert observed["blocked"] == "quantlab.run is blocked"


def _inputs(root: Path) -> None:
    import pyarrow as pa  # type: ignore[import-untyped]
    import pyarrow.parquet as pq  # type: ignore[import-untyped]
    from tokenizers import (  # type: ignore[import-untyped]
        Tokenizer,
        models,
        pre_tokenizers,
    )

    pq.write_table(pa.Table.from_pylist([{"text": "first"}, {"text": " second"}]),
                   root / "wiki.parquet")
    pq.write_table(pa.Table.from_pylist([{"text": 3}]), root / "bad-wiki.parquet")
    pq.write_table(pa.Table.from_pylist([{"id": "item-1", "answerKey": "A"}]),
                   root / "arc.parquet")
    tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0, "alpha": 1, "beta": 2}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    (root / "tokenizer").mkdir()
    tokenizer.save(str(root / "tokenizer/tokenizer.json"))
    (root / "tokenizer/tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "PreTrainedTokenizerFast", "unk_token": "[UNK]"}),
        encoding="utf-8",
    )


def test_moved_helpers_work_with_quantlab_run_blocked(tmp_path: Path) -> None:
    _inputs(tmp_path)
    observed = _child(CALLS, str(tmp_path))
    assert observed["rows"] == ["first", " second"]
    assert observed["items"] == [{"id": "item-1", "answerKey": "A"}]
    assert observed["bad_wiki"] == ["PROTOCOL_INVALID", "wikitext"]
    assert observed["ids"] == [1, 2, 0]
    assert observed["mismatch"] == ["FREEZE_MISMATCH", "audit"]
    assert observed["missing"] == ["FREEZE_MISMATCH", "audit"]
    assert observed["run_loaded"] is False
