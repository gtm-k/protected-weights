"""``cloudrun.inputs``: dataset pins, split-only paths, pin checks around row reads, model pins.

The builders here (a tiny real Qwen3 snapshot with its pins, a byte-level BOS-adding tokenizer,
synthetic parquet datasets with their pins) are shared with ``test_score.py``. Tests that read
the real local inputs find them through ``QUANTLAB_ARTIFACTS_ROOT`` (default ``<repo>/artifacts``)
and skip only when it is absent. These tests never open a sealed test file; the final-mode tests
in ``test_score.py`` do. Every refusal asserts the exception type and its message or code.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import pytest
import torch

from cloudrun import inputs
from quantlab.hf32_contract import (
    QWEN3_06B,
    QWEN3_32B,
    Check,
    ErrorCode,
    HF32Error,
    Profile,
    canonical_json,
)
from quantlab.hf32_source import file_digests

REPO = Path(__file__).resolve().parents[2]
ARTIFACTS = Path(os.environ.get("QUANTLAB_ARTIFACTS_ROOT") or REPO / "artifacts")
PROJECT = ARTIFACTS.parent
needs_artifacts = pytest.mark.usefixtures("require_artifacts")

# The plan's pins (PLAN.md P5, configs/dataset-pins.json).
PLAN_PINS = {
    "wikitext": (
        "Salesforce/wikitext",
        "wikitext-2-raw-v1",
        "b08601e04326c79dfdd32d625aee71d232d685c3",
        "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91",
    ),
    "arc": (
        "allenai/ai2_arc",
        "ARC-Easy",
        "210d026faf9955653af8916fad021475a3f00453",
        "4160597d618ae851c7eb04e281574f3f654776216ac6b6641588d64527b47177",
    ),
}
TINY_REVISION = "1" * 40
TINY_VOCAB = 272  # 256 byte tokens + <bos> + spare rows


# --------------------------------------------------------------------------- builders


def write_byte_tokenizer(directory: Path) -> None:
    """A byte-level fast tokenizer (no merges) that adds ``<bos>`` when special tokens are on."""
    from tokenizers import (  # type: ignore[import-untyped]  # No stubs in the pinned stack.
        Tokenizer,
        decoders,
        models,
        pre_tokenizers,
        processors,
    )
    from transformers import PreTrainedTokenizerFast

    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    vocab = {char: index for index, char in enumerate(alphabet)}
    vocab["<bos>"] = len(vocab)
    core = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    core.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    core.decoder = decoders.ByteLevel()
    core.post_processor = processors.TemplateProcessing(
        single="<bos> $A", special_tokens=[("<bos>", vocab["<bos>"])]
    )
    # Transformers exposes this constructor without type annotations.
    fast = PreTrainedTokenizerFast(  # type: ignore[no-untyped-call]
        tokenizer_object=core, bos_token="<bos>"
    )
    fast.save_pretrained(str(directory))


@dataclass(frozen=True)
class TinyModel:
    model_dir: Path
    profile: Profile
    pins_path: Path
    state: dict[str, torch.Tensor]
    anchor: str


def tiny_profile(pins_sha256: str, *, tied: bool = True) -> Profile:
    """A test-only profile (never in ``PROFILES``) whose Qwen3 layout is one small layer."""
    return Profile(
        name="test-tiny-qwen3",
        model_id="test/tiny-qwen3",
        revision=TINY_REVISION,
        pins_file="tiny-pins.json",
        pins_sha256=pins_sha256,
        shard_count=1,
        single_file="model.safetensors",
        tie_word_embeddings=tied,
        num_hidden_layers=1,
        hidden_size=128,
        intermediate_size=128,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=128,
        vocab_size=TINY_VOCAB,
    )


def write_snapshot(
    model_dir: Path, state: Mapping[str, torch.Tensor], *, model_id: str, revision: str
) -> tuple[Path, str]:
    """Write ``model.safetensors`` and canonical pins beside ``model_dir``; return (pins, sha)."""
    from safetensors.torch import save_file

    save_file(
        {name: state[name].detach().contiguous().clone() for name in sorted(state)},
        str(model_dir / "model.safetensors"),
        metadata={"format": "pt"},
    )
    files = []
    for path in sorted(model_dir.iterdir(), key=lambda item: item.name.encode("utf-8")):
        size, sha, oid = file_digests(path)
        files.append({"path": path.name, "nbytes": size, "sha256": sha, "git_blob_oid": oid})
    config_raw = (model_dir / "config.json").read_bytes()
    pins = {
        "schema_version": 1,
        "model_id": model_id,
        "revision": revision,
        "config": json.loads(config_raw),
        "config_sha256": hashlib.sha256(config_raw).hexdigest(),
        "files": files,
        "single_file": "model.safetensors",
        "total_tensor_bytes": sum(2 * value.numel() for value in state.values()),
    }
    raw = canonical_json(pins)
    pins_path = model_dir.parent / f"{model_dir.name}-pins.json"
    pins_path.write_bytes(raw)
    return pins_path, hashlib.sha256(raw).hexdigest()


def write_tiny_qwen3(root: Path, *, tied: bool = True, seed: int = 431) -> TinyModel:
    """A genuine one-layer BF16 Qwen3 snapshot with the byte tokenizer and its pins."""
    from transformers import AutoModelForCausalLM, Qwen3Config

    from quantlab import state_digest

    model_dir = root / "tiny-qwen3"
    model_dir.mkdir(parents=True)
    # Transformers exposes Qwen3Config without typed constructor annotations.
    config = Qwen3Config(  # type: ignore[no-untyped-call]
        vocab_size=TINY_VOCAB,
        hidden_size=128,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=128,
        max_position_embeddings=4096,
        tie_word_embeddings=tied,
        attention_dropout=0.0,
    )
    config.save_pretrained(str(model_dir))
    write_byte_tokenizer(model_dir)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = cast(
            torch.nn.Module,
            AutoModelForCausalLM.from_config(  # type: ignore[no-untyped-call]
                config, torch_dtype=torch.bfloat16, attn_implementation="eager"
            ),
        )
    state = {name: value.detach().clone() for name, value in model.state_dict().items()}
    del model
    pins_path, pins_sha256 = write_snapshot(
        model_dir, state, model_id="test/tiny-qwen3", revision=TINY_REVISION
    )
    return TinyModel(
        model_dir=model_dir,
        profile=tiny_profile(pins_sha256, tied=tied),
        pins_path=pins_path,
        state=state,
        anchor=state_digest(state),
    )


def wikitext_rows(split: str) -> list[str]:
    words = "the quick brown fox jumps over a lazy dog near é river".split()
    rows = ["", f" = {split.title()} heading = ", ""]
    for index in range(24):
        rows.append(" " + " ".join(words[(index + k) % len(words)] for k in range(9)) + " .")
        rows.append("" if index % 5 else f" = = Part {index} = = ")
    return rows


def arc_items(split: str, count: int = 6) -> list[dict[str, object]]:
    items: list[dict[str, object]] = []
    for index in range(count):
        width = 3 + index % 3
        labels = [chr(ord("A") + k) for k in range(width)]
        items.append(
            {
                "id": f"{split}-{index:03d}",
                "question": f"Which choice {index} fits the {split} question?",
                "choices": {
                    "text": [f"option {k} for {index}" + " é" * (k % 2) for k in range(width)],
                    "label": labels,
                },
                "answerKey": labels[index % width],
            }
        )
    return items


def write_parquet(path: Path, rows: list[dict[str, object]]) -> None:
    import pyarrow as pa  # type: ignore[import-untyped]
    import pyarrow.parquet as parquet  # type: ignore[import-untyped]

    path.parent.mkdir(parents=True, exist_ok=True)
    parquet.write_table(pa.Table.from_pylist(rows), str(path))


@dataclass(frozen=True)
class Datasets:
    roots: dict[str, Path]
    layout: str
    pins_path: Path
    pins_sha256: str
    files: dict[tuple[str, str], Path]


def write_datasets(root: Path, *, layout: str = "local", splits: tuple[str, ...] = inputs.SPLITS,
                   arc_count: int = 6) -> Datasets:
    """Synthetic WikiText and ARC parquet files for ``splits`` and pins naming every split.

    ``local`` puts both datasets under one project root at ``inputs.LOCAL_PATHS``; ``hub`` gives
    each dataset its own root with the files at their repository paths. A split left out of
    ``splits`` is pinned but never written, so any read of it fails.
    """
    roots = (
        {name: root for name in inputs.DATASETS}
        if layout == "local"
        else {name: root / name for name in inputs.DATASETS}
    )
    datasets: dict[str, object] = {}
    files: dict[tuple[str, str], Path] = {}
    for name in inputs.DATASETS:
        repository, config, revision, _ = PLAN_PINS[name]
        pinned: dict[str, object] = {}
        for split in inputs.SPLITS:
            repo_path = f"{config}/{split}-00000-of-00001.parquet"
            relative = repo_path if layout == "hub" else inputs.LOCAL_PATHS[(name, split)]
            path = roots[name] / relative
            content: list[dict[str, object]] = (
                [{"text": row} for row in wikitext_rows(split)]
                if name == "wikitext"
                else arc_items(split, arc_count)
            )
            write_parquet(path, content)
            raw = path.read_bytes()
            if split not in splits:
                path.unlink()
            files[(name, split)] = path
            pinned[split] = {
                "path": repo_path,
                "nbytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
                "git_blob_oid": hashlib.sha1(b"blob %d\0" % len(raw) + raw).hexdigest(),
            }
        datasets[name] = {
            "repository": repository,
            "config": config,
            "revision": revision,
            "splits": pinned,
        }
    raw_pins = canonical_json({"schema_version": 1, "datasets": datasets})
    pins_path = root / "dataset-pins.json"
    pins_path.write_bytes(raw_pins)
    return Datasets(roots, layout, pins_path, hashlib.sha256(raw_pins).hexdigest(), files)


# --------------------------------------------------------------------------- committed pins


def test_committed_pins_hash_to_the_pinned_constant_and_hold_the_plan_values() -> None:
    raw = inputs.DATASET_PINS_PATH.read_bytes()
    assert inputs.DATASET_PINS_PATH == REPO / "configs" / "dataset-pins.json"
    assert hashlib.sha256(raw).hexdigest() == inputs.DATASET_PINS_SHA256
    assert raw == canonical_json(json.loads(raw))
    pins = inputs.load_dataset_pins()
    datasets = cast(dict[str, dict[str, object]], pins["datasets"])
    for name, (repository, config, revision, test_sha) in PLAN_PINS.items():
        entry = datasets[name]
        assert (entry["repository"], entry["config"], entry["revision"]) == (
            repository,
            config,
            revision,
        )
        splits = cast(dict[str, dict[str, object]], entry["splits"])
        assert splits["test"]["sha256"] == test_sha
        for split in inputs.SPLITS:
            assert splits[split]["path"] == f"{config}/{split}-00000-of-00001.parquet"


def test_committed_pins_agree_with_the_hf32_datasets_block() -> None:
    hf32 = json.loads((REPO / "configs" / "hf32-input-pins.json").read_bytes())
    archived = {
        row["path"]: row for key in ("wiki", "arc") for row in hf32["datasets"][key]["files"]
    }
    pins = inputs.load_dataset_pins()
    datasets = cast(dict[str, dict[str, dict[str, dict[str, object]]]], pins["datasets"])
    compared = 0
    for name in inputs.DATASETS:
        for split in inputs.SPLITS:
            row = datasets[name]["splits"][split]
            assert archived[row["path"]] == row
            compared += 1
    assert compared == 4


@pytest.mark.requires_real
@needs_artifacts
@pytest.mark.parametrize("name", inputs.DATASETS)
def test_validation_pins_equal_the_local_validation_files(name: str) -> None:
    pins = inputs.load_dataset_pins()
    files = inputs.dataset_files(pins, {key: PROJECT for key in inputs.DATASETS}, "local",
                                 "validation")
    raw = files[name].path.read_bytes()
    assert files[name].path == PROJECT / "artifacts" / "data" / name / "validation.parquet"
    assert (len(raw), hashlib.sha256(raw).hexdigest()) == (files[name].nbytes, files[name].sha256)
    inputs.verify_dataset_file(files[name])


def test_pins_with_a_changed_revision_are_refused(tmp_path: Path) -> None:
    pins = json.loads(inputs.DATASET_PINS_PATH.read_bytes())
    pins["datasets"]["wikitext"]["revision"] = "0" * 40
    changed = tmp_path / "dataset-pins.json"
    changed.write_bytes(canonical_json(pins))
    with pytest.raises(inputs.InputRefused, match="dataset pins: SHA-256 differs from the pinned") as failure:
        inputs.load_dataset_pins(changed)
    assert failure.value.refusal_id == "input-dataset-hash"


def test_pins_with_a_changed_dataset_hash_are_refused(tmp_path: Path) -> None:
    pins = json.loads(inputs.DATASET_PINS_PATH.read_bytes())
    pins["datasets"]["arc"]["splits"]["test"]["sha256"] = "0" * 64
    changed = tmp_path / "dataset-pins.json"
    changed.write_bytes(canonical_json(pins))
    with pytest.raises(inputs.InputRefused, match="dataset pins: SHA-256 differs from the pinned"):
        inputs.load_dataset_pins(changed)


@pytest.mark.parametrize(
    "change",
    ["missing_split", "extra_dataset", "bad_revision", "absolute_path", "schema_version"],
)
def test_malformed_pins_are_refused_even_under_their_own_hash(tmp_path: Path, change: str) -> None:
    pins = json.loads(inputs.DATASET_PINS_PATH.read_bytes())
    if change == "missing_split":
        del pins["datasets"]["arc"]["splits"]["validation"]
    elif change == "extra_dataset":
        pins["datasets"]["squad"] = pins["datasets"]["arc"]
    elif change == "bad_revision":
        pins["datasets"]["arc"]["revision"] = "main"
    elif change == "absolute_path":
        pins["datasets"]["arc"]["splits"]["test"]["path"] = "/" + "data/test.parquet"
    else:
        pins["schema_version"] = 2
    raw = canonical_json(pins)
    path = tmp_path / "pins.json"
    path.write_bytes(raw)
    sha = hashlib.sha256(raw).hexdigest()
    if change == "schema_version":
        with pytest.raises(inputs.InputRefused, match="unknown schema_version"):
            inputs.load_dataset_pins(path, sha)
    else:
        with pytest.raises(HF32Error) as failure:
            inputs.load_dataset_pins(path, sha)
        assert (failure.value.code, failure.value.check) == (ErrorCode.INTEGRITY, Check.SCHEMA)


# --------------------------------------------------------------------------- dataset paths


@pytest.mark.parametrize("layout", inputs.LAYOUTS)
@pytest.mark.parametrize("split", inputs.SPLITS)
def test_dataset_files_build_paths_for_one_split_only(layout: str, split: str) -> None:
    pins = inputs.load_dataset_pins()
    roots = {"wikitext": Path("wiki-root"), "arc": Path("arc-root")}
    files = inputs.dataset_files(pins, roots, layout, split)
    assert set(files) == set(inputs.DATASETS)
    for name, file in files.items():
        assert (file.dataset, file.split) == (name, split)
        config = PLAN_PINS[name][1]
        expected = (
            f"{config}/{split}-00000-of-00001.parquet"
            if layout == "hub"
            else inputs.LOCAL_PATHS[(name, split)]
        )
        assert file.path == roots[name] / expected
    other = "test" if split == "validation" else "validation"
    other_paths = {str(path) for path in inputs.LOCAL_PATHS.values() if other in path} | {
        f"{PLAN_PINS[name][1]}/{other}-00000-of-00001.parquet" for name in inputs.DATASETS
    }
    assert not any(file.path.as_posix().endswith(tuple(other_paths)) for file in files.values())


def test_local_test_paths_are_the_sealed_copies() -> None:
    assert inputs.LOCAL_PATHS[("wikitext", "test")] == (
        ".review/four-version-pilot/sealed-inputs/wikitext.bin"
    )
    assert inputs.LOCAL_PATHS[("arc", "test")] == ".review/four-version-pilot/sealed-inputs/arc.bin"


@pytest.mark.parametrize(
    ("layout", "split", "roots", "message"),
    [
        ("mirror", "validation", ("wikitext", "arc"), "unknown data layout 'mirror'"),
        ("hub", "train", ("wikitext", "arc"), "unknown split 'train'"),
        ("hub", "test", ("wikitext",), "data roots must name exactly: wikitext, arc"),
    ],
)
def test_dataset_files_refuse_unknown_requests(
    layout: str, split: str, roots: tuple[str, ...], message: str
) -> None:
    pins = inputs.load_dataset_pins()
    with pytest.raises(inputs.InputRefused, match=message):
        inputs.dataset_files(pins, {name: Path(name) for name in roots}, layout, split)


# --------------------------------------------------------------------------- row reads


@pytest.mark.parametrize("layout", inputs.LAYOUTS)
def test_read_rows_returns_the_pinned_split(tmp_path: Path, layout: str) -> None:
    data = write_datasets(tmp_path / "data", layout=layout)
    pins = inputs.load_dataset_pins(data.pins_path, data.pins_sha256)
    for split in inputs.SPLITS:
        rows, items = inputs.read_rows(inputs.dataset_files(pins, data.roots, layout, split),
                                      mode="dev" if split == "validation" else "final")
        assert rows == wikitext_rows(split)
        assert [item["id"] for item in items] == [item["id"] for item in arc_items(split)]


def test_wrong_dataset_hash_is_refused_before_any_row_is_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = write_datasets(tmp_path / "data")
    pins = inputs.load_dataset_pins(data.pins_path, data.pins_sha256)
    target = data.files[("arc", "validation")]
    raw = bytearray(target.read_bytes())
    raw[len(raw) // 2] ^= 0x01  # Same size, one bit changed.
    target.write_bytes(bytes(raw))
    reads: list[object] = []
    import quantlab.scoring_io as scoring_io

    monkeypatch.setattr(scoring_io, "_dataset_rows", lambda *args: reads.append(args))
    files = inputs.dataset_files(pins, data.roots, "local", "validation")
    with pytest.raises(inputs.InputRefused, match="arc validation: bytes differ from the pin"):
        inputs.read_rows(files)
    assert reads == []


def test_wrong_dataset_size_is_refused(tmp_path: Path) -> None:
    data = write_datasets(tmp_path / "data")
    pins = inputs.load_dataset_pins(data.pins_path, data.pins_sha256)
    target = data.files[("wikitext", "validation")]
    target.write_bytes(target.read_bytes() + b"\0")
    with pytest.raises(inputs.InputRefused, match="wikitext validation: bytes differ from the pin"):
        inputs.read_rows(inputs.dataset_files(pins, data.roots, "local", "validation"))


def test_a_file_changed_during_the_read_is_refused_after_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = write_datasets(tmp_path / "data")
    pins = inputs.load_dataset_pins(data.pins_path, data.pins_sha256)
    import quantlab.scoring_io as scoring_io

    real = scoring_io._dataset_rows
    target = data.files[("wikitext", "validation")]

    def read_then_change(wiki: Path, arc: Path) -> tuple[list[str], list[dict[str, object]]]:
        result = real(wiki, arc)
        raw = bytearray(target.read_bytes())
        raw[-20] ^= 0x01
        target.write_bytes(bytes(raw))
        return result

    monkeypatch.setattr(scoring_io, "_dataset_rows", read_then_change)
    with pytest.raises(inputs.InputRefused, match="wikitext validation: bytes differ from the pin"):
        inputs.read_rows(inputs.dataset_files(pins, data.roots, "local", "validation"))


def test_a_missing_dataset_file_is_refused(tmp_path: Path) -> None:
    data = write_datasets(tmp_path / "data", splits=("validation",))
    pins = inputs.load_dataset_pins(data.pins_path, data.pins_sha256)
    with pytest.raises(HF32Error) as failure:
        inputs.read_rows(inputs.dataset_files(pins, data.roots, "local", "test"), mode="final")
    assert failure.value.check == Check.SOURCE_FILE


def test_a_linked_dataset_file_is_refused(tmp_path: Path) -> None:
    data = write_datasets(tmp_path / "data")
    pins = inputs.load_dataset_pins(data.pins_path, data.pins_sha256)
    target = data.files[("arc", "validation")]
    moved = target.with_name("real.parquet")
    target.rename(moved)
    try:
        target.symlink_to(moved)
    except OSError:
        pytest.skip("this account cannot create symbolic links")
    with pytest.raises(HF32Error) as failure:
        inputs.read_rows(inputs.dataset_files(pins, data.roots, "local", "validation"))
    assert failure.value.check == Check.SOURCE_FILE


def test_read_rows_refuses_mixed_splits(tmp_path: Path) -> None:
    data = write_datasets(tmp_path / "data")
    pins = inputs.load_dataset_pins(data.pins_path, data.pins_sha256)
    files = {
        "wikitext": inputs.dataset_files(pins, data.roots, "local", "validation")["wikitext"],
        "arc": inputs.dataset_files(pins, data.roots, "local", "test")["arc"],
    }
    with pytest.raises(inputs.InputRefused, match="read_rows needs one split of every dataset"):
        inputs.read_rows(files)


# --------------------------------------------------------------------------- model pins


def test_resolve_model_audits_the_tiny_snapshot(tmp_path: Path) -> None:
    tiny = write_tiny_qwen3(tmp_path)
    resolved = inputs.resolve_model(tiny.model_dir, tiny.profile, tiny.pins_path)
    assert resolved.source.state_anchor == tiny.anchor
    assert resolved.source.revision == TINY_REVISION
    assert [tensor.name for tensor in resolved.source.tensors] == list(tiny.profile.tensor_specs())
    pins = json.loads(tiny.pins_path.read_bytes())
    assert resolved.config_sha256 == pins["config_sha256"]


def test_resolve_model_refuses_a_wrong_revision(tmp_path: Path) -> None:
    tiny = write_tiny_qwen3(tmp_path)
    profile = tiny_profile(tiny.profile.pins_sha256)
    import dataclasses

    wrong = dataclasses.replace(profile, revision="2" * 40)
    with pytest.raises(HF32Error) as failure:
        inputs.resolve_model(tiny.model_dir, wrong, tiny.pins_path)
    assert (failure.value.code, failure.value.check) == (ErrorCode.CONFIG, Check.SOURCE_CONFIG)
    assert getattr(failure.value, "refusal_id", None) == "input-model-revision"


def test_resolve_model_refuses_changed_pins(tmp_path: Path) -> None:
    tiny = write_tiny_qwen3(tmp_path)
    pins = json.loads(tiny.pins_path.read_bytes())
    pins["revision"] = "2" * 40
    tiny.pins_path.write_bytes(canonical_json(pins))
    with pytest.raises(HF32Error) as failure:
        inputs.resolve_model(tiny.model_dir, tiny.profile, tiny.pins_path)
    assert (failure.value.code, failure.value.check) == (
        ErrorCode.FREEZE_MISMATCH,
        Check.SOURCE_CONFIG,
    )


def test_resolve_model_refuses_a_changed_weight_byte(tmp_path: Path) -> None:
    tiny = write_tiny_qwen3(tmp_path)
    weights = tiny.model_dir / "model.safetensors"
    raw = bytearray(weights.read_bytes())
    raw[-3] ^= 0x01
    weights.write_bytes(bytes(raw))
    with pytest.raises(HF32Error) as failure:
        inputs.resolve_model(tiny.model_dir, tiny.profile, tiny.pins_path)
    assert (failure.value.check, failure.value.shard_id) == (Check.SOURCE_FILE, "model.safetensors")


def test_model_assets_are_audited_without_reading_weights(tmp_path: Path) -> None:
    tiny = write_tiny_qwen3(tmp_path)
    weights = tiny.model_dir / "model.safetensors"
    weights.write_bytes(b"not read")
    pins = json.loads(tiny.pins_path.read_bytes())
    assert inputs.verify_model_assets(tiny.model_dir, tiny.profile, tiny.pins_path) == (
        pins["config_sha256"]
    )


@pytest.mark.parametrize("name", ["tokenizer.json", "config.json"])
def test_model_assets_refuse_a_changed_asset(tmp_path: Path, name: str) -> None:
    tiny = write_tiny_qwen3(tmp_path)
    path = tiny.model_dir / name
    path.write_bytes(path.read_bytes().replace(b"{", b"{ ", 1))
    with pytest.raises(HF32Error) as failure:
        inputs.verify_model_assets(tiny.model_dir, tiny.profile, tiny.pins_path)
    assert (failure.value.check, failure.value.shard_id) == (Check.SOURCE_FILE, name)


@pytest.mark.parametrize("profile", [QWEN3_06B, QWEN3_32B], ids=lambda item: item.name)
def test_committed_model_pins_name_config_and_tokenizer_assets(profile: Profile) -> None:
    from quantlab.hf32_source import load_input_pins

    pins = load_input_pins(profile)
    assets = {
        cast(str, row["path"])
        for row in cast(list[dict[str, object]], pins["files"])
        if not cast(str, row["path"]).endswith(inputs.WEIGHT_SUFFIX)
    }
    assert {"config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json"} <= assets
    assert "merges.txt" in assets


@pytest.mark.requires_real
@needs_artifacts
def test_real_06b_assets_verify_against_the_committed_pins() -> None:
    pins = json.loads((REPO / "configs" / "q06b-input-pins.json").read_bytes())
    assert inputs.verify_model_assets(ARTIFACTS / "original", QWEN3_06B) == pins["config_sha256"]


def test_read_rows_refuses_test_split_in_dev_before_open(tmp_path: Path,
                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    data = write_datasets(tmp_path / "data")
    pins = inputs.load_dataset_pins(data.pins_path, data.pins_sha256)
    files = inputs.dataset_files(pins, data.roots, data.layout, "test")
    monkeypatch.setattr(inputs, "verify_dataset_file", lambda file: pytest.fail("opened test split"))
    with pytest.raises(inputs.InputRefused, match="split does not match mode"):
        inputs.read_rows(files, mode="dev")


def test_missing_artifacts_fixture_fails_under_gate(tmp_path: Path,
                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    import tests.cloudrun.test_inputs as module
    from tests.cloudrun import conftest
    monkeypatch.setattr(module, "ARTIFACTS", tmp_path / "absent")
    monkeypatch.setattr(conftest._state, "enabled", True)
    try:
        with pytest.raises(pytest.fail.Exception, match="gate run requires the artifacts root"):
            conftest.require_artifacts._get_wrapped_function()()
    except pytest.skip.Exception as error:
        raise AssertionError("missing artifacts must fail the gate") from error


@pytest.mark.parametrize("fault,refusal", [("mode", "input-mode"), ("split", "input-split"),
                                          ("counts", "input-counts")])
def test_input_requests_have_specific_identity(tmp_path: Path, fault: str, refusal: str) -> None:
    data = write_datasets(tmp_path / "data")
    pins = inputs.load_dataset_pins(data.pins_path, data.pins_sha256)
    files = inputs.dataset_files(pins, data.roots, data.layout, "test")
    if fault == "counts":
        files.pop("arc")
    with pytest.raises(inputs.InputRefused) as caught:
        inputs.read_rows(files, mode="unknown" if fault == "mode" else "dev")
    assert caught.value.refusal_id == refusal


def test_input_default_refusal_identity() -> None:
    assert inputs.InputRefused.refusal_id == "input-refused"
    assert inputs.InputRefused("planted").refusal_id == "input-refused"


def test_dataset_roots_count_has_specific_identity() -> None:
    pins = inputs.load_dataset_pins()
    with pytest.raises(inputs.InputRefused) as caught:
        inputs.dataset_files(pins, {"wikitext": Path("unused")}, "hub", "validation")
    assert caught.value.refusal_id == "input-counts"
