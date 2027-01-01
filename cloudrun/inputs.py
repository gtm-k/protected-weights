"""Pinned scoring inputs for ``python -m cloudrun score`` (PLAN.md P5).

Model: ``resolve_model`` audits the profile's pinned snapshot with
``hf32_source.build_source_manifest``: every pinned file is hashed, and every weight file (each
32B shard) is read through ``hf32_source``'s authenticated reader. ``verify_model_assets`` audits
the pinned non-weight files (config and tokenizer) that every arm reads.

Datasets: ``configs/dataset-pins.json`` (its SHA-256 is pinned here) names each dataset's
repository, revision and, per split, the repository path, size and SHA-256. The mode chooses one
split, and ``dataset_files`` builds paths for that split only, so the dev path never builds a
test-file path. Two layouts place the pinned files: ``hub`` (a mounted dataset repository, one
root per dataset, files at their repository paths) and ``local`` (one project root, files where
``scripts/prepare_inputs.py`` stored them; the test files are the sealed ``.bin`` copies).
``read_rows`` checks each file against its pin before and after ``quantlab.scoring_io`` reads
the rows. Every path enters by argument; the committed pins file is found beside the package.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, cast

from quantlab.hf32_contract import (
    Check,
    ErrorCode,
    HF32Error,
    Profile,
    digest,
    object_fields,
    read_json,
    relative_path,
    uint,
)
from quantlab.hf32_source import (
    SourceManifest,
    audit_pinned_files,
    build_source_manifest,
    checked_regular_file,
    file_digests,
    load_input_pins,
)

if TYPE_CHECKING:
    from quantlab.scoring_io import Record

DATASET_PINS_PATH = Path(__file__).resolve().parents[1] / "configs" / "dataset-pins.json"
DATASET_PINS_SHA256 = "416142c84e467d2c55c4df7c3fbd2ecab19de192b8e2ebee5099cee8e5af2166"
MAX_DATASET_PINS_BYTES = 64 * 1024
DATASETS = ("wikitext", "arc")
SPLITS = ("validation", "test")
MODE_SPLITS = {"dev": "validation", "final": "test"}
LAYOUTS = ("hub", "local")
# Where scripts/prepare_inputs.py stored the pinned files, relative to the project root.
LOCAL_PATHS: Mapping[tuple[str, str], str] = {
    ("wikitext", "validation"): "artifacts/data/wikitext/validation.parquet",
    ("wikitext", "test"): ".review/four-version-pilot/sealed-inputs/wikitext.bin",
    ("arc", "validation"): "artifacts/data/arc/validation.parquet",
    ("arc", "test"): ".review/four-version-pilot/sealed-inputs/arc.bin",
}
WEIGHT_SUFFIX = ".safetensors"


class InputRefused(Exception):
    """A scoring input is not the pinned one, or the request names no valid input."""

    refusal_id = "input-refused"

    def __init__(self, message: str, *, refusal_id: str | None = None) -> None:
        super().__init__(message)
        if refusal_id is not None:
            self.refusal_id = refusal_id


@dataclass(frozen=True)
class DatasetFile:
    dataset: str
    split: str
    path: Path
    nbytes: int
    sha256: str


@dataclass(frozen=True)
class ModelInputs:
    source: SourceManifest
    config_sha256: str


def load_dataset_pins(
    path: Path = DATASET_PINS_PATH, sha256: str = DATASET_PINS_SHA256
) -> dict[str, object]:
    """Read the dataset pins; refuse them unless their bytes hash to ``sha256``."""
    info = checked_regular_file(path)
    if not 0 < info.st_size <= MAX_DATASET_PINS_BYTES:
        raise InputRefused("dataset pins: file size is outside the allowed range")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise InputRefused("dataset pins: SHA-256 differs from the pinned value", refusal_id="input-dataset-hash")
    pins = object_fields(read_json(raw, limit=MAX_DATASET_PINS_BYTES), {"schema_version", "datasets"})
    if pins["schema_version"] != 1:
        raise InputRefused("dataset pins: unknown schema_version")
    datasets = object_fields(pins["datasets"], set(DATASETS))
    for name in DATASETS:
        entry = object_fields(datasets[name], {"repository", "config", "revision", "splits"})
        digest(entry["revision"], 40)
        splits = object_fields(entry["splits"], set(SPLITS))
        for split in SPLITS:
            row = object_fields(splits[split], {"path", "nbytes", "sha256", "git_blob_oid"})
            relative_path(row["path"])
            uint(row["nbytes"])
            digest(row["sha256"])
            digest(row["git_blob_oid"], 40)
    return pins


def dataset_files(
    pins: Mapping[str, object], roots: Mapping[str, Path], layout: str, split: str
) -> dict[str, DatasetFile]:
    """Paths and pins of one split only. ``roots`` maps each dataset to its root directory."""
    if layout not in LAYOUTS:
        raise InputRefused(f"unknown data layout {layout!r}")
    if split not in SPLITS:
        raise InputRefused(f"unknown split {split!r}", refusal_id="input-split")
    if set(roots) != set(DATASETS):
        raise InputRefused("data roots must name exactly: " + ", ".join(DATASETS),
                           refusal_id="input-counts")
    datasets = cast(Mapping[str, Mapping[str, object]], pins["datasets"])
    files: dict[str, DatasetFile] = {}
    for name in DATASETS:
        splits = cast(Mapping[str, Mapping[str, object]], datasets[name]["splits"])
        row = splits[split]
        relative = cast(str, row["path"]) if layout == "hub" else LOCAL_PATHS[(name, split)]
        files[name] = DatasetFile(
            dataset=name,
            split=split,
            path=roots[name] / relative,
            nbytes=cast(int, row["nbytes"]),
            sha256=cast(str, row["sha256"]),
        )
    return files


def verify_dataset_file(file: DatasetFile) -> None:
    """The file must be a regular, unlinked file with the pinned size and SHA-256."""
    nbytes, sha256, _ = file_digests(file.path)
    if nbytes != file.nbytes or sha256 != file.sha256:
        raise InputRefused(f"{file.dataset} {file.split}: bytes differ from the pin", refusal_id="input-dataset-hash")


def read_rows(files: Mapping[str, DatasetFile], *, mode: str = "dev") -> tuple[list[str], list[Record]]:
    """WikiText rows and ARC items, read with ``quantlab.scoring_io`` between two pin checks."""
    from quantlab.scoring_io import _dataset_rows

    if set(files) != set(DATASETS) or len({file.split for file in files.values()}) != 1:
        raise InputRefused("read_rows needs one split of every dataset", refusal_id="input-counts")
    if mode not in MODE_SPLITS:
        raise InputRefused("read_rows split does not match mode", refusal_id="input-mode")
    if any(file.split != MODE_SPLITS[mode] for file in files.values()):
        raise InputRefused("read_rows split does not match mode", refusal_id="input-split")
    for name in DATASETS:
        verify_dataset_file(files[name])
    rows, items = _dataset_rows(files["wikitext"].path, files["arc"].path)
    for name in DATASETS:
        verify_dataset_file(files[name])
    return rows, items


def resolve_model(model_dir: Path, profile: Profile, pins_path: Path | None = None) -> ModelInputs:
    """Audit the profile's pinned snapshot; ``pins_path`` defaults to the committed pins."""
    pins = load_input_pins(profile, pins_path)
    if pins.get("revision") != profile.revision:
        error = HF32Error(ErrorCode.CONFIG, check=Check.SOURCE_CONFIG)
        error.refusal_id = "input-model-revision"  # type: ignore[attr-defined]  # Upstream coded error, retained type.
        raise error
    source = build_source_manifest(model_dir, pins, profile=profile)
    return ModelInputs(source=source, config_sha256=digest(pins["config_sha256"]))


def verify_model_assets(model_dir: Path, profile: Profile, pins_path: Path | None = None) -> str:
    """Audit the pinned non-weight files (config, tokenizer); return the pinned config SHA-256."""
    pins = load_input_pins(profile, pins_path)
    if pins.get("revision") != profile.revision:
        error = HF32Error(ErrorCode.CONFIG, check=Check.SOURCE_CONFIG)
        error.refusal_id = "input-model-revision"  # type: ignore[attr-defined]  # Upstream coded error, retained type.
        raise error
    rows = [
        row
        for row in cast(list[dict[str, object]], pins["files"])
        if not cast(str, row["path"]).endswith(WEIGHT_SUFFIX)
    ]
    audited = {record.path: record.sha256 for record in audit_pinned_files(model_dir, rows)}
    config_sha256 = digest(pins["config_sha256"])
    if audited.get("config.json") != config_sha256:
        raise InputRefused("model assets: config.json differs from the pinned config_sha256")
    return config_sha256
