"""Tiny wire fixtures and the test-only source profile shared by the HF32 synthetic tests."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import struct
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypedDict, cast

from quantlab.hf32_contract import QWEN3_32B, Profile, TensorSpec, canonical_json
from quantlab.hf32_source import SourceManifest


@dataclass(frozen=True)
class SyntheticProfile(Profile):
    """The test-only profile (PLAN.md A1b): explicit small specs under a real identity.

    It is defined here, under ``tests/``, and is never in ``PROFILES``, so
    ``profile_named`` (the ``--profile`` lookup) refuses it. ``aliases`` replaces the
    tied alias groups when the synthetic tensor names are not the Qwen3 names.
    """

    specs: tuple[tuple[str, tuple[int, ...], str | None], ...] = ()
    aliases: tuple[tuple[str, ...], ...] | None = None

    def tensor_specs(self) -> dict[str, TensorSpec]:
        return {name: TensorSpec(shape, role) for name, shape, role in self.specs}

    def tied_groups(self) -> list[list[str]]:
        if self.aliases is None:
            return super().tied_groups()
        return [list(group) for group in self.aliases]


def synthetic_profile(
    specs: Mapping[str, TensorSpec],
    *,
    base: Profile = QWEN3_32B,
    name: str = "test-synthetic",
    pins: object = None,
    aliases: tuple[tuple[str, ...], ...] | None = None,
    **changes: Any,
) -> SyntheticProfile:
    """``base``'s identity with these specs; ``pins`` sets ``pins_sha256`` to their hash."""
    fields: dict[str, Any] = {
        item.name: getattr(base, item.name) for item in dataclasses.fields(Profile)
    }
    fields["name"] = name
    if pins is not None:
        fields["pins_sha256"] = hashlib.sha256(canonical_json(pins)).hexdigest()
    fields.update(changes)
    rows = tuple((key, spec.shape, spec.role) for key, spec in specs.items())
    return SyntheticProfile(**fields, specs=rows, aliases=aliases)


def source_profile(source: SourceManifest, **changes: Any) -> SyntheticProfile:
    """The test-only profile whose specs and revision are exactly this source's."""
    specs = {tensor.name: TensorSpec(tensor.shape, tensor.role) for tensor in source.tensors}
    return synthetic_profile(specs, **{"revision": source.revision, **changes})


def write_shard(path: Path, tensors: list[tuple[str, tuple[int, ...], bytes]]) -> bytes:
    header: dict[str, object] = {}
    payload = bytearray()
    for name, shape, raw in tensors:
        start = len(payload)
        payload.extend(raw)
        header[name] = {
            "dtype": "BF16",
            "shape": list(shape),
            "data_offsets": [start, len(payload)],
        }
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    result = struct.pack("<Q", len(encoded)) + encoded + payload
    path.write_bytes(result)
    return result


class PackageWire(TypedDict):
    schema_version: int
    format: str
    arm: str
    source_pin: str
    contract_sha256: str
    source_anchor: str
    decoded_anchor: str
    files: list[dict[str, object]]
    tensors: list[dict[str, object]]


def package_manifest(arm: str) -> PackageWire:
    """Metadata-sized synthetic inventory; no claimed payload bytes are created."""
    from quantlab.hf32_contract import object_fields, sequence
    from quantlab.hf32_source import load_input_pins

    pins = load_input_pins(QWEN3_32B)
    specs = QWEN3_32B.tensor_specs()
    files: list[dict[str, object]] = []
    tensors: list[dict[str, object]] = []
    if arm == "original":
        files = [
            dict(row, sha256=row["sha256"] or "a" * 64)
            for item in sequence(pins["files"], 24)
            for row in [object_fields(item)]
        ]
        for row in files:
            row.pop("git_blob_oid")
    for index, (name, spec) in enumerate(specs.items()):
        payload = (
            object_fields(pins["weight_map"])[name]
            if arm == "original"
            else f"tensors/{index:03d}.safetensors"
        )
        if arm != "original":
            files.append({"path": payload, "nbytes": 2 * spec.numel + 256, "sha256": "a" * 64})
        lengths = {"words": spec.numel}
        groups = protected = 0
        meta = None
        if spec.role is not None and arm != "original":
            groups = spec.numel // 128
            if arm == "magnitude":
                protected = spec.numel // 4
                lengths = {
                    "codes": spec.numel - protected,
                    "mask": spec.numel,
                    "protected": protected,
                    "scales": groups,
                }
            else:
                lengths = {"packed": spec.numel // 8, "scale": groups, "zero": groups}
                meta = "b" * 64
        entry: dict[str, object] = {
            "name": name,
            "dtype": "BF16",
            "shape": list(spec.shape),
            "role": spec.role,
            "source_sha256": "c" * 64,
            "decoded_sha256": "c" * 64 if arm == "original" or spec.role is None else "d" * 64,
            "payloads": [payload],
            "group_count": groups,
            "protected_count": protected,
            "stream_lengths": lengths,
            "hqq_meta_sha256": meta,
        }
        if meta is not None:
            entry["nbits"] = 8 if arm == "hqq8" else 4
        tensors.append(entry)
    return {
        "schema_version": 1,
        "format": f"cloud32-{arm}-v1",
        "arm": arm,
        "source_pin": QWEN3_32B.revision,
        "contract_sha256": "2" * 64,
        "source_anchor": "3" * 64,
        "decoded_anchor": "3" * 64 if arm == "original" else "4" * 64,
        "files": sorted(files, key=lambda row: cast(str, row["path"]).encode("utf-8")),
        "tensors": tensors,
    }


def tiny_source(root: Path) -> tuple[dict[str, object], dict[str, object]]:
    """Real tiny source bytes; callers substitute only the exact32B guard."""
    import hashlib

    from quantlab.hf32_contract import TensorSpec, canonical_json
    from quantlab.hf32_source import file_digests

    specs = {"a.weight": TensorSpec((10, 128), "mlp.up_proj"),
             "z.weight": TensorSpec((1, 128), "mlp.up_proj")}
    weights = {name: "source.safetensors" for name in specs}
    write_shard(root / "source.safetensors", [
        ("z.weight", (1, 128), b"\x80\x3f" * 128),
        ("a.weight", (10, 128), b"\0\0" * 1280),
    ])
    config = canonical_json({})
    index = canonical_json({"metadata": {"total_size": 2816}, "weight_map": weights})
    (root / "config.json").write_bytes(config)
    (root / "model.safetensors.index.json").write_bytes(index)
    files = []
    for path in sorted(root.iterdir()):
        size, sha, oid = file_digests(path)
        files.append({"path": path.name, "nbytes": size, "sha256": sha, "git_blob_oid": oid})
    pins: dict[str, object] = {"files": files, "config": {}, "weight_map": weights,
        "total_tensor_bytes": 2816, "config_sha256": hashlib.sha256(config).hexdigest(),
        "index_sha256": hashlib.sha256(index).hexdigest()}
    return pins, cast(dict[str, object], specs)


# Moved unchanged from the retired quantlab/hf32_run.py (cloud32-v2 P1b). Historical freeze
# fc47999b authenticates these runtime-only distribution METADATA files; test_hqq's public CPU
# fixture copies them beside the vendor files.
ENCODER_METADATA = (
    (
        "einops-0.8.1.dist-info/METADATA",
        13451,
        "79529559045603ccd27713c844f2b57247c48e93135077bdb904bc53ed189403",
    ),
    (
        "hqq-0.2.8.post1.dist-info/METADATA",
        597,
        "45c1ba7b6c98fa2bba77b5dec49a0cf1d3d1bed129d0316e5b1d9dbc0eabd3f3",
    ),
    (
        "termcolor-3.1.0.dist-info/METADATA",
        6380,
        "f56675a9eed04059269e713ee86b40fd296c0df8c3107687be429c457da39d38",
    ),
)
