"""Build the L1 HQQ8 reference once, from the validated P6 run and its source.

Run as ``python -m scripts.build_hqq8_reference``. All paths enter by argument.
The all-target range measurement follows the package's validated group metadata;
the smallest scale is measured from the native payloads, never re-quantized.
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from safetensors import safe_open

from cloudrun import inputs, limits, parity, runtime
from quantlab import hf32_contract as C
from quantlab.hf32_hqq_decoder import payload_header
from quantlab.hf32_source import SourceManifest, iter_word_groups

Record = dict[str, Any]


class ReferenceRefused(ValueError):
    """A reference is incomplete, uses another source, or lacks runtime evidence."""


def runtime_facts(golden: Path) -> Record:
    return {"device": torch.cuda.get_device_name(0), "driver": runtime._driver_version(),
            "torch": str(torch.__version__), "hqq8_golden_sha256": parity.sha256(golden)}


def target_statistics(manifest: C.PackageManifest, source: SourceManifest,
                      package: Path, profile: C.Profile) -> Record:
    expected = {name for name, spec in profile.tensor_specs().items() if spec.role is not None}
    targets = [entry for entry in manifest.tensors if entry.role is not None]
    source_targets = {tensor.name: tensor for tensor in source.tensors if tensor.role is not None}
    if (not expected or {row.name for row in targets} != expected or len(targets) != len(expected)
            or set(source_targets) != expected):
        raise ReferenceRefused("statistics require every profile target exactly once")
    if manifest.arm is not C.Arm.HQQ8 or manifest.source_anchor != source.state_anchor:
        raise ReferenceRefused("HQQ8 package source anchor differs")
    files = {row.path: row for row in manifest.files}
    rows: Record = {}
    for entry in targets:
        tensor = source_targets[entry.name]
        if tensor.sha256 != entry.source_sha256 or tensor.shape != entry.shape:
            raise ReferenceRefused("HQQ8 target source digest or shape differs")
        relative = entry.payloads[0]
        path = package / relative
        if parity.sha256(path) != files[relative].sha256:
            raise ReferenceRefused("HQQ8 target payload hash differs")
        meta = payload_header(path, shape=entry.shape, meta_sha256=entry.hqq_meta_sha256, nbits=entry.nbits)
        assert meta is not None  # payload_header's target branch returns validated metadata.
        group_size = cast(int, meta["group_size"])
        largest = 0.0
        groups = 0
        for batch in iter_word_groups(tensor):
            words = np.frombuffer(batch.raw, dtype="<u2").astype("<u4")
            values = (words << 16).view("<f4").reshape(-1, group_size)
            ranges = values.max(axis=1) - values.min(axis=1)
            largest = max(largest, float(ranges.max()))
            groups += len(ranges)
        with safe_open(path, framework="np") as handle:  # type: ignore[no-untyped-call]  # Safetensors extension has no stubs.
            scales = handle.get_tensor("scale")
        smallest = float(scales.min())
        if (groups != entry.group_count or not math.isfinite(largest)
                or not np.isfinite(scales).all() or smallest <= 0):
            raise ReferenceRefused("HQQ8 group count, range or scale is invalid")
        rows[entry.name] = {"groups": groups, "largest_group_range": largest,
                            "smallest_scale": smallest, "source_sha256": tensor.sha256,
                            "payload_sha256": files[relative].sha256}
    return {"n_targets": len(expected), "largest_group_range": max(row["largest_group_range"] for row in rows.values()),
            "smallest_scale": min(row["smallest_scale"] for row in rows.values()), "per_tensor": rows}


def validate_reference(record: Record, profile: C.Profile) -> None:
    """Refuse a partial reference, including every O2 and F42 field."""
    required = {"format", "profile", "state_sha256", "tensor_digests", "ppl", "ppl_hex",
                "correct_count", "correct_norm_count", "n_items", "per_item_predictions",
                "plausibility", "runtime", "target_statistics"}
    runtime_keys = {"device", "driver", "torch", "hqq8_golden_sha256"}
    statistics_keys = {"n_targets", "largest_group_range", "smallest_scale", "per_tensor"}
    if (not required <= record.keys() or not runtime_keys <= record.get("runtime", {}).keys()
            or not statistics_keys <= record.get("target_statistics", {}).keys()):
        raise ReferenceRefused("missing required reference fields")
    if any(not isinstance(record["runtime"][key], str) or not record["runtime"][key] for key in runtime_keys):
        raise ReferenceRefused("empty required reference fields in runtime")
    C.digest(record["runtime"]["hqq8_golden_sha256"])
    C.digest(record["state_sha256"])
    expected = {name for name, spec in profile.tensor_specs().items() if spec.role is not None}
    stats = record["target_statistics"]
    if (record["profile"] != profile.name or set(record["tensor_digests"]) != set(profile.tensor_specs())
            or stats["n_targets"] != len(expected) or set(stats["per_tensor"]) != expected
            or record["ppl_hex"] != record["ppl"].hex()
            or len(record["per_item_predictions"]) != record["n_items"]):
        raise ReferenceRefused("reference values or target coverage differ")


def build_reference(*, run: Path, parity_path: Path, model: Path, golden: Path, out: Path, profile: C.Profile) -> Record:
    l1_parity_sha256 = parity.admit_l1(run, parity_path, profile)
    source = inputs.resolve_model(model, profile).source
    manifest, _ = parity.load_manifest(run / "hqq8", profile, set(profile.tensor_specs()))
    hqq8 = parity.load_score(run / "hqq8/scored", arm="hqq8", profile=profile.name, anchor=manifest.decoded_anchor)
    original = parity.load_score(run / "original/scored", arm="original", profile=profile.name, anchor=source.state_anchor)
    protocol = parity.protocol_comparison(hqq8, run / "hqq8/scored", original, run / "original/scored")
    if not protocol["equal"]:
        raise ReferenceRefused("HQQ8 and Original protocol counts, hashes, inventory or gold labels differ")
    facts = runtime_facts(golden)
    if any(facts[key] != hqq8["fingerprint"][key] for key in ("device", "driver", "torch")):
        raise ReferenceRefused("reference runtime differs from the L1 score runtime")
    record: Record = {"format": "cloudrun-hqq8-reference-v1", "profile": profile.name,
                      "l1_parity_sha256": l1_parity_sha256,
                      "state_sha256": manifest.decoded_anchor,
                      "tensor_digests": {row.name: row.decoded_sha256 for row in manifest.tensors},
                      "ppl": hqq8["ppl"], "ppl_hex": hqq8["ppl"].hex(),
                      "correct_count": hqq8["correct_count"], "correct_norm_count": hqq8["correct_norm_count"],
                      "n_items": hqq8["n_items"],
                      "per_item_predictions": parity.read_items(parity.contained(run / "hqq8/scored", hqq8["items"]["path"])),
                      "plausibility": asdict(limits.hqq8_plausibility(hqq8["ppl"], original["ppl"],
                          hqq8["correct_norm_count"], original["correct_norm_count"], original["n_items"])),
                      "runtime": facts, "score_fingerprint": hqq8["fingerprint"],
                      "target_statistics": target_statistics(manifest, source, run / "hqq8/package", profile)}
    validate_reference(record, profile)
    with out.open("xb") as handle:
        handle.write(C.canonical_json(record))
    return record


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-folder", type=Path, required=True)
    parser.add_argument("--parity", type=Path, required=True, metavar="FILE")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--golden", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--profile", choices=tuple(C.PROFILES), required=True)
    args = parser.parse_args(argv)
    record = build_reference(run=args.run_folder, parity_path=args.parity, model=args.model, golden=args.golden,
                             out=args.out, profile=C.profile_named(args.profile))
    print(C.canonical_json({"plausible": record["plausibility"]["plausible"],
                            "n_targets": record["target_statistics"]["n_targets"]}).decode(), end="")
    return int(not record["plausibility"]["plausible"])


if __name__ == "__main__":
    raise SystemExit(main())
