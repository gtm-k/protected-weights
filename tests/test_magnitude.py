"""Matched selector acceptance, independent corruption and frozen legacy parity."""

from __future__ import annotations

import math
import struct
from pathlib import Path

import numpy as np
import pytest
import torch

from quantlab.codebook import _verify_coefficients, _verify_fit
from quantlab.codebook_decoder import ARMS
from quantlab.codebook_numerics import fit_groups

ARM = "magnitude-uniform3-fit10"


def test_magnitude_protects_per_group_prime_count_and_stable_top() -> None:
    values = torch.tensor(
        ([127.0, -127.0, 100.0, -100.0, 2.0, 1.0, 0.0, -0.0] * 16), dtype=torch.bfloat16
    ).reshape(1, 128)
    words = values.view(torch.uint16).numpy()
    prime = fit_groups(words, "uniform", prime=True)
    fitted = fit_groups(words, "uniform", selection="magnitude")
    k = int(prime.mask.sum())
    order = sorted(range(128), key=lambda i: (-abs(float(values[0, i])), i))
    assert np.flatnonzero(fitted.mask[0]).tolist() == sorted(order[:k])
    checked = _verify_fit(words, _verify_coefficients("uniform"), False, selection="magnitude")
    assert np.array_equal(fitted.mask, checked.mask)
    assert np.array_equal(fitted.words, checked.words)
    assert fitted.scales.tobytes() == checked.scales.tobytes()
    assert np.array_equal(fitted.words[fitted.mask], words[fitted.mask])
    assert ARMS == (
        "uniform3-fit10",
        "golden3-fit10",
        "prime-uniform3-fit10",
        "prime-golden3-fit10",
    )


def test_magnitude_zero_and_nonfinite_closed_selection() -> None:
    words = np.zeros((2, 128), dtype=np.uint16)
    words[0, 0] = 0x8000
    fit = fit_groups(words, "uniform", selection="magnitude")
    assert not fit.mask.any() and np.all(fit.words == 0)
    words[1, 3] = 0x7F80
    with pytest.raises(ValueError, match="finite"):
        fit_groups(words, "uniform", selection="magnitude")
    with pytest.raises(ValueError, match="selection"):
        fit_groups(np.zeros((1, 128), dtype=np.uint16), "uniform", selection="other")


def test_frozen_full_tree_legacy_oracle(tmp_path: Path) -> None:
    import hashlib
    import json
    import subprocess
    import sys

    from quantlab import state_digest
    from quantlab.codebook import validate_package
    from quantlab.codebook_decoder import decode_package
    from quantlab.codebook_run import synthetic_assets, synthetic_state

    base = "136082fe67c5a87c37ad2ac7371e2d6048492c9a"
    root = Path(__file__).resolve().parents[1]
    private = tmp_path / "private"
    expected = {
        "quantlab/codebook_numerics.py": "ffd2c5e490c18f3e879345cc62852ecc29a0b16d12efd75f245b88c412691d4e",
        "quantlab/codebook.py": "541c3ad2c0580d9267d8ca2dc328cd9664ce2e9d84b5686606b804c6a01338a7",
        "quantlab/codebook_decoder.py": "e65936af9aecbfee460e47d9a998ddbb8d98dd15a5b83ed460b2cd8eee47e00b",
    }
    names = (
        subprocess.check_output(
            ["git", "-C", str(root), "ls-tree", "-r", "--name-only", base], timeout=30
        )
        .decode()
        .splitlines()
    )
    blobs = {}
    for name in names:
        if name.startswith("quantlab/") and name.endswith(".py"):
            raw = subprocess.check_output(
                ["git", "-C", str(root), "show", base + ":" + name], timeout=30
            )
            digest = hashlib.sha256(raw).hexdigest()
            if name in expected:
                assert digest == expected[name]
            path = private / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
            blobs[name] = digest
    (private / "blobs.json").write_text(json.dumps(blobs), encoding="utf-8")
    assets = synthetic_assets(tmp_path / "assets")
    script = r"""import hashlib, importlib.util, json, pathlib, sys
root=pathlib.Path(sys.argv[1]).resolve()
sys.path.insert(0,str(root))
import numpy as np
import torch
from quantlab import state_digest
from quantlab.codebook_numerics import fit_groups
from quantlab.codebook import build_package, validate_package
from quantlab.codebook_decoder import decode_package
state={"weight":torch.linspace(-1,1,16*128).reshape(16,128).bfloat16(),"anchor":torch.tensor([-0.,.5],dtype=torch.bfloat16)}
words=state["weight"].view(torch.uint16).numpy().reshape(-1,128)
arrays={}
for ruler in ("uniform","golden"):
 for prime in (False,True):
  fitted=fit_groups(words,ruler,prime=prime)
  for key in ("codes","words","scales","candidate_scales","candidate_sse"):
   arrays[ruler+str(prime)+key]=getattr(fitted,key)
package=root/"legacy-package"
built=build_package(state,{"weight"},package,"prime-uniform3-fit10",assets=pathlib.Path(sys.argv[2]))
checked=validate_package(state,{"weight"},package,assets=pathlib.Path(sys.argv[2]))
assert state_digest(decode_package(package,expected_anchor=checked["expected_state_sha256"]))==built["state_sha256"]
np.savez(root/"traces.npz",**arrays)
blobs=json.loads((root/"blobs.json").read_text(encoding="utf-8"))
imports={}
# AFTER all calls: builder's lazy fitter and other transitive imports included.
for name,module in list(sys.modules.items()):
 if name=="quantlab" or name.startswith("quantlab."):
  path=pathlib.Path(module.__file__).resolve()
  assert path.is_relative_to(root),str(path)
  relative=path.relative_to(root).as_posix()
  actual=hashlib.sha256(path.read_bytes()).hexdigest()
  assert actual==blobs[relative]
  imports[name]={"path":str(path),"sha256":actual}
(root/"oracle.json").write_text(json.dumps({"anchor":built["state_sha256"],"imports":imports,"sys_path":sys.path,"origin":importlib.util.find_spec("quantlab").origin}),encoding="utf-8")
"""
    outcome = subprocess.run(
        [sys.executable, "-I", "-B", "-c", script, str(private), str(assets)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=90,
    )
    assert outcome.returncode == 0, outcome.stdout + outcome.stderr
    oracle = json.loads((private / "oracle.json").read_text(encoding="utf-8"))
    assert oracle["anchor"] == "5ee1237aa6b0ec27743c49d387cf6ef2c1355676d056314113af05a07099bc69"
    assert "quantlab.codebook_numerics" in oracle["imports"]
    assert Path(oracle["origin"]).resolve() == (private / "quantlab/__init__.py").resolve()
    state, targets = synthetic_state()
    words = state["weight"].view(torch.uint16).numpy().reshape(-1, 128)
    with np.load(private / "traces.npz", allow_pickle=False) as traces:
        for ruler in ("uniform", "golden"):
            for prime in (False, True):
                fitted = fit_groups(words, ruler, prime=prime)
                for key in ("codes", "words", "scales", "candidate_scales", "candidate_sse"):
                    assert (
                        getattr(fitted, key).tobytes() == traces[ruler + str(prime) + key].tobytes()
                    )
    fresh = subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            str(root / "quantlab/codebook_decoder.py"),
            str(private / "legacy-package"),
            str(tmp_path / "legacy-dense.safetensors"),
            str(tmp_path / "legacy-evidence.json"),
            oracle["anchor"],
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
    )
    assert fresh.returncode == 0, fresh.stdout + fresh.stderr
    assert (
        json.loads((tmp_path / "legacy-evidence.json").read_text(encoding="utf-8"))["state_sha256"]
        == oracle["anchor"]
    )
    checked = validate_package(state, targets, private / "legacy-package", assets=assets)
    assert checked["expected_state_sha256"] == oracle["anchor"]
    assert (
        state_digest(decode_package(private / "legacy-package", expected_anchor=oracle["anchor"]))
        == oracle["anchor"]
    )


@pytest.mark.parametrize("kind", ["mask", "codes", "scales", "exact", "untouched"])
def test_self_hashed_corruption_rejected(tmp_path: Path, kind: str) -> None:
    import json

    from safetensors.torch import load_file, save_file

    from quantlab.codebook import build_package, validate_package
    from quantlab.codebook_decoder import canonical, inventory_files
    from quantlab.codebook_run import synthetic_assets, synthetic_state

    state, targets = synthetic_state()
    assets = synthetic_assets(tmp_path / "assets")
    package = tmp_path / "package"
    build_package(state, targets, package, ARM, assets=assets)
    file = package / ("untouched.safetensors" if kind == "untouched" else "targets.safetensors")
    payload = {name: tensor.clone() for name, tensor in load_file(str(file)).items()}
    if kind == "mask":
        mask = np.unpackbits(payload["t0000.mask"].numpy(), bitorder="little")
        yes = np.flatnonzero(mask[:128])
        no = np.flatnonzero(~mask[:128].astype(bool))
        mask[yes[0]], mask[no[0]] = 0, 1  # Preserve count; choose wrong magnitude/index.
        payload["t0000.mask"] = torch.from_numpy(np.packbits(mask, bitorder="little"))
    elif kind == "untouched":
        payload["anchor"].view(torch.int16)[0] ^= 1
    else:
        value = payload["t0000." + kind]
        if kind == "scales":
            value[0] *= 1.125
        else:
            value[0] ^= 1
    save_file(payload, str(file))
    manifest_path = package / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"] = inventory_files(package, manifest=False)
    manifest_path.write_bytes(canonical(manifest))
    with pytest.raises(ValueError):
        validate_package(state, targets, package, assets=assets)


def test_magnitude_extremes_and_chunk_invariance(tmp_path: Path) -> None:
    from quantlab.codebook import build_package, validate_package
    from quantlab.codebook_run import synthetic_assets, synthetic_state

    state, targets = synthetic_state()
    state["weight"][0] = torch.tensor([0x7F7F, 0xFF7F, 1, 0x8001] * 32, dtype=torch.uint16).view(
        torch.bfloat16
    )
    assets = synthetic_assets(tmp_path / "assets")
    anchors = []
    for chunk in (1, 3, 8):
        package = tmp_path / ("p" + str(chunk))
        manifest = build_package(state, targets, package, ARM, assets=assets, chunk_rows=chunk)
        validate_package(state, targets, package, assets=assets, chunk_rows=2)
        anchors.append(manifest["state_sha256"])
    assert len(set(anchors)) == 1


def magnitude_scalar_word(value: float) -> int:
    try:
        raw = struct.unpack("<I", struct.pack("<f", value))[0]
    except OverflowError:
        raw = 0x7F800000 if value > 0 else 0xFF800000
    return int(((raw + 0x7FFF + ((raw >> 16) & 1)) >> 16) & 0xFFFF)


def magnitude_scalar_value(word: int) -> float:
    return float(struct.unpack("<f", struct.pack("<I", word << 16))[0])


def magnitude_scalar_fit(words: list[int]) -> dict[str, object]:
    small = float.fromhex("0x1.5555555555555p-2")
    medium = float.fromhex("0x1.5555555555555p-1")
    coeff = [-1.0, -medium, -small, 0.0, small, medium, 1.0]
    values = [magnitude_scalar_value(w) for w in words]
    maximum = max(abs(v) for v in values)
    labels = [
        min(127, math.floor(abs(v) / (maximum / 127) + 0.5)) if maximum else 0 for v in values
    ]
    k = sum(
        label >= 2 and all(label % d for d in range(2, math.isqrt(label) + 1)) for label in labels
    )
    selected = set(sorted(range(128), key=lambda i: (-abs(values[i]), i))[:k])
    mask = [i in selected for i in range(128)]
    eligible = [i for i in range(128) if not mask[i]]
    if not eligible or all(values[i] == 0 for i in eligible):
        return {
            "scale": 1.0,
            "codes": [3] * 128,
            "sse": 0.0,
            "step": -1,
            "mask": mask,
            "trace_scales": [1.0] * 11,
            "trace_sse": [0.0] * 11,
            "invalid": False,
        }
    scale = float(np.float32(max(abs(values[i]) for i in eligible)))
    best = math.inf
    selected_scale, selected_codes, selected_step = scale, [3] * 128, -1
    trace_scales, trace_sse = [], []
    invalid = False
    for step in range(11):
        levels = [magnitude_scalar_value(magnitude_scalar_word(c * scale)) for c in coeff]
        codes = [3] * 128
        error = 0.0
        for i in eligible:
            codes[i] = min([3, 2, 4, 1, 5, 0, 6], key=lambda j: abs(values[i] - levels[j]))
            delta = values[i] - levels[codes[i]]
            error = error + delta * delta
        trace_scales.append(scale)
        trace_sse.append(error)
        if error < best:
            best, selected_scale, selected_codes, selected_step = error, scale, codes, step
        if step != 10:
            numerator = denominator = 0.0
            for i in eligible:
                c = coeff[codes[i]]
                numerator = numerator + values[i] * c
                denominator = denominator + c * c
            with np.errstate(over="ignore", invalid="ignore"):
                proposed = float(np.float32(numerator / denominator)) if denominator else 0.0
            if (
                proposed > 0
                and math.isfinite(proposed)
                and all(
                    math.isfinite(magnitude_scalar_value(magnitude_scalar_word(c * proposed)))
                    for c in coeff
                )
            ):
                scale = proposed
            else:
                invalid = True
    return {
        "scale": selected_scale,
        "codes": selected_codes,
        "sse": best,
        "step": selected_step,
        "mask": mask,
        "trace_scales": trace_scales,
        "trace_sse": trace_sse,
        "invalid": invalid,
    }


def test_magnitude_all_eleven_positions_independent_scalar() -> None:
    source = torch.linspace(-1.75, 1.25, 128).bfloat16().reshape(1, 128)
    source[0, :8] = torch.tensor(
        [0.0, -0.0, 1.0, -1.0, 1.0, -1.0, 0.125, -0.125], dtype=torch.bfloat16
    )
    words = source.view(torch.uint16).numpy()
    expected = magnitude_scalar_fit(words[0].tolist())
    actual = fit_groups(words, "uniform", selection="magnitude")
    assert actual.mask[0].tolist() == expected["mask"]
    assert actual.scales[0] == expected["scale"]
    assert actual.codes[0].tolist() == expected["codes"]
    assert actual.sse[0] == expected["sse"]
    assert actual.best_steps[0] == expected["step"]
    assert actual.candidate_scales[:, 0].tolist() == expected["trace_scales"]
    assert actual.candidate_sse[:, 0].tolist() == expected["trace_sse"]
    assert bool(actual.invalid_repeats[0]) == expected["invalid"]
