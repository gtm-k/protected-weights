"""Explicit reference mounts preserve the historical scoring protocol."""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
import torch

from quantlab import PilotError
from quantlab.evaluate import (
    REFERENCE,
    REFERENCE_HASHES,
    audit_arc_tokenization,
    score_arc,
)


class CharacterTokenizer:
    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        assert not add_special_tokens
        return [ord(char) % 16 for char in text]


class PositionModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(1, dtype=torch.bfloat16))

    def forward(self, input_ids: torch.Tensor) -> SimpleNamespace:
        positions = torch.arange(input_ids.shape[1], dtype=torch.float32)
        vocab = torch.arange(16, dtype=torch.float32)
        logits = positions[:, None] % 19 * vocab[None, :] / 37
        logits = logits + input_ids[0, :, None].float() * vocab[None, :] / 101
        return SimpleNamespace(logits=logits[None, :, :])


def _items() -> list[dict[str, object]]:
    return [
        {
            "id": f"é-{index}",
            "question": "Why?",
            "choices": {"text": ["é", "e\u0301", "same", "same"], "label": ["1", "2", "3", "4"]},
            "answerKey": "1",
        }
        for index in range(10)
    ]


# The reference files come from <QUANTLAB_ARTIFACTS_ROOT>/reference (default <repo>/artifacts),
# as P5's score stage passes them, never from the frozen Windows default evaluate.REFERENCE,
# which exists only on the owner's Windows checkout (RU-A review 1, F17).
REPO = Path(__file__).resolve().parents[2]
ARTIFACTS = Path(os.environ.get("QUANTLAB_ARTIFACTS_ROOT") or REPO / "artifacts")
REFERENCE_SOURCE = ARTIFACTS / "reference"
SCORE_FIELDS = ("items_sha256", "smoke_evidence_sha256", "tokenization_sha256", "acc_norm")


@pytest.fixture(autouse=True)
def reference_inputs(request: pytest.FixtureRequest) -> None:
    """Missing local reference inputs may skip outside a gate; the gate promotes the skip."""
    if request.node.get_closest_marker("requires_real") is not None:
        missing = [name for name in REFERENCE_HASHES if not (REFERENCE_SOURCE / name).is_file()]
        if missing:
            pytest.skip(f"reference files absent at {REFERENCE_SOURCE}: {', '.join(missing)}")


def _reference(root: Path) -> Path:
    target = root / "linux" / "opt" / "reference"
    target.mkdir(parents=True)
    for name, expected in REFERENCE_HASHES.items():
        source = REFERENCE_SOURCE / name
        assert hashlib.sha256(source.read_bytes()).hexdigest() == expected
        shutil.copyfile(source, target / name)
    return target


@pytest.mark.requires_real
def test_explicit_reference_root_reaches_audit_score_and_smoke(tmp_path: Path) -> None:
    reference = _reference(tmp_path)
    tokenizer = CharacterTokenizer()
    items = _items()
    expected = audit_arc_tokenization(tokenizer, items, reference_root=REFERENCE_SOURCE)
    assert audit_arc_tokenization(tokenizer, items, reference_root=reference) == expected
    source_score = score_arc(PositionModel(), tokenizer, items, tmp_path / "source", tmp_path,
                         smoke_items=10, reference_root=REFERENCE_SOURCE)
    copied_score = score_arc(PositionModel(), tokenizer, items, tmp_path / "explicit", tmp_path,
                         smoke_items=10, reference_root=reference)
    for name in SCORE_FIELDS:
        assert copied_score[name] == source_score[name]


@pytest.mark.skipif(not REFERENCE.is_dir(), reason=(
    "the frozen evaluate.REFERENCE default is the owner's Windows path and exists only on that "
    "checkout; evaluate.py is never edited, and Linux scoring always passes reference_root"))
def test_frozen_default_reference_equals_the_explicit_root(tmp_path: Path) -> None:
    """Where the frozen default exists, scoring through it equals the explicit root."""
    tokenizer = CharacterTokenizer()
    items = _items()
    assert audit_arc_tokenization(tokenizer, items) == audit_arc_tokenization(
        tokenizer, items, reference_root=_reference(tmp_path))
    default = score_arc(PositionModel(), tokenizer, items, tmp_path / "default", tmp_path,
                        smoke_items=10)
    explicit = score_arc(PositionModel(), tokenizer, items, tmp_path / "explicit", tmp_path,
                         smoke_items=10, reference_root=REFERENCE_SOURCE)
    for name in SCORE_FIELDS:
        assert default[name] == explicit[name]


@pytest.mark.requires_real
@pytest.mark.parametrize("name", list(REFERENCE_HASHES))
def test_explicit_reference_root_rejects_every_changed_reference(
    tmp_path: Path, name: str,
) -> None:
    reference = _reference(tmp_path)
    (reference / name).write_bytes(b"changed reference")
    with pytest.raises(PilotError):
        audit_arc_tokenization(CharacterTokenizer(), _items(), reference_root=reference)


def test_explicit_reference_missing_root_is_a_coded_error(tmp_path: Path) -> None:
    with pytest.raises(PilotError):
        audit_arc_tokenization(CharacterTokenizer(), _items(), reference_root=tmp_path / "missing")



@pytest.mark.requires_real
def test_reference_root_rejects_a_linked_ancestor(tmp_path: Path) -> None:
    reference = _reference(tmp_path)
    alias = tmp_path / "ancestor-link"
    if os.name == "nt":
        linked = subprocess.run(["cmd", "/d", "/c", "mklink", "/J", str(alias),
                                 str(reference.parent)], capture_output=True, text=True, check=False)
        assert linked.returncode == 0, linked.stderr
    else:
        alias.symlink_to(reference.parent, target_is_directory=True)
    assert (alias / "reference" / "model.py").read_bytes() == (reference / "model.py").read_bytes()
    with pytest.raises(PilotError):
        audit_arc_tokenization(CharacterTokenizer(), _items(), reference_root=alias / "reference")



@pytest.mark.requires_real
@pytest.mark.parametrize("scorer", ["wiki", "arc"])
def test_observe_original_state_hash_calls_preserves_score_bytes(
    tmp_path: Path, scorer: str,
) -> None:
    import sys
    from types import FrameType

    import quantlab
    import quantlab.evaluate as evaluator
    import quantlab.hf32_load as loader

    original = quantlab.state_digest
    calls: list[str] = []

    def prior_profile(frame: FrameType, event: str, arg: object) -> None:
        if frame.f_code is original.__code__:
            calls.append(event)

    def score(root: Path) -> dict[str, object]:
        model = PositionModel()
        if scorer == "wiki":
            return evaluator.score_wikitext(model, CharacterTokenizer(), ["synthetic text"],
                                             None, root / "score", root)
        return evaluator.score_arc(model, CharacterTokenizer(), _items(),
                                    root / "score", root, smoke_items=10,
                                    reference_root=REFERENCE_SOURCE)

    expected = score(tmp_path / "baseline")
    previous = sys.getprofile()
    try:
        sys.setprofile(prior_profile)
        with loader.observe_state_hashes() as observations:
            assert evaluator.__dict__["state_digest"] is loader.__dict__["state_digest"] is original
            assert quantlab.state_digest is original
            actual = score(tmp_path / "observed")
        assert sys.getprofile() is prior_profile
    finally:
        sys.setprofile(previous)
    assert actual == expected
    assert len(observations) == 2
    caller = "quantlab.evaluate.score_wikitext" if scorer == "wiki" else "quantlab.evaluate.score_arc"
    assert [item["caller"] for item in observations] == [caller, caller]
    assert all(isinstance(item["seconds"], float) and item["seconds"] > 0 for item in observations)
    assert [item["line"] for item in observations] == ([243, 263] if scorer == "wiki" else [407, 471])
    assert calls.count("call") == calls.count("return") == 2
    def files(root: Path) -> dict[str, bytes]:
        return {str(path.relative_to(root)): path.read_bytes() for path in root.rglob("*")
                if path.is_file()}
    assert files(tmp_path / "observed") == files(tmp_path / "baseline")


def test_state_hash_observer_restores_profile_after_scoring_failure(tmp_path: Path) -> None:
    import sys

    from quantlab import state_digest
    from quantlab.evaluate import score_wikitext
    from quantlab.hf32_load import observe_state_hashes

    def fail(completed: int, total: int, section: str) -> None:
        raise RuntimeError("synthetic scoring failure")

    previous = sys.getprofile()
    with pytest.raises(RuntimeError, match="synthetic scoring failure"), observe_state_hashes() as observations:
        score_wikitext(PositionModel(), CharacterTokenizer(), ["synthetic text"], None,
                        tmp_path / "failed", tmp_path, progress=fail)
    assert sys.getprofile() is previous
    assert len(observations) == 1 and cast(float, observations[0]["seconds"]) > 0
    # A later direct call is outside the observation scope.
    state_digest(PositionModel().state_dict())
    assert len(observations) == 1



def test_state_hash_observer_records_a_failing_original_digest() -> None:
    import sys

    from quantlab import state_digest
    from quantlab.hf32_load import observe_state_hashes

    previous = sys.getprofile()
    with pytest.raises(PilotError), observe_state_hashes() as observations:
        state_digest({"bad": torch.zeros(1, dtype=torch.float32)})
    assert sys.getprofile() is previous
    assert len(observations) == 1
    assert observations[0]["returned"] is False
    assert isinstance(observations[0]["seconds"], float) and observations[0]["seconds"] > 0


def test_state_hash_observer_restores_a_failing_prior_profile() -> None:
    import sys
    from types import FrameType

    from quantlab import state_digest
    from quantlab.hf32_load import observe_state_hashes

    failed = False
    def prior_profile(frame: FrameType, event: str, arg: object) -> None:
        nonlocal failed
        if frame.f_code is state_digest.__code__ and event == "return" and not failed:
            failed = True
            raise RuntimeError("synthetic prior profiler failure")

    previous = sys.getprofile()
    try:
        sys.setprofile(prior_profile)
        with pytest.raises(RuntimeError, match="synthetic prior profiler failure"), observe_state_hashes() as observations:
            state_digest(PositionModel().state_dict())
        assert sys.getprofile() is prior_profile
    finally:
        sys.setprofile(previous)
    assert len(observations) == 1 and observations[0]["returned"] is True



def test_state_hash_observer_refuses_nonforwardable_cprofile_without_displacing_it() -> None:
    import cProfile
    import sys

    from quantlab.hf32_contract import HF32Error
    from quantlab.hf32_load import observe_state_hashes

    previous = sys.getprofile()
    profiler = cProfile.Profile()
    try:
        profiler.enable()
        with pytest.raises(HF32Error), observe_state_hashes():
            pytest.fail("nonforwardable profiler must be refused before observation")
        # The stdlib stub omits the native cProfile object observed at runtime.
        assert cast(object, sys.getprofile()) is profiler
    finally:
        profiler.disable()
        sys.setprofile(previous)
