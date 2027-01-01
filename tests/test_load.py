from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
import torch

from quantlab import PilotError, state_digest
from quantlab.load import load_model


class TiedToy(torch.nn.Module):
    positions: torch.Tensor

    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(_attn_implementation="eager")
        self.embedding = torch.nn.Embedding(4, 2, dtype=torch.bfloat16)
        self.head = torch.nn.Linear(2, 4, bias=False, dtype=torch.bfloat16)
        self.tie_weights()
        self.register_buffer("positions", torch.arange(4), persistent=False)

    def tie_weights(self) -> None:
        self.head.weight = self.embedding.weight


def test_shared_loader_strict_bits_buffers_aliases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import quantlab.load as module

    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    factory_calls: list[dict[str, object]] = []
    parameter_ids: list[int] = []

    def factory(config: object, **kwargs: object) -> TiedToy:
        factory_calls.append(kwargs)
        toy = TiedToy()
        parameter_ids.append(id(toy.embedding.weight))
        return toy

    monkeypatch.setattr(module.AutoConfig, "from_pretrained", lambda *args, **kwargs: object())
    monkeypatch.setattr(module.AutoModelForCausalLM, "from_config", factory)
    expected = TiedToy().state_dict()
    expected = {key: value.clone() for key, value in expected.items()}
    expected["embedding.weight"][0, 0] = -0.0
    expected["head.weight"] = expected["embedding.weight"].clone()
    live, audit = load_model(expected, tmp_path, "cpu")
    assert id(cast(TiedToy, live).embedding.weight) == parameter_ids[0]
    assert state_digest(live.state_dict()) == state_digest(expected)
    assert audit["state_sha256_before"] == audit["state_sha256_after"] == state_digest(expected)
    assert audit["all_params_bf16"] and audit["strict_state_bits"]
    assert audit["tied_storage_groups"] == [["embedding.weight", "head.weight"]]
    assert "positions" in cast(dict[str, str], audit["buffer_hashes"])
    assert factory_calls == [{"torch_dtype": torch.bfloat16, "attn_implementation": "eager"}]
    expected["head.weight"][0, 0] = 1.0
    with pytest.raises(PilotError):
        load_model(expected, tmp_path, "cpu")
    expected["extra"] = torch.zeros(1, dtype=torch.bfloat16)
    with pytest.raises(PilotError):
        load_model(expected, tmp_path, "cpu")


@pytest.mark.parametrize("corruption", ["buffer", "alias", "dtype"])
def test_loader_rechecks_device_placement(
    corruption: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import quantlab.load as module

    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(module.AutoConfig, "from_pretrained", lambda *a, **k: object())
    monkeypatch.setattr(module.AutoModelForCausalLM, "from_config", lambda *a, **k: TiedToy())
    state = {name: value.clone() for name, value in TiedToy().state_dict().items()}

    def corrupt_to(model: TiedToy, **kwargs: object) -> TiedToy:
        if corruption == "buffer":
            model.positions.add_(1)
        elif corruption == "alias":
            model.head.weight = torch.nn.Parameter(model.head.weight.clone())
        else:
            model.embedding.weight = torch.nn.Parameter(model.embedding.weight.float())
        return model

    monkeypatch.setattr(TiedToy, "to", corrupt_to)
    with pytest.raises(PilotError):
        load_model(state, tmp_path, "cpu")


def test_native_smoke_toy_repeat_reference_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hashlib
    import weakref

    import quantlab.load as module

    class ForwardToy(TiedToy):
        def forward(self, input_ids: torch.Tensor) -> SimpleNamespace:
            return SimpleNamespace(logits=self.head(self.embedding(input_ids)))

    live = ForwardToy().eval()
    raw = b"synthetic source, no real model bytes"
    (tmp_path / "model.safetensors").write_bytes(raw)
    monkeypatch.setattr(module, "SOURCE_SHA256", hashlib.sha256(raw).hexdigest())
    references: list[weakref.ReferenceType[ForwardToy]] = []

    def factory(*args: object, **kwargs: object) -> ForwardToy:
        assert kwargs == {
            "local_files_only": True,
            "trust_remote_code": False,
            "torch_dtype": torch.bfloat16,
            "attn_implementation": "eager",
        }
        ref = ForwardToy()
        ref.load_state_dict(live.state_dict(), strict=True, assign=False)
        references.append(weakref.ref(ref))
        return ref

    monkeypatch.setattr(module.AutoModelForCausalLM, "from_pretrained", factory)
    result = module.native_reference_smoke(live, tmp_path, torch.tensor([[0, 1, 2]]))
    assert result["passed"] and result["repeat_bit_identical"] and result["max_abs_diff"] == 0.0
    assert references[0]() is None
    (tmp_path / "model.safetensors").write_bytes(b"custom")
    with pytest.raises(PilotError):
        module.native_reference_smoke(live, tmp_path, torch.tensor([[0]]))


def test_loader_strict_call_and_live_deterministic_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import quantlab.load as module

    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(module.AutoConfig, "from_pretrained", lambda *a, **k: object())
    monkeypatch.setattr(module.AutoModelForCausalLM, "from_config", lambda *a, **k: TiedToy())
    calls: list[tuple[bool, bool]] = []
    original = torch.nn.Module.load_state_dict

    def load_state(
        model: torch.nn.Module,
        state: dict[str, torch.Tensor],
        strict: bool = True,
        assign: bool = False,
    ) -> object:
        calls.append((strict, assign))
        return original(model, state, strict=strict, assign=assign)

    monkeypatch.setattr(torch.nn.Module, "load_state_dict", load_state)
    state = {name: value.clone() for name, value in TiedToy().state_dict().items()}
    _, audit = module.load_model(state, tmp_path, "cpu")
    assert calls == [(True, False)]
    flags = cast(dict[str, object], audit["deterministic_flags"])
    assert flags == {
        "seed": 2129,
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        "deterministic_algorithms": True,
        "warn_only": False,
        "cudnn_benchmark": False,
        "cudnn_deterministic": True,
        "cuda_matmul_allow_tf32": False,
        "cudnn_allow_tf32": False,
    }
    assert torch.are_deterministic_algorithms_enabled()
    assert not torch.is_deterministic_algorithms_warn_only_enabled()
    assert not torch.backends.cudnn.benchmark and torch.backends.cudnn.deterministic
    assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32


def test_loader_refuses_settings_changed_during_construction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import quantlab.load as module

    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(module.AutoConfig, "from_pretrained", lambda *a, **k: object())

    def factory(*args: object, **kwargs: object) -> TiedToy:
        toy = TiedToy()
        torch.use_deterministic_algorithms(False)
        return toy

    monkeypatch.setattr(module.AutoModelForCausalLM, "from_config", factory)
    state = {name: value.clone() for name, value in TiedToy().state_dict().items()}
    try:
        with pytest.raises(PilotError):
            module.load_model(state, tmp_path, "cpu")
    finally:
        module.deterministic_settings()


@pytest.mark.parametrize("mode", ["mismatch", "within_tolerance", "dtype", "nonfinite", "repeat"])
def test_native_reference_smoke_branches_and_release(
    mode: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hashlib
    import weakref

    import quantlab.load as module

    class ConstantToy(TiedToy):
        def __init__(self, delta: float = 0.0, repeat: bool = False) -> None:
            super().__init__()
            self.delta = delta
            self.calls = 0
            self.repeat = repeat

        def forward(self, input_ids: torch.Tensor) -> SimpleNamespace:
            self.calls += 1
            value = 1.0 + self.delta + (self.calls / 100 if self.repeat else 0)
            return SimpleNamespace(logits=torch.full((1, input_ids.shape[1], 4), value))

    live = ConstantToy(repeat=mode == "repeat").eval()
    raw = b"synthetic-original-only"
    (tmp_path / "model.safetensors").write_bytes(raw)
    monkeypatch.setattr(module, "SOURCE_SHA256", hashlib.sha256(raw).hexdigest())
    refs: list[weakref.ReferenceType[ConstantToy]] = []

    def factory(*args: object, **kwargs: object) -> ConstantToy:
        assert kwargs == {
            "local_files_only": True,
            "trust_remote_code": False,
            "torch_dtype": torch.bfloat16,
            "attn_implementation": "eager",
        }
        assert torch.are_deterministic_algorithms_enabled()
        assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
        ref = ConstantToy(
            0.01
            if mode == "mismatch"
            else 1e-6
            if mode == "within_tolerance"
            else float("nan")
            if mode == "nonfinite"
            else 0.0
        )
        if mode == "dtype":
            ref.float()
        refs.append(weakref.ref(ref))
        return ref

    monkeypatch.setattr(module.AutoModelForCausalLM, "from_pretrained", factory)
    if mode == "within_tolerance":
        audit = module.native_reference_smoke(live, tmp_path, torch.tensor([[0, 1]]))
        assert 0 < cast(float, audit["max_abs_diff"]) < 1e-5
        assert audit["atol"] == audit["rtol"] == 1e-5 and audit["passed"]
    else:
        with pytest.raises(PilotError):
            module.native_reference_smoke(live, tmp_path, torch.tensor([[0, 1]]))
    assert refs[0]() is None
