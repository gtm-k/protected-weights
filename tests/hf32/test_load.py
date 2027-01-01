"""Real tiny BF16 shards exercise strict loading without a pretrained model."""

from __future__ import annotations

import hashlib
import json
import struct
import weakref
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
import torch

from quantlab import state_digest
from quantlab.hf32_contract import (
    Check,
    ErrorCode,
    HF32Error,
    TensorSpec,
    streamed_state_anchor,
)
from quantlab.hf32_source import SourceManifest, SourceTensor, inspect_safetensor
from tests.hf32.support import SyntheticProfile, source_profile

# Synthetic sources carry a fixed test revision; the profile names the same one.
REVISION = "5" * 40


class Toy(torch.nn.Module):
    positions: torch.Tensor

    def __init__(self, tied: bool) -> None:
        super().__init__()
        self.config = SimpleNamespace(_attn_implementation="eager", tie_word_embeddings=tied)
        self.embedding = torch.nn.Embedding(4, 2, dtype=torch.bfloat16)
        self.head = torch.nn.Linear(2, 4, bias=False, dtype=torch.bfloat16)
        self.tie_weights()
        self.register_buffer("positions", torch.arange(4), persistent=False)

    def tie_weights(self) -> None:
        if self.config.tie_word_embeddings:
            self.head.weight = self.embedding.weight

    def forward(self, input_ids: torch.Tensor) -> SimpleNamespace:
        return SimpleNamespace(logits=self.head(self.embedding(input_ids)))


def _source(tmp_path: Path, tied: bool) -> tuple[SourceManifest, str]:
    config = json.dumps({"tie_word_embeddings": tied}).encode("utf-8")
    (tmp_path / "config.json").write_bytes(config)
    words = {
        "embedding.weight": [0x8000, 0x3F80, 0xBF80, 0x3F00, 0x4000, 0, 0xBF00, 0x3FC0],
        "head.weight": [0x8000, 0x3F80, 0xBF80, 0x3F00, 0x4000, 0, 0xBF00, 0x3FC0]
        if tied else [0x3F00, 0xBF00, 0x4000, 0x4040, 0, 0x3F80, 0xBF80, 0x8000],
    }
    tensors: list[SourceTensor] = []
    # Deliberately reverse physical shard and UTF8 tensor-name order.
    for index, name in enumerate(reversed(list(words))):
        raw = struct.pack("<8H", *words[name])
        header = json.dumps({name: {"dtype": "BF16", "shape": [4, 2],
                                   "data_offsets": [0, len(raw)]}}, separators=(",", ":")).encode()
        path = tmp_path / f"shard-{index}.safetensors"
        path.write_bytes(struct.pack("<Q", len(header)) + header + raw)
        tensors.extend(inspect_safetensor(path, {name: TensorSpec((4, 2), None)}))
    tensors.sort(key=lambda item: item.name.encode("utf-8"))
    anchor = streamed_state_anchor((item.name, item.shape, item.blocks()) for item in tensors)
    return SourceManifest(tmp_path, REVISION, (), tuple(tensors), anchor), hashlib.sha256(config).hexdigest()


def _profile(source: SourceManifest, tied: bool) -> SyntheticProfile:
    """The test-only profile of a Toy source: its tensors and the embedding/head alias."""
    return source_profile(source, aliases=(("embedding.weight", "head.weight"),) if tied else ())


def _factories(monkeypatch: pytest.MonkeyPatch, tied: bool) -> list[weakref.ReferenceType[Toy]]:
    import quantlab.hf32_load as module

    refs: list[weakref.ReferenceType[Toy]] = []

    def factory(config: object, **kwargs: object) -> Toy:
        assert kwargs == {"torch_dtype": torch.bfloat16, "attn_implementation": "eager"}
        toy = Toy(tied)
        refs.append(weakref.ref(toy))
        return toy

    monkeypatch.setattr(module.AutoConfig, "from_pretrained", lambda *args, **kwargs: object())
    monkeypatch.setattr(module.AutoModelForCausalLM, "from_config", factory)
    return refs


@pytest.mark.parametrize("tied", [True, False])
def test_strict_shards_preserve_physical_words_aliases_and_hash_timing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tied: bool,
) -> None:
    from quantlab.hf32_load import load_sharded_model

    source, config_hash = _source(tmp_path, tied)
    _factories(monkeypatch, tied)
    model, audit = load_sharded_model(source, tmp_path, "cpu", expected_config_sha256=config_hash,
                                      profile=_profile(source, tied))
    assert state_digest(model.state_dict()) == source.state_anchor
    assert audit["state_sha256_before"] == audit["state_sha256_after"] == source.state_anchor
    assert audit["tied_storage_groups"] == ([["embedding.weight", "head.weight"]] if tied else [])
    assert audit["config_sha256"] == config_hash
    assert len(cast(list[float], audit["state_hash_seconds"])) >= 2
    assert all(value >= 0 for value in cast(list[float], audit["state_hash_seconds"]))
    assert cast(Toy, model).embedding.weight.view(torch.int16)[0, 0].item() == -32768


@pytest.mark.parametrize("corruption", ["missing", "extra", "word", "config", "alias", "buffer", "dtype"])
def test_sharded_loader_rejects_materialized_corruption(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, corruption: str,
) -> None:
    from quantlab.hf32_load import load_sharded_model

    source, config_hash = _source(tmp_path, True)
    profile = _profile(source, True)
    _factories(monkeypatch, True)
    original_to = Toy.to

    def corrupt_to(model: Toy, *, device: str) -> Toy:
        result = original_to(model, device=device)
        if corruption == "alias":
            result.head.weight = torch.nn.Parameter(result.head.weight.clone())
        elif corruption == "buffer":
            result.positions.add_(1)
        elif corruption == "dtype":
            result.embedding.weight = torch.nn.Parameter(result.embedding.weight.float())
        elif corruption == "word":
            with torch.no_grad():
                result.embedding.weight[0, 0] = 1
        return result

    monkeypatch.setattr(Toy, "to", corrupt_to)
    if corruption == "missing":
        source = SourceManifest(source.snapshot, source.revision, (), source.tensors[:1], source.state_anchor)
    elif corruption == "extra":
        monkeypatch.setattr(Toy, "state_dict", lambda self: {**torch.nn.Module.state_dict(self),
                                                             "extra": torch.zeros(1, dtype=torch.bfloat16)})
    elif corruption == "config":
        (tmp_path / "config.json").write_bytes(b"changed")
    with pytest.raises(HF32Error):
        load_sharded_model(source, tmp_path, "cpu", expected_config_sha256=config_hash,
                           profile=profile)


def test_changed_shard_words_are_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from quantlab.hf32_load import load_sharded_model

    source, config_hash = _source(tmp_path, False)
    _factories(monkeypatch, False)
    path = source.tensors[0].path
    raw = bytearray(path.read_bytes())
    raw[-1] ^= 1
    path.write_bytes(raw)
    with pytest.raises(HF32Error):
        load_sharded_model(source, tmp_path, "cpu", expected_config_sha256=config_hash,
                           profile=_profile(source, False))


@pytest.mark.parametrize("tied", [True, False])
def test_native_comparison_allocator_refuses_two_live_residents(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tied: bool,
) -> None:
    import quantlab.hf32_load as module

    source, config_hash = _source(tmp_path, tied)
    refs = _factories(monkeypatch, tied)

    def native(*args: object, **kwargs: object) -> Toy:
        assert all(ref() is None for ref in refs), "allocator refuses two live residents"
        assert kwargs == {"local_files_only": True, "trust_remote_code": False,
                          "torch_dtype": torch.bfloat16, "attn_implementation": "eager"}
        toy = Toy(tied)
        state = toy.state_dict()
        with torch.no_grad():
            for tensor in source.tensors:
                raw = b"".join(tensor.blocks())
                state[tensor.name].copy_(torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(tensor.shape))
        refs.append(weakref.ref(toy))
        return toy

    monkeypatch.setattr(module.AutoModelForCausalLM, "from_pretrained", native)
    result = module.compare_original_loads(source, tmp_path, torch.tensor([[0, 1, 2]]), "cpu",
                                           expected_config_sha256=config_hash,
                                           profile=_profile(source, tied))
    assert result["passed"] and result["repeat_bit_identical"]
    assert result["max_abs_diff"] == 0
    assert result["slice_shape"] == [3, 4]
    assert all(ref() is None for ref in refs)


def test_state_digest_cpu_transfers_release_each_tensor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from quantlab.hf32_load import load_sharded_model

    source, config_hash = _source(tmp_path, False)
    _factories(monkeypatch, False)
    original = torch.Tensor.cpu
    refs: list[weakref.ReferenceType[torch.Tensor]] = []
    sizes: list[int] = []

    def bounded_cpu(
        tensor: torch.Tensor, memory_format: torch.memory_format = torch.preserve_format,
    ) -> torch.Tensor:
        assert all(ref() is None for ref in refs), "previous host transfer remains resident"
        copied = original(tensor, memory_format=memory_format).clone()
        refs.append(weakref.ref(copied))
        sizes.append(copied.numel() * copied.element_size())
        return copied

    monkeypatch.setattr(torch.Tensor, "cpu", bounded_cpu)
    model, _ = load_sharded_model(source, tmp_path, "cpu", expected_config_sha256=config_hash,
                                  profile=_profile(source, False))
    assert state_digest(model.state_dict()) == source.state_anchor
    assert max(sizes) <= max(32, max(item.nbytes for item in source.tensors))
    assert all(ref() is None for ref in refs)



def test_scalar_outside_the_profile_is_refused_and_copy_stays_exact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TensorSpec has no rank 0, so no profile lists a scalar: the profile check refuses it
    before construction. The descriptor copy primitive still writes the exact rank-0 word."""
    import quantlab.hf32_load as module

    source, config_hash = _source(tmp_path, False)
    profile = _profile(source, False)
    name, raw = "temperature", struct.pack("<H", 0x8000)
    header = json.dumps({name: {"dtype": "BF16", "shape": [],
                               "data_offsets": [0, 2]}}, separators=(",", ":")).encode()
    path = tmp_path / "scalar.safetensors"
    path.write_bytes(struct.pack("<Q", len(header)) + header + raw)
    # Exercise the generic descriptor loader without changing production TensorSpec's rank guard.
    scalar = SourceTensor(path, name, (), None, 8 + len(header), 2,
                          hashlib.sha256(raw).hexdigest())
    tensors = (*source.tensors, scalar)
    anchor = streamed_state_anchor((item.name, item.shape, item.blocks()) for item in tensors)
    source = SourceManifest(tmp_path, REVISION, (), tensors, anchor)

    class ScalarToy(Toy):
        def __init__(self) -> None:
            super().__init__(False)
            self.temperature = torch.nn.Parameter(torch.zeros((), dtype=torch.bfloat16))

    _factories(monkeypatch, False)
    monkeypatch.setattr(module.AutoModelForCausalLM, "from_config", lambda *args, **kwargs: ScalarToy())
    with pytest.raises(HF32Error) as caught:
        module.load_sharded_model(source, tmp_path, "cpu", expected_config_sha256=config_hash,
                                  profile=profile)
    assert type(caught.value) is HF32Error and str(caught.value) == "CONFIG"
    assert (caught.value.code, caught.value.check) == (ErrorCode.CONFIG, Check.LOAD)
    value = torch.ones((), dtype=torch.bfloat16)
    module._copy_tensor(value, scalar)
    assert value.reshape(-1).view(torch.int16).item() == -32768


def test_authenticated_tied_sources_with_disagreeing_words_are_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from quantlab.hf32_load import load_sharded_model

    source, config_hash = _source(tmp_path, True)
    head = next(item for item in source.tensors if item.name == "head.weight")
    raw = bytearray(head.path.read_bytes())
    raw[-2:] = struct.pack("<H", 0x3F80)
    head.path.write_bytes(raw)
    tensors = tuple(item if item.name != head.name else
                    inspect_safetensor(head.path, {head.name: TensorSpec(head.shape, None)})[0]
                    for item in source.tensors)
    anchor = streamed_state_anchor((item.name, item.shape, item.blocks()) for item in tensors)
    source = SourceManifest(tmp_path, REVISION, (), tensors, anchor)
    _factories(monkeypatch, True)
    with pytest.raises(HF32Error) as caught:
        load_sharded_model(source, tmp_path, "cpu", expected_config_sha256=config_hash,
                           profile=_profile(source, True))
    # The tied profile refuses the disagreeing alias words before construction.
    assert (caught.value.code, caught.value.check) == (ErrorCode.INTEGRITY, Check.LOAD)
    assert caught.value.tensor_name == "embedding.weight"


@pytest.mark.parametrize("resident,stage,corruption", [
    ("strict", "forward", "alias"), ("strict", "forward", "buffer"),
    ("strict", "forward", "attention"), ("native", "placement", "buffer"),
    ("native", "forward", "alias"), ("native", "forward", "buffer"),
    ("native", "forward", "attention"), ("native", "forward", "word"),
    ("native", "construction", "alias"), ("native", "construction", "buffer"),
])
def test_sequential_comparison_rejects_mutated_live_invariants(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, resident: str, stage: str, corruption: str,
) -> None:
    import quantlab.hf32_load as module

    source, config_hash = _source(tmp_path, True)
    refs = _factories(monkeypatch, True)
    native_ids: set[int] = set()

    def corrupt(model: Toy) -> None:
        if corruption == "alias":
            model.head.weight = torch.nn.Parameter(model.head.weight.clone())
        elif corruption == "buffer":
            model.positions.add_(1)
        elif corruption == "attention":
            model.config._attn_implementation = "sdpa"
        else:
            with torch.no_grad():
                model.embedding.weight[0, 0] = 1

    def targeted(model: Toy) -> bool:
        return (id(model) in native_ids) == (resident == "native")

    original_to, original_forward = Toy.to, Toy.forward

    def placed(model: Toy, *, device: str) -> Toy:
        result = original_to(model, device=device)
        if targeted(model) and stage == "placement":
            corrupt(model)
        return result

    def forward(model: Toy, input_ids: torch.Tensor) -> SimpleNamespace:
        result = original_forward(model, input_ids)
        if targeted(model) and stage == "forward":
            corrupt(model)
        return result

    def native(*args: object, **kwargs: object) -> Toy:
        assert all(ref() is None for ref in refs), "strict model was not released"
        toy = Toy(True)
        state = toy.state_dict()
        with torch.no_grad():
            for tensor in source.tensors:
                state[tensor.name].copy_(torch.frombuffer(bytearray(b"".join(tensor.blocks())),
                                                        dtype=torch.bfloat16).reshape(tensor.shape))
        native_ids.add(id(toy))
        refs.append(weakref.ref(toy))
        if targeted(toy) and stage == "construction":
            corrupt(toy)
        return toy

    monkeypatch.setattr(Toy, "to", placed)
    monkeypatch.setattr(Toy, "forward", forward)
    monkeypatch.setattr(module.AutoModelForCausalLM, "from_pretrained", native)
    with pytest.raises(HF32Error):
        module.compare_original_loads(source, tmp_path, torch.tensor([[0, 1, 2]]), "cpu",
                                      expected_config_sha256=config_hash,
                                      profile=_profile(source, True))



def test_sequential_real_shards_retain_only_fixed_cpu_slices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import quantlab.hf32_load as module

    source, config_hash = _source(tmp_path, False)
    tensors: list[SourceTensor] = []
    for item in source.tensors:
        name, shape = item.name, (96, 2)
        raw = b"".join(item.blocks()) * 24
        header = json.dumps({name: {"dtype": "BF16", "shape": list(shape),
                                   "data_offsets": [0, len(raw)]}}, separators=(",", ":")).encode()
        path = tmp_path / (name + ".safetensors")
        path.write_bytes(struct.pack("<Q", len(header)) + header + raw)
        tensors.extend(inspect_safetensor(path, {name: TensorSpec(shape, None)}))
    anchor = streamed_state_anchor((item.name, item.shape, item.blocks()) for item in tensors)
    source = SourceManifest(tmp_path, REVISION, (), tuple(tensors), anchor)
    residents: list[weakref.ReferenceType[Toy]] = []
    full_logits: list[weakref.ReferenceType[torch.Tensor]] = []
    slices: list[weakref.ReferenceType[torch.Tensor]] = []
    slice_shapes: list[tuple[int, ...]] = []

    class WideToy(Toy):
        def __init__(self) -> None:
            super().__init__(False)
            self.embedding = torch.nn.Embedding(96, 2, dtype=torch.bfloat16)
            self.head = torch.nn.Linear(2, 96, bias=False, dtype=torch.bfloat16)

        def forward(self, input_ids: torch.Tensor) -> SimpleNamespace:
            result = super().forward(input_ids)
            assert result.logits.shape == (1, 32, 96)
            full_logits.append(weakref.ref(result.logits))
            return result

    def strict(*args: object, **kwargs: object) -> WideToy:
        assert all(ref() is None for ref in residents)
        model = WideToy()
        residents.append(weakref.ref(model))
        return model

    def native(*args: object, **kwargs: object) -> WideToy:
        assert all(ref() is None for ref in residents), "two models remain resident"
        assert all(ref() is None for ref in full_logits), "full forward logits escaped"
        retained = [value for ref in slices if (value := ref()) is not None]
        assert len(retained) == 1
        assert retained[0].device.type == "cpu" and retained[0].shape == (8, 64)
        model = WideToy()
        state = model.state_dict()
        with torch.no_grad():
            for item in source.tensors:
                state[item.name].copy_(torch.frombuffer(bytearray(b"".join(item.blocks())),
                                                      dtype=torch.bfloat16).reshape(item.shape))
        residents.append(weakref.ref(model))
        return model

    slice_logits = module._slice_logits

    def observed_slice(model: torch.nn.Module, tokens: torch.Tensor) -> torch.Tensor:
        assert tokens.device.type == "cpu" and tokens.shape == (1, 32)
        result = slice_logits(model, tokens)
        slices.append(weakref.ref(result))
        slice_shapes.append(tuple(result.shape))
        assert all(ref() is None for ref in full_logits)
        return result

    monkeypatch.setattr(module.AutoConfig, "from_pretrained", lambda *args, **kwargs: object())
    monkeypatch.setattr(module.AutoModelForCausalLM, "from_config", strict)
    monkeypatch.setattr(module.AutoModelForCausalLM, "from_pretrained", native)
    monkeypatch.setattr(module, "_slice_logits", observed_slice)
    result = module.compare_original_loads(source, tmp_path, torch.arange(32)[None, :], "cpu",
                                           expected_config_sha256=config_hash,
                                           profile=_profile(source, False))
    assert result["passed"] and result["slice_shape"] == [8, 64]
    assert slice_shapes == [(8, 64)] * 3
    assert all(ref() is None for ref in residents)
    assert all(ref() is None for ref in full_logits)
    assert all(ref() is None for ref in slices)



@pytest.mark.parametrize("tied", [True, False])
def test_genuine_qwen3_sharded_native_and_strict_parity(tmp_path: Path, tied: bool) -> None:
    """Actual local Transformers factories, with no pretrained or cached assets."""
    import gc

    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM, Qwen3Config

    from quantlab.hf32_load import compare_original_loads, load_sharded_model
    from quantlab.load import _aliases, _raw

    # Transformers exposes Qwen3Config without typed constructor annotations.
    config = Qwen3Config(vocab_size=32, hidden_size=16, intermediate_size=32,  # type: ignore[no-untyped-call]
                         num_hidden_layers=1, num_attention_heads=2,
                         num_key_value_heads=1, head_dim=8, max_position_embeddings=64,
                         tie_word_embeddings=tied, attention_dropout=0.0)
    config.save_pretrained(tmp_path)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(431)
        generated = cast(torch.nn.Module, AutoModelForCausalLM.from_config(  # type: ignore[no-untyped-call]
            config, torch_dtype=torch.bfloat16, attn_implementation="eager"))
    resident = weakref.ref(generated)
    expected_aliases = _aliases(generated)
    expected_anchor = state_digest(generated.state_dict())
    weight_map: dict[str, str] = {}
    tensors: list[SourceTensor] = []
    # Store every physical state name, including both tied aliases, in real shards.
    for index, (name, value) in enumerate(sorted(generated.state_dict().items())):
        shard = f"model-{index:05d}.safetensors"
        save_file({name: value.detach().contiguous().clone()}, str(tmp_path / shard),
                  metadata={"format": "pt"})
        weight_map[name] = shard
        tensors.extend(inspect_safetensor(tmp_path / shard,
                       {name: TensorSpec(tuple(value.shape), None)}))
    del value, generated
    gc.collect()
    assert resident() is None
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": sum(item.nbytes for item in tensors)},
        "weight_map": weight_map,
    }), encoding="utf-8")
    assert len(set(weight_map.values())) > 1
    source = SourceManifest(tmp_path, REVISION, (), tuple(tensors),
                            streamed_state_anchor((item.name, item.shape, item.blocks())
                                                  for item in tensors))
    assert source.state_anchor == expected_anchor
    config_hash = hashlib.sha256((tmp_path / "config.json").read_bytes()).hexdigest()
    profile = source_profile(source, tie_word_embeddings=tied)
    strict, audit = load_sharded_model(source, tmp_path, "cpu",
                                       expected_config_sha256=config_hash, profile=profile)
    strict_ref = weakref.ref(strict)
    assert state_digest(strict.state_dict()) == expected_anchor
    assert _aliases(strict) == audit["tied_storage_groups"] == expected_aliases
    assert expected_aliases == ([["lm_head.weight", "model.embed_tokens.weight"]] if tied else [])
    del strict
    gc.collect()
    assert strict_ref() is None
    tokens = torch.arange(12, dtype=torch.long)[None, :]
    token_words = _raw(tokens)
    result = compare_original_loads(source, tmp_path, tokens, "cpu",
                                    expected_config_sha256=config_hash, profile=profile)
    assert result["passed"] and result["repeat_bit_identical"]
    assert result["source_state_sha256"] == expected_anchor
    assert result["max_abs_diff"] == 0.0 and result["slice_shape"] == [8, 32]
    assert result["token_sha256"] == hashlib.sha256(token_words).hexdigest()
    assert _raw(tokens) == token_words
    assert len(cast(list[float], result["state_hash_seconds"])) == 6
