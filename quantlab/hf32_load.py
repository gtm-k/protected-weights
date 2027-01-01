"""Strict descriptor-based BF16 shard loading and one-resident Original smoke.

The production worker supplies a previously authenticated source/dense receipt.
This low-level loader reads bounded source blocks into one materialized model;
it never builds a dictionary of CPU copies of the full state.
"""

from __future__ import annotations

import gc
import hashlib
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import FrameType
from typing import cast

import torch
from transformers import AutoConfig as AutoConfig
from transformers import AutoModelForCausalLM as AutoModelForCausalLM

from quantlab import PilotError, state_digest
from quantlab.hf32_contract import (
    Check,
    ErrorCode,
    HF32Error,
    Profile,
    check_tied_alias,
    digest,
    streamed_state_anchor,
)
from quantlab.hf32_source import (
    SourceManifest,
    SourceTensor,
    checked_regular_file,
    file_digests,
    iter_source_tensors,
)
from quantlab.load import (
    _aliases,
    _buffers,
    _deterministic_flags,
    _raw,
    deterministic_settings,
)


def _config_hash(config_dir: Path, expected: str) -> str:
    path = config_dir / "config.json"
    if checked_regular_file(path).st_size > 8 * 2**20:
        raise HF32Error(ErrorCode.CONFIG, check=Check.LOAD)
    actual = file_digests(path)[1]
    if actual != digest(expected):
        raise HF32Error(ErrorCode.FREEZE_MISMATCH, check=Check.SOURCE_CONFIG)
    return actual


def _timed_state(model: torch.nn.Module, timings: list[float]) -> str:
    begin = time.perf_counter()
    try:
        # Existing historical tensor-at-time implementation, unchanged.
        return state_digest(model.state_dict())
    finally:
        timings.append(time.perf_counter() - begin)



@contextmanager
def observe_state_hashes() -> Iterator[list[dict[str, object]]]:
    """Measure original digest calls in this thread without replacing the callable.

    Wrap scoring in this scope and retain the yielded observations with its load
    audit. Each entry gives the caller, source line and measured wall seconds,
    including on digest failure. Existing profiling callbacks are forwarded and
    restored on every scope exit. Opaque native profiler hooks are refused
    before mutation. No frame or model is retained in the records.
    """
    observations: list[dict[str, object]] = []
    active: dict[int, tuple[int, str, int]] = {}
    previous = sys.getprofile()
    if previous is not None and not callable(previous):
        raise HF32Error(ErrorCode.CONFIG, check=Check.LOAD)
    code, namespace = state_digest.__code__, state_digest.__globals__

    def profile(frame: FrameType, event: str, arg: object) -> None:
        if frame.f_code is code and frame.f_globals is namespace:
            if event == "call":
                begin = time.perf_counter_ns()
                caller = frame.f_back
                name = (f"{caller.f_globals.get('__name__', '')}.{caller.f_code.co_name}"
                        if caller is not None else "unknown")
                active[id(frame)] = (begin, name, caller.f_lineno if caller is not None else 0)
            elif event == "return":
                end = time.perf_counter_ns()
                started = active.pop(id(frame), None)
                if started is not None:
                    begin, name, line = started
                    observations.append({"caller": name, "line": line,
                                         "seconds": (end - begin) / 1_000_000_000,
                                         "returned": isinstance(arg, str)})
        if previous is not None:
            previous(frame, event, arg)

    try:
        sys.setprofile(profile)
        yield observations
    finally:
        sys.setprofile(previous)


def _validate_words(model: torch.nn.Module, tensors: tuple[SourceTensor, ...]) -> None:
    live = model.state_dict()  # Views only; never clone a complete model state.
    if set(live) != {tensor.name for tensor in tensors}:
        raise HF32Error(check=Check.LOAD)
    for tensor in tensors:
        value = live[tensor.name]
        if (value.dtype != torch.bfloat16 or tuple(value.shape) != tensor.shape
                or value.device.type == "meta" or value.layout != torch.strided
                or not bool(torch.isfinite(value).all())
                or hashlib.sha256(_raw(value)).hexdigest() != tensor.sha256):
            raise HF32Error(check=Check.LOAD, tensor_name=tensor.name,
                            shard_id=tensor.shard_id)
    if (any(value.dtype != torch.bfloat16 for value in model.parameters())
            or getattr(getattr(model, "config", None), "_attn_implementation", None) != "eager"):
        raise HF32Error(ErrorCode.CONFIG, check=Check.LOAD)


def _on_device(model: torch.nn.Module, device: str) -> bool:
    expected = torch.device(device)
    return all(value.device.type == expected.type and (
        expected.type == "cpu" or expected.index is None or value.device.index == expected.index
    ) for value in (*model.parameters(), *model.buffers()))


def _comparison_invariants(model: torch.nn.Module, audit: dict[str, object], device: str) -> bool:
    return (
        _aliases(model) == audit["tied_storage_groups"]
        and _buffers(model) == audit["buffer_hashes"]
        and _deterministic_flags() == audit["deterministic_flags"]
        and getattr(getattr(model, "config", None), "_attn_implementation", None) == "eager"
        and all(not module.training for module in model.modules())
        and _on_device(model, device)
    )


def _check_profile(source: SourceManifest, profile: Profile) -> None:
    """The source must be this profile's revision and exact tensor list, aliases equal."""
    specs = profile.tensor_specs()
    if source.revision != profile.revision or [
        (tensor.name, tensor.shape, tensor.role) for tensor in source.tensors
    ] != [(name, spec.shape, spec.role) for name, spec in specs.items()]:
        raise HF32Error(ErrorCode.CONFIG, check=Check.LOAD)
    check_tied_alias(
        profile, {tensor.name: tensor.sha256 for tensor in source.tensors}, check=Check.LOAD
    )


def _copy_tensor(value: torch.Tensor, source: SourceTensor) -> None:
    if (value.dtype != torch.bfloat16 or tuple(value.shape) != source.shape
            or value.device.type != "cpu" or not value.is_contiguous()
            or value.numel() * 2 != source.nbytes):
        raise HF32Error(check=Check.LOAD, tensor_name=source.name, shard_id=source.shard_id)
    destination = value.reshape(-1).view(torch.uint8)
    offset = 0
    with torch.no_grad():
        for raw in source.blocks():
            chunk = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
            destination[offset:offset + len(raw)].copy_(chunk)
            offset += len(raw)
            del chunk, raw
    if offset != destination.numel():
        raise HF32Error(ErrorCode.COUNT, check=Check.LOAD, tensor_name=source.name)


def load_sharded_model(
    source: SourceManifest, config_dir: Path, device: str, *, expected_config_sha256: str,
    profile: Profile,
) -> tuple[torch.nn.Module, dict[str, object]]:
    """Load exact physical names/words, preserving constructed aliases and buffers.

    Construction is materialized CPU BF16. Alias evidence is storage identity of
    real tensors before and after loading/placement, never meta data pointers.
    Source descriptors are metadata; only one bounded block is copied at a time.
    The source must be ``profile``'s, and the constructed model's alias groups
    must be exactly ``profile.tied_groups()``.
    """
    timings: list[float] = []
    try:
        _check_profile(source, profile)
        flags = deterministic_settings()
        config_hash = _config_hash(config_dir, expected_config_sha256)
        tensors = tuple(iter_source_tensors(source))
        begin = time.perf_counter()
        source_anchor = streamed_state_anchor((item.name, item.shape, item.blocks()) for item in tensors)
        source_seconds = time.perf_counter() - begin
        if not tensors or source_anchor != digest(source.state_anchor):
            raise HF32Error(check=Check.STATE_ANCHOR)
        config = AutoConfig.from_pretrained(str(config_dir), local_files_only=True,
                                            trust_remote_code=False)
        model = cast(torch.nn.Module, AutoModelForCausalLM.from_config(  # type: ignore[no-untyped-call]
            config, torch_dtype=torch.bfloat16, attn_implementation="eager",
        ))
        # Reject meta factories before any pointer-based alias operation.
        if any(value.device.type == "meta" for value in model.state_dict().values()):
            raise HF32Error(ErrorCode.CONFIG, check=Check.LOAD)
        aliases, buffers = _aliases(model), _buffers(model)
        if aliases != profile.tied_groups():
            raise HF32Error(ErrorCode.CONFIG, check=Check.LOAD)
        state = model.state_dict()
        if set(state) != {item.name for item in tensors}:
            raise HF32Error(check=Check.LOAD)
        for item in tensors:
            _copy_tensor(state[item.name], item)
        del state
        tie = getattr(model, "tie_weights", None)
        if not callable(tie):
            raise HF32Error(ErrorCode.CONFIG, check=Check.LOAD)
        tie()
        loaded_buffers = _buffers(model)
        persistent_names = {item.name for item in tensors}
        if (_aliases(model) != aliases or any(
            loaded_buffers.get(name) != value for name, value in buffers.items()
            if name not in persistent_names
        )):
            raise HF32Error(check=Check.LOAD)
        _validate_words(model, tensors)
        before = _timed_state(model, timings)
        if before != source_anchor:
            raise HF32Error(check=Check.STATE_ANCHOR)
        model.to(device=device)
        model.eval()
        _validate_words(model, tensors)
        after = _timed_state(model, timings)
        if (after != before or not _on_device(model, device)
                or _aliases(model) != aliases or _buffers(model) != loaded_buffers
                or _deterministic_flags() != flags
                or _config_hash(config_dir, expected_config_sha256) != config_hash):
            raise HF32Error(check=Check.LOAD)
        return model, {
            "all_params_bf16": True, "attention": "eager", "config_sha256": config_hash,
            "buffer_hashes": loaded_buffers, "tied_storage_groups": aliases,
            "strict_state_bits": True, "state_sha256_before": before, "state_sha256_after": after,
            "deterministic_flags": flags, "state_hash_seconds": timings,
            "source_hash_seconds": source_seconds,
        }
    except (PilotError, OSError, RuntimeError, ValueError, TypeError) as error:
        raise HF32Error(check=Check.LOAD) from error


def _slice_logits(model: torch.nn.Module, tokens: torch.Tensor) -> torch.Tensor:
    device = next(model.parameters()).device
    with torch.inference_mode():
        output = model(input_ids=tokens.to(device=device))
        raw = getattr(output, "logits", None)
        if (not isinstance(raw, torch.Tensor) or raw.ndim != 3 or raw.shape[:2] != tokens.shape
                or raw.shape[-1] < 1 or not bool(torch.isfinite(raw).all())):
            raise HF32Error(ErrorCode.NONFINITE, check=Check.DEV_SMOKE)
        # Copy only fixed slices to CPU before releasing this model and its logits.
        result = raw[0, :8, :64].detach().cpu().clone()
        del raw, output
        return result


def _release_device(device: str) -> None:
    gc.collect()
    if torch.device(device).type == "cuda":
        torch.cuda.empty_cache()


def compare_original_loads(
    source: SourceManifest, config_dir: Path, token_ids: torch.Tensor, device: str, *,
    expected_config_sha256: str, profile: Profile,
) -> dict[str, object]:
    """Strict Original followed by native Original; never two model residents.

    Retain at most a 1x32 CPU token slice and an 8x64 CPU logit slice between
    loads. Source/package construction, full scoring and orchestration are not
    performed by this smoke function.
    """
    if (token_ids.dtype != torch.long or token_ids.ndim != 2 or token_ids.shape[0] != 1
            or not 0 < token_ids.shape[1] <= 32 or bool((token_ids < 0).any())):
        raise HF32Error(ErrorCode.CONFIG, check=Check.DEV_SMOKE)
    tokens = token_ids.detach().cpu().clone()
    timings: list[float] = []
    try:
        model, strict_audit = load_sharded_model(source, config_dir, device,
                                                expected_config_sha256=expected_config_sha256,
                                                profile=profile)
        try:
            first = _slice_logits(model, tokens)
            repeated = _slice_logits(model, tokens)
            _validate_words(model, tuple(iter_source_tensors(source)))
            if (_raw(first) != _raw(repeated)
                    or not _comparison_invariants(model, strict_audit, device)
                    or _config_hash(config_dir, expected_config_sha256) != expected_config_sha256
                    or _timed_state(model, timings) != source.state_anchor):
                raise HF32Error(check=Check.DEV_SMOKE)
            del repeated
        finally:
            del model
            _release_device(device)
        flags = deterministic_settings()
        _config_hash(config_dir, expected_config_sha256)
        native = cast(torch.nn.Module, AutoModelForCausalLM.from_pretrained(
            str(config_dir), local_files_only=True, trust_remote_code=False,
            torch_dtype=torch.bfloat16, attn_implementation="eager",
        ))
        try:
            tensors = tuple(iter_source_tensors(source))
            _validate_words(native, tensors)
            if (not _on_device(native, "cpu")
                    or _aliases(native) != strict_audit["tied_storage_groups"]
                    or _buffers(native) != strict_audit["buffer_hashes"]
                    or _timed_state(native, timings) != source.state_anchor):
                raise HF32Error(check=Check.DEV_SMOKE)
            native.to(device=device).eval()
            _validate_words(native, tensors)
            if (not _comparison_invariants(native, strict_audit, device)
                    or _timed_state(native, timings) != source.state_anchor):
                raise HF32Error(check=Check.DEV_SMOKE)
            result = _slice_logits(native, tokens)
            _validate_words(native, tensors)
            if (first.shape != result.shape
                    or not _comparison_invariants(native, strict_audit, device)
                    or not torch.allclose(first.float(), result.float(), atol=1e-5, rtol=1e-5)
                    or _timed_state(native, timings) != source.state_anchor
                    or _deterministic_flags() != flags
                    or _config_hash(config_dir, expected_config_sha256) != expected_config_sha256):
                raise HF32Error(check=Check.DEV_SMOKE)
            return {
                "passed": True, "repeat_bit_identical": True,
                "max_abs_diff": float((first.float() - result.float()).abs().max()),
                "atol": 1e-5, "rtol": 1e-5, "slice_shape": list(first.shape),
                "token_sha256": hashlib.sha256(_raw(tokens)).hexdigest(),
                "state_hash_seconds": [*cast(list[float], strict_audit["state_hash_seconds"]), *timings],
                "source_state_sha256": source.state_anchor,
            }
        finally:
            del native
            _release_device(device)
    except (PilotError, OSError, RuntimeError, ValueError, TypeError) as error:
        raise HF32Error(check=Check.DEV_SMOKE) from error
