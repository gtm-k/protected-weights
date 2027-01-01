"""One strict, shared BF16/eager loader; no arm-specific inference fallback."""

from __future__ import annotations

import gc
import hashlib
import os
import random
from pathlib import Path
from typing import cast

import numpy as np
import torch
from transformers import AutoConfig as AutoConfig
from transformers import AutoModelForCausalLM as AutoModelForCausalLM

from quantlab import ErrorCode, ErrorSection, PilotError, state_digest

SOURCE_SHA256 = "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"


def deterministic_settings() -> dict[str, object]:
    """Apply the same explicit flags before any model construction."""
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    random.seed(2129)
    np.random.seed(2129)
    torch.manual_seed(2129)
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return _deterministic_flags()


def _deterministic_flags() -> dict[str, object]:
    return {
        "seed": 2129,
        "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
    }


def _raw(tensor: torch.Tensor) -> bytes:
    return tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


def _buffers(model: torch.nn.Module) -> dict[str, str]:
    return {
        name: hashlib.sha256(
            str(value.dtype).encode("ascii")
            + repr(tuple(value.shape)).encode("ascii")
            + _raw(value)
        ).hexdigest()
        for name, value in model.named_buffers(remove_duplicate=False)
    }


def _aliases(model: torch.nn.Module) -> list[list[str]]:
    groups: dict[tuple[str, int, int, tuple[int, ...], tuple[int, ...]], list[str]] = {}
    for name, value in model.named_parameters(remove_duplicate=False):
        identity = (
            str(value.device),
            value.untyped_storage().data_ptr(),
            int(value.storage_offset()),
            tuple(value.shape),
            tuple(value.stride()),
        )
        groups.setdefault(identity, []).append(name)
    return sorted(sorted(names) for names in groups.values() if len(names) > 1)


def load_model(
    state: dict[str, torch.Tensor], config_dir: Path, device: str
) -> tuple[torch.nn.Module, dict[str, object]]:
    flags = deterministic_settings()
    expected_digest = state_digest(state)
    config = AutoConfig.from_pretrained(
        str(config_dir), local_files_only=True, trust_remote_code=False
    )
    model = cast(
        torch.nn.Module,
        AutoModelForCausalLM.from_config(  # type: ignore[no-untyped-call]  # Pinned factory is untyped.
            config, torch_dtype=torch.bfloat16, attn_implementation="eager"
        ),
    )
    initial_buffers, initial_aliases = _buffers(model), _aliases(model)
    initialized = model.state_dict()
    if set(initialized) != set(state):
        raise PilotError(ErrorCode.INTEGRITY, ErrorSection.LOAD)
    for name, value in state.items():
        if value.dtype != initialized[name].dtype or value.shape != initialized[name].shape:
            raise PilotError(ErrorCode.INTEGRITY, ErrorSection.LOAD)
    try:
        model.load_state_dict(state, strict=True, assign=False)
    except RuntimeError as error:
        raise PilotError(ErrorCode.INTEGRITY, ErrorSection.LOAD) from error
    tie = getattr(model, "tie_weights", None)
    if not callable(tie):
        raise PilotError(ErrorCode.CONFIG, ErrorSection.LOAD)
    tie()
    # Persistent buffers must match supplied state; nonpersistent buffers retain construction bits.
    persistent_names = set(initialized)
    after_buffers = _buffers(model)
    for name, digest in initial_buffers.items():
        if name not in persistent_names and after_buffers.get(name) != digest:
            raise PilotError(ErrorCode.INTEGRITY, ErrorSection.LOAD)
    if _aliases(model) != initial_aliases:
        raise PilotError(ErrorCode.INTEGRITY, ErrorSection.LOAD)
    if any(value.dtype != torch.bfloat16 for value in model.parameters()):
        raise PilotError(ErrorCode.INTEGRITY, ErrorSection.LOAD)
    if getattr(getattr(model, "config", None), "_attn_implementation", None) != "eager":
        raise PilotError(ErrorCode.CONFIG, ErrorSection.LOAD)
    live = model.state_dict()
    for name, expected in state.items():
        if (
            live[name].dtype != expected.dtype
            or live[name].shape != expected.shape
            or _raw(live[name]) != _raw(expected)
        ):
            raise PilotError(ErrorCode.INTEGRITY, ErrorSection.LOAD)
    before = state_digest(live)
    if before != expected_digest:
        raise PilotError(ErrorCode.INTEGRITY, ErrorSection.LOAD)
    model.to(device=device)
    model.eval()
    after = state_digest(model.state_dict())
    if _buffers(model) != after_buffers or _aliases(model) != initial_aliases:
        raise PilotError(ErrorCode.INTEGRITY, ErrorSection.LOAD)
    if after != before:
        raise PilotError(ErrorCode.INTEGRITY, ErrorSection.LOAD)
    if _deterministic_flags() != flags:
        raise PilotError(ErrorCode.CONFIG, ErrorSection.LOAD)
    return model, {
        "all_params_bf16": True,
        "attention": "eager",
        "config_sha256": hashlib.sha256((config_dir / "config.json").read_bytes()).hexdigest(),
        "buffer_hashes": _buffers(model),
        "tied_storage_groups": _aliases(model),
        "strict_state_bits": True,
        "state_sha256_before": before,
        "state_sha256_after": after,
        "deterministic_flags": flags,
    }


def _logits(model: torch.nn.Module, token_ids: torch.Tensor) -> torch.Tensor:
    output = model(input_ids=token_ids)
    logits = getattr(output, "logits", None)
    if not isinstance(logits, torch.Tensor):
        raise PilotError(ErrorCode.CONFIG, ErrorSection.SMOKE)
    if not bool(torch.isfinite(logits).all()):
        raise PilotError(ErrorCode.NONFINITE, ErrorSection.SMOKE)
    return logits


def native_reference_smoke(
    live_model: torch.nn.Module, config_dir: Path, token_ids: torch.Tensor
) -> dict[str, object]:
    # Original only: refuse an asset-only custom directory and verify pinned bytes.
    source = config_dir / "model.safetensors"
    digest = hashlib.sha256()
    with source.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != SOURCE_SHA256:
        raise PilotError(ErrorCode.INTEGRITY, ErrorSection.SMOKE)
    flags = deterministic_settings()
    device = next(live_model.parameters()).device
    tokens = token_ids.to(device=device)
    reference = cast(
        torch.nn.Module,
        AutoModelForCausalLM.from_pretrained(
            str(config_dir),
            local_files_only=True,
            trust_remote_code=False,
            torch_dtype=torch.bfloat16,
            attn_implementation="eager",
        ),
    )
    reference.to(device=device).eval()
    try:
        if (
            any(value.dtype != torch.bfloat16 for value in reference.parameters())
            or getattr(getattr(reference, "config", None), "_attn_implementation", None) != "eager"
            or _deterministic_flags() != flags
        ):
            raise PilotError(ErrorCode.CONFIG, ErrorSection.SMOKE)
        with torch.inference_mode():
            first = _logits(live_model, tokens)
            repeated = _logits(live_model, tokens)
            native = _logits(reference, tokens)
        if _deterministic_flags() != flags:
            raise PilotError(ErrorCode.CONFIG, ErrorSection.SMOKE)
        if first.shape != native.shape or _raw(first) != _raw(repeated):
            raise PilotError(ErrorCode.INTEGRITY, ErrorSection.SMOKE)
        if not torch.allclose(first.float(), native.float(), atol=1e-5, rtol=1e-5):
            raise PilotError(ErrorCode.INTEGRITY, ErrorSection.SMOKE)
        return {
            "passed": True,
            "repeat_bit_identical": True,
            "max_abs_diff": float((first.float() - native.float()).abs().max()),
            "atol": 1e-5,
            "rtol": 1e-5,
            "reference_sha256": SOURCE_SHA256,
        }
    finally:
        del reference
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
