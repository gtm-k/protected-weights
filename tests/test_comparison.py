"""Synthetic matched-count numerical and package contract tests."""

from pathlib import Path
from typing import cast

import numpy as np
import pytest
import torch


def test_random_golden_and_zero_group_rng_contract() -> None:
    from quantlab.comparison_numerics import RandomSelector

    selector = RandomSelector()
    source = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 127]], dtype=torch.bfloat16)
    result = selector.encode(source.view(torch.uint16).numpy())
    assert result.mask.tolist() == [[False, True, True, False, True, True, False, False]]
    assert result.scales.tolist() == [63.5]
    assert (
        result.words.tolist()
        == torch.tensor([[0, 1, 2, 0, 4, 5, 0, 127]], dtype=torch.bfloat16)
        .view(torch.uint16)
        .tolist()
    )
    empty = selector.encode(np.zeros((1, 8), dtype=np.uint16))
    assert not empty.mask.any()
    assert empty.scales.tolist() == [1.0]
    second = selector.encode(source.view(torch.uint16).numpy())
    assert second.mask.tolist() == [[True, False, True, False, False, True, True, False]]


def test_chunk_size_and_dictionary_order_do_not_change_random_package(tmp_path: Path) -> None:
    from quantlab.comparison import build_package, validate_random_package
    from quantlab.comparison_decoder import decode_package, inventory_files

    state = {
        "z": torch.linspace(-1, 1, 4 * 133).reshape(4, 133).bfloat16(),
        "a": torch.tensor([-0.0, 1.0], dtype=torch.bfloat16),
    }
    a, b = tmp_path / "a", tmp_path / "b"
    build_package(state, {"z"}, a, "random3-seed2129", chunk_rows=1)
    build_package(dict(reversed(list(state.items()))), {"z"}, b, "random3-seed2129", chunk_rows=3)
    assert inventory_files(a) == inventory_files(b)
    decoded = decode_package(a)
    assert torch.equal(decoded["a"].view(torch.int16), state["a"].view(torch.int16))
    assert validate_random_package(state, {"z"}, a)["groups"] == 8
    assert decoded["z"].shape == (4, 133)


def test_pack_rejects_reserved_codes_nonzero_padding_and_hash_corruption(tmp_path: Path) -> None:
    from quantlab.comparison import build_package
    from quantlab.comparison_decoder import decode_package, unpack

    with pytest.raises(ValueError, match="padding"):
        unpack(np.array([255], dtype=np.uint8), 1, 1)
    with pytest.raises(ValueError, match="reserved"):
        unpack(np.array([7], dtype=np.uint8), 1, 3)
    package = tmp_path / "p"
    build_package(
        {"w": torch.ones((1, 8), dtype=torch.bfloat16)}, {"w"}, package, "random3-seed2129"
    )
    payload = package / "tensor-0000.safetensors"
    payload.write_bytes(payload.read_bytes() + b"x")
    with pytest.raises(ValueError, match="inventory"):
        decode_package(package)


def test_numpy_pin_is_enforced_before_random_generation(monkeypatch: pytest.MonkeyPatch) -> None:
    from quantlab.comparison_numerics import RandomSelector

    monkeypatch.setattr(np, "__version__", "0.0")
    with pytest.raises(RuntimeError, match="NumPy"):
        RandomSelector()


def test_payload_target_untouched_and_decoder_overhead_are_separate(tmp_path: Path) -> None:
    from quantlab.comparison import build_package, package_size

    path = tmp_path / "p"
    build_package(
        {"a": torch.ones(3, dtype=torch.bfloat16), "z": torch.ones((1, 128), dtype=torch.bfloat16)},
        {"z"},
        path,
        "random3-seed2129",
    )
    sizes = package_size(path)
    assert sizes["target_payload_bytes"] == (path / "tensor-0001.safetensors").stat().st_size
    assert sizes["untouched_payload_bytes"] == (path / "tensor-0000.safetensors").stat().st_size
    assert sizes["payload_bytes"] == cast(int, sizes["target_payload_bytes"]) + cast(
        int, sizes["untouched_payload_bytes"]
    )
    assert sizes["complete_bytes"] == cast(int, sizes["payload_bytes"]) + cast(
        int, sizes["decoder_vendor_asset_bytes"]
    )


def test_all_selected_and_selected_negative_zero_keep_raw_words(tmp_path: Path) -> None:
    from quantlab.comparison import build_package, validate_random_package
    from quantlab.comparison_decoder import decode_package

    for name, tensor in {
        "all": torch.ones((1, 128), dtype=torch.bfloat16),
        "signed": torch.tensor([[0, -0.0, 2, 3, 4, 5, 6, 127]], dtype=torch.bfloat16),
    }.items():
        package = tmp_path / name
        build_package({"w": tensor}, {"w"}, package, "random3-seed2129")
        validate_random_package({"w": tensor}, {"w"}, package)
        decoded = decode_package(package)["w"].view(torch.uint16)
        if name == "all":
            assert torch.equal(decoded, tensor.view(torch.uint16))
        else:
            assert decoded[0, 1].item() == 0x8000
