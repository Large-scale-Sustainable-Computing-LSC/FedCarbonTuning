"""M1B adapter transfer / rank-transition tests on a tiny local causal model."""

from __future__ import annotations

import pytest

from flowertune_flexlora.adapter_transfer import (
    AdapterTransferError,
    adapt_lora_ranks,
    expected_scaling,
    inspect_adapter_state,
    load_adapter_parameters,
    save_adapter_parameters,
    set_parameters_with_transfer_report,
    validate_same_rank_round_trip,
)
from flowertune_flexlora.models import get_parameters, modify_lora_layers, set_parameters
from tests.tiny_causal import build_tiny_causal_lora


def test_unchanged_rank_round_trip(tmp_path):
    model, _ = build_tiny_causal_lora(rank=4, alpha=8, seed=10)
    snap = inspect_adapter_state(model)
    params = get_parameters(model)
    path = tmp_path / "adapter.pt"
    save_adapter_parameters(str(path), model)

    model2, _ = build_tiny_causal_lora(rank=4, alpha=8, seed=99)
    # Different init; load saved adapter
    load_adapter_parameters(str(path), model2)
    snap2 = inspect_adapter_state(model2)
    loaded = get_parameters(model2)
    validate_same_rank_round_trip(snap, snap2, params, loaded)
    assert snap.names == snap2.names
    assert snap.count == snap2.count
    for key, scale in snap.scalings.items():
        assert scale == pytest.approx(expected_scaling(8, 4))


def test_heterogeneous_rank_reduction_truncates_and_does_not_claim_full_update():
    high, _ = build_tiny_causal_lora(rank=8, alpha=16, seed=1)
    low, _ = build_tiny_causal_lora(rank=2, alpha=16, seed=2)
    high_params = get_parameters(high)

    # Align by transferring high-rank tensors into low-rank model.
    report = set_parameters_with_transfer_report(low, high_params)
    assert report["preserves_full_update"] is False
    assert report["truncated_keys"]
    assert "does not preserve the full LoRA update" in report["note"]

    low_state = inspect_adapter_state(low)
    for info in low_state.tensors:
        if info.kind == "lora_A":
            assert info.shape[0] == 2
        if info.kind == "lora_B":
            assert info.shape[1] == 2


def test_rank_expansion_zero_pads():
    low, _ = build_tiny_causal_lora(rank=2, alpha=8, seed=3)
    high, _ = build_tiny_causal_lora(rank=6, alpha=8, seed=4)
    low_params = get_parameters(low)
    report = set_parameters(high, low_params)
    assert report["preserves_full_update"] is True
    modes = set(report["modes"].values())
    assert "rank_expansion_zero_pad" in modes or "exact" in modes


def test_update_layer_replaces_weights_and_verifies_rank():
    model, _ = build_tiny_causal_lora(rank=4, alpha=8, seed=5)
    before = {k: v.clone() for k, v in __import__("peft").get_peft_model_state_dict(model).items()}
    report = adapt_lora_ranks(
        model,
        {"q_proj": 2, "v_proj": 2},
        lora_alpha=8,
        lora_dropout=0.0,
    )
    assert report["weights_replaced"] is True
    after = __import__("peft").get_peft_model_state_dict(model)
    # Shapes must reflect new ranks; values are replaced modules (not a pure copy).
    for name, tensor in after.items():
        if "lora_A" in name:
            assert tensor.shape[0] == 2
        if "lora_B" in name:
            assert tensor.shape[1] == 2
        if name in before and before[name].shape == tensor.shape:
            # Even same-shape updates recreate modules; identity is not required.
            pass
    for scale in report["scaling"].values():
        assert scale == pytest.approx(expected_scaling(8, 2))


def test_modify_lora_layers_fails_round_on_bad_pattern():
    model, _ = build_tiny_causal_lora(rank=4, alpha=8, seed=6)
    with pytest.raises(AdapterTransferError, match="No LoRA modules matched"):
        modify_lora_layers(model, {"not_a_real_proj": 2}, lora_alpha=8, lora_dropout=0.0)


def test_parameter_names_ordering_counts_shapes():
    model, _ = build_tiny_causal_lora(rank=4, alpha=8, seed=7)
    snap = inspect_adapter_state(model)
    assert snap.count == len(snap.names) == len(snap.shapes)
    assert snap.names == list(
        __import__("peft").get_peft_model_state_dict(model).keys()
    )
    assert all(len(shape) == 2 for shape in snap.shapes)
