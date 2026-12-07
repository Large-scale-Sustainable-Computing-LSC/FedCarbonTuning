"""M1B adapter transfer fidelity regression tests."""

from __future__ import annotations

import pytest
import torch

from flowertune_flexlora.adapter_transfer import (
    PRESERVATION_NOT_PRESERVED,
    PRESERVATION_PRESERVED,
    SCHEMA_LEGACY_POSITIONAL,
    SCHEMA_NAMED,
    TRANSFER_MODE_EXACT,
    TRANSFER_MODE_TRUNCATION,
    TRANSFER_MODE_ZERO_PAD,
    AdapterTransferError,
    adapt_lora_ranks,
    effective_lora_update,
    expected_scaling,
    get_parameters_with_names,
    inspect_adapter_state,
    load_adapter_parameters,
    save_adapter_parameters,
    set_parameters_with_transfer_report,
    validate_same_rank_round_trip,
)
from flowertune_flexlora.models import get_parameters, modify_lora_layers, set_parameters
from tests.tiny_causal import build_tiny_causal_lora


def test_unchanged_rank_named_round_trip(tmp_path):
    model, _ = build_tiny_causal_lora(rank=4, alpha=8, seed=10)
    snap = inspect_adapter_state(model)
    names, params = get_parameters_with_names(model)
    path = tmp_path / "adapter.pt"
    save_adapter_parameters(str(path), model)

    model2, _ = build_tiny_causal_lora(rank=4, alpha=8, seed=99)
    load_adapter_parameters(str(path), model2)
    snap2 = inspect_adapter_state(model2)
    loaded_names, loaded = get_parameters_with_names(model2)
    assert names == loaded_names
    validate_same_rank_round_trip(snap, snap2, params, loaded)
    report = set_parameters(model2, params, source_names=names)
    assert report["schema_mode"] == SCHEMA_NAMED
    assert report["effective_update_preservation"] == PRESERVATION_PRESERVED
    assert all(m == TRANSFER_MODE_EXACT for m in report["modes"].values())


def test_reordered_equal_shaped_tensors_detected_by_schema():
    model, _ = build_tiny_causal_lora(rank=4, alpha=8, seed=1)
    names, params = get_parameters_with_names(model)
    if len(names) < 2:
        pytest.skip("need at least two adapter tensors")
    # Swap first two parameter arrays but keep claimed names in original order
    # would be same as exact; instead pass permuted names with original arrays.
    bad_names = list(names)
    bad_names[0], bad_names[1] = bad_names[1], bad_names[0]
    with pytest.raises(AdapterTransferError, match="name/schema mismatch"):
        set_parameters_with_transfer_report(model, params, source_names=bad_names)


def test_legacy_positional_mode_labelled_unverified():
    model, _ = build_tiny_causal_lora(rank=4, alpha=8, seed=2)
    params = get_parameters(model)
    report = set_parameters(model, params)  # no source_names
    assert report["schema_mode"] == SCHEMA_LEGACY_POSITIONAL
    assert "unverified" in report["note"]


def test_effective_update_sBA_nonzero_exact_and_truncation():
    # Deterministic nonzero A/B factors.
    a = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])  # (2, 3)
    b = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])  # (3, 2)
    scaling = 2.0
    full = effective_lora_update(a, b, scaling)
    assert full.shape == (3, 3)
    assert not torch.allclose(full, torch.zeros_like(full))

    # Truncation to rank 1: full update is not preserved.
    a_t = a[:1, :]
    b_t = b[:, :1]
    truncated = effective_lora_update(a_t, b_t, scaling)
    assert not torch.allclose(full, truncated)

    high, _ = build_tiny_causal_lora(rank=8, alpha=16, seed=1)
    low, _ = build_tiny_causal_lora(rank=2, alpha=16, seed=2)
    # Force nonzero factors on high model.
    with torch.no_grad():
        for name, param in __import__("peft").get_peft_model_state_dict(high).items():
            param.add_(0.25)
    high_names, high_params = get_parameters_with_names(high)
    # Positional into differently-ranked model: names won't match module ranks but
    # key order matches for same architecture; use named only if names equal.
    low_names, _ = get_parameters_with_names(low)
    assert high_names == low_names
    report = set_parameters_with_transfer_report(
        low, high_params, source_names=high_names
    )
    assert TRANSFER_MODE_TRUNCATION in set(report["modes"].values())
    assert report["effective_update_preservation"] == PRESERVATION_NOT_PRESERVED
    assert "preserves_full_update" not in report
    assert report["source_ranks"]
    assert report["target_ranks"]
    assert report["target_scalings"]


def test_zero_padding_mode_does_not_claim_preservation_from_shapes_alone():
    low, _ = build_tiny_causal_lora(rank=2, alpha=8, seed=3)
    high, _ = build_tiny_causal_lora(rank=6, alpha=8, seed=4)
    # Standard LoRA init leaves B=0 (trivial zero update). Force nonzero A/B.
    with torch.no_grad():
        state = __import__("peft").get_peft_model_state_dict(low)
        for name, param in state.items():
            param.add_(0.5)
            if "lora_B" in name:
                param.add_(0.25)
    names, params = get_parameters_with_names(low)
    # Confirm source effective update is nonzero under α/r.
    a_key = next(n for n in names if "lora_A" in n)
    b_key = a_key.replace("lora_A", "lora_B")
    src_idx = {n: i for i, n in enumerate(names)}
    src_update = effective_lora_update(
        params[src_idx[a_key]], params[src_idx[b_key]], expected_scaling(8, 2)
    )
    assert not torch.allclose(src_update, torch.zeros_like(src_update))

    report = set_parameters(high, params, source_names=names)
    assert TRANSFER_MODE_ZERO_PAD in set(report["modes"].values())
    # Different ranks ⇒ different α/r scaling; zero-pad does not compensate.
    assert report["effective_update_preservation"] == PRESERVATION_NOT_PRESERVED
    assert report["source_scalings"] is not None
    assert report["target_scalings"] is not None


def test_update_layer_replaces_weights_and_verifies_rank():
    model, _ = build_tiny_causal_lora(rank=4, alpha=8, seed=5)
    report = adapt_lora_ranks(
        model,
        {"q_proj": 2, "v_proj": 2},
        lora_alpha=8,
        lora_dropout=0.0,
    )
    assert report["weights_replaced"] is True
    after = __import__("peft").get_peft_model_state_dict(model)
    for name, tensor in after.items():
        if "lora_A" in name:
            assert tensor.shape[0] == 2
        if "lora_B" in name:
            assert tensor.shape[1] == 2
    for scale in report["scaling"].values():
        assert scale == pytest.approx(expected_scaling(8, 2))


def test_modify_lora_layers_fails_round_on_bad_pattern():
    model, _ = build_tiny_causal_lora(rank=4, alpha=8, seed=6)
    with pytest.raises(AdapterTransferError, match="No LoRA modules matched"):
        modify_lora_layers(model, {"not_a_real_proj": 2}, lora_alpha=8, lora_dropout=0.0)
