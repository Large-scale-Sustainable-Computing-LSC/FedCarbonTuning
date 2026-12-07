"""M1C verified parameter-exchange unit tests."""

from __future__ import annotations

import json

import numpy as np
import pytest

from flowertune_flexlora.adapter_transfer import AdapterTransferError
from flowertune_flexlora.parameter_exchange import (
    CONFIG_KEY_ALLOW_UNVERIFIED,
    CONFIG_KEY_NAMES,
    CONFIG_KEY_SNAPSHOT,
    build_global_adapter_interpretation,
    encode_exchange_metadata,
    extract_client_exchange_from_metrics,
    parse_exchange_config,
    resolve_load_metadata,
    validate_arrays_against_metadata,
)
from flowertune_flexlora.evaluation import (
    METRIC_SCOPE_CLIENT_PROJECTION,
    METRIC_SCOPE_GLOBAL_ADAPTER,
    EvaluationError,
    GenerationEvalConfig,
    GenerationExample,
    evaluate_global_adapter,
)
from flowertune_flexlora.adapter_transfer import (
    get_parameters_with_names,
    inspect_adapter_state,
    set_parameters_with_transfer_report,
)
from tests.tiny_causal import build_tiny_causal_lora


def test_encode_decode_and_validate_round_trip():
    model, _ = build_tiny_causal_lora(rank=2, alpha=4, seed=3)
    snap = inspect_adapter_state(model)
    names, params = get_parameters_with_names(model)
    meta = encode_exchange_metadata(names, snap)
    parsed = parse_exchange_config(meta)
    assert parsed["names"] == names
    assert parsed["snapshot"].names == names
    validate_arrays_against_metadata(params, names, snap)


def test_reject_reordered_equal_shaped_metadata():
    model, _ = build_tiny_causal_lora(rank=2, alpha=4, seed=4)
    names, params = get_parameters_with_names(model)
    snap = inspect_adapter_state(model)
    bad_names = list(names)
    if len(bad_names) < 2:
        pytest.skip("need >=2 tensors")
    bad_names[0], bad_names[1] = bad_names[1], bad_names[0]
    with pytest.raises(AdapterTransferError, match="name/order mismatch"):
        validate_arrays_against_metadata(params, bad_names, snap)


def test_reject_shape_incompatible_metadata():
    model, _ = build_tiny_causal_lora(rank=2, alpha=4, seed=5)
    names, params = get_parameters_with_names(model)
    snap = inspect_adapter_state(model)
    bad = [np.zeros_like(p) for p in params]
    bad[0] = np.zeros((99, 99), dtype=bad[0].dtype)
    with pytest.raises(AdapterTransferError, match="Shape mismatch"):
        validate_arrays_against_metadata(bad, names, snap)


def test_legacy_positional_requires_explicit_opt_in():
    with pytest.raises(AdapterTransferError, match="unverified positional"):
        resolve_load_metadata({})
    names, snap, mode = resolve_load_metadata({CONFIG_KEY_ALLOW_UNVERIFIED: True})
    assert names is None and snap is None
    assert "unverified" in mode


def test_extract_client_exchange_from_metrics():
    model, _ = build_tiny_causal_lora(rank=2, alpha=4, seed=6)
    snap = inspect_adapter_state(model)
    names, _ = get_parameters_with_names(model)
    metrics = encode_exchange_metadata(names, snap)
    out_names, out_snap = extract_client_exchange_from_metrics(metrics)
    assert out_names == names
    assert out_snap.ranks == snap.ranks


def test_global_interpretation_does_not_merge_client_scalings():
    global_model, _ = build_tiny_causal_lora(rank=4, alpha=8, seed=7)
    c1, _ = build_tiny_causal_lora(rank=2, alpha=4, seed=8)
    c2, _ = build_tiny_causal_lora(rank=4, alpha=16, seed=9)
    interp = build_global_adapter_interpretation(
        global_model,
        aggregation_method="padded_factor_avg",
        client_source_snapshots=[inspect_adapter_state(c1), inspect_adapter_state(c2)],
    )
    assert interp["client_source_scalings_merged"] is False
    assert interp["client_source_scalings_interchangeable"] is False
    assert interp["padded_factor_avg_mathematics_unchanged"] is True
    assert interp["global_scalings"]
    assert len(interp["client_source_scalings"]) == 2


def test_evaluate_global_adapter_rejects_unverified_and_projection():
    src, tok = build_tiny_causal_lora(rank=4, alpha=8, seed=10)
    dst, _ = build_tiny_causal_lora(rank=2, alpha=4, seed=11)
    names, params = get_parameters_with_names(src)
    examples = [GenerationExample(prompt="### Response:\n", reference="hello")]
    # Heterogeneous projection must not claim full global performance.
    with pytest.raises(EvaluationError, match="full global-adapter"):
        evaluate_global_adapter(
            dst,
            tok,
            examples,
            generation_config=GenerationEvalConfig(max_new_tokens=2, seed=0),
            parameters=params,
            source_param_names=names,
            source_snapshot=inspect_adapter_state(src),
            reject_incompatible_global_eval=True,
        )
    metrics = evaluate_global_adapter(
        dst,
        tok,
        examples,
        generation_config=GenerationEvalConfig(max_new_tokens=2, seed=0),
        parameters=params,
        source_param_names=names,
        source_snapshot=inspect_adapter_state(src),
        reject_incompatible_global_eval=False,
    )
    assert metrics["eval_scope"] == METRIC_SCOPE_CLIENT_PROJECTION
    assert metrics["global_adapter_evaluation"] is False
    assert "transfer_report_json" in metrics


def test_evaluate_global_adapter_validates_rank_label():
    model, tok = build_tiny_causal_lora(rank=2, alpha=4, seed=12)
    with pytest.raises(EvaluationError, match="mismatches model ranks"):
        evaluate_global_adapter(
            model,
            tok,
            [GenerationExample(prompt="### Response:\n", reference="x")],
            generation_config=GenerationEvalConfig(max_new_tokens=1, seed=0),
            adapter_rank_config={"q_proj": 99},
        )


def test_evaluate_global_adapter_exact_named_claims_global():
    model, tok = build_tiny_causal_lora(rank=2, alpha=4, seed=13)
    names, params = get_parameters_with_names(model)
    snap = inspect_adapter_state(model)
    model2, _ = build_tiny_causal_lora(rank=2, alpha=4, seed=99)
    metrics = evaluate_global_adapter(
        model2,
        tok,
        [GenerationExample(prompt="### Response:\n", reference="hello")],
        generation_config=GenerationEvalConfig(max_new_tokens=2, seed=0),
        parameters=params,
        source_param_names=names,
        source_snapshot=snap,
        adapter_rank_config={"q_proj": 2, "v_proj": 2},
    )
    assert metrics["eval_scope"] == METRIC_SCOPE_GLOBAL_ADAPTER
    assert metrics["global_adapter_evaluation"] is True


def test_flower_parameters_serde_preserves_arrays():
    """Exercise real Flower Parameters serialization used on the wire."""
    from flwr.common import ndarrays_to_parameters, parameters_to_ndarrays

    model, _ = build_tiny_causal_lora(rank=2, alpha=4, seed=14)
    names, params = get_parameters_with_names(model)
    wire = ndarrays_to_parameters(params)
    restored = parameters_to_ndarrays(wire)
    assert len(restored) == len(params)
    for a, b in zip(params, restored):
        np.testing.assert_array_equal(a, b)
    # Metadata still validates after serde.
    validate_arrays_against_metadata(restored, names, inspect_adapter_state(model))
