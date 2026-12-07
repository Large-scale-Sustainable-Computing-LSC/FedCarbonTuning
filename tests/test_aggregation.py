"""CPU padded_factor_avg tests (production aggregation path; no GPU required)."""

import warnings

import numpy as np
import pytest
from flwr.common import ndarrays_to_parameters, parameters_to_ndarrays

from flowertune_flexlora.aggregation import (
    AggregationError,
    flexlora_aggregate,
    padded_factor_avg,
    resolve_aggregation_method,
)


def _pack(arrays):
    return ndarrays_to_parameters(arrays)


def test_homogeneous_padded_factor_avg_cpu():
    a = np.ones((4, 8), dtype=np.float32)
    b = np.ones((8, 4), dtype=np.float32) * 2
    client0 = _pack([a, b])
    client1 = _pack([a * 3, b * 3])
    info = {
        0: {"type": "lora_A", "name": "x.lora_A"},
        1: {"type": "lora_B", "name": "x.lora_B"},
    }
    out = padded_factor_avg(
        [(client0, 1), (client1, 1)],
        info,
        device=__import__("torch").device("cpu"),
    )
    arrays = parameters_to_ndarrays(out)
    # equal weights => mean
    np.testing.assert_allclose(arrays[0], (a + a * 3) / 2, rtol=1e-5)
    np.testing.assert_allclose(arrays[1], (b + b * 3) / 2, rtol=1e-5)


def test_heterogeneous_rank_padding():
    a0 = np.ones((2, 4), dtype=np.float32)
    a1 = np.ones((4, 4), dtype=np.float32) * 3
    b0 = np.ones((4, 2), dtype=np.float32)
    b1 = np.ones((4, 4), dtype=np.float32) * 3
    info = {
        0: {"type": "lora_A", "name": "x.lora_A"},
        1: {"type": "lora_B", "name": "x.lora_B"},
    }
    out = padded_factor_avg(
        [(_pack([a0, b0]), 1), (_pack([a1, b1]), 1)],
        info,
        device=__import__("torch").device("cpu"),
    )
    arrays = parameters_to_ndarrays(out)
    assert arrays[0].shape == (4, 4)
    assert arrays[1].shape == (4, 4)
    # Client0 contributes only to first 2 ranks with weight 0.5
    np.testing.assert_allclose(arrays[0][:2], a0 * 0.5 + a1[:2] * 0.5, rtol=1e-5)
    np.testing.assert_allclose(arrays[0][2:], a1[2:] * 0.5, rtol=1e-5)


def test_empty_and_bad_weights():
    with pytest.raises(AggregationError):
        padded_factor_avg([], None)
    a = np.ones((2, 2), dtype=np.float32)
    with pytest.raises(AggregationError):
        padded_factor_avg([(_pack([a]), 0)], {0: {"type": "other", "name": "n"}})


def test_incompatible_dimensions():
    a0 = np.ones((2, 4), dtype=np.float32)
    a1 = np.ones((2, 5), dtype=np.float32)
    info = {0: {"type": "lora_A", "name": "x.lora_A"}}
    with pytest.raises(AggregationError, match="in_features"):
        padded_factor_avg(
            [(_pack([a0]), 1), (_pack([a1]), 1)],
            info,
            device=__import__("torch").device("cpu"),
        )


def test_weighted_average_skips_missing_metrics():
    from flowertune_flexlora.aggregation import weighted_average
    from flowertune_flexlora.evaluation import METRIC_SCOPE_LOCAL_PRE_AGG

    out = weighted_average(
        [
            (
                50,
                {
                    "train_loss": 1.0,
                    "generation_rougeL": 0.4,
                    "eval_num_examples": 2,
                    "eval_scope": METRIC_SCOPE_LOCAL_PRE_AGG,
                    "eval_split": "validation",
                },
            ),
            (
                50,
                {
                    "train_loss": 3.0,
                    "eval_num_examples": 2,
                    "eval_scope": METRIC_SCOPE_LOCAL_PRE_AGG,
                    "eval_split": "validation",
                },
            ),  # missing generation
        ]
    )
    assert out["train_loss"] == pytest.approx(2.0)
    assert out["generation_rougeL"] == pytest.approx(0.4)
    assert out["metrics_scope"] == "local_pre_aggregation_average"
    assert out["eval_scope"] == METRIC_SCOPE_LOCAL_PRE_AGG
    assert out["eval_split"] == "validation"
    assert "eval_rougeL" not in out


def test_weighted_average_preserves_evaluate_scope_and_split():
    """Distributed evaluate metrics must not be labelled local_pre_aggregation_average."""
    from flowertune_flexlora.aggregation import weighted_average
    from flowertune_flexlora.evaluation import (
        METRIC_SCOPE_CLIENT_PROJECTION,
        METRIC_SCOPE_GLOBAL_ADAPTER,
    )

    uniform = weighted_average(
        [
            (
                10,
                {
                    "generation_rougeL": 0.2,
                    "eval_num_examples": 4,
                    "eval_scope": METRIC_SCOPE_CLIENT_PROJECTION,
                    "eval_split": "validation",
                },
            ),
            (
                10,
                {
                    "generation_rougeL": 0.4,
                    "eval_num_examples": 4,
                    "eval_scope": METRIC_SCOPE_CLIENT_PROJECTION,
                    "eval_split": "validation",
                },
            ),
        ]
    )
    assert uniform["generation_rougeL"] == pytest.approx(0.3)
    assert uniform["metrics_scope"] == METRIC_SCOPE_CLIENT_PROJECTION
    assert uniform["eval_scope"] == METRIC_SCOPE_CLIENT_PROJECTION
    assert uniform["eval_split"] == "validation"
    assert uniform["metrics_scope"] != "local_pre_aggregation_average"

    mixed = weighted_average(
        [
            (
                10,
                {
                    "generation_rougeL": 0.5,
                    "eval_num_examples": 2,
                    "eval_scope": METRIC_SCOPE_CLIENT_PROJECTION,
                    "eval_split": "validation",
                },
            ),
            (
                10,
                {
                    "generation_rougeL": 0.7,
                    "eval_num_examples": 2,
                    "eval_scope": METRIC_SCOPE_GLOBAL_ADAPTER,
                    "eval_split": "test",
                },
            ),
        ]
    )
    assert mixed["metrics_scope"] == "mixed_evaluation_scopes"
    assert mixed["eval_scope"] == "mixed_evaluation_scopes"
    assert mixed["eval_split"] == "mixed"
    assert "metrics_scopes_json" in mixed
    assert "eval_splits_json" in mixed
    assert "local_pre_aggregation_average" not in mixed["metrics_scope"]


def test_flexlora_alias_same_method_not_redirected():
    assert resolve_aggregation_method("flexlora") == "padded_factor_avg"
    a = np.ones((2, 2), dtype=np.float32)
    info = {0: {"type": "other", "name": "n"}}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out_alias = flexlora_aggregate([(_pack([a]), 1)], info)
        out_main = padded_factor_avg(
            [(_pack([a]), 1)], info, device=__import__("torch").device("cpu")
        )
    assert any("deprecated" in str(w.message).lower() for w in caught)
    np.testing.assert_allclose(
        parameters_to_ndarrays(out_alias)[0],
        parameters_to_ndarrays(out_main)[0],
    )
