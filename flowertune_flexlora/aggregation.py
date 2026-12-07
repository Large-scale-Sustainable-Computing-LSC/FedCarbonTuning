"""Federated aggregation helpers.

``padded_factor_avg`` is the recovered zero-padding factor-averaging method.
``flexlora`` remains a deprecated configuration alias for that same method and
must never silently redirect to a different algorithm (e.g. Bai et al. SVD FlexLoRA).
"""

from __future__ import annotations

import warnings
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from peft import get_peft_model_state_dict

from flwr.common import Parameters, ndarrays_to_parameters, parameters_to_ndarrays
from flwr.server.strategy.aggregate import aggregate


PADDED_FACTOR_AVG = "padded_factor_avg"
FLEXLORA_ALIAS = "flexlora"
SUPPORTED_BASELINES = {PADDED_FACTOR_AVG, FLEXLORA_ALIAS, "fedavg"}


class AggregationError(ValueError):
    """Raised when aggregation inputs are invalid."""


def _summarize_eval_scopes_and_splits(
    metrics: List[Tuple[int, Dict]],
) -> Dict[str, object]:
    """Derive aggregated scope/split labels from per-client evaluation fields.

    Fit metrics that report ``eval_scope=local_pre_aggregation`` stay labelled
    ``local_pre_aggregation_average``. Distributed Flower *evaluate* results keep
    the clients' actual scope/split; mixed values are reported explicitly.
    """
    import json

    from flowertune_flexlora.evaluation import METRIC_SCOPE_LOCAL_PRE_AGG

    scopes = [
        str(m["eval_scope"])
        for _, m in metrics
        if isinstance(m, dict) and m.get("eval_scope") is not None
    ]
    splits = [
        str(m["eval_split"])
        for _, m in metrics
        if isinstance(m, dict) and m.get("eval_split") is not None
    ]
    unique_scopes = sorted(set(scopes))
    unique_splits = sorted(set(splits))
    has_train = any(
        isinstance(m, dict) and "train_loss" in m for _, m in metrics
    )

    out: Dict[str, object] = {}
    if not unique_scopes:
        # Legacy / incomplete client payloads.
        if has_train:
            out["metrics_scope"] = "local_pre_aggregation_average"
            out["metrics_scope_note"] = (
                "Averaged local client fit metrics; not global aggregated-adapter evaluation"
            )
        else:
            out["metrics_scope"] = "unspecified"
            out["metrics_scope_note"] = (
                "Client metrics lacked eval_scope; scope left unspecified"
            )
    elif unique_scopes == [METRIC_SCOPE_LOCAL_PRE_AGG]:
        out["metrics_scope"] = "local_pre_aggregation_average"
        out["eval_scope"] = METRIC_SCOPE_LOCAL_PRE_AGG
        out["metrics_scope_note"] = (
            "Averaged local pre-aggregation client metrics; "
            "not global aggregated-adapter evaluation"
        )
    elif len(unique_scopes) == 1:
        scope = unique_scopes[0]
        out["metrics_scope"] = scope
        out["eval_scope"] = scope
        out["metrics_scope_note"] = (
            f"Averaged client evaluation metrics with uniform eval_scope={scope}"
        )
    else:
        out["metrics_scope"] = "mixed_evaluation_scopes"
        out["eval_scope"] = "mixed_evaluation_scopes"
        out["metrics_scopes_json"] = json.dumps(unique_scopes)
        out["metrics_scope_note"] = (
            "Clients reported differing eval_scope values; numeric averages may "
            "mix incompatible model scopes — inspect metrics_scopes_json"
        )

    if unique_splits:
        if len(unique_splits) == 1:
            out["eval_split"] = unique_splits[0]
        else:
            out["eval_split"] = "mixed"
            out["eval_splits_json"] = json.dumps(unique_splits)
    return out


def weighted_average(metrics: List[Tuple[int, Dict]]) -> Dict:
    """Aggregate numeric metrics using relevant evaluation sample counts.

    Missing metric keys are skipped (not treated as zero). When a client
    reports ``eval_num_examples`` / ``val_num_examples``, that count is used
    for evaluation metrics instead of the training ``num_examples`` tuple slot.

    Scope labelling follows client ``eval_scope`` / ``eval_split`` when present:
    local pre-aggregation fit averages stay ``local_pre_aggregation_average``;
    distributed evaluate results preserve the reported scope/split (or mark mixed).
    """
    from flowertune_flexlora.evaluation import weighted_metric_average

    if not metrics:
        return {}

    remapped: List[Tuple[int, Dict]] = []
    for num_examples, client_metrics in metrics:
        m = dict(client_metrics)
        eval_count = m.get(
            "eval_num_examples",
            m.get("val_num_examples", m.get("test_num_examples", num_examples)),
        )
        m.setdefault("eval_num_examples", int(eval_count))
        remapped.append((int(num_examples), m))

    eval_keys = [
        "eval_loss",
        "eval_rougeL",  # legacy alias; may be absent on generation-only clients
        "generation_rougeL",
        "teacher_forced_argmax_rougeL",
        "val_generation_rougeL",
        "local_pre_aggregation_val_generation_rougeL",
    ]
    aggregated = weighted_metric_average(
        remapped,
        metric_keys=eval_keys,
        example_count_key="eval_num_examples",
    )

    train_entries: List[Tuple[int, Dict]] = []
    for num_examples, client_metrics in metrics:
        if "train_loss" not in client_metrics:
            continue
        train_n = int(client_metrics.get("train_num_examples", num_examples))
        if train_n <= 0:
            continue
        train_entries.append((train_n, {"train_loss": float(client_metrics["train_loss"])}))
    if train_entries:
        total = sum(n for n, _ in train_entries)
        aggregated["train_loss"] = sum(n * m["train_loss"] for n, m in train_entries) / total

    if aggregated or any(
        isinstance(m, dict) and (m.get("eval_scope") or m.get("eval_split"))
        for _, m in metrics
    ):
        aggregated.update(_summarize_eval_scopes_and_splits(metrics))
    return aggregated


def fedavg_aggregate(results: List[Tuple[Parameters, int]]) -> Parameters:
    """Standard FedAvg aggregation."""
    if not results:
        raise AggregationError("fedavg_aggregate received empty results")
    weights_results = [
        (parameters_to_ndarrays(parameters), num_examples)
        for parameters, num_examples in results
    ]
    return ndarrays_to_parameters(aggregate(weights_results))


def extract_param_info(model) -> Dict[int, Dict[str, str]]:
    """Extract parameter structure information from a PEFT model."""
    state_dict = get_peft_model_state_dict(model)
    param_info = {}
    for i, (name, _) in enumerate(state_dict.items()):
        if "lora_A" in name:
            param_info[i] = {"type": "lora_A", "name": name}
        elif "lora_B" in name:
            param_info[i] = {"type": "lora_B", "name": name}
        else:
            param_info[i] = {"type": "other", "name": name}
    return param_info


def resolve_aggregation_method(name: str) -> str:
    """Normalize baseline name; keep flexlora as deprecated alias only."""
    key = str(name).strip().lower()
    if key == FLEXLORA_ALIAS:
        warnings.warn(
            "model.baseline='flexlora' is a deprecated alias for "
            "'padded_factor_avg' (zero-padding factor-averaging). "
            "It does not invoke Bai et al. FlexLoRA SVD aggregation.",
            DeprecationWarning,
            stacklevel=2,
        )
        return PADDED_FACTOR_AVG
    if key == PADDED_FACTOR_AVG:
        return PADDED_FACTOR_AVG
    if key == "fedavg":
        return "fedavg"
    raise AggregationError(
        f"Unknown aggregation method {name!r}; "
        f"supported: {sorted(SUPPORTED_BASELINES)}"
    )


def _validate_factor_inputs(
    params_list: Sequence[Sequence[np.ndarray]],
    weights: np.ndarray,
    param_info: Optional[Dict[int, Dict[str, str]]],
) -> None:
    if not params_list:
        raise AggregationError("padded_factor_avg received empty client parameter list")
    n_params = len(params_list[0])
    if n_params == 0:
        raise AggregationError("padded_factor_avg: clients provided zero parameters")
    for i, params in enumerate(params_list):
        if len(params) != n_params:
            raise AggregationError(
                f"Client {i} parameter count {len(params)} != expected {n_params}"
            )
    if weights.ndim != 1 or len(weights) != len(params_list):
        raise AggregationError("Aggregation weights must be 1-D and match client count")
    if np.any(weights < 0):
        raise AggregationError("Aggregation weights must be nonnegative")
    if not np.isfinite(weights).all():
        raise AggregationError("Aggregation weights must be finite")
    total = float(np.sum(weights))
    if total <= 0:
        raise AggregationError("Aggregation weights must sum to a positive value")

    if param_info:
        names = [param_info[i]["name"] for i in range(len(param_info))]
        if len(names) != n_params:
            raise AggregationError(
                f"param_info length {len(names)} does not match parameter count {n_params}"
            )


def padded_factor_avg(
    results: List[Tuple[Parameters, int]],
    param_info: Dict = None,
    *,
    device: Optional[torch.device] = None,
) -> Parameters:
    """Zero-padding factor-averaging of heterogeneous LoRA A/B factors.

    Preserves the recovered numerical intent:
    - ``lora_A``: pad/accumulate along rank rows
    - ``lora_B``: pad/accumulate along rank columns
    - other tensors: direct weighted accumulation
    - client weights: ``num_examples`` normalized to sum 1
    """
    if not results:
        raise AggregationError("padded_factor_avg received empty results")

    params_list = [parameters_to_ndarrays(parameters) for parameters, _ in results]
    weights = np.array([num_examples for _, num_examples in results], dtype=np.float64)
    _validate_factor_inputs(params_list, weights, param_info)
    weights = weights / np.sum(weights)

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    merged_params = []
    for param_idx in range(len(params_list[0])):
        param_type = "other"
        if param_info and param_idx in param_info:
            param_type = param_info[param_idx]["type"]

        shapes = [np.asarray(params[param_idx]).shape for params in params_list]
        if param_type == "lora_A":
            # (rank, in_features)
            in_dims = {shape[1] for shape in shapes}
            if len(in_dims) != 1:
                raise AggregationError(
                    f"Incompatible lora_A in_features at index {param_idx}: {shapes}"
                )
            max_rows = max(shape[0] for shape in shapes)
            cols = shapes[0][1]
            final_shape = (max_rows, cols)
        elif param_type == "lora_B":
            # (out_features, rank)
            out_dims = {shape[0] for shape in shapes}
            if len(out_dims) != 1:
                raise AggregationError(
                    f"Incompatible lora_B out_features at index {param_idx}: {shapes}"
                )
            rows = shapes[0][0]
            max_cols = max(shape[1] for shape in shapes)
            final_shape = (rows, max_cols)
        else:
            if len(set(shapes)) != 1:
                raise AggregationError(
                    f"Incompatible shapes for parameter {param_idx}: {shapes}"
                )
            final_shape = shapes[0]

        merged_tensor = torch.zeros(final_shape, device=device, dtype=torch.float32)

        for i, params in enumerate(params_list):
            client_tensor = torch.as_tensor(
                params[param_idx], device=device, dtype=torch.float32
            )
            if param_type == "lora_A":
                client_rows = client_tensor.shape[0]
                merged_tensor[:client_rows, :].add_(client_tensor, alpha=float(weights[i]))
            elif param_type == "lora_B":
                client_cols = client_tensor.shape[1]
                merged_tensor[:, :client_cols].add_(client_tensor, alpha=float(weights[i]))
            else:
                merged_tensor.add_(client_tensor, alpha=float(weights[i]))
            del client_tensor

        merged_params.append(merged_tensor.detach().cpu().numpy())
        del merged_tensor

    if device.type == "cuda":
        torch.cuda.empty_cache()

    return ndarrays_to_parameters(merged_params)


def flexlora_aggregate(
    results: List[Tuple[Parameters, int]], param_info: Dict = None
) -> Parameters:
    """Deprecated alias for :func:`padded_factor_avg` (same mathematics)."""
    warnings.warn(
        "flexlora_aggregate() is deprecated; use padded_factor_avg(). "
        "This alias preserves zero-padding factor-averaging and does not "
        "implement Bai et al. FlexLoRA.",
        DeprecationWarning,
        stacklevel=2,
    )
    return padded_factor_avg(results, param_info)
