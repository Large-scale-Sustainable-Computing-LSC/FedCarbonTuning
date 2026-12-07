"""Flower-compatible verified adapter parameter exchange (M1C).

Carries ordered PEFT parameter names and authoritative source rank/scaling
metadata through Flower ``FitIns`` / fit-metrics configs (Scalar-safe JSON).

Does **not** change ``padded_factor_avg`` mathematics. Adding metadata only
enables schema validation before load/aggregate; it does not invent a merged
client scaling for the server/global adapter.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from flowertune_flexlora.adapter_transfer import (
    SCHEMA_LEGACY_POSITIONAL,
    SCHEMA_NAMED,
    AdapterSnapshot,
    AdapterTransferError,
    inspect_adapter_state,
)


# Flower Config / metrics keys (JSON strings → Scalar-safe).
CONFIG_KEY_NAMES = "adapter_param_names_json"
CONFIG_KEY_SNAPSHOT = "adapter_snapshot_json"
CONFIG_KEY_EXCHANGE_MODE = "adapter_exchange_mode"
CONFIG_KEY_ALLOW_UNVERIFIED = "allow_unverified_positional"
CONFIG_KEY_GLOBAL_INTERPRETATION = "global_adapter_interpretation_json"

EXCHANGE_NAMED = "named_schema_verified"
EXCHANGE_LEGACY = "unverified_positional"


def snapshot_to_json(snapshot: AdapterSnapshot) -> str:
    return json.dumps(snapshot.as_dict(), sort_keys=True)


def snapshot_from_mapping(data: Mapping[str, Any]) -> AdapterSnapshot:
    """Rebuild an ``AdapterSnapshot`` from a serialised mapping."""
    names = [str(n) for n in data.get("names", [])]
    shapes_raw = data.get("shapes", [])
    shapes: List[Tuple[int, ...]] = [tuple(int(x) for x in s) for s in shapes_raw]
    scalings = {str(k): float(v) for k, v in dict(data.get("scalings", {})).items()}
    ranks = {str(k): int(v) for k, v in dict(data.get("ranks", {})).items()}
    alphas = {str(k): int(v) for k, v in dict(data.get("alphas", {})).items()}
    count = int(data.get("count", len(names)))
    if count != len(names):
        raise AdapterTransferError(
            f"Snapshot count {count} does not match names length {len(names)}"
        )
    if shapes and len(shapes) != len(names):
        raise AdapterTransferError(
            f"Snapshot shapes length {len(shapes)} != names length {len(names)}"
        )
    return AdapterSnapshot(
        names=names,
        shapes=shapes if shapes else [],
        count=count,
        tensors=[],
        scalings=scalings,
        ranks=ranks,
        alphas=alphas,
    )


def snapshot_from_json(payload: str) -> AdapterSnapshot:
    try:
        data = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise AdapterTransferError(f"Invalid adapter_snapshot_json: {exc}") from exc
    if not isinstance(data, dict):
        raise AdapterTransferError("adapter_snapshot_json must decode to an object")
    return snapshot_from_mapping(data)


def encode_exchange_metadata(
    names: Sequence[str],
    snapshot: AdapterSnapshot,
    *,
    exchange_mode: str = EXCHANGE_NAMED,
    global_interpretation: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Encode names + snapshot for Flower Config / metrics."""
    if list(names) != list(snapshot.names):
        raise AdapterTransferError(
            "encode_exchange_metadata: names must match snapshot.names exactly"
        )
    out: Dict[str, Any] = {
        CONFIG_KEY_NAMES: json.dumps(list(names)),
        CONFIG_KEY_SNAPSHOT: snapshot_to_json(snapshot),
        CONFIG_KEY_EXCHANGE_MODE: str(exchange_mode),
    }
    if global_interpretation is not None:
        out[CONFIG_KEY_GLOBAL_INTERPRETATION] = json.dumps(
            dict(global_interpretation), sort_keys=True
        )
    return out


def metadata_from_model(model) -> Tuple[List[str], AdapterSnapshot, Dict[str, Any]]:
    """Inspect model and return ``(names, snapshot, encoded_metadata)``."""
    snapshot = inspect_adapter_state(model)
    encoded = encode_exchange_metadata(snapshot.names, snapshot, exchange_mode=EXCHANGE_NAMED)
    return list(snapshot.names), snapshot, encoded


def parse_exchange_config(
    config: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Parse Flower fit/evaluate config for exchange metadata.

    Returns a dict with keys:
    ``mode``, ``names``, ``snapshot``, ``allow_unverified``, ``global_interpretation``.
    """
    config = config or {}
    allow_raw = config.get(CONFIG_KEY_ALLOW_UNVERIFIED, False)
    if isinstance(allow_raw, str):
        allow_unverified = allow_raw.lower() in {"1", "true", "yes"}
    else:
        allow_unverified = bool(allow_raw)

    mode = str(config.get(CONFIG_KEY_EXCHANGE_MODE, "") or "")
    names_json = config.get(CONFIG_KEY_NAMES)
    snap_json = config.get(CONFIG_KEY_SNAPSHOT)

    names: Optional[List[str]] = None
    snapshot: Optional[AdapterSnapshot] = None
    if names_json is not None and snap_json is not None:
        try:
            names = [str(n) for n in json.loads(str(names_json))]
        except json.JSONDecodeError as exc:
            raise AdapterTransferError(f"Invalid adapter_param_names_json: {exc}") from exc
        snapshot = snapshot_from_json(str(snap_json))
        if names != snapshot.names:
            raise AdapterTransferError(
                "adapter_param_names_json does not match snapshot.names"
            )
        if not mode:
            mode = EXCHANGE_NAMED
    elif names_json is not None or snap_json is not None:
        raise AdapterTransferError(
            "Incomplete exchange metadata: both adapter_param_names_json and "
            "adapter_snapshot_json are required for verified mode"
        )
    else:
        if not mode:
            mode = EXCHANGE_LEGACY if allow_unverified else ""

    interpretation = None
    interp_json = config.get(CONFIG_KEY_GLOBAL_INTERPRETATION)
    if interp_json is not None:
        try:
            interpretation = json.loads(str(interp_json))
        except json.JSONDecodeError as exc:
            raise AdapterTransferError(
                f"Invalid global_adapter_interpretation_json: {exc}"
            ) from exc

    return {
        "mode": mode,
        "names": names,
        "snapshot": snapshot,
        "allow_unverified": allow_unverified,
        "global_interpretation": interpretation,
    }


def validate_arrays_against_metadata(
    parameters: Sequence[np.ndarray],
    names: Sequence[str],
    snapshot: AdapterSnapshot,
) -> None:
    """Validate NDArrays against claimed names/shapes before load or aggregate.

    Rejects count mismatches and equal-shaped but reordered claims (names must
    align with the snapshot order and claimed shapes).
    """
    if list(names) != list(snapshot.names):
        raise AdapterTransferError(
            "Parameter name/order mismatch vs snapshot "
            f"(claimed={list(names)!r} snapshot={list(snapshot.names)!r})"
        )
    if len(parameters) != len(names):
        raise AdapterTransferError(
            f"Parameter count mismatch: {len(parameters)} arrays vs {len(names)} names"
        )
    if snapshot.shapes and len(snapshot.shapes) != len(parameters):
        raise AdapterTransferError(
            f"Snapshot shapes length {len(snapshot.shapes)} != array count {len(parameters)}"
        )
    for idx, (name, arr) in enumerate(zip(names, parameters)):
        claimed = tuple(arr.shape)
        if snapshot.shapes:
            expected = tuple(snapshot.shapes[idx])
            if claimed != expected:
                raise AdapterTransferError(
                    f"Shape mismatch for {name} at index {idx}: "
                    f"array={claimed} snapshot={expected}"
                )


def resolve_load_metadata(
    config: Optional[Mapping[str, Any]],
) -> Tuple[Optional[List[str]], Optional[AdapterSnapshot], str]:
    """Decide named vs legacy positional load from Flower config.

    Verified named mode is the default when metadata is present.
    Legacy positional mode is opt-in via ``allow_unverified_positional``.
    """
    parsed = parse_exchange_config(config)
    if parsed["names"] is not None and parsed["snapshot"] is not None:
        return parsed["names"], parsed["snapshot"], SCHEMA_NAMED
    if parsed["allow_unverified"]:
        return None, None, SCHEMA_LEGACY_POSITIONAL
    raise AdapterTransferError(
        "Refusing unverified positional parameter load. Provide "
        f"{CONFIG_KEY_NAMES}+{CONFIG_KEY_SNAPSHOT}, or set "
        f"{CONFIG_KEY_ALLOW_UNVERIFIED}=true explicitly (unverified)."
    )


def build_global_adapter_interpretation(
    model,
    *,
    aggregation_method: str,
    client_source_snapshots: Optional[Sequence[AdapterSnapshot]] = None,
) -> Dict[str, Any]:
    """Define the server/global adapter's rank and scaling interpretation.

    After ``padded_factor_avg``, factors live in the **global model**'s rank
    slots and use that model's PEFT scaling (α/r). Client source scalings are
    recorded for provenance only and are **not** treated as interchangeable or
    merged into a single invented source scale. Metadata does not alter the
    padded-factor mathematics.
    """
    snapshot = inspect_adapter_state(model)
    client_scales: List[Dict[str, float]] = []
    client_ranks: List[Dict[str, int]] = []
    if client_source_snapshots:
        for snap in client_source_snapshots:
            client_scales.append(dict(snap.scalings))
            client_ranks.append(dict(snap.ranks))

    distinct_scale_sets = {tuple(sorted((k, round(v, 8)) for k, v in s.items())) for s in client_scales}
    return {
        "aggregation_method": str(aggregation_method),
        "global_param_names": list(snapshot.names),
        "global_ranks": dict(snapshot.ranks),
        "global_alphas": dict(snapshot.alphas),
        "global_scalings": dict(snapshot.scalings),
        "scaling_interpretation": (
            "Aggregated A/B factors are interpreted under the server/global "
            "adapter's PEFT scaling (alpha/r on the global model). "
            "Client source scalings are not merged into one authoritative scale."
        ),
        "client_source_scalings_merged": False,
        "client_source_scalings_interchangeable": False,
        "client_source_scaling_sets_count": len(distinct_scale_sets),
        "client_source_ranks": client_ranks,
        "client_source_scalings": client_scales,
        "padded_factor_avg_mathematics_unchanged": True,
        "note": (
            "Exchange metadata enables schema validation only; it does not "
            "change padded_factor_avg padding or weighted averaging."
        ),
    }


def extract_client_exchange_from_metrics(
    metrics: Mapping[str, Any],
) -> Tuple[Optional[List[str]], Optional[AdapterSnapshot]]:
    """Pull exchange metadata from a client's fit metrics, if present."""
    names_json = metrics.get(CONFIG_KEY_NAMES)
    snap_json = metrics.get(CONFIG_KEY_SNAPSHOT)
    if names_json is None and snap_json is None:
        return None, None
    if names_json is None or snap_json is None:
        raise AdapterTransferError(
            "Client metrics contain incomplete adapter exchange metadata"
        )
    names = [str(n) for n in json.loads(str(names_json))]
    snapshot = snapshot_from_json(str(snap_json))
    if names != snapshot.names:
        raise AdapterTransferError(
            "Client metrics names do not match embedded snapshot.names"
        )
    return names, snapshot
