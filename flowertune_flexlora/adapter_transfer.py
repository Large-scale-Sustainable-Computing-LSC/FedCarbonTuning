"""Adapter parameter transfer and rank-transition helpers for M1B.

Important PEFT behaviour (peft>=0.22 ``LoraLayer.update_layer``):
the method **replaces** ``lora_A`` / ``lora_B`` modules with newly constructed
layers. Existing adapter weights are **not** preserved across
``update_layer``. Rank reduction via truncation does **not** preserve the full
LoRA update; rank expansion zero-pads newly introduced directions.

Transfer reports distinguish tensor modes from effective-update preservation
(``s * B @ A``). Shape agreement alone never implies full-update preservation.
No silent scaling-compensation algorithm is introduced; aggregation mathematics
remain unchanged.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from peft import LoraConfig, get_peft_model_state_dict, set_peft_model_state_dict
from peft.tuners.lora.layer import LoraLayer


class AdapterTransferError(ValueError):
    """Raised when adapter transfer or rank adaptation fails."""


TRANSFER_MODE_EXACT = "exact_tensor_transfer"
TRANSFER_MODE_ZERO_PAD = "zero_padding"
TRANSFER_MODE_TRUNCATION = "truncation"
TRANSFER_MODE_UNKNOWN = "unknown"

PRESERVATION_PRESERVED = "effective_update_preserved"
PRESERVATION_NOT_PRESERVED = "effective_update_not_preserved"
PRESERVATION_UNKNOWN = "unknown_preservation"

SCHEMA_NAMED = "named_schema_verified"
SCHEMA_LEGACY_POSITIONAL = "unverified_positional"


@dataclass
class AdapterTensorInfo:
    name: str
    shape: Tuple[int, ...]
    dtype: str
    kind: str  # lora_A | lora_B | other


@dataclass
class AdapterSnapshot:
    names: List[str]
    shapes: List[Tuple[int, ...]]
    count: int
    tensors: List[AdapterTensorInfo]
    scalings: Dict[str, float] = field(default_factory=dict)
    ranks: Dict[str, int] = field(default_factory=dict)
    alphas: Dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "names": list(self.names),
            "shapes": [list(s) for s in self.shapes],
            "count": self.count,
            "scalings": dict(self.scalings),
            "ranks": dict(self.ranks),
            "alphas": dict(self.alphas),
        }


def _kind_for_name(name: str) -> str:
    if "lora_A" in name:
        return "lora_A"
    if "lora_B" in name:
        return "lora_B"
    return "other"


def inspect_adapter_state(model) -> AdapterSnapshot:
    """Collect parameter names, shapes, counts, and LoRA scaling metadata."""
    state = get_peft_model_state_dict(model)
    names = list(state.keys())
    shapes = [tuple(v.shape) for v in state.values()]
    tensors = [
        AdapterTensorInfo(
            name=name,
            shape=tuple(tensor.shape),
            dtype=str(tensor.dtype),
            kind=_kind_for_name(name),
        )
        for name, tensor in state.items()
    ]

    scalings: Dict[str, float] = {}
    ranks: Dict[str, int] = {}
    alphas: Dict[str, int] = {}
    for module_name, module in model.named_modules():
        if not isinstance(module, LoraLayer):
            continue
        for adapter_name, scale in getattr(module, "scaling", {}).items():
            key = f"{module_name}:{adapter_name}"
            scalings[key] = float(scale)
            ranks[key] = int(module.r[adapter_name])
            alphas[key] = int(module.lora_alpha[adapter_name])

    return AdapterSnapshot(
        names=names,
        shapes=shapes,
        count=len(names),
        tensors=tensors,
        scalings=scalings,
        ranks=ranks,
        alphas=alphas,
    )


def get_parameters_with_names(model) -> Tuple[List[str], List[np.ndarray]]:
    state = get_peft_model_state_dict(model)
    names = list(state.keys())
    params = [val.detach().cpu().numpy() for val in state.values()]
    return names, params


def parameters_from_state_dict(state: Mapping[str, torch.Tensor]) -> List[np.ndarray]:
    return [val.detach().cpu().numpy() for val in state.values()]


def state_dict_from_parameters(
    names: Sequence[str],
    parameters: Sequence[np.ndarray],
) -> Dict[str, torch.Tensor]:
    if len(names) != len(parameters):
        raise AdapterTransferError(
            f"Parameter count mismatch: {len(names)} names vs {len(parameters)} arrays"
        )
    return {name: torch.tensor(arr) for name, arr in zip(names, parameters)}


def validate_same_rank_round_trip(
    source_snapshot: AdapterSnapshot,
    target_snapshot: AdapterSnapshot,
    source_params: Sequence[np.ndarray],
    loaded_params: Sequence[np.ndarray],
    *,
    rtol: float = 1e-5,
    atol: float = 1e-8,
) -> None:
    """Validate unchanged-rank name/order/count/shape/value round trip."""
    if source_snapshot.names != target_snapshot.names:
        raise AdapterTransferError(
            f"Parameter name/order mismatch:\n  source={source_snapshot.names}\n"
            f"  target={target_snapshot.names}"
        )
    if source_snapshot.count != target_snapshot.count:
        raise AdapterTransferError("Parameter count mismatch after round trip")
    if source_snapshot.shapes != target_snapshot.shapes:
        raise AdapterTransferError(
            f"Shape mismatch after round trip: {source_snapshot.shapes} vs {target_snapshot.shapes}"
        )
    if len(source_params) != len(loaded_params):
        raise AdapterTransferError("Round-trip parameter list length mismatch")
    for name, src, dst, shape in zip(
        source_snapshot.names, source_params, loaded_params, source_snapshot.shapes
    ):
        if tuple(src.shape) != shape or tuple(dst.shape) != shape:
            raise AdapterTransferError(f"Shape drift for {name}")
        if not np.allclose(src, dst, rtol=rtol, atol=atol):
            raise AdapterTransferError(f"Value mismatch for {name} after round trip")


def effective_lora_update(
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    scaling: float,
) -> torch.Tensor:
    """Compute ``s * B @ A`` for Linear LoRA factors.

    ``lora_A`` is ``(rank, in_features)``; ``lora_B`` is ``(out_features, rank)``.
    """
    a = torch.as_tensor(lora_a, dtype=torch.float64)
    b = torch.as_tensor(lora_b, dtype=torch.float64)
    return float(scaling) * (b @ a)


def transfer_lora_parameter(
    incoming: torch.Tensor,
    current_shape: Tuple[int, ...],
    kind: str,
) -> Tuple[torch.Tensor, str, Dict[str, int]]:
    """Transfer one LoRA tensor with explicit rank-change semantics.

    Returns ``(adapted_tensor, mode, rank_meta)`` where mode is one of
    ``exact_tensor_transfer``, ``truncation``, ``zero_padding``.
    """
    incoming_shape = tuple(incoming.shape)
    if incoming_shape == current_shape:
        if kind == "lora_A":
            ranks = {"source_rank": incoming_shape[0], "target_rank": current_shape[0]}
        elif kind == "lora_B":
            ranks = {"source_rank": incoming_shape[1], "target_rank": current_shape[1]}
        else:
            ranks = {}
        return incoming, TRANSFER_MODE_EXACT, ranks

    if kind == "lora_A":
        if len(incoming_shape) != 2 or len(current_shape) != 2:
            raise AdapterTransferError(f"Unexpected lora_A shapes {incoming_shape} -> {current_shape}")
        rank_c, in_c = current_shape
        rank_i, in_i = incoming_shape
        if in_c != in_i:
            raise AdapterTransferError(
                f"lora_A in_features mismatch: {in_i} vs {in_c}"
            )
        adapted = torch.zeros(current_shape, dtype=incoming.dtype, device=incoming.device)
        keep = min(rank_c, rank_i)
        adapted[:keep, :] = incoming[:keep, :]
        mode = TRANSFER_MODE_TRUNCATION if rank_i > rank_c else TRANSFER_MODE_ZERO_PAD
        return adapted, mode, {"source_rank": rank_i, "target_rank": rank_c, "kept_rank": keep}

    if kind == "lora_B":
        if len(incoming_shape) != 2 or len(current_shape) != 2:
            raise AdapterTransferError(f"Unexpected lora_B shapes {incoming_shape} -> {current_shape}")
        out_c, rank_c = current_shape
        out_i, rank_i = incoming_shape
        if out_c != out_i:
            raise AdapterTransferError(
                f"lora_B out_features mismatch: {out_i} vs {out_c}"
            )
        adapted = torch.zeros(current_shape, dtype=incoming.dtype, device=incoming.device)
        keep = min(rank_c, rank_i)
        adapted[:, :keep] = incoming[:, :keep]
        mode = TRANSFER_MODE_TRUNCATION if rank_i > rank_c else TRANSFER_MODE_ZERO_PAD
        return adapted, mode, {"source_rank": rank_i, "target_rank": rank_c, "kept_rank": keep}

    raise AdapterTransferError(
        f"Non-LoRA parameter shape mismatch for kind={kind}: {incoming_shape} vs {current_shape}"
    )


def _pair_lora_keys(names: Sequence[str]) -> List[Tuple[str, str]]:
    """Pair ``lora_A`` / ``lora_B`` keys that share a module prefix."""
    a_keys = [n for n in names if "lora_A" in n]
    pairs: List[Tuple[str, str]] = []
    for a_key in a_keys:
        b_key = a_key.replace("lora_A", "lora_B")
        if b_key in names:
            pairs.append((a_key, b_key))
    return pairs


def _module_scaling_for_param(
    snapshot: AdapterSnapshot,
    param_name: str,
) -> Optional[float]:
    for key, scale in snapshot.scalings.items():
        module_key = key.split(":")[0]
        if module_key and module_key in param_name:
            return float(scale)
    return None


def _infer_source_scale(
    source_snapshot: AdapterSnapshot,
    target_snapshot: AdapterSnapshot,
    a_key: str,
    source_rank: int,
    *,
    source_scaling_authoritative: bool,
) -> Optional[float]:
    """Resolve source LoRA scaling without inventing compensation."""
    if source_scaling_authoritative:
        return _module_scaling_for_param(source_snapshot, a_key)
    # Infer standard α/r from target alpha metadata and the source tensor rank.
    alpha = None
    for key, value in target_snapshot.alphas.items():
        if key.split(":")[0] in a_key:
            alpha = int(value)
            break
    if alpha is None or source_rank <= 0:
        return None
    return expected_scaling(alpha, source_rank, use_rslora=False)


def assess_effective_update_preservation(
    source_state: Mapping[str, torch.Tensor],
    target_state: Mapping[str, torch.Tensor],
    source_snapshot: AdapterSnapshot,
    target_snapshot: AdapterSnapshot,
    modes: Mapping[str, str],
    *,
    source_scaling_authoritative: bool = True,
    rtol: float = 1e-5,
    atol: float = 1e-6,
) -> Dict[str, Any]:
    """Assess whether ``s*B*A`` is preserved; never infer from shapes alone."""
    pair_results: Dict[str, str] = {}
    for a_key, b_key in _pair_lora_keys(list(target_state.keys())):
        if a_key not in source_state or b_key not in source_state:
            pair_results[a_key] = PRESERVATION_UNKNOWN
            continue
        mode_a = modes.get(a_key, TRANSFER_MODE_UNKNOWN)
        mode_b = modes.get(b_key, TRANSFER_MODE_UNKNOWN)
        # Truncation always drops components of the full update.
        if mode_a == TRANSFER_MODE_TRUNCATION or mode_b == TRANSFER_MODE_TRUNCATION:
            pair_results[a_key] = PRESERVATION_NOT_PRESERVED
            continue

        src_a = torch.as_tensor(source_state[a_key])
        src_rank = int(src_a.shape[0])
        src_scale = _infer_source_scale(
            source_snapshot,
            target_snapshot,
            a_key,
            src_rank,
            source_scaling_authoritative=source_scaling_authoritative,
        )
        tgt_scale = _module_scaling_for_param(target_snapshot, a_key)
        if src_scale is None or tgt_scale is None:
            pair_results[a_key] = PRESERVATION_UNKNOWN
            continue
        src_update = effective_lora_update(source_state[a_key], source_state[b_key], src_scale)
        tgt_update = effective_lora_update(target_state[a_key], target_state[b_key], tgt_scale)
        if src_update.shape != tgt_update.shape:
            # Zero-pad expands the factor shapes; compare overlapping contribution
            # under each side's true scaling (no compensation).
            keep_r = min(src_a.shape[0], torch.as_tensor(target_state[a_key]).shape[0])
            tgt_a = torch.as_tensor(target_state[a_key])[:keep_r, :]
            tgt_b = torch.as_tensor(target_state[b_key])[:, :keep_r]
            overlap_tgt = effective_lora_update(tgt_a, tgt_b, tgt_scale)
            if torch.allclose(src_update, overlap_tgt, rtol=rtol, atol=atol) and math.isclose(
                src_scale, tgt_scale, rel_tol=1e-6, abs_tol=1e-8
            ):
                pair_results[a_key] = PRESERVATION_PRESERVED
            else:
                # Typical α/r change under rank expansion ⇒ not preserved.
                pair_results[a_key] = PRESERVATION_NOT_PRESERVED
            continue
        if torch.allclose(src_update, tgt_update, rtol=rtol, atol=atol):
            pair_results[a_key] = PRESERVATION_PRESERVED
        else:
            pair_results[a_key] = PRESERVATION_NOT_PRESERVED

    if not pair_results:
        overall = PRESERVATION_UNKNOWN
    elif all(v == PRESERVATION_PRESERVED for v in pair_results.values()):
        overall = PRESERVATION_PRESERVED
    elif any(v == PRESERVATION_NOT_PRESERVED for v in pair_results.values()):
        overall = PRESERVATION_NOT_PRESERVED
    else:
        overall = PRESERVATION_UNKNOWN
    return {"overall": overall, "per_pair": pair_results}


def set_parameters_with_transfer_report(
    model,
    parameters: Sequence[np.ndarray],
    *,
    source_names: Optional[Sequence[str]] = None,
    source_snapshot: Optional[AdapterSnapshot] = None,
) -> Dict[str, Any]:
    """Set PEFT parameters and return an explicit transfer fidelity report.

    When ``source_names`` is provided, names/order must match the target PEFT
    state dict (detects equal-shaped reordered tensors). When omitted, the
    transfer is labelled ``unverified_positional`` (legacy Flower NDArrays path).
    """
    model_state = get_peft_model_state_dict(model)
    names = list(model_state.keys())
    if len(parameters) != len(names):
        raise AdapterTransferError(
            f"Incoming parameter count {len(parameters)} != model count {len(names)}"
        )

    if source_names is None:
        schema_mode = SCHEMA_LEGACY_POSITIONAL
    else:
        if list(source_names) != names:
            raise AdapterTransferError(
                "Source parameter name/schema mismatch vs target model. "
                f"source={list(source_names)!r} target={names!r}"
            )
        schema_mode = SCHEMA_NAMED

    target_snapshot_before = inspect_adapter_state(model)
    new_state: Dict[str, torch.Tensor] = {}
    modes: Dict[str, str] = {}
    rank_meta: Dict[str, Dict[str, int]] = {}
    source_state_for_eval: Dict[str, torch.Tensor] = {}

    for name, current, incoming_np in zip(names, model_state.values(), parameters):
        incoming = torch.as_tensor(incoming_np)
        source_state_for_eval[name] = incoming.detach().clone()
        kind = _kind_for_name(name)
        if tuple(incoming.shape) == tuple(current.shape):
            new_state[name] = incoming
            modes[name] = TRANSFER_MODE_EXACT
            if kind == "lora_A":
                rank_meta[name] = {
                    "source_rank": int(incoming.shape[0]),
                    "target_rank": int(current.shape[0]),
                }
            elif kind == "lora_B":
                rank_meta[name] = {
                    "source_rank": int(incoming.shape[1]),
                    "target_rank": int(current.shape[1]),
                }
            continue
        if kind not in {"lora_A", "lora_B"}:
            raise AdapterTransferError(
                f"Refusing silent reshape for non-LoRA parameter {name}: "
                f"{tuple(incoming.shape)} vs {tuple(current.shape)}"
            )
        adapted, mode, meta = transfer_lora_parameter(incoming, tuple(current.shape), kind)
        new_state[name] = adapted
        modes[name] = mode
        rank_meta[name] = meta

    set_peft_model_state_dict(model, new_state)
    target_snapshot = inspect_adapter_state(model)

    source_scaling_authoritative = source_snapshot is not None
    if source_snapshot is None:
        # Minimal placeholder; source α/r is inferred from target alpha + source rank.
        source_snapshot = AdapterSnapshot(
            names=list(source_state_for_eval.keys()),
            shapes=[tuple(v.shape) for v in source_state_for_eval.values()],
            count=len(source_state_for_eval),
            tensors=[],
            scalings={},
            ranks={
                k: int(meta.get("source_rank", 0))
                for k, meta in rank_meta.items()
                if "source_rank" in meta
            },
            alphas={},
        )

    preservation = assess_effective_update_preservation(
        source_state_for_eval,
        new_state,
        source_snapshot,
        target_snapshot,
        modes,
        source_scaling_authoritative=source_scaling_authoritative,
    )

    # Never claim full-update preservation from shape checks alone.
    report = {
        "modes": modes,
        "rank_meta": rank_meta,
        "source_ranks": {
            k: v.get("source_rank") for k, v in rank_meta.items() if "source_rank" in v
        },
        "target_ranks": {
            k: v.get("target_rank") for k, v in rank_meta.items() if "target_rank" in v
        },
        "source_scalings": dict(source_snapshot.scalings),
        "target_scalings": dict(target_snapshot.scalings),
        "schema_mode": schema_mode,
        "effective_update_preservation": preservation["overall"],
        "effective_update_per_pair": preservation["per_pair"],
        "note": (
            "Tensor transfer modes are exact_tensor_transfer / zero_padding / truncation. "
            "effective_update_preservation is assessed via s*B@A when possible; "
            "shape agreement alone never implies full-update preservation. "
            f"schema_mode={schema_mode}."
        ),
    }
    if schema_mode == SCHEMA_LEGACY_POSITIONAL:
        report["note"] += (
            " Legacy positional NDArrays transfer is unverified for name/order safety."
        )
    return report


def expected_scaling(lora_alpha: int, rank: int, *, use_rslora: bool = False) -> float:
    if rank <= 0:
        raise AdapterTransferError("rank must be positive")
    if use_rslora:
        return float(lora_alpha) / math.sqrt(rank)
    return float(lora_alpha) / float(rank)


def adapt_lora_ranks(
    model,
    rank_pattern: Mapping[str, int],
    *,
    lora_alpha: int = 16,
    lora_dropout: float = 0.05,
    use_rslora: bool = False,
    adapter_name: str = "default",
) -> Dict[str, Any]:
    """Apply rank changes via PEFT ``update_layer`` and verify they took effect."""
    if not rank_pattern:
        return {
            "adapted_modules": [],
            "weights_replaced": False,
            "verified_ranks": {},
        }

    lora_config = LoraConfig(
        r=max(int(r) for r in rank_pattern.values()),
        lora_alpha=int(lora_alpha),
        lora_dropout=float(lora_dropout),
        use_rslora=bool(use_rslora),
        init_lora_weights=False,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=list(rank_pattern.keys()),
    )

    adapted_modules: List[str] = []
    for name, module in model.named_modules():
        if not hasattr(module, "update_layer"):
            continue
        for key, rank in rank_pattern.items():
            if key not in name:
                continue
            before = None
            if isinstance(module, LoraLayer) and adapter_name in module.r:
                before = {
                    "r": int(module.r[adapter_name]),
                    "alpha": int(module.lora_alpha[adapter_name]),
                    "scaling": float(module.scaling[adapter_name]),
                }
            module.update_layer(adapter_name, int(rank), int(lora_alpha), lora_config)
            adapted_modules.append(name)

            if not isinstance(module, LoraLayer):
                raise AdapterTransferError(
                    f"Module {name} lacks LoraLayer metadata after update_layer"
                )
            if adapter_name not in module.r or int(module.r[adapter_name]) != int(rank):
                raise AdapterTransferError(
                    f"Rank adaptation failed for {name}: expected r={rank}, "
                    f"got {module.r.get(adapter_name)!r}"
                )
            expected = expected_scaling(int(lora_alpha), int(rank), use_rslora=use_rslora)
            actual_scale = float(module.scaling[adapter_name])
            if not math.isclose(actual_scale, expected, rel_tol=1e-6, abs_tol=1e-8):
                raise AdapterTransferError(
                    f"LoRA scaling mismatch for {name}: expected {expected}, got {actual_scale}"
                )
            if before is not None and before["r"] != int(rank):
                if adapter_name not in module.lora_A or adapter_name not in module.lora_B:
                    raise AdapterTransferError(
                        f"update_layer did not install lora_A/B for {name}"
                    )

    if not adapted_modules:
        raise AdapterTransferError(
            f"No LoRA modules matched rank_pattern keys {list(rank_pattern)}"
        )

    snapshot = inspect_adapter_state(model)
    verified = {
        key: rank
        for key, rank in snapshot.ranks.items()
        if any(pattern_key in key for pattern_key in rank_pattern)
    }
    for pattern_key, expected_rank in rank_pattern.items():
        matched = [r for k, r in verified.items() if pattern_key in k]
        if not matched:
            raise AdapterTransferError(
                f"After adaptation, no verified rank found for pattern key {pattern_key}"
            )
        if any(r != int(expected_rank) for r in matched):
            raise AdapterTransferError(
                f"Verified ranks for {pattern_key} not applied: {matched} != {expected_rank}"
            )

    return {
        "adapted_modules": adapted_modules,
        "weights_replaced": True,
        "verified_ranks": verified,
        "scaling": {
            k: v
            for k, v in snapshot.scalings.items()
            if any(pattern_key in k for pattern_key in rank_pattern)
        },
        "note": (
            "PEFT update_layer replaces lora_A/lora_B modules; "
            "prior adapter weights are not preserved."
        ),
    }


def save_adapter_parameters(path: str, model) -> AdapterSnapshot:
    """Save adapter tensors and metadata without foundation-model weights."""
    snapshot = inspect_adapter_state(model)
    state = get_peft_model_state_dict(model)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    payload = {
        "state_dict": {k: v.detach().cpu() for k, v in state.items()},
        "snapshot": snapshot.as_dict(),
        "param_names": list(state.keys()),
    }
    torch.save(payload, path)
    return snapshot


def load_adapter_parameters(path: str, model) -> AdapterSnapshot:
    """Load adapter tensors into ``model`` and validate names/shapes."""
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(path, map_location="cpu")
    state = payload["state_dict"]
    current = get_peft_model_state_dict(model)
    saved_names = list(payload.get("param_names", state.keys()))
    if saved_names != list(current.keys()):
        raise AdapterTransferError(
            "Saved adapter parameter names/order do not match target model"
        )
    if list(state.keys()) != list(current.keys()):
        raise AdapterTransferError(
            "Saved adapter state_dict keys/order do not match target model"
        )
    for key in state:
        if tuple(state[key].shape) != tuple(current[key].shape):
            raise AdapterTransferError(
                f"Saved shape mismatch for {key}: {tuple(state[key].shape)} vs {tuple(current[key].shape)}"
            )
    set_peft_model_state_dict(model, state)
    return inspect_adapter_state(model)
