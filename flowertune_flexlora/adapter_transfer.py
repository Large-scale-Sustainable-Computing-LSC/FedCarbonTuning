"""Adapter parameter transfer and rank-transition helpers for M1B.

Important PEFT behaviour (peft>=0.22 ``LoraLayer.update_layer``):
the method **replaces** ``lora_A`` / ``lora_B`` modules with newly constructed
layers. Existing adapter weights are **not** preserved across
``update_layer``. Rank reduction via truncation does **not** preserve the full
LoRA update; rank expansion zero-pads newly introduced directions.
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


def transfer_lora_parameter(
    incoming: torch.Tensor,
    current_shape: Tuple[int, ...],
    kind: str,
) -> Tuple[torch.Tensor, str]:
    """Transfer one LoRA tensor with explicit rank-change semantics.

    Returns ``(adapted_tensor, mode)`` where mode is one of:
    ``exact``, ``rank_reduction_truncation``, ``rank_expansion_zero_pad``.

    Truncation does **not** preserve the full update.
    """
    incoming_shape = tuple(incoming.shape)
    if incoming_shape == current_shape:
        return incoming, "exact"

    if kind == "lora_A":
        # (rank, in_features)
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
        mode = (
            "rank_reduction_truncation"
            if rank_i > rank_c
            else "rank_expansion_zero_pad"
        )
        return adapted, mode

    if kind == "lora_B":
        # (out_features, rank)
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
        mode = (
            "rank_reduction_truncation"
            if rank_i > rank_c
            else "rank_expansion_zero_pad"
        )
        return adapted, mode

    raise AdapterTransferError(
        f"Non-LoRA parameter shape mismatch for kind={kind}: {incoming_shape} vs {current_shape}"
    )


def set_parameters_with_transfer_report(
    model,
    parameters: Sequence[np.ndarray],
) -> Dict[str, Any]:
    """Set PEFT parameters and return an explicit transfer report."""
    model_state = get_peft_model_state_dict(model)
    names = list(model_state.keys())
    if len(parameters) != len(names):
        raise AdapterTransferError(
            f"Incoming parameter count {len(parameters)} != model count {len(names)}"
        )

    new_state: Dict[str, torch.Tensor] = {}
    modes: Dict[str, str] = {}
    truncation_keys: List[str] = []

    for name, current, incoming_np in zip(names, model_state.values(), parameters):
        incoming = torch.as_tensor(incoming_np)
        kind = _kind_for_name(name)
        if tuple(incoming.shape) == tuple(current.shape):
            new_state[name] = incoming
            modes[name] = "exact"
            continue
        if kind not in {"lora_A", "lora_B"}:
            raise AdapterTransferError(
                f"Refusing silent reshape for non-LoRA parameter {name}: "
                f"{tuple(incoming.shape)} vs {tuple(current.shape)}"
            )
        adapted, mode = transfer_lora_parameter(incoming, tuple(current.shape), kind)
        new_state[name] = adapted
        modes[name] = mode
        if mode == "rank_reduction_truncation":
            truncation_keys.append(name)

    set_peft_model_state_dict(model, new_state)
    report = {
        "modes": modes,
        "truncated_keys": truncation_keys,
        "preserves_full_update": len(truncation_keys) == 0,
        "note": (
            "Rank truncation copies only min(rank) factors; "
            "it does not preserve the full LoRA update."
            if truncation_keys
            else "All transferred tensors matched target shapes or were zero-padded."
        ),
    }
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
    """Apply rank changes via PEFT ``update_layer`` and verify they took effect.

    ``update_layer`` **replaces** adapter modules. Previous weights are discarded.
    On verification failure this raises ``AdapterTransferError`` so callers can
    fail the federated round instead of reporting an unapplied rank.
    """
    if not rank_pattern:
        return {
            "adapted_modules": [],
            "weights_replaced": False,
            "verified_ranks": {},
        }

    # Build a config object for peft>=0.22 update_layer(adapter, r, alpha, config).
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
            # Document replacement semantics when rank changes.
            if before is not None and before["r"] != int(rank):
                # New Linear modules are allocated inside update_layer.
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
    if list(state.keys()) != list(current.keys()):
        raise AdapterTransferError(
            "Saved adapter parameter names/order do not match target model"
        )
    for key in state:
        if tuple(state[key].shape) != tuple(current[key].shape):
            raise AdapterTransferError(
                f"Saved shape mismatch for {key}: {tuple(state[key].shape)} vs {tuple(current[key].shape)}"
            )
    set_peft_model_state_dict(model, state)
    return inspect_adapter_state(model)
