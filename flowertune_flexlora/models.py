import math
import torch
from omegaconf import DictConfig
from typing import Dict, List, Optional, Union
import random
import numpy as np
from scipy.stats import norm

from peft import (
    LoraConfig,
    get_peft_model,
    get_peft_model_state_dict,
)
from peft.utils import prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, BitsAndBytesConfig

from flwr.common.typing import NDArrays


def cosine_annealing(
    current_round: int,
    total_round: int,
    lrate_max: float = 1e-6,
    lrate_min: float = 1e-7,
) -> float:
    """Implement cosine annealing learning rate schedule."""
    cos_inner = math.pi * current_round / total_round
    return lrate_min + 0.5 * (lrate_max - lrate_min) * (1 + math.cos(cos_inner))


def validate_custom_config(custom_config: Dict, num_clients: int) -> None:
    """Validate custom configuration for LoRA ranks and distribution."""
    # Check count matching
    if len(custom_config) != num_clients:
        raise ValueError(f"Custom config has {len(custom_config)} clients, but num-clients is {num_clients}")

    # Check if client IDs are consecutive from 0
    expected_ids = set(range(num_clients))
    actual_ids = set(int(k) for k in custom_config.keys())
    if actual_ids != expected_ids:
        raise ValueError(f"Custom config client IDs {actual_ids} don't match expected {expected_ids}")
    
    # Check if rank types are valid
    valid_types = {"Type_0", "Type_1", "Type_2", "Type_3"}
    for client_id, rank_type in custom_config.items():
        if rank_type not in valid_types:
            raise ValueError(f"Invalid rank type '{rank_type}' for client {client_id}. Must be one of {valid_types}")


def generate_client_lora_configs(
    num_clients: int,
    distribution: str,
    custom_config: Optional[Dict] = None,
    seed: Optional[int] = None,
) -> Dict[int, Dict]:
    """Generate LoRA configurations for all clients based on distribution strategy.

    Relative / quantile-style heterogeneous assignments are unchanged. When
    ``seed`` is provided, ``random`` / ``heavy_tail*`` / ``normal`` sampling is
    drawn from seeded RNGs for repeatability (not a full determinism guarantee).
    """
    # Define different LoRA configurations based on original implementation
    config_types = {
        'Type_0': {'q_proj': 8, 'v_proj': 8, 'k_proj': 8, 'o_proj': 8,
                  'gate_proj': 8, 'down_proj': 8, 'up_proj': 8},
        'Type_1': {'q_proj': 128, 'v_proj': 128, 'k_proj': 128, 'o_proj': 128,
                  'gate_proj': 128, 'down_proj': 128, 'up_proj': 128},
        'Type_2': {'q_proj': 32, 'v_proj': 32, 'k_proj': 32, 'o_proj': 32,
                  'gate_proj': 128, 'down_proj': 128, 'up_proj': 128},
        'Type_3': {'q_proj': 32, 'v_proj': 32, 'k_proj': 32, 'o_proj': 32,
                  'gate_proj': 32, 'down_proj': 32, 'up_proj': 32}
    }

    rng = random.Random(seed) if seed is not None else random
    np_rng = np.random.default_rng(seed) if seed is not None else np.random

    # For homogeneous distribution, return None (all clients use same config)
    if distribution == "homo":
        return {client_id: None for client_id in range(num_clients)}

    # For heterogeneous distributions, generate client-specific configs
    client_configs = {}

    if distribution == "custom":
        if custom_config is None:
            raise ValueError("Custom distribution requires a custom_config dictionary")

        validate_custom_config(custom_config, num_clients)

        for client_id in range(num_clients):
            client_key = client_id
            if client_key not in custom_config and str(client_key) in custom_config:
                client_key = str(client_key)

            if client_key in custom_config:
                type_name = custom_config[client_key]
                client_configs[client_id] = config_types[type_name].copy()
                print(f"Custom config: Client {client_id} -> {type_name}: {client_configs[client_id]}")
            else:
                raise ValueError(f"No configuration found for client {client_id} in custom_config")

    elif distribution == "random":
        for client_id in range(num_clients):
            type_idx = rng.randint(0, 3)
            client_configs[client_id] = config_types[f'Type_{type_idx}']

    elif distribution == "heavy_tail":
        for client_id in range(num_clients):
            rand_num = rng.random()
            if rand_num < 0.80:
                config_type = 'Type_0'
            elif rand_num < 0.90:
                config_type = 'Type_1'
            elif rand_num < 0.95:
                config_type = 'Type_2'
            else:
                config_type = 'Type_3'
            client_configs[client_id] = config_types[config_type]

    elif distribution == "heavy_tail_strong":
        for client_id in range(num_clients):
            rand_num = rng.random()
            if rand_num < 0.80:
                config_type = 'Type_1'
            elif rand_num < 0.90:
                config_type = 'Type_2'
            elif rand_num < 0.95:
                config_type = 'Type_3'
            else:
                config_type = 'Type_0'
            client_configs[client_id] = config_types[config_type]

    elif distribution == "normal":
        # Original relative / continuous sampling over Type indices
        positions = np.array([0, 3, 2, 1])
        mu = 1.5
        sigma = 0.7
        probabilities = norm.pdf(positions, mu, sigma)
        probabilities /= probabilities.sum()

        for client_id in range(num_clients):
            selected_var = int(np_rng.choice(positions, p=probabilities))
            client_configs[client_id] = config_types[f'Type_{selected_var}']

    else:
        for client_id in range(num_clients):
            client_configs[client_id] = config_types['Type_0']

    return client_configs


def _resolve_torch_dtype(model_cfg: DictConfig):
    """Resolve torch dtype from config; default bfloat16, smoke/CPU may use float32."""
    raw = None
    if hasattr(model_cfg, "torch_dtype"):
        raw = model_cfg.torch_dtype
    if raw is None:
        return torch.bfloat16
    text = str(raw).lower()
    if text in {"float32", "fp32", "float"}:
        return torch.float32
    if text in {"float16", "fp16", "half"}:
        return torch.float16
    if text in {"bfloat16", "bf16"}:
        return torch.bfloat16
    raise ValueError(f"Unsupported model.torch_dtype={raw!r}")


def _resolve_device_map(model_cfg: DictConfig):
    """Resolve device_map; ``none`` / empty disables auto placement (CPU-friendly)."""
    raw = "auto"
    if hasattr(model_cfg, "device_map"):
        raw = model_cfg.device_map
    if raw is None:
        return "auto"
    text = str(raw).lower()
    if text in {"none", "null", "", "false"}:
        return None
    return raw


def _load_base_causal_lm(model_cfg: DictConfig, quantization_config):
    """Load base causal LM; supports ``backend=tiny_local`` without HF downloads."""
    backend = str(getattr(model_cfg, "backend", "huggingface") or "huggingface").lower()
    if backend in {"tiny_local", "tiny", "smoke"}:
        from tests.tiny_causal import build_tiny_base_model

        return build_tiny_base_model(model_cfg)

    kwargs = {
        "quantization_config": quantization_config,
        "torch_dtype": _resolve_torch_dtype(model_cfg),
    }
    device_map = _resolve_device_map(model_cfg)
    if device_map is not None:
        kwargs["device_map"] = device_map
    return AutoModelForCausalLM.from_pretrained(model_cfg.name, **kwargs)


def get_global_model(model_cfg: DictConfig, client_lora_configs: Optional[Dict[int, Dict]] = None, carbon_aware_enabled: bool = False) -> torch.nn.Module:
    """Load server model with max rank configuration.
    """
    # Setup quantization if specified
    quantization_config = None
    if hasattr(model_cfg, 'quantization') and model_cfg.quantization is not None:
        if model_cfg.quantization == 4:
            quantization_config = BitsAndBytesConfig(load_in_4bit=True)
        elif model_cfg.quantization == 8:
            quantization_config = BitsAndBytesConfig(load_in_8bit=True)

    # Load base model (HF path or tiny_local smoke backend)
    model = _load_base_causal_lm(model_cfg, quantization_config)

    # Prepare model for training if using quantization
    if quantization_config is not None:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=model_cfg.gradient_checkpointing
        )

    if carbon_aware_enabled:
        # Carbon-aware mode: Use fixed max rank (64) for compatibility
        # This ensures the global model can accommodate any dynamic rank assignments
        # from the carbon API's quartile-based rank distribution
        layer_ranks = {
            'q_proj': 128, 'v_proj': 128, 'k_proj': 128, 'o_proj': 128, 
            'gate_proj': 128, 'down_proj': 128, 'up_proj': 128
        }
    else:
        # Traditional mode: Use client_lora_configs to determine max ranks
        default_ranks = {'q_proj': 8, 'v_proj': 8, 'k_proj': 8, 'o_proj': 8, 
                  'gate_proj': 8, 'down_proj': 8, 'up_proj': 8}
    
        # Initialize layer_ranks with default values
        layer_ranks = default_ranks.copy()
        
        # If client_lora_configs is provided, find maximum rank for each layer
        if client_lora_configs and model_cfg.lora.distribution != "homo":
            # Track maximum rank for each layer across all clients
            for client_id, config in client_lora_configs.items():
                if config is None:  # Skip clients with no specific config
                    continue
                    
                # Update maximum rank for each layer
                for layer, rank in config.items():
                    if layer in layer_ranks:
                        layer_ranks[layer] = max(layer_ranks[layer], rank)
                    else:
                        layer_ranks[layer] = rank

    # Handle target_modules as either string or list
    target_modules = model_cfg.lora.target_modules
    if isinstance(target_modules, str):
        # Convert comma-separated string to list
        target_modules = [module.strip() for module in target_modules.split(',')]

    # Define LoRA configuration
    lora_config_args = {
        "r": model_cfg.lora.peft_lora_r,
        "lora_alpha": model_cfg.lora.peft_lora_alpha,
        "lora_dropout": model_cfg.get("lora_dropout", 0.05),
        "bias": "none",
        "task_type": "CAUSAL_LM",
        "target_modules": target_modules
    }

    # Only add rank_pattern if we have heterogeneous configurations
    if model_cfg.baseline != "fedavg" and model_cfg.lora.distribution != "homo":
        lora_config_args["rank_pattern"] = layer_ranks

    lora_config = LoraConfig(**lora_config_args)

    print(f"Model - get_global_model: Using LoRA configuration: {lora_config}")

    # Apply LoRA to model
    model = get_peft_model(model, lora_config)

    return model


def get_local_model(
    model_cfg: DictConfig, 
    client_id: int = 0, 
    rank_config: Optional[Dict[str, int]] = None
) -> torch.nn.Module:
    """Create model with unified configuration handling.
    
    This function handles both carbon-aware and traditional configurations.
    
    Args:
        model_cfg: Model configuration
        client_id: Client identifier for fallback configurations
        rank_config: Explicit rank configuration (carbon-aware or server-provided)
                    If None, uses homogeneous configuration
        
    Returns:
        Model with PEFT/LoRA applied
    """
    # Setup quantization if specified
    quantization_config = None
    if hasattr(model_cfg, 'quantization') and model_cfg.quantization is not None:
        if model_cfg.quantization == 4:
            quantization_config = BitsAndBytesConfig(load_in_4bit=True)
        elif model_cfg.quantization == 8:
            quantization_config = BitsAndBytesConfig(load_in_8bit=True)
    
    # Load base model (HF path or tiny_local smoke backend)
    model = _load_base_causal_lm(model_cfg, quantization_config)
    
    # Prepare model for training if using quantization
    if quantization_config is not None:
        model = prepare_model_for_kbit_training(
            model, 
            use_gradient_checkpointing=model_cfg.gradient_checkpointing
        )
    
    # Use provided rank configuration (could be carbon-aware or server-provided)
    layer_ranks = rank_config

    # Handle target_modules as either string or list
    target_modules = model_cfg.lora.target_modules
    if isinstance(target_modules, str):
        # Convert comma-separated string to list
        target_modules = [module.strip() for module in target_modules.split(',')]
    
    # Define LoRA configuration
    lora_config_args = {
        "r": model_cfg.lora.peft_lora_r,
        "lora_alpha": model_cfg.lora.peft_lora_alpha,
        "lora_dropout": model_cfg.get("lora_dropout", 0.05),
        "bias": "none",
        "task_type": "CAUSAL_LM",
        "target_modules": target_modules,
    }
    
    # Only add rank_pattern for heterogeneous LoRA (not for homo strategy)
    if layer_ranks is not None:
        lora_config_args["rank_pattern"] = layer_ranks
    
    lora_config = LoraConfig(**lora_config_args)

    print(f"Model - get_local_model: Using LoRA configuration: {lora_config}")
    
    # Apply LoRA to model
    model = get_peft_model(model, lora_config)
    
    return model


def modify_lora_layers(
    model,
    rank_pattern: Dict[str, int],
    lora_alpha: int = 16,
    lora_dropout: float = 0.05,
) -> Dict:
    """Adapt LoRA ranks in-place via PEFT ``update_layer``.

    PEFT replaces ``lora_A`` / ``lora_B`` modules; prior weights are not kept.
    Raises ``AdapterTransferError`` if the requested ranks are not applied.
    """
    from flowertune_flexlora.adapter_transfer import adapt_lora_ranks

    if rank_pattern is None:
        return {"adapted_modules": [], "weights_replaced": False, "verified_ranks": {}}

    alpha = lora_alpha
    # Preserve historical "alpha == 0 means use r" behaviour for callers.
    if lora_alpha == 0:
        # Per-layer alpha=r is handled inside adapt by passing each rank when
        # patterns are homogeneous; for mixed ranks use max(r) only if alpha!=0.
        # When alpha is 0, apply each module with alpha=r via repeated calls.
        reports = []
        for key, rank in rank_pattern.items():
            reports.append(
                adapt_lora_ranks(
                    model,
                    {key: int(rank)},
                    lora_alpha=int(rank),
                    lora_dropout=lora_dropout,
                )
            )
        merged = {
            "adapted_modules": [m for r in reports for m in r["adapted_modules"]],
            "weights_replaced": True,
            "verified_ranks": {k: v for r in reports for k, v in r["verified_ranks"].items()},
            "note": reports[-1]["note"] if reports else "",
        }
        return merged

    return adapt_lora_ranks(
        model,
        rank_pattern,
        lora_alpha=int(alpha),
        lora_dropout=lora_dropout,
    )


def set_parameters(
    model,
    parameters: NDArrays,
    *,
    source_names: Optional[List[str]] = None,
    source_snapshot=None,
) -> Dict:
    """Set model parameters from NumPy arrays with explicit rank-transfer semantics.

    When ``source_names`` is omitted (typical Flower NDArrays path), the transfer
    is labelled ``unverified_positional``. Named schema checks catch equal-shaped
    reordered tensors. Returns a fidelity report (modes + s*B@A assessment).
    """
    from flowertune_flexlora.adapter_transfer import set_parameters_with_transfer_report

    return set_parameters_with_transfer_report(
        model,
        parameters,
        source_names=source_names,
        source_snapshot=source_snapshot,
    )


def get_parameters(model) -> NDArrays:
    """Get model parameters as list of NumPy arrays (positional; names not on wire)."""
    state_dict = get_peft_model_state_dict(model)
    return [val.cpu().numpy() for _, val in state_dict.items()]


def get_named_parameters(model):
    """Return ``(names, ndarrays)`` for schema-verified transfers."""
    from flowertune_flexlora.adapter_transfer import get_parameters_with_names

    return get_parameters_with_names(model)
