import math
import torch
from omegaconf import DictConfig
from collections import OrderedDict
from typing import Dict, List, Optional, Union
import random
import numpy as np
from scipy.stats import norm

from peft import (
    LoraConfig,
    get_peft_model,
    get_peft_model_state_dict,
    set_peft_model_state_dict,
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


def generate_client_lora_configs(num_clients: int, distribution: str, custom_config: Optional[Dict] = None) -> Dict[int, Dict]:
    """Generate LoRA configurations for all clients based on distribution strategy.
    
    This follows the original implementation by generating all client configs at once
    and storing them in a dictionary, ensuring they remain consistent across rounds.
    
    Args:
        num_clients: Total number of clients
        distribution: Strategy for LoRA rank distribution
        
    Returns:
        Dictionary mapping client IDs to their LoRA configurations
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
    
    # For homogeneous distribution, return None (all clients use same config)
    if distribution == "homo":
        return {client_id: None for client_id in range(num_clients)}
    
    # For heterogeneous distributions, generate client-specific configs
    client_configs = {}

    if distribution == "custom":
        # Custom distribution provided by user
        if custom_config is None:
            raise ValueError("Custom distribution requires a custom_config dictionary")
        
        validate_custom_config(custom_config, num_clients)
        
        for client_id in range(num_clients):
            client_key = client_id
            if client_key not in custom_config and str(client_key) in custom_config:
                # Handle both int and str keys
                client_key = str(client_key)
            
            if client_key in custom_config:
                type_name = custom_config[client_key]
                client_configs[client_id] = config_types[type_name].copy()
                print(f"Custom config: Client {client_id} -> {type_name}: {client_configs[client_id]}")
            else:
                raise ValueError(f"No configuration found for client {client_id} in custom_config")
    
    elif distribution == "random":
        # Random selection as in original code
        for client_id in range(num_clients):
            type_idx = random.randint(0, 3)
            client_configs[client_id] = config_types[f'Type_{type_idx}']
    
    elif distribution == "heavy_tail":
        # Heavy-tailed distribution as in original code
        for client_id in range(num_clients):
            rand_num = random.random()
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
        # Reversed heavy-tail distribution
        for client_id in range(num_clients):
            rand_num = random.random()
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
        # Normal distribution as in original code
        positions = np.array([0, 3, 2, 1])
        mu = 1.5
        sigma = 0.7
        probabilities = norm.pdf(positions, mu, sigma)
        probabilities /= probabilities.sum()
        
        for client_id in range(num_clients):
            selected_var = np.random.choice(positions, p=probabilities)
            client_configs[client_id] = config_types[f'Type_{selected_var}']
    
    else:
        # Default to Type_0 for unknown strategies
        for client_id in range(num_clients):
            client_configs[client_id] = config_types['Type_0']
    
    return client_configs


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

    # Load base model
    model = AutoModelForCausalLM.from_pretrained(
        model_cfg.name,
        quantization_config=quantization_config,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )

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
    
    # Load base model
    model = AutoModelForCausalLM.from_pretrained(
        model_cfg.name,
        quantization_config=quantization_config,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    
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


def modify_lora_layers(model, rank_pattern: Dict[str, int], lora_alpha: int = 16, lora_dropout: float = 0.05) -> None:
    """Modify LoRA adapter configurations for heterogeneous ranks.
    
    This function updates the ranks of existing LoRA adapters in a model without
    recreating the entire model, which is more efficient for federated learning
    where only parameters are exchanged between rounds.
    
    Args:
        model: The PEFT model to modify
        rank_pattern: Dictionary mapping layer names to ranks
        lora_alpha: LoRA alpha parameter (default: 16)
        lora_dropout: Dropout probability for LoRA layers (default: 0.05)
    """
    if rank_pattern is None:
        # For homogeneous strategy, no rank pattern modification needed
        return
        
    adapter_name = "default"  # Default adapter name in PEFT
    
    for name, module in model.named_modules():
        for key, r in rank_pattern.items():
            if key in name and hasattr(module, "update_layer"):
                # Use r as alpha if lora_alpha is 0, else use lora_alpha
                alpha = r if lora_alpha == 0 else lora_alpha
                
                # Update the layer with new rank
                module.update_layer(
                    adapter_name, 
                    r, 
                    alpha, 
                    lora_dropout, 
                    init_lora_weights=False,
                    use_rslora=False
                )


def set_parameters(model, parameters: NDArrays) -> None:
    """Set model parameters from list of NumPy arrays, handling different LoRA ranks.

    Args:
        model: Model to update
        parameters: List of parameters as NumPy arrays
    """
    # Get current model's state dict keys and shapes
    model_state_dict = get_peft_model_state_dict(model)
    peft_state_dict_keys = model_state_dict.keys()

    # Create an empty state dict to hold adapted parameters
    new_state_dict = OrderedDict()

    # Go through model's parameters and adapt incoming parameters to match
    for i, (key, param) in enumerate(zip(peft_state_dict_keys, model_state_dict.values())):
        if i >= len(parameters):
            # Skip if we don't have parameters for this key
            continue

        # Get current parameter shape and incoming parameter
        current_shape = param.shape
        incoming_param = torch.tensor(parameters[i])
        incoming_shape = incoming_param.shape

        # Check if shapes match
        if current_shape == incoming_shape:
            # Shapes match, use parameter as is
            new_state_dict[key] = incoming_param
        else:
            # Shapes don't match, need to adapt
            if 'lora_A' in key:
                # Handle A matrix (rank x input_dim)
                rank_current, input_dim = current_shape
                rank_incoming, input_dim_incoming = incoming_shape

                # Ensure input dimensions match
                if input_dim != input_dim_incoming:
                    raise ValueError(f"Input dimensions don't match for {key}: {input_dim} vs {input_dim_incoming}")

                # Create adapted parameter by taking subset or padding with zeros
                adapted_param = torch.zeros(current_shape, dtype=incoming_param.dtype)
                min_rank = min(rank_current, rank_incoming)
                adapted_param[:min_rank, :] = incoming_param[:min_rank, :]
                new_state_dict[key] = adapted_param

            elif 'lora_B' in key:
                # Handle B matrix (output_dim x rank)
                output_dim, rank_current = current_shape
                output_dim_incoming, rank_incoming = incoming_shape

                # Ensure output dimensions match
                if output_dim != output_dim_incoming:
                    raise ValueError(f"Output dimensions don't match for {key}: {output_dim} vs {output_dim_incoming}")

                # Create adapted parameter by taking subset or padding with zeros
                adapted_param = torch.zeros(current_shape, dtype=incoming_param.dtype)
                min_rank = min(rank_current, rank_incoming)
                adapted_param[:, :min_rank] = incoming_param[:, :min_rank]
                new_state_dict[key] = adapted_param

            else:
                # For other parameters (not LoRA A or B), try direct assignment
                # This might still fail if shapes are incompatible
                try:
                    new_state_dict[key] = incoming_param
                except Exception as e:
                    print(f"Warning: Could not set parameter {key}: {e}")

    # Set the adapted parameters
    set_peft_model_state_dict(model, new_state_dict)


def get_parameters(model) -> NDArrays:
    """Get model parameters as list of NumPy arrays.
    
    Args:
        model: Model to extract parameters from
        
    Returns:
        List of NumPy arrays representing model parameters
    """
    state_dict = get_peft_model_state_dict(model)
    return [val.cpu().numpy() for _, val in state_dict.items()]
