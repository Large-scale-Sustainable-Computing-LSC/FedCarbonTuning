import torch
import numpy as np
from typing import List, Dict, Tuple, Optional
from collections import OrderedDict
from peft import get_peft_model_state_dict

from flwr.common import Parameters, ndarrays_to_parameters, parameters_to_ndarrays
from flwr.server.strategy.aggregate import aggregate


def weighted_average(metrics: List[Tuple[int, Dict]]) -> Dict:
    """Aggregate metrics weighted by number of examples."""
    if not metrics:
        return {}
    
    # Get total examples
    total_examples = sum(num_examples for num_examples, _ in metrics)
    
    # Initialize result
    aggregated = {}
    
    # Aggregate core training metrics only
    core_metrics = ["train_loss", "eval_loss", "eval_rougeL"]
    for metric in core_metrics:
        if any(metric in m for _, m in metrics):
            values = [num_examples * m.get(metric, 0.0) for num_examples, m in metrics]
            aggregated[metric] = sum(values) / total_examples
    
    return aggregated


def fedavg_aggregate(results: List[Tuple[Parameters, int]]) -> Parameters:
    """Standard FedAvg aggregation."""
    # Extract parameters and weights
    weights_results = [
        (parameters_to_ndarrays(parameters), num_examples)
        for parameters, num_examples in results
    ]

    # Use Flower's aggregate function
    return ndarrays_to_parameters(aggregate(weights_results))


def extract_param_info(model):
    """Extract parameter structure information from model.
    
    Args:
        model: PEFT model with LoRA adapters
        
    Returns:
        Dictionary mapping parameter indices to their types and names
    """
    state_dict = get_peft_model_state_dict(model)
    param_info = {}

    # Map parameter names to their indices
    for i, (name, _) in enumerate(state_dict.items()):
        if 'lora_A' in name:
            param_info[i] = {'type': 'lora_A', 'name': name}
        elif 'lora_B' in name:
            param_info[i] = {'type': 'lora_B', 'name': name}

    return param_info


def flexlora_aggregate(results: List[Tuple[Parameters, int]], param_info: Dict = None) -> Parameters:
    """FlexLoRA aggregation that merges different LoRA ranks.
    
    This method uses parameter structure information to correctly identify LoRA matrices.
    
    Args:
        results: List of (parameters, num_examples) tuples from clients
        param_info: Dictionary mapping parameter indices to their types
        
    Returns:
        Aggregated parameters
    """
    # Convert results to arrays
    params_list = [parameters_to_ndarrays(parameters) for parameters, _ in results]
    weights = np.array([num_examples for _, num_examples in results])
    weights = weights / np.sum(weights)  # Normalize weights

    # Create merged parameters list
    merged_params = []

    # Process parameters
    for param_idx in range(len(params_list[0])):
        # Determine parameter type using param_info if available
        param_type = 'other'
        if param_info and param_idx in param_info:
            param_type = param_info[param_idx]['type']

        # Determine final tensor shape based on parameter type
        if param_type == 'lora_A':
            max_rows = max(torch.tensor(params[param_idx]).shape[0] for params in params_list)
            cols = torch.tensor(params_list[0][param_idx]).shape[1]
            final_shape = (max_rows, cols)
        elif param_type == 'lora_B':
            rows = torch.tensor(params_list[0][param_idx]).shape[0]
            max_cols = max(torch.tensor(params[param_idx]).shape[1] for params in params_list)
            final_shape = (rows, max_cols)
        else:
            final_shape = torch.tensor(params_list[0][param_idx]).shape
        
        merged_tensor = torch.zeros(final_shape, device='cuda', dtype=torch.float32)

        for i, params in enumerate(params_list):
            client_tensor = torch.tensor(params[param_idx], device='cuda', dtype=torch.float32)

            if param_type == 'lora_A':
                # LoRA A matrix: accumulate rows up to client's rank
                client_rows = client_tensor.shape[0]
                merged_tensor[:client_rows, :].add_(client_tensor, alpha=weights[i])
            elif param_type == 'lora_B':
                # LoRA B matrix: accumulate columns up to client's rank  
                client_cols = client_tensor.shape[1]
                merged_tensor[:, :client_cols].add_(client_tensor, alpha=weights[i])
            else:
                # Standard parameters: direct weighted accumulation
                merged_tensor.add_(client_tensor, alpha=weights[i])
            
            del client_tensor

        # Add to merged parameters list
        merged_params.append(merged_tensor.cpu().numpy())

        del merged_tensor
    
    torch.cuda.empty_cache()

    return ndarrays_to_parameters(merged_params)
