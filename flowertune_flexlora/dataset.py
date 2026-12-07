import os
import json
from typing import Dict, Optional, List, Any, Tuple, Union

import torch
from datasets import Dataset
from transformers import AutoTokenizer

from utils.prompter import Prompter


def load_dataset(
    dataset_path: str,
    client_id: int,
    file_template: str,
    cache_dir: Optional[str] = None
) -> Dataset:
    """Load a dataset file for a specific client.
    
    Args:
        dataset_path: Base path to dataset directory
        client_id: Identifier for the client
        file_template: Template string for dataset files (e.g., "local_training_{}.json")
        cache_dir: Optional directory for caching datasets
        
    Returns:
        Loaded dataset
    """
    # Construct file path using template
    file_name = file_template.format(client_id)
    file_path = os.path.join(dataset_path, file_name)
    
    # Ensure file exists
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

    try:
        # Load the JSON file
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        # Check if data is a list or dict and handle appropriately
        if isinstance(data, list):
            # Create a Dataset directly from the list of examples
            dataset = Dataset.from_list(data)
        elif isinstance(data, dict):
            # Create a Dataset from a dictionary (keys are field names, values are lists)
            dataset = Dataset.from_dict(data)
        else:
            raise ValueError(f"Unexpected data format in {file_path}. Expected list or dict, got {type(data)}")

        return dataset

    except Exception as e:
        print(f"Error loading dataset from {file_path}: {e}")
        raise


def load_dataset_from_path(file_path: str, cache_dir: Optional[str] = None) -> Dataset:
    """Load a dataset file from an explicit file path.
    
    Args:
        file_path: Full path to the dataset file
        cache_dir: Optional directory for caching datasets
        
    Returns:
        Loaded dataset
    """
    # Ensure file exists
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

    try:
        # Load the JSON file
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        # Check if data is a list or dict and handle appropriately
        if isinstance(data, list):
            # Create a Dataset directly from the list of examples
            dataset = Dataset.from_list(data)
        elif isinstance(data, dict):
            # Create a Dataset from a dictionary (keys are field names, values are lists)
            dataset = Dataset.from_dict(data)
        else:
            raise ValueError(f"Unexpected data format in {file_path}. Expected list or dict, got {type(data)}")

        return dataset

    except Exception as e:
        print(f"Error loading dataset from {file_path}: {e}")
        raise


def tokenize(
    tokenizer,
    prompt: str,
    cutoff_len: int = 512,
    add_eos_token: bool = True
) -> Dict[str, List[int]]:
    """Tokenize prompt with proper handling of special tokens.
    
    Args:
        tokenizer: Tokenizer to use
        prompt: Text to tokenize
        cutoff_len: Maximum sequence length
        add_eos_token: Whether to add EOS token at end
        
    Returns:
        Dictionary with input_ids, attention_mask, and labels
    """
    result = tokenizer(
        prompt,
        truncation=True,
        max_length=cutoff_len,
        padding=False,
        return_tensors=None,
    )
    
    # Add EOS token if needed
    if (
        result["input_ids"][-1] != tokenizer.eos_token_id
        and len(result["input_ids"]) < cutoff_len
        and add_eos_token
    ):
        result["input_ids"].append(tokenizer.eos_token_id)
        result["attention_mask"].append(1)

    # Set up labels for training
    result["labels"] = result["input_ids"].copy()
    
    return result


def generate_and_tokenize_prompt(
    data_point: Dict[str, str],
    prompter: Prompter,
    tokenizer,
    cutoff_len: int = 512,
    train_on_inputs: bool = True
) -> Dict[str, List[int]]:
    """Generate prompt from data point and tokenize it.
    
    Args:
        data_point: Dictionary containing instruction, input, and output
        prompter: Prompter object for generating prompts
        tokenizer: Tokenizer to use
        cutoff_len: Maximum sequence length
        train_on_inputs: Whether to train on input text
        
    Returns:
        Tokenized prompt with input_ids, attention_mask, and labels
    """
    # Generate full prompt (instruction + input + output)
    full_prompt = prompter.generate_prompt(
        data_point["instruction"],
        data_point.get("input", ""),
        data_point["output"],
    )
    
    # Tokenize full prompt
    tokenized_full_prompt = tokenize(tokenizer, full_prompt, cutoff_len=cutoff_len)
    
    # If not training on inputs, mask out the input portion in labels
    if not train_on_inputs:
        # Generate prompt with just instruction and input
        user_prompt = prompter.generate_prompt(
            data_point["instruction"],
            data_point["input"]
        )
        # Tokenize user prompt to get its length
        tokenized_user_prompt = tokenize(tokenizer, user_prompt, add_eos_token=False)
        user_prompt_len = len(tokenized_user_prompt["input_ids"])

        # Replace labels for input portion with -100 (ignored in loss calculation)
        tokenized_full_prompt["labels"] = [
            -100
        ] * user_prompt_len + tokenized_full_prompt["labels"][user_prompt_len:]
    
    return tokenized_full_prompt


def prepare_client_datasets(
    client_id: int,
    dataset_cfg: Dict[str, Any],
    tokenizer,
    prompter: Prompter
) -> Tuple[Dataset, Dataset, Dataset, int]:
    """Prepare train, eval, and test datasets for a client using template-based file loading.
    
    Args:
        client_id: Client identifier
        dataset_cfg: Dataset configuration
        tokenizer: Tokenizer for processing text
        prompter: Prompter for generating prompts
        
    Returns:
        Tuple of (train_dataset, eval_dataset, test_dataset, val_set_size)
    """
    # Load the raw datasets
    train_dataset = load_dataset(
        dataset_cfg["path"],
        client_id,
        dataset_cfg["train_file_template"],
        dataset_cfg.get("cache_dir")
    )
    
    eval_dataset = load_dataset(
        dataset_cfg["path"],
        client_id,
        dataset_cfg["eval_file_template"],
        dataset_cfg.get("cache_dir")
    )
    
    test_dataset = load_dataset(
        dataset_cfg["path"],
        client_id,
        dataset_cfg["test_file_template"],
        dataset_cfg.get("cache_dir")
    )
    
    # Check if we should split training data for validation
    val_set_size = dataset_cfg.get("val_set_size", 0)
    
    if val_set_size > 0:
        # Split training data into train and validation
        train_val_split = train_dataset.train_test_split(
            test_size=val_set_size, 
            shuffle=True, 
            seed=42
        )
        train_dataset = train_val_split["train"].shuffle()
        eval_dataset = train_val_split["test"].shuffle()
    else:
        # Use separate datasets without splitting
        train_dataset = train_dataset.shuffle()
        eval_dataset = eval_dataset.shuffle()
        test_dataset = test_dataset.shuffle()
    
    # Process datasets (generate prompts and tokenize)
    train_dataset = train_dataset.map(
        lambda x: generate_and_tokenize_prompt(
            x,
            prompter,
            tokenizer,
            cutoff_len=dataset_cfg.get("cutoff_len", 512),
            train_on_inputs=dataset_cfg.get("train_on_inputs", True)
        )
    )
    
    eval_dataset = eval_dataset.map(
        lambda x: generate_and_tokenize_prompt(
            x,
            prompter,
            tokenizer,
            cutoff_len=dataset_cfg.get("cutoff_len", 512),
            train_on_inputs=dataset_cfg.get("train_on_inputs", True)
        )
    )
    
    test_dataset = test_dataset.map(
        lambda x: generate_and_tokenize_prompt(
            x,
            prompter,
            tokenizer,
            cutoff_len=dataset_cfg.get("cutoff_len", 512),
            train_on_inputs=dataset_cfg.get("train_on_inputs", True)
        )
    )

    # Store the size of the evaluation dataset
    val_set_size = len(eval_dataset)
    
    return train_dataset, eval_dataset, test_dataset, val_set_size


def prepare_client_datasets_from_api(
    api_dataset_cfg: Dict[str, Any],
    tokenizer,
    prompter: Prompter
) -> Tuple[Dataset, Dataset, Dataset, int]:
    """Prepare train, eval, and test datasets for a client using explicit API file paths.
    
    Args:
        api_dataset_cfg: API-based dataset configuration with explicit file paths
        tokenizer: Tokenizer for processing text
        prompter: Prompter for generating prompts
        
    Returns:
        Tuple of (train_dataset, eval_dataset, test_dataset, val_set_size)
    """
    # Load the raw datasets from explicit paths
    train_dataset = load_dataset_from_path(
        api_dataset_cfg["training_path"],
        api_dataset_cfg.get("cache_dir")
    )
    
    eval_dataset = load_dataset_from_path(
        api_dataset_cfg["eval_path"],
        api_dataset_cfg.get("cache_dir")
    )
    
    test_dataset = load_dataset_from_path(
        api_dataset_cfg["test_path"],
        api_dataset_cfg.get("cache_dir")
    )
    
    # Check if we should split training data for validation
    val_set_size = api_dataset_cfg.get("val_set_size", 0)
    
    shuffle_seed = int(api_dataset_cfg.get("shuffle_seed", 42))

    if val_set_size > 0:
        # Split training data into train and validation
        train_val_split = train_dataset.train_test_split(
            test_size=val_set_size,
            shuffle=True,
            seed=shuffle_seed,
        )
        train_dataset = train_val_split["train"].shuffle(seed=shuffle_seed)
        eval_dataset = train_val_split["test"].shuffle(seed=shuffle_seed)
    else:
        # Use separate datasets without splitting
        train_dataset = train_dataset.shuffle(seed=shuffle_seed)
        eval_dataset = eval_dataset.shuffle(seed=shuffle_seed)
        test_dataset = test_dataset.shuffle(seed=shuffle_seed)

    # Process datasets (generate prompts and tokenize)
    train_dataset = train_dataset.map(
        lambda x: generate_and_tokenize_prompt(
            x,
            prompter,
            tokenizer,
            cutoff_len=api_dataset_cfg.get("cutoff_len", 512),
            train_on_inputs=api_dataset_cfg.get("train_on_inputs", True)
        )
    )

    eval_dataset = eval_dataset.map(
        lambda x: generate_and_tokenize_prompt(
            x,
            prompter,
            tokenizer,
            cutoff_len=api_dataset_cfg.get("cutoff_len", 512),
            train_on_inputs=api_dataset_cfg.get("train_on_inputs", True)
        )
    )

    test_dataset = test_dataset.map(
        lambda x: generate_and_tokenize_prompt(
            x,
            prompter,
            tokenizer,
            cutoff_len=api_dataset_cfg.get("cutoff_len", 512),
            train_on_inputs=api_dataset_cfg.get("train_on_inputs", True)
        )
    )

    # Store the size of the evaluation dataset
    val_set_size = len(eval_dataset)
    
    return train_dataset, eval_dataset, test_dataset, val_set_size


def get_tokenizer(model_name: str, *, backend: str = "huggingface"):
    """Get tokenizer for model with proper configuration.

    ``backend=tiny_local`` returns the offline tiny WordLevel tokenizer (M1C
    smoke); otherwise loads via ``AutoTokenizer.from_pretrained``.
    """
    backend_key = str(backend or "huggingface").lower()
    if backend_key in {"tiny_local", "tiny", "smoke"} or str(model_name).startswith(
        "tiny://"
    ):
        from tests.tiny_causal import get_cached_tiny_tokenizer

        tokenizer = get_cached_tiny_tokenizer()
        tokenizer.padding_side = "left"
        return tokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token_id = 0  # Set pad token to 0
    tokenizer.padding_side = "left"  # Pad on the left for generation
    return tokenizer


def replace_keys(input_dict, match="-", target="_"):
    """Recursively replace match string with target string in dictionary keys.
    
    Args:
        input_dict: Dictionary to process
        match: String to replace
        target: Replacement string
        
    Returns:
        Dictionary with replaced keys
    """
    new_dict = {}
    for key, value in input_dict.items():
        new_key = key.replace(match, target)
        if isinstance(value, dict):
            new_dict[new_key] = replace_keys(value, match, target)
        else:
            new_dict[new_key] = value
    return new_dict