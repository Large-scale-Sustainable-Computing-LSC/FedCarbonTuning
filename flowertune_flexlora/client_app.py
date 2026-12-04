import os
import warnings
import gc
from typing import Dict, Tuple, List, Any, Optional

import torch
import transformers
import evaluate
import numpy as np
import json
from transformers import DataCollatorForSeq2Seq

from flwr.client import ClientApp, NumPyClient
from flwr.common import Context
from flwr.common.config import unflatten_dict
from flwr.common.typing import NDArrays, Scalar
from omegaconf import DictConfig

from flowertune_flexlora.dataset import (
    get_tokenizer,
    prepare_client_datasets,
    prepare_client_datasets_from_api,
    replace_keys,
)
from flowertune_flexlora.models import (
    cosine_annealing,
    get_local_model,
    set_parameters,
    get_parameters,
    modify_lora_layers,
)
from flowertune_flexlora.client_identity import resolve_client_id
from flowertune_flexlora.time_clock import build_clock_from_config
from flowertune_flexlora.reproducibility import dataset_shuffle_seed, resolve_seed, seed_all
from utils.prompter import Prompter
from api.api_client_integration import (
    ConfigAPIClient,
    CarbonEmissionCalculator,
    create_client_summary
)

# Avoid warnings
os.environ["TOKENIZERS_PARALLELISM"] = "true"
warnings.filterwarnings("ignore", category=UserWarning)


class LoRAClient(NumPyClient):
    """Enhanced Flower client for LoRA training with carbon-aware rank adaptation."""

    def __init__(
        self,
        client_id: int,
        model_cfg: DictConfig,
        train_cfg: DictConfig,
        dataset_cfg: DictConfig,
        num_rounds: int,
        num_clients: int,
        api_base_url: str = "http://localhost:8000",
        carbon_aware_enabled: bool = False,
        clock=None,
        seed: int = 42,
        assumed_power_w: float = 100.0,
    ):
        self.client_id = client_id
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.model_cfg = model_cfg
        self.train_cfg = train_cfg
        self.dataset_cfg = dataset_cfg
        self.num_rounds = num_rounds
        self.num_clients = num_clients
        self.api_base_url = api_base_url
        self.carbon_aware_enabled = carbon_aware_enabled
        self.clock = clock
        self.seed = seed
        self.assumed_power_w = assumed_power_w

        # Initialize API client
        self._initialize_api_client()
        if not self.api_client or not self.client_config:
            raise RuntimeError(f"Client: Client {self.client_id}: API client initialization failed - required for operation")

        # Initialize components
        self.tokenizer = get_tokenizer(model_cfg.name)
        self.prompter = Prompter(train_cfg.get("prompt_template", "alpaca"))

        self._prepare_datasets()

        self._initialize_model()

        self.current_round = 0

    def _initialize_api_client(self):
        """Initialize API client and get configuration - required for operation."""
        try:
            self.api_client = ConfigAPIClient(
                self.api_base_url,
                self.carbon_aware_enabled,
                clock=self.clock,
            )
            print(f"Client: Client {self.client_id}: API client initialized")

            # Get client configuration
            self.client_config = self.api_client.get_client_config(self.client_id)
            print(f"Client: Client {self.client_id}: Retrieved client configuration from API")

            if self.client_config.region is None:
                raise RuntimeError(
                    f"Client {self.client_id}: region mapping missing; refusing silent substitution"
                )

            if self.carbon_aware_enabled and self.client_config:
                # Carbon-aware mode: use API-provided rank config
                self.current_rank_config = self.client_config.rank_config
                print(f"Client: Client {self.client_id}: Carbon-aware initial rank: {self.client_config.current_rank_type}")

            # Initialize carbon tracking (fixed_power_estimate)
            self.carbon_tracker = CarbonEmissionCalculator(
                self.client_id,
                self.api_client,
                assumed_power_w=self.assumed_power_w,
            )
            print(f"Client: Client {self.client_id}: Carbon tracking initialized")

        except Exception as e:
            print(f"Client: Client {self.client_id}: API client initialization failed: {e}")
            raise

    def _prepare_datasets(self):
        """Prepare datasets using API configuration."""
        if not self.api_client or not self.client_config:
            raise RuntimeError(f"Client: Client {self.client_id}: API client required for dataset configuration")

        try:
            dataset_paths = self.api_client.get_dataset_paths(self.client_id)

            api_dataset_cfg = {
                "training_path": dataset_paths["training_path"],
                "eval_path": dataset_paths["eval_path"],
                "test_path": dataset_paths["test_path"],
                "val_set_size": self.dataset_cfg.get("val_set_size", 0),
                "cutoff_len": self.train_cfg.get("seq_length", 512),
                "train_on_inputs": self.train_cfg.get("train_on_inputs", True),
                "shuffle_seed": dataset_shuffle_seed(self.seed, self.client_id),
            }

            print(f"Client: Client {self.client_id}: Using API dataset configuration")
            print(f"Client: Client {self.client_id}: Training path: {dataset_paths['training_path']}")
            print(f"Client: Client {self.client_id}: Eval path: {dataset_paths['eval_path']}")
            print(f"Client: Client {self.client_id}: Test path: {dataset_paths['test_path']}")

            self.train_dataset, self.eval_dataset, self.test_dataset, self.val_set_size = prepare_client_datasets_from_api(
                api_dataset_cfg, self.tokenizer, self.prompter
            )

            print(f"Client: Client {self.client_id}: Datasets prepared successfully")

        except Exception as e:
            print(f"Client: Client {self.client_id}: Failed to prepare datasets from API: {e}")
            raise RuntimeError(f"Client {self.client_id}: Dataset preparation failed - API required") from e

    def _initialize_model(self):
        """Initialize model based on mode."""
        self.model = None

        if self.carbon_aware_enabled and self.current_rank_config:
            # Carbon-aware mode: create model immediately with API-provided ranks
            print(f"Client: Carbon-aware mode - Client {self.client_id}: Creating model with carbon-aware ranks")
            self.model = get_local_model(self.model_cfg, self.client_id, self.current_rank_config)
            self.model.to(self.device)
            self._cleanup_memory()
        else:
            # Traditional mode: defer model creation until server config is received
            print(f"Client: Traditional mode - Client {self.client_id}: Deferring model creation until server configuration")
    
    def _cleanup_memory(self):
        """Clean up GPU memory."""
        torch.cuda.empty_cache()
        gc.collect()
    
    def _check_carbon_aware_updates(self) -> Tuple[bool, Optional[str], Optional[Dict[str, int]]]:
        try:
            should_update, new_assignments, rank_changes = self.api_client.check_and_update_carbon_aware_ranks()

            if should_update and self.client_id in rank_changes:
                old_rank, new_rank = rank_changes[self.client_id]
                new_rank_config = self.api_client.rank_manager.get_rank_config_for_client(self.client_id)
                
                print(f"Client: Client {self.client_id}: Carbon-aware rank update: {old_rank} -> {new_rank}")
                return True, new_rank, new_rank_config
            
            return False, None, None
        
        except Exception as e:
            print(f"Client: Client {self.client_id}: Error checking carbon-aware updates: {e}")
            return False, None, None
    
    def _adapt_model_ranks(self, new_rank_type: str, new_rank_config: Dict[str, int]) -> bool:
        """Adapt model LoRA ranks to new configuration."""
        try:
            print(f"Client: Client {self.client_id}: Adapting model ranks to {new_rank_type}")

            modify_lora_layers(
                self.model,
                new_rank_config,
                lora_alpha=self.model_cfg.lora.peft_lora_alpha,
                lora_dropout=self.model_cfg.lora.lora_dropout
            )

            # Update current state
            self.current_rank_config = new_rank_config
            
            print(f"Client: Client {self.client_id}: Model rank adaptation completed")
            return True
        
        except Exception as e:
            print(f"Client: Client {self.client_id}: Model rank adaptation failed: {e}")
            return False
    
    def _create_model_with_server_config(self, server_lora_config: Optional[Dict[str, int]]) -> None:
        """Create model using server-provided LoRA configuration."""
        print(f"Client: Client {self.client_id}: Creating model with server configuration")
        
        self.model = get_local_model(self.model_cfg, self.client_id, server_lora_config)
        self.model.to(self.device)
        self._cleanup_memory()
    
    def _get_traditional_rank_type(self, config: Dict[str, Scalar]) -> str:
        """Determine rank type in traditional mode from server configuration."""
        if "client_lora_configs_json" not in config:
            return "Homo"
        
        try:
            client_lora_configs = json.loads(config["client_lora_configs_json"])
            client_config = client_lora_configs.get(str(self.client_id))
            
            if not client_config:
                return "Unknown"
            
            # Find matching rank type
            from api.api_client_integration import LORA_RANK_TYPES
            for rank_type, rank_config in LORA_RANK_TYPES.items():
                if client_config == rank_config:
                    return rank_type
            
            return "Unknown"
            
        except (json.JSONDecodeError, KeyError):
            return "Unknown"
    
    def compute_metrics(self, pred):
        """Compute ROUGE metrics for evaluation."""
        labels_ids = pred.label_ids
        labels_ids[labels_ids == -100] = 1829  # Original code's value

        # Get predicted ids
        pred_ids = np.argmax(pred.predictions, axis=-1)

        del pred
        torch.cuda.empty_cache()

        # Decode predictions and labels
        pred_str = self.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
        label_str = self.tokenizer.batch_decode(labels_ids, skip_special_tokens=True)

        # Load and compute ROUGE
        try:
            rouge = evaluate.load('./evaluate/metrics/rouge/rouge.py')
        except (FileNotFoundError, ImportError):
            rouge = evaluate.load('rouge')
            
        rouge_output = rouge.compute(
            predictions=pred_str, 
            references=label_str, 
            use_aggregator=True,
            rouge_types=['rougeL']
        )
        
        return {
            'rougeL': round(rouge_output["rougeL"], 4)
        }
    
    def fit(self, parameters: NDArrays, config: Dict[str, Scalar]) -> Tuple[NDArrays, int, Dict]:
        """Train model on local dataset."""
        print(f"Client: Client {self.client_id}: fitting for round {config.get('current_round', 'unknown')}")

        # Carbon-aware mode: check for carbon-aware rank updates
        rank_updated = False
        if self.carbon_aware_enabled:
            should_update, new_rank_type, new_rank_config = self._check_carbon_aware_updates()
            if should_update:
                rank_updated = self._adapt_model_ranks(new_rank_type, new_rank_config)

        # Update round counter
        self.current_round = int(config.get("current_round", 0))

        # Handle model creation for traditional mode
        if self.model is None:
            if self.carbon_aware_enabled:
                raise RuntimeError(f"Client: Client {self.client_id}: Model not initialized in carbon-aware mode")
            else:
                # Traditional mode - create model with server configuration
                server_lora_config = None
                if "client_lora_configs_json" in config:
                    client_lora_configs = json.loads(config["client_lora_configs_json"])
                    server_lora_config = client_lora_configs.get(str(self.client_id))
                    print(f"Client: Client {self.client_id}: Received server LoRA config: {server_lora_config}")
                
                self._create_model_with_server_config(server_lora_config)
        
        # Set global parameters
        if len(parameters) > 0:
            set_parameters(self.model, parameters)
            self._cleanup_memory()

        # Start carbon tracking before intensive computation
        # Boundary: includes train + local eval; excludes server/communication/idle.
        if self.carbon_tracker:
            self.carbon_tracker.start_tracking()

        emissions = None
        emissions_result = None
        try:
            # Calculate learning rate with cosine annealing
            learning_rate = cosine_annealing(
                self.current_round,
                self.num_rounds,
                self.train_cfg.learning_rate_max,
                self.train_cfg.learning_rate_min,
            )

            # Configure training arguments
            training_args = transformers.TrainingArguments(
                per_device_train_batch_size=self.train_cfg.training_arguments.per_device_train_batch_size,
                per_device_eval_batch_size=self.train_cfg.training_arguments.per_device_train_batch_size,
                gradient_accumulation_steps=self.train_cfg.training_arguments.gradient_accumulation_steps,
                warmup_steps=self.train_cfg.warmup,
                num_train_epochs=self.train_cfg.num_epochs,
                learning_rate=learning_rate,
                fp16=False,
                logging_steps=self.train_cfg.training_arguments.logging_steps,
                optim=self.train_cfg.training_arguments.optim,
                eval_strategy=self.train_cfg.training_arguments.eval_strategy,
                save_strategy="no",
                output_dir=f"./results/client_{self.client_id}",
                group_by_length=self.train_cfg.training_arguments.group_by_length,
                report_to=self.train_cfg.training_arguments.report_to,
                dataloader_drop_last=False,
            )

            # Create trainer
            trainer = transformers.Trainer(
                model=self.model,
                args=training_args,
                train_dataset=self.train_dataset,
                eval_dataset=self.eval_dataset,
                data_collator=DataCollatorForSeq2Seq(
                    self.tokenizer,
                    pad_to_multiple_of=8,
                    return_tensors="pt",
                    padding=True
                ),
                compute_metrics=self.compute_metrics,
            )

            # Train and local evaluate
            print(f"Client: Client {self.client_id}: Starting training")
            train_results = trainer.train()
            print(f"Client: Client {self.client_id}: Training completed")

            local_eval_results = trainer.evaluate()
            print(f"Client: Client {self.client_id}: Evaluating completed")

            if self.carbon_tracker:
                emissions = self.carbon_tracker.stop_tracking(success=True)
                emissions_result = self.carbon_tracker.last_result

            # Clean up trainer
            del trainer
            self.model.zero_grad()
            self._cleanup_memory()

            # Prepare metrics
            metrics = {
                "train_loss": float(train_results.metrics.get("train_loss", 0.0)),
                "eval_loss": float(local_eval_results.get("eval_loss", 0.0)),
                "eval_rougeL": float(local_eval_results.get("eval_rougeL", 0.0)),
                "client_id": int(self.client_id),
            }

            # Add carbon and rank information.
            # current_rank_type = rank used for the returned update this round.
            # initial_config_rank_type comes from startup config summary only.
            if self.client_config:
                if self.carbon_aware_enabled:
                    current_rank_type = self.api_client.rank_manager.state.current_rank_assignments.get(
                        self.client_id, "Type_0"
                    )
                    metrics["rank_updated"] = rank_updated
                else:
                    current_rank_type = self._get_traditional_rank_type(config)
                    metrics["rank_updated"] = False

                metrics["current_rank_type"] = current_rank_type

                summary = create_client_summary(
                    self.client_config,
                    emissions,
                    emissions_result=emissions_result,
                )
                metrics.update(summary)
                # Guard against any future summary key collision
                metrics["current_rank_type"] = current_rank_type

            updated_parameters = get_parameters(self.model)
            return updated_parameters, len(self.train_dataset), metrics

        except Exception:
            if self.carbon_tracker:
                self.carbon_tracker.abort_tracking()
            raise
    
    def evaluate(self, parameters: NDArrays, config: Dict[str, Scalar]) -> Tuple[float, int, Dict]:
        """Evaluate model on local dataset."""
        print(f"Client: Client {self.client_id}: Evaluating on local dataset")

        # Ensure model exists
        if self.model is None:
            if self.carbon_aware_enabled:
                raise RuntimeError(f"Client {self.client_id}: Model not initialized in carbon-aware mode")
            else:
                # Traditional mode - create model with server configuration
                server_lora_config = None
                if "client_lora_configs_json" in config:
                    client_lora_configs = json.loads(config["client_lora_configs_json"])
                    server_lora_config = client_lora_configs.get(str(self.client_id))
                    print(f"Client {self.client_id}: Received server LoRA config for evaluation: {server_lora_config}")
                
                self._create_model_with_server_config(server_lora_config)

        # Set parameters
        if len(parameters) > 0:
            set_parameters(self.model, parameters)
            self._cleanup_memory()
        
        # Configure evaluation arguments
        eval_args = transformers.TrainingArguments(
            per_device_eval_batch_size=self.train_cfg.training_arguments.per_device_train_batch_size,
            output_dir=f"./results/eval_client_{self.client_id}",
            report_to="none",
        )

        # Create evaluator
        evaluator = transformers.Trainer(
            model=self.model,
            args=eval_args,
            eval_dataset=self.test_dataset,
            data_collator=DataCollatorForSeq2Seq(
                self.tokenizer, 
                pad_to_multiple_of=8, 
                return_tensors="pt",
                padding=True
            ),
            compute_metrics=self.compute_metrics,
        )

        # Run evaluation
        results = evaluator.evaluate()

        # Clean up
        del evaluator
        self.model.zero_grad()
        self._cleanup_memory()

        # Add current mode information
        if self.client_config:
            results["mode"] = "carbon_aware" if self.carbon_aware_enabled else "traditional"

        return float(results["eval_loss"]), len(self.test_dataset), results


def client_fn(context: Context) -> LoRAClient:
    """Create a Flower client instance with carbon-aware features."""
    # Parse configuration
    cfg = DictConfig(replace_keys(unflatten_dict(context.run_config)))
    num_clients = int(context.run_config.get("num-clients", 4))
    num_rounds = int(context.run_config.get("num-server-rounds", 10))
    api_base_url = context.run_config.get("api-base-url", "http://localhost:8000")
    carbon_aware_enabled = context.run_config.get("carbon-aware-enabled", False)
    if isinstance(carbon_aware_enabled, str):
        carbon_aware_enabled = carbon_aware_enabled.lower() == "true"

    seed = resolve_seed(context.run_config)
    seed_all(seed)
    clock = build_clock_from_config(dict(context.run_config))

    assumed_power = float(
        context.run_config.get(
            "runtime.assumed-power-w",
            context.run_config.get("runtime-assumed-power-w", 100.0),
        )
    )

    node_config = getattr(context, "node_config", None) or {}
    client_id, id_source = resolve_client_id(node_config, num_clients)

    print(f"Client: Client {client_id}: Starting initialization (identity={id_source})")
    print(f"Client: Client {client_id}: API URL = {api_base_url}")
    print(f"Client: Client {client_id}: Carbon-aware = {carbon_aware_enabled}")

    client = LoRAClient(
        client_id=client_id,
        model_cfg=cfg.model,
        train_cfg=cfg.train,
        dataset_cfg=cfg.dataset,
        num_rounds=num_rounds,
        num_clients=num_clients,
        api_base_url=api_base_url,
        carbon_aware_enabled=carbon_aware_enabled,
        clock=clock,
        seed=seed,
        assumed_power_w=assumed_power,
    ).to_client()

    print(f"Client: Client {client_id}: Successfully created client")
    return client


# Flower ClientApp
app = ClientApp(client_fn)
