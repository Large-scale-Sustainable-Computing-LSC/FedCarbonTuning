import os
import torch
import numpy as np
import json
from datetime import datetime
from typing import List, Tuple, Dict, Optional, Union

from flwr.common import Context, Parameters, ndarrays_to_parameters, parameters_to_ndarrays, FitIns, FitRes
from flwr.common.config import unflatten_dict
from flwr.common.typing import Scalar
from flwr.server import ServerApp, ServerAppComponents, ServerConfig
from flwr.server.strategy import FedAvg
from flwr.server.client_proxy import ClientProxy
from omegaconf import DictConfig

from flowertune_flexlora.dataset import replace_keys
from api.api_client_integration import (
    test_api_connection,
    configure_api_server
)
from flowertune_flexlora.models import (
    generate_client_lora_configs,
    get_global_model,
    get_parameters,
)
from flowertune_flexlora.aggregation import (
    extract_param_info,
    fedavg_aggregate,
    padded_factor_avg,
    resolve_aggregation_method,
    weighted_average,
)
from flowertune_flexlora.reproducibility import resolve_seed, seed_all
from flowertune_flexlora.time_clock import build_clock_from_config
from flowertune_flexlora.evaluation import GENERATION_ROUGE_KEY
# Global adapter evaluation entry point: flowertune_flexlora.evaluation.evaluate_global_adapter


class EarlyStoppingManager:
    """Manager for early stopping functionality."""
    
    def __init__(self, enabled: bool = False, patience: int = 3):
        self.enabled = enabled
        self.patience = patience
        self.best_rouge_l = 0.0
        self.best_round = 0
        self.patience_counter = 0
        self.should_stop = False

        if self.enabled:
            print(f"Server: Early stopping enabled with patience {self.patience}")
        else:
            print("Server: Early stopping disabled")
    
    def check_stopping(self, current_round: int, metrics: Dict[str, Scalar]) -> bool:
        """Check early stopping using local validation generation scores.

        Uses averaged **local pre-aggregation** validation generation ROUGE when
        present. This is intentionally **not** global-adapter performance.
        """
        if not self.enabled:
            return False

        current_rouge_l = metrics.get(
            "local_pre_aggregation_val_generation_rougeL",
            metrics.get(
                "val_generation_rougeL",
                metrics.get(GENERATION_ROUGE_KEY, metrics.get("eval_rougeL", 0.0)),
            ),
        )
        
        if current_rouge_l > self.best_rouge_l:
            self.best_rouge_l = current_rouge_l
            self.best_round = current_round
            self.patience_counter = 0
            print(f"Server: Round {current_round}: New best ROUGE-L: {current_rouge_l:.4f}")
        else:
            self.patience_counter += 1
            print(f"Server: Round {current_round}: ROUGE-L: {current_rouge_l:.4f} "
                  f"(no improvement, patience: {self.patience_counter}/{self.patience})")
        
        if self.patience_counter >= self.patience:
            self.should_stop = True
            print(f"Server: Early stopping triggered! Best round was {self.best_round} "
                  f"with ROUGE-L: {self.best_rouge_l:.4f}")
            return True
        
        return False
    
    def get_metrics(self) -> Dict[str, any]:
        """Get current best metrics."""
        return {
            "early_stop_triggered": self.should_stop,
            "best_rouge_l": self.best_rouge_l,
            "best_round": self.best_round,
            "patience_counter": self.patience_counter,
        }


class CarbonMetricsProcessor:
    """Processes carbon-aware metrics from clients."""

    def __init__(self):
        self.history = []
    
    def process_metrics(self, results: List[Tuple[ClientProxy, FitRes]]) -> Dict[str, any]:
        """Process and summarize carbon-aware metrics."""
        carbon_metrics = {}

        rank_types = {}
        rank_updates = 0
        total_emissions = 0.0
        emission_count = 0

        for client, fit_res in results:
            metrics = fit_res.metrics
            client_id = metrics.get("client_id", "unknown")

            if "current_rank_type" in metrics:
                rank_types[client_id] = metrics["current_rank_type"]
            
            # How many clients updated their rank type in this round
            if metrics.get("rank_updated", False):
                rank_updates += 1
            
            if "carbon_emissions_kg" in metrics:
                total_emissions += float(metrics["carbon_emissions_kg"])
                emission_count += 1
        
        if rank_types:
            carbon_metrics["client_rank_types"] = rank_types
            carbon_metrics["num_rank_updates"] = rank_updates

            rank_distribution = {}
            for rank_type in rank_types.values():
                rank_distribution[rank_type] = rank_distribution.get(rank_type, 0) + 1
            carbon_metrics["rank_distribution"] = rank_distribution
        
        if emission_count > 0:
            carbon_metrics["total_carbon_emissions_kg"] = total_emissions
            carbon_metrics["avg_carbon_emissions_kg"] = total_emissions / emission_count
        
        return carbon_metrics
    
    def add_to_history(self, round_num: int, metrics: Dict[str, any]):
        """Add processed metrics to history."""
        self.history.append({
            "round": round_num,
            **metrics
        })


class ModelSaver:
    """Handles model saving functionality."""

    def __init__(
        self, 
        model_cfg: DictConfig, 
        save_path: str, 
        save_interval: int, 
        client_lora_configs: Dict = None, 
        carbon_aware_enabled: bool = False
    ):
        self.model_cfg = model_cfg
        self.save_path = save_path
        self.save_interval = save_interval
        self.client_lora_configs = client_lora_configs
        self.carbon_aware_enabled = carbon_aware_enabled

        # Pre-compute PEFT keys to avoid creating temp models repeatedly
        self._peft_keys = self._get_peft_keys()
    
    def _get_peft_keys(self) -> List[str]:
        """Pre-compute PEFT keys from a temporary model."""
        try:
            temp_model = get_global_model(self.model_cfg, self.client_lora_configs, self.carbon_aware_enabled)
            peft_keys = [k for k in temp_model.state_dict().keys() if "lora" in k]
            del temp_model
            return peft_keys
        except Exception as e:
            print(f"Server: Error getting PEFT keys: {e}")
            return []
    
    def save_model(self, server_round: int, parameters, metrics: Dict) -> None:
        """Save model and related data."""
        if server_round % self.save_interval != 0 and server_round != 1:
            return
        
        try:
            round_path = f"{self.save_path}/round_{server_round}"
            os.makedirs(round_path, exist_ok=True)

            # Save model parameters
            self._save_model_parameters(round_path, parameters)
            
            # Save running summaries
            self._save_carbon_summary(round_path, server_round, metrics)
            self._save_early_stop_summary(round_path, server_round, metrics)
            
            print(f"Server: Model and summaries saved to {round_path}")
            
        except Exception as e:
            print(f"Server: Error saving model: {e}")
    
    def _save_model_parameters(self, round_path: str, parameters):
        """Save model parameters as state dict."""
        if hasattr(parameters, 'tensors'):
            params_list = parameters_to_ndarrays(parameters)
        else:
            params_list = parameters

        state_dict = {}
        for i, key in enumerate(self._peft_keys):
            if i < len(params_list):
                state_dict[key] = torch.tensor(params_list[i])
        
        torch.save(state_dict, os.path.join(round_path, "adapter_model.bin"))

    def _save_carbon_summary(self, round_path: str, server_round: int, metrics: Dict):
        """Save carbon-aware summary if available."""
        if "client_rank_types" not in metrics:
            return
        
        carbon_summary = {
            "round": server_round,
            "client_rank_types": metrics["client_rank_types"],
            "rank_distribution": metrics.get("rank_distribution", {}),
            "num_rank_updates": metrics.get("num_rank_updates", 0),
            "total_carbon_emissions_kg": metrics.get("total_carbon_emissions_kg", 0.0),
        }
        
        with open(os.path.join(round_path, "carbon_summary.json"), "w") as f:
            json.dump(carbon_summary, f, indent=2)
    
    def _save_early_stop_summary(self, round_path: str, server_round: int, metrics: Dict):
        """Save early stopping summary if available."""
        if "early_stop_triggered" not in metrics:
            return
        
        early_stop_summary = {
            "round": server_round,
            "early_stop_triggered": metrics["early_stop_triggered"],
            "best_rouge_l": metrics.get("best_rouge_l", 0.0),
            "best_round": metrics.get("best_round", 0),
            "patience_counter": metrics.get("patience_counter", 0),
        }
        
        with open(os.path.join(round_path, "early_stop_summary.json"), "w") as f:
            json.dump(early_stop_summary, f, indent=2)


class LoRAStrategy(FedAvg):
    """Enhanced LoRA strategy for federated learning with carbon-aware client support."""

    def __init__(
        self,
        aggregation_method: str = "flexlora",
        param_info: Optional[Dict] = None,
        model_cfg: Optional[DictConfig] = None,
        client_lora_configs: Optional[Dict[int, Dict]] = None,
        early_stopping_manager: Optional[EarlyStoppingManager] = None,
        carbon_metrics_processor: Optional[CarbonMetricsProcessor] = None,
        api_base_url: Optional[str] = None,
        carbon_aware_enabled: bool = False,
        model_saver: Optional[ModelSaver] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.aggregation_method = aggregation_method
        self.current_round = 0
        self.param_info = param_info
        self.model_cfg = model_cfg
        self.client_lora_configs = client_lora_configs
        self.api_base_url = api_base_url
        self.carbon_aware_enabled = carbon_aware_enabled

        # Initialize managers
        self.early_stopping = early_stopping_manager or EarlyStoppingManager()
        self.carbon_processor = carbon_metrics_processor or CarbonMetricsProcessor()
        self.model_saver = model_saver

        # State
        self.last_aggregated_metrics = {}

        print(f"Server: LoRAStrategy initialized:")
        print(f"Server:   - Aggregation method: {aggregation_method}")
        print(f"Server:   - Carbon-aware: {carbon_aware_enabled}")
        print(f"Server:   - Early stopping: {self.early_stopping.enabled}")
    
    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, FitRes]],
        failures: List[BaseException],
    ) -> Tuple[Optional[Parameters], Dict[str, Scalar]]:
        """Aggregate model parameters and metrics from all clients."""
        print(f"Server: Round {server_round}: Aggregation starts")
        self.current_round = server_round

        # Handle failures
        if failures:
            print(f"Server: Round {server_round}: {len(failures)} client(s) failed")
            for i, failure in enumerate(failures):
                print(f"Server:  Failure {i + 1}: {str(failure)}")
        
        if not results:
            print(f"Server: Round {server_round}: All clients failed, keeping previous model parameters")
            return None, {}
        
        # Initialize metrics
        aggregated_metrics = {
            "round": server_round,
            "num_clients": len(results),
            "num_failures": len(failures)
        }

        # Process carbon metrics
        carbon_summary = self.carbon_processor.process_metrics(results)
        if carbon_summary:
            aggregated_metrics.update(carbon_summary)
            self.carbon_processor.add_to_history(server_round, carbon_summary)
        
        # Aggregate parameters
        aggregated_parameters = self._aggregate_parameters(results)

        # Aggregate all clients metrics
        self._aggregate_client_metrics(results, aggregated_metrics)
        
        # Check early stopping
        early_stop_triggered = self.early_stopping.check_stopping(server_round, aggregated_metrics)
        aggregated_metrics.update(self.early_stopping.get_metrics())

        if early_stop_triggered:
            print(f"Server: Early stopping triggered at round {server_round}")
        
        self.last_aggregated_metrics = aggregated_metrics
        print(f"Server: Round {server_round} metrics: {aggregated_metrics}")

        # Save model if configured
        if hasattr(self, 'model_saver') and self.model_saver:
            self.model_saver.save_model(server_round, aggregated_parameters, aggregated_metrics)

        return aggregated_parameters, aggregated_metrics
    
    def _aggregate_parameters(self, results: List[Tuple[ClientProxy, FitRes]]) -> Parameters:
        """Aggregate model parameters based on the chosen method."""
        fit_results = [
            (fit_res.parameters, fit_res.num_examples)
            for client, fit_res in results
        ]

        method = resolve_aggregation_method(self.aggregation_method)
        print(f"Server: Aggregating with {method} method (configured={self.aggregation_method})")

        if method == "fedavg":
            return fedavg_aggregate(fit_results)
        if method == "padded_factor_avg":
            return padded_factor_avg(fit_results, self.param_info)
        raise ValueError(f"Server: Unknown aggregation method: {self.aggregation_method}")
    
    def _aggregate_client_metrics(self, results: List[Tuple[ClientProxy, FitRes]], 
                                 aggregated_metrics: Dict[str, Scalar]):
        """Aggregate metrics from all clients results."""
        metrics_results = [
            (fit_res.num_examples, fit_res.metrics)
            for _, fit_res in results
        ]

        try:
            metrics = weighted_average(metrics_results)
            aggregated_metrics.update(metrics)
        except Exception as e:
            print(f"Server: Error aggregating metrics: {e}")

    def configure_fit(
        self, server_round: int, parameters: Parameters, client_manager
    ) -> List[Tuple[ClientProxy, FitIns]]:
        """Configure the next round of training."""
        # Check early stopping first
        if self.early_stopping.should_stop:
            print(f"Server: Early stopping triggered: Skipping round {server_round} configuration")
            return []
        
        # Build configuration
        config = {"current_round": server_round}

        if self.api_base_url:
            config["api-base-url"] = self.api_base_url

        # Add client configs for traditional mode
        if not self.carbon_aware_enabled and self.client_lora_configs:
            config["client_lora_configs_json"] = json.dumps(self.client_lora_configs)
            print(f"Server: Round {server_round}: Traditional mode - sending rank configs to clients")
        elif self.carbon_aware_enabled:
            print(f"Server: Round {server_round}: Carbon-aware mode - clients determine ranks dynamically")
        
        print(f"Server: Round {server_round} fit config: {config}")

        # Sample clients
        sample_size, min_num_clients = self.num_fit_clients(client_manager.num_available())
        clients = client_manager.sample(
            num_clients=sample_size, min_num_clients=min_num_clients
        )

        print(f"Server: Round {server_round}: Sampled {len(clients)} clients for training")

        # Create fit configurations
        return [(client, FitIns(parameters, config)) for client in clients]


def initialize_api_integration(api_base_url: str, num_clients: int):
    """Initialize API integration if available."""
    try:
        if not test_api_connection(api_base_url):
            raise RuntimeError(f"Server: API connection failed to {api_base_url}")
        
        success = configure_api_server(api_base_url, num_clients)
        if not success:
            raise RuntimeError(f"Server: Failed to configure API server with active clients")
        
        print(f"Server: Successfully configured API for {num_clients} active clients")

    except Exception as e:
        print(f"Server: Error initializing API integration: {e}")
        raise RuntimeError(f"Server: API integration failed with error: {e}")


def setup_client_configs(cfg: DictConfig, num_clients: int, carbon_aware_enabled: bool) -> Optional[Dict]:
    """Setup client LoRA configurations based on mode."""
    if carbon_aware_enabled:
        print("Server: Carbon-aware mode enabled: Skipping traditional rank generation")
        return None

    print("Server: Traditional mode: Generating client rank configurations")

    # Handle custom configurations
    custom_config = None
    if cfg.model.lora.distribution == "custom":
        if hasattr(cfg.model.lora, "custom_config") and cfg.model.lora.custom_config is not None:
            custom_config = cfg.model.lora.custom_config
            print(f"Server: Using custom LoRA configuration: {custom_config}")
        else:
            raise ValueError("Server: Custom distribution requires model.lora.custom_config to be specified")
    
    seed = None
    if hasattr(cfg, "runtime") and cfg.runtime is not None:
        seed = cfg.runtime.get("seed", None)
    return generate_client_lora_configs(
        num_clients,
        cfg.model.lora.distribution,
        custom_config=custom_config,
        seed=seed,
    )


def server_fn(context: Context) -> ServerAppComponents:
    """Configure Flower server for FlexLoRA with carbon-aware client support."""
    print("Server: Server app starting...")

    # Create output directory
    current_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    save_path = os.path.join(os.getcwd(), f"results/{current_time}")
    os.makedirs(save_path, exist_ok=True)

    # Parse configuration
    num_rounds = int(context.run_config["num-server-rounds"])
    num_clients = int(context.run_config["num-clients"])
    api_base_url = context.run_config.get("api-base-url", "http://localhost:8000")
    carbon_aware_enabled = context.run_config.get("carbon-aware-enabled", False)
    if isinstance(carbon_aware_enabled, str):
        carbon_aware_enabled = carbon_aware_enabled.lower() == "true"
    
    print(f"Server: Running with {num_rounds} rounds, {num_clients} clients, "
          f"API base URL: {api_base_url}, Carbon-aware: {carbon_aware_enabled}")

    cfg = DictConfig(replace_keys(unflatten_dict(context.run_config)))
    seed = resolve_seed(context.run_config)
    seed_info = seed_all(seed)
    print(f"Server: Seeding applied: {seed_info}")
    # Clock is constructed for explicit historical/fixed modes; server does not
    # claim this reproduces Jiang or thesis timelines by itself.
    _ = build_clock_from_config(dict(context.run_config))
    if not hasattr(cfg, "runtime") or cfg.runtime is None:
        from omegaconf import OmegaConf
        cfg = OmegaConf.merge(cfg, {"runtime": {"seed": seed}})
    else:
        cfg.runtime.seed = seed

    initialize_api_integration(api_base_url, num_clients)

    # Setup early stopping
    early_stop_enabled = cfg.get("early_stop", {}).get("enabled", False)
    early_stop_patience = cfg.get("early_stop", {}).get("patience", 3)
    early_stopping_manager = EarlyStoppingManager(early_stop_enabled, early_stop_patience)

    # Setup carbon metrics processor
    carbon_metrics_processor = CarbonMetricsProcessor()

    # Setup client configuration
    client_lora_configs = setup_client_configs(cfg, num_clients, carbon_aware_enabled)

    # Initialize global model and parameters
    init_model = get_global_model(
        cfg.model, 
        client_lora_configs=client_lora_configs, 
        carbon_aware_enabled=carbon_aware_enabled
    )
    init_parameters = ndarrays_to_parameters(get_parameters(init_model))

    # Determine aggregation method (flexlora is a deprecated alias)
    aggregation_method = cfg.model.baseline
    resolved_method = resolve_aggregation_method(aggregation_method)

    # Extract parameter info for padded factor aggregation
    param_info = (
        extract_param_info(init_model) if resolved_method == "padded_factor_avg" else None
    )

    # Setup model saving if enabled
    model_saver = None
    save_interval = cfg.train.get("save_every_round", 0)
    if save_interval > 0:
        model_saver = ModelSaver(
            cfg.model,
            save_path,
            save_interval, 
            client_lora_configs,
            carbon_aware_enabled
        )

    # Create strategy
    strategy = LoRAStrategy(
        aggregation_method=aggregation_method,
        fraction_fit=float(cfg.strategy.fraction_fit),
        fraction_evaluate=float(cfg.strategy.fraction_evaluate),
        initial_parameters=init_parameters,
        fit_metrics_aggregation_fn=weighted_average,
        evaluate_metrics_aggregation_fn=weighted_average,
        param_info=param_info,
        model_cfg=cfg.model,
        min_fit_clients=2,
        min_available_clients=2,
        client_lora_configs=client_lora_configs,
        early_stopping_manager=early_stopping_manager,
        carbon_metrics_processor=carbon_metrics_processor,
        api_base_url=api_base_url,
        carbon_aware_enabled=carbon_aware_enabled,
        model_saver=model_saver,
    )

    # Configure server
    server_config = ServerConfig(num_rounds=num_rounds)

    # Log final configuration
    print(f"Server: FlexLoRA Server configured:")
    print(f"Server:   - Aggregation method: {aggregation_method}")
    print(f"Server:   - Carbon-aware features: {carbon_aware_enabled}")
    print(f"Server:   - Number of clients: {num_clients}")
    print(f"Server:   - Number of rounds: {num_rounds}")
    print(f"Server:   - API base URL: {api_base_url}")

    return ServerAppComponents(strategy=strategy, config=server_config)


# Flower ServerApp
app = ServerApp(server_fn=server_fn)