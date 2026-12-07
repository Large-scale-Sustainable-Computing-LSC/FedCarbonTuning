import os
import warnings
import gc
from typing import Dict, Tuple, List, Any, Optional

import torch
import transformers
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
    get_named_parameters,
    modify_lora_layers,
)
from flowertune_flexlora.client_identity import resolve_client_id
from flowertune_flexlora.time_clock import build_clock_from_config
from flowertune_flexlora.reproducibility import dataset_shuffle_seed, resolve_seed, seed_all
from flowertune_flexlora.evaluation import (
    GENERATION_ROUGE_KEY,
    METRIC_SCOPE_CLIENT_PROJECTION,
    METRIC_SCOPE_LOCAL_PRE_AGG,
    TEACHER_FORCED_LEGACY_1829_KEY,
    TEACHER_FORCED_PAD_REPLACEMENT_KEY,
    GenerationEvalConfig,
    compute_teacher_forced_argmax_rouge,
    evaluate_generation_rouge,
    examples_from_instruction_records,
    flower_safe_metrics,
    resolve_eval_split,
    resolve_model_scope,
)
from flowertune_flexlora.adapter_transfer import AdapterTransferError, inspect_adapter_state
from flowertune_flexlora.parameter_exchange import (
    encode_exchange_metadata,
    resolve_load_metadata,
    validate_arrays_against_metadata,
)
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
        self.current_rank_config = None
        self._last_transfer_report: Dict[str, Any] = {
            "loaded_global_parameters": False,
            "effective_update_preservation": "n/a",
            "schema_mode": "n/a",
        }

        # Initialize API client
        self._initialize_api_client()
        if not self.api_client or not self.client_config:
            raise RuntimeError(f"Client: Client {self.client_id}: API client initialization failed - required for operation")

        # Initialize components
        backend = str(getattr(model_cfg, "backend", "huggingface") or "huggingface")
        self.tokenizer = get_tokenizer(model_cfg.name, backend=backend)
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
        """Clean up accelerator memory when available (CPU-safe)."""
        if torch.cuda.is_available():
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
        """Adapt model LoRA ranks to new configuration.

        On failure, raises so the federated round fails rather than reporting a
        rank that was not actually applied. PEFT ``update_layer`` replaces
        adapter weights; truncation does not preserve the full update.
        """
        print(f"Client: Client {self.client_id}: Adapting model ranks to {new_rank_type}")
        try:
            report = modify_lora_layers(
                self.model,
                new_rank_config,
                lora_alpha=self.model_cfg.lora.peft_lora_alpha,
                lora_dropout=self.model_cfg.lora.lora_dropout,
            )
        except AdapterTransferError as exc:
            print(f"Client: Client {self.client_id}: Model rank adaptation failed: {exc}")
            raise RuntimeError(
                f"Client {self.client_id}: rank adaptation to {new_rank_type} failed; "
                "failing the round rather than reporting an unapplied rank"
            ) from exc

        self.current_rank_config = new_rank_config
        print(
            f"Client: Client {self.client_id}: Model rank adaptation completed "
            f"(weights_replaced={report.get('weights_replaced')})"
        )
        return True

    def _generation_config(self) -> GenerationEvalConfig:
        gen_cfg = self.train_cfg.get("generation", {}) or {}
        return GenerationEvalConfig(
            max_new_tokens=int(gen_cfg.get("max_new_tokens", 64)),
            do_sample=bool(gen_cfg.get("do_sample", False)),
            temperature=float(gen_cfg.get("temperature", 1.0)),
            top_p=float(gen_cfg.get("top_p", 1.0)),
            top_k=int(gen_cfg.get("top_k", 0)),
            num_beams=int(gen_cfg.get("num_beams", 1)),
            repetition_penalty=float(gen_cfg.get("repetition_penalty", 1.0)),
            seed=int(gen_cfg["seed"]) if gen_cfg.get("seed") is not None else self.seed,
        )

    def _build_training_arguments(
        self,
        *,
        learning_rate: Optional[float] = None,
        output_dir: str,
        for_eval_only: bool = False,
    ) -> transformers.TrainingArguments:
        """Build ``TrainingArguments`` compatible with installed transformers.

        transformers>=5 moved ``group_by_length`` to
        ``train_sampling_strategy='group_by_length'``. Unknown kwargs are
        omitted after probing the installed signature.
        """
        import inspect

        ta_cfg = self.train_cfg.training_arguments
        kwargs: Dict[str, Any] = {
            "output_dir": output_dir,
            "report_to": ta_cfg.report_to,
            "per_device_eval_batch_size": ta_cfg.per_device_train_batch_size,
        }
        if for_eval_only:
            # Minimal eval-only args.
            pass
        else:
            kwargs.update(
                {
                    "per_device_train_batch_size": ta_cfg.per_device_train_batch_size,
                    "gradient_accumulation_steps": ta_cfg.gradient_accumulation_steps,
                    "warmup_steps": self.train_cfg.warmup,
                    "num_train_epochs": self.train_cfg.num_epochs,
                    "learning_rate": float(learning_rate if learning_rate is not None else 0.0),
                    "fp16": False,
                    "logging_steps": ta_cfg.logging_steps,
                    "optim": ta_cfg.optim,
                    "save_strategy": "no",
                    "dataloader_drop_last": False,
                }
            )
            # Prefer modern eval_strategy; fall back for older installs.
            eval_strategy = ta_cfg.get("eval_strategy", ta_cfg.get("evaluation_strategy", "no"))
            kwargs["eval_strategy"] = eval_strategy
            kwargs["evaluation_strategy"] = eval_strategy

            group_by_length = bool(ta_cfg.get("group_by_length", False))
            if group_by_length:
                kwargs["group_by_length"] = True
                kwargs["train_sampling_strategy"] = "group_by_length"
            else:
                kwargs["group_by_length"] = False

        supported = inspect.signature(transformers.TrainingArguments.__init__).parameters
        filtered = {k: v for k, v in kwargs.items() if k in supported}
        # If only the legacy name exists, keep evaluation_strategy.
        if "eval_strategy" not in supported and "evaluation_strategy" in kwargs:
            filtered["evaluation_strategy"] = kwargs["evaluation_strategy"]
        if "evaluation_strategy" not in supported:
            filtered.pop("evaluation_strategy", None)
        return transformers.TrainingArguments(**filtered)

    def _records_from_dataset(self, dataset) -> List[Dict[str, Any]]:
        required = ("instruction", "output")
        cols = set(getattr(dataset, "column_names", []) or [])
        if not all(c in cols for c in required):
            raise RuntimeError(
                f"Client {self.client_id}: dataset lacks instruction/output columns "
                "required for prompt-only generation evaluation"
            )
        records = []
        for row in dataset:
            records.append(
                {
                    "instruction": row["instruction"],
                    "input": row.get("input", ""),
                    "output": row["output"],
                }
            )
        return records

    def _run_generation_eval(
        self,
        dataset,
        *,
        split: str,
        scope: str,
        transfer_semantics: Optional[str] = None,
    ) -> Dict[str, Any]:
        examples = examples_from_instruction_records(
            self._records_from_dataset(dataset),
            prompter=self.prompter,
        )
        report = evaluate_generation_rouge(
            self.model,
            self.tokenizer,
            examples,
            self._generation_config(),
            scope=scope,
            split=split,
            adapter_rank_config=dict(self.current_rank_config)
            if getattr(self, "current_rank_config", None)
            else None,
            device=self.device,
            transfer_semantics=transfer_semantics,
        )
        return report.as_metrics_dict(flower_safe=True)

    def compute_metrics(self, pred):
        """Teacher-forced argmax ROUGE variants (explicitly named; not generation).

        Emits both the recovered legacy-1829 metric and the pad-replacement
        variant. They are not claimed to be directly comparable to each other
        or to generation ROUGE.
        """
        legacy_key, legacy_score = compute_teacher_forced_argmax_rouge(
            self.tokenizer,
            pred.predictions,
            pred.label_ids,
            variant="legacy_1829",
        )
        pad_key, pad_score = compute_teacher_forced_argmax_rouge(
            self.tokenizer,
            pred.predictions,
            pred.label_ids,
            variant="pad_replacement",
        )
        return {
            legacy_key: round(legacy_score, 4),
            pad_key: round(pad_score, 4),
        }

    def _apply_incoming_parameters(
        self,
        parameters: NDArrays,
        config: Optional[Dict[str, Scalar]] = None,
    ) -> Dict[str, Any]:
        """Load server/global parameters using verified named metadata when present.

        Legacy positional mode is opt-in via ``allow_unverified_positional``.
        Metadata is validated against arrays before loading.
        """
        if len(parameters) == 0:
            self._last_transfer_report = {
                "loaded_global_parameters": False,
                "effective_update_preservation": "n/a",
                "schema_mode": "n/a",
            }
            return self._last_transfer_report

        names, snapshot, schema_mode = resolve_load_metadata(config)
        if names is not None and snapshot is not None:
            validate_arrays_against_metadata(parameters, names, snapshot)
        report = set_parameters(
            self.model,
            parameters,
            source_names=names,
            source_snapshot=snapshot,
        )
        report = dict(report)
        report["loaded_global_parameters"] = True
        # Ensure schema label matches the exchange decision even if set_parameters
        # was called without names under explicit legacy opt-in.
        report.setdefault("schema_mode", schema_mode)
        self._last_transfer_report = report
        return report

    def _outgoing_exchange_metrics(self) -> Dict[str, Any]:
        """Attach ordered names + authoritative source snapshot for the server."""
        names, arrays = get_named_parameters(self.model)
        snapshot = inspect_adapter_state(self.model)
        # Validate self-consistency before putting metadata on the wire.
        validate_arrays_against_metadata(arrays, names, snapshot)
        return encode_exchange_metadata(names, snapshot)

    def _scope_from_transfer(self, transfer_report: Optional[Dict[str, Any]]) -> str:
        return resolve_model_scope(
            loaded_global_parameters=bool(
                transfer_report and transfer_report.get("loaded_global_parameters")
            ),
            transfer_report=transfer_report,
        )
    
    def _create_model_with_server_config(self, server_lora_config: Optional[Dict[str, int]]) -> None:
        """Create model using server-provided LoRA configuration."""
        print(f"Client: Client {self.client_id}: Creating model with server configuration")
        
        self.model = get_local_model(self.model_cfg, self.client_id, server_lora_config)
        self.current_rank_config = server_lora_config
        self.model.to(self.device)
        self._cleanup_memory()
    
    def _get_traditional_rank_type(self, config: Dict[str, Scalar]) -> str:
        """Determine rank type label in traditional mode from server configuration.

        ``Homo`` means homogeneous / no per-client pattern (explicit JSON null or
        absent configs). ``Type_*`` is returned only when the pattern matches a
        known ``LORA_RANK_TYPES`` entry. Otherwise ``Unknown`` — not a policy
        category; inspect ``actual_lora_rank_config_json`` for the real ranks.
        """
        if "client_lora_configs_json" not in config:
            return "Homo"

        try:
            client_lora_configs = json.loads(config["client_lora_configs_json"])
            if str(self.client_id) in client_lora_configs:
                client_config = client_lora_configs.get(str(self.client_id))
            elif self.client_id in client_lora_configs:
                client_config = client_lora_configs.get(self.client_id)
            else:
                return "Unknown"

            # Homogeneous traditional mode stores per-client null patterns.
            if client_config is None:
                return "Homo"

            from api.api_client_integration import LORA_RANK_TYPES

            for rank_type, rank_config in LORA_RANK_TYPES.items():
                if client_config == rank_config:
                    return rank_type

            # Pattern present but not a named Type_* bucket.
            return "Unknown"

        except (json.JSONDecodeError, KeyError, TypeError):
            return "Unknown"

    def _actual_lora_rank_config(self) -> Optional[Dict[str, int]]:
        """Return the rank pattern actually installed on the local model."""
        if self.current_rank_config:
            return {str(k): int(v) for k, v in dict(self.current_rank_config).items()}
        if self.model is None:
            return None
        # Homogeneous / deferred pattern: report PEFT module ranks (not Type_*).
        from peft.tuners.lora.layer import LoraLayer

        ranks: Dict[str, int] = {}
        for module_name, module in self.model.named_modules():
            if not isinstance(module, LoraLayer):
                continue
            short = module_name.rsplit(".", 1)[-1]
            for adapter_name, rank in getattr(module, "r", {}).items():
                ranks[short] = int(rank)
                ranks[f"{short}:{adapter_name}"] = int(rank)
        return ranks or None
    
    def fit(self, parameters: NDArrays, config: Dict[str, Scalar]) -> Tuple[NDArrays, int, Dict]:
        """Train model on local dataset; validate on the validation split only."""
        print(f"Client: Client {self.client_id}: fitting for round {config.get('current_round', 'unknown')}")

        # Carbon-aware mode: check for carbon-aware rank updates
        rank_updated = False
        if self.carbon_aware_enabled:
            should_update, new_rank_type, new_rank_config = self._check_carbon_aware_updates()
            if should_update:
                # Raises on failure — do not continue with an unapplied rank.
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
        
        # Load global/server parameters (verified named metadata preferred).
        transfer_report = self._apply_incoming_parameters(parameters, config)
        if transfer_report.get("loaded_global_parameters"):
            print(
                f"Client: Client {self.client_id}: transfer "
                f"preservation={transfer_report.get('effective_update_preservation')} "
                f"schema={transfer_report.get('schema_mode')}"
            )
            self._cleanup_memory()

        # After local training, metrics describe the local pre-aggregation model.
        # Incoming projection scope is recorded separately for the load step.
        incoming_scope = self._scope_from_transfer(transfer_report)

        # Start carbon tracking before intensive computation
        # Boundary: includes train + local val eval; excludes server/communication/idle.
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

            # Configure training arguments (version-tolerant for transformers 4.x/5.x).
            training_args = self._build_training_arguments(
                learning_rate=learning_rate,
                output_dir=f"./results/client_{self.client_id}",
                for_eval_only=False,
            )

            # Trainer uses validation data for loss; generation ROUGE is separate.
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

            print(f"Client: Client {self.client_id}: Starting training")
            train_results = trainer.train()
            print(f"Client: Client {self.client_id}: Training completed")

            # Validation-only local metrics for early stopping / checkpoint selection.
            local_eval_results = trainer.evaluate()
            print(f"Client: Client {self.client_id}: Validation loss/teacher-forced eval completed")

            # Post-training metrics are local pre-aggregation (returned update).
            generation_metrics = self._run_generation_eval(
                self.eval_dataset,
                split="validation",
                scope=METRIC_SCOPE_LOCAL_PRE_AGG,
            )
            print(f"Client: Client {self.client_id}: Validation generation eval completed")

            if self.carbon_tracker:
                emissions = self.carbon_tracker.stop_tracking(success=True)
                emissions_result = self.carbon_tracker.last_result

            del trainer
            self.model.zero_grad()
            self._cleanup_memory()

            val_n = len(self.eval_dataset)
            metrics: Dict[str, Any] = {
                "train_loss": float(train_results.metrics.get("train_loss", 0.0)),
                "eval_loss": float(local_eval_results.get("eval_loss", 0.0)),
                "client_id": int(self.client_id),
                "train_num_examples": int(len(self.train_dataset)),
                "val_num_examples": int(val_n),
                "eval_num_examples": int(val_n),
                "eval_scope": METRIC_SCOPE_LOCAL_PRE_AGG,
                "eval_split": "validation",
                "incoming_param_scope": incoming_scope,
                "transfer_schema_mode": str(transfer_report.get("schema_mode", "n/a")),
                "effective_update_preservation": str(
                    transfer_report.get("effective_update_preservation", "n/a")
                ),
            }
            if self.current_rank_config is not None:
                metrics["projection_rank_config_json"] = json.dumps(
                    dict(self.current_rank_config), sort_keys=True
                )
            if transfer_report.get("target_ranks"):
                metrics["projection_target_ranks_json"] = json.dumps(
                    transfer_report["target_ranks"], sort_keys=True
                )
            if transfer_report.get("source_ranks"):
                metrics["projection_source_ranks_json"] = json.dumps(
                    transfer_report["source_ranks"], sort_keys=True
                )
            if transfer_report.get("source_scalings") is not None:
                metrics["incoming_source_scalings_json"] = json.dumps(
                    transfer_report["source_scalings"], sort_keys=True
                )

            for key in (
                TEACHER_FORCED_LEGACY_1829_KEY,
                TEACHER_FORCED_PAD_REPLACEMENT_KEY,
            ):
                if key in local_eval_results:
                    metrics[key] = float(local_eval_results[key])
                elif f"eval_{key}" in local_eval_results:
                    metrics[key] = float(local_eval_results[f"eval_{key}"])

            gen_score = float(generation_metrics[GENERATION_ROUGE_KEY])
            metrics[GENERATION_ROUGE_KEY] = gen_score
            metrics["val_generation_rougeL"] = gen_score
            metrics["local_pre_aggregation_val_generation_rougeL"] = gen_score
            # Compatibility key for EarlyStoppingManager; labelled as local val generation.
            metrics["eval_rougeL"] = gen_score
            metrics["generation_config_json"] = generation_metrics.get(
                "generation_config_json", self._generation_config().to_json()
            )

            # Add carbon and rank information.
            # current_rank_type = rank used for the returned update this round.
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
                metrics["current_rank_type"] = current_rank_type
                # Keep synthetic-test accounting labels explicit for smoke runs.
                metrics.setdefault("emission_accounting_mode", "fixed_power_estimate")
                metrics.setdefault(
                    "emission_accounting_label",
                    "synthetic_test_fixed_power_estimate",
                )

            actual_ranks = self._actual_lora_rank_config()
            if actual_ranks is not None:
                metrics["actual_lora_rank_config_json"] = json.dumps(
                    actual_ranks, sort_keys=True
                )
            if metrics.get("current_rank_type") == "Unknown":
                metrics["rank_type_note"] = (
                    "current_rank_type=Unknown means the installed pattern did not "
                    "match a named LORA_RANK_TYPES bucket; see "
                    "actual_lora_rank_config_json for the real ranks (not a policy category)."
                )

            # Verified exchange metadata for the returned update (names + snapshot).
            metrics.update(self._outgoing_exchange_metrics())

            updated_parameters = get_parameters(self.model)
            return updated_parameters, len(self.train_dataset), flower_safe_metrics(metrics)

        except Exception:
            if self.carbon_tracker:
                self.carbon_tracker.abort_tracking()
            raise
    
    def evaluate(self, parameters: NDArrays, config: Dict[str, Scalar]) -> Tuple[float, int, Dict]:
        """Flower evaluate: validation by default; test only with explicit action."""
        split = resolve_eval_split(config)
        dataset = self.test_dataset if split == "test" else self.eval_dataset
        print(
            f"Client: Client {self.client_id}: Evaluating on local {split.upper()} dataset "
            f"(explicit_final_test={split == 'test'})"
        )

        # Ensure model exists
        if self.model is None:
            if self.carbon_aware_enabled:
                raise RuntimeError(f"Client {self.client_id}: Model not initialized in carbon-aware mode")
            else:
                server_lora_config = None
                if "client_lora_configs_json" in config:
                    client_lora_configs = json.loads(config["client_lora_configs_json"])
                    server_lora_config = client_lora_configs.get(str(self.client_id))
                    print(f"Client {self.client_id}: Received server LoRA config for evaluation: {server_lora_config}")
                
                self._create_model_with_server_config(server_lora_config)

        transfer_report = self._apply_incoming_parameters(parameters, config)
        scope = self._scope_from_transfer(transfer_report)
        self._cleanup_memory()

        eval_args = self._build_training_arguments(
            output_dir=f"./results/eval_client_{self.client_id}",
            for_eval_only=True,
        )

        evaluator = transformers.Trainer(
            model=self.model,
            args=eval_args,
            eval_dataset=dataset,
            data_collator=DataCollatorForSeq2Seq(
                self.tokenizer, 
                pad_to_multiple_of=8, 
                return_tensors="pt",
                padding=True
            ),
            compute_metrics=self.compute_metrics,
        )

        results = evaluator.evaluate()
        generation_metrics = self._run_generation_eval(
            dataset,
            split=split,
            scope=scope,
            transfer_semantics=str(
                transfer_report.get("effective_update_preservation", "n/a")
            ),
        )

        del evaluator
        self.model.zero_grad()
        self._cleanup_memory()

        n_examples = len(dataset)
        out: Dict[str, Any] = {
            "eval_loss": float(results["eval_loss"]),
            "eval_scope": scope,
            "eval_split": split,
            "eval_num_examples": int(n_examples),
            "transfer_schema_mode": str(transfer_report.get("schema_mode", "n/a")),
            "effective_update_preservation": str(
                transfer_report.get("effective_update_preservation", "n/a")
            ),
        }
        if split == "test":
            out["test_num_examples"] = int(n_examples)
        else:
            out["val_num_examples"] = int(n_examples)
        if self.current_rank_config is not None:
            out["projection_rank_config_json"] = json.dumps(
                dict(self.current_rank_config), sort_keys=True
            )
        if transfer_report.get("target_ranks"):
            out["projection_target_ranks_json"] = json.dumps(
                transfer_report["target_ranks"], sort_keys=True
            )
        if transfer_report.get("source_ranks"):
            out["projection_source_ranks_json"] = json.dumps(
                transfer_report["source_ranks"], sort_keys=True
            )
        for key in (
            TEACHER_FORCED_LEGACY_1829_KEY,
            TEACHER_FORCED_PAD_REPLACEMENT_KEY,
        ):
            if key in results:
                out[key] = float(results[key])
            elif f"eval_{key}" in results:
                out[key] = float(results[f"eval_{key}"])
        gen_score = float(generation_metrics[GENERATION_ROUGE_KEY])
        out[GENERATION_ROUGE_KEY] = gen_score
        out["eval_rougeL"] = gen_score
        out["generation_config_json"] = generation_metrics.get(
            "generation_config_json", self._generation_config().to_json()
        )
        if scope == METRIC_SCOPE_CLIENT_PROJECTION:
            out["scope_note"] = (
                "Scores reflect a client-rank projection of global adapter parameters; "
                "not a local pre-aggregation model and not necessarily the full global adapter."
            )
        if self.client_config:
            out["mode"] = "carbon_aware" if self.carbon_aware_enabled else "traditional"

        return float(out["eval_loss"]), n_examples, flower_safe_metrics(out)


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
