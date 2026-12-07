"""M1C integrated wire-path checks (Flower Parameters serde + client/strategy helpers).

This is **not** a full Flower SuperLink/simulation run. It validates verified
adapter exchange, aggregation metadata, and scalar-safe metrics on the real
serialization types used on the wire. Full deployment evidence lives in
``docs/plan/m1c-smoke-evidence.md``.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest
import uvicorn
from flwr.common import ndarrays_to_parameters, parameters_to_ndarrays
from flwr.common.serde import metrics_to_proto
from omegaconf import OmegaConf

from api.config_api_server import create_app
from flowertune_flexlora.aggregation import extract_param_info
from flowertune_flexlora.client_app import LoRAClient
from flowertune_flexlora.models import get_global_model, get_parameters
from flowertune_flexlora.parameter_exchange import (
    CONFIG_KEY_NAMES,
    CONFIG_KEY_SNAPSHOT,
    extract_client_exchange_from_metrics,
    validate_arrays_against_metadata,
)
from flowertune_flexlora.server_app import LoRAStrategy
from flowertune_flexlora.time_clock import FixedUtcClock

FIXTURE_CONFIG = Path(__file__).parent / "fixtures" / "config"
FIXED_UTC = "2024-01-27T10:15:00+00:00"


@pytest.fixture(scope="module")
def api_url():
    app, _manager = create_app(
        config_path=str(FIXTURE_CONFIG),
        clock=FixedUtcClock(FIXED_UTC),
    )
    config = uvicorn.Config(app, host="127.0.0.1", port=8765, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 30
    import urllib.request

    while time.time() < deadline:
        try:
            with urllib.request.urlopen("http://127.0.0.1:8765/", timeout=0.5) as resp:
                if resp.status == 200:
                    break
        except Exception:
            time.sleep(0.2)
    else:
        pytest.fail("API fixture failed to start")
    # Activate 3 clients via HTTP so ConfigAPIClient paths work.
    import urllib.request as ureq

    req = ureq.Request(
        "http://127.0.0.1:8765/config/active-clients/3",
        method="POST",
        data=b"",
    )
    with ureq.urlopen(req, timeout=5) as resp:
        assert resp.status == 200
    yield "http://127.0.0.1:8765"
    server.should_exit = True


def _tiny_cfg():
    return OmegaConf.create(
        {
            "model": {
                "name": "tiny://m1c-wire",
                "backend": "tiny_local",
                "torch_dtype": "float32",
                "device_map": "none",
                "gradient_checkpointing": False,
                "baseline": "padded_factor_avg",
                "lora": {
                    "peft_lora_r": 4,
                    "peft_lora_alpha": 8,
                    "distribution": "homo",
                    "target_modules": "q_proj,v_proj",
                    "lora_dropout": 0.0,
                },
                "tiny": {
                    "hidden_size": 32,
                    "num_hidden_layers": 2,
                    "num_attention_heads": 4,
                    "intermediate_size": 64,
                    "max_position_embeddings": 128,
                    "seed": 0,
                },
            },
            "train": {
                "seq_length": 64,
                "learning_rate_max": 1e-4,
                "learning_rate_min": 1e-5,
                "num_epochs": 1,
                "warmup": 0,
                "prompt_template": "alpaca",
                "train_on_inputs": True,
                "generation": {"max_new_tokens": 4, "do_sample": False},
                "training_arguments": {
                    "per_device_train_batch_size": 1,
                    "gradient_accumulation_steps": 1,
                    "eval_strategy": "no",
                    "optim": "adamw_torch",
                    "logging_steps": 1,
                    "group_by_length": False,
                    "report_to": "none",
                },
            },
            "dataset": {"val_set_size": 0},
        }
    )


def test_two_round_verified_exchange_with_flower_parameters(api_url):
    cfg = _tiny_cfg()
    init_model = get_global_model(cfg.model, client_lora_configs=None, carbon_aware_enabled=False)
    param_info = extract_param_info(init_model)
    init_params = ndarrays_to_parameters(get_parameters(init_model))

    strategy = LoRAStrategy(
        aggregation_method="padded_factor_avg",
        fraction_fit=1.0,
        fraction_evaluate=0.0,
        initial_parameters=init_params,
        param_info=param_info,
        model_cfg=cfg.model,
        min_fit_clients=3,
        min_available_clients=3,
        client_lora_configs=None,
        api_base_url=api_url,
        carbon_aware_enabled=False,
        init_model=init_model,
        allow_unverified_positional=False,
        num_server_rounds=2,
    )

    clients = []
    for client_id in range(3):
        clients.append(
            LoRAClient(
                client_id=client_id,
                model_cfg=cfg.model,
                train_cfg=cfg.train,
                dataset_cfg=cfg.dataset,
                num_rounds=2,
                num_clients=3,
                api_base_url=api_url,
                carbon_aware_enabled=False,
                clock=FixedUtcClock(FIXED_UTC),
                seed=42,
                assumed_power_w=100.0,
            )
        )

    parameters = init_params
    for round_id in range(1, 3):
        fit_config = strategy._fit_config_with_exchange(round_id)
        assert CONFIG_KEY_NAMES in fit_config
        assert CONFIG_KEY_SNAPSHOT in fit_config

        fit_results = []
        for client in clients:
            arrays = parameters_to_ndarrays(parameters)
            # Real Flower Parameters serde before client load.
            wire = ndarrays_to_parameters(arrays)
            arrays2 = parameters_to_ndarrays(wire)
            updated, n, metrics = client.fit(arrays2, fit_config)
            assert CONFIG_KEY_NAMES in metrics
            assert metrics["eval_scope"] == "local_pre_aggregation"
            assert metrics.get("emission_accounting_mode") == "fixed_power_estimate"
            # Scalar-safe for Flower
            metrics_to_proto(metrics)
            names, snap = extract_client_exchange_from_metrics(metrics)
            validate_arrays_against_metadata(updated, names, snap)
            from flwr.common import FitRes
            from flwr.common import Status, Code

            fit_results.append(
                (
                    type("P", (), {"cid": str(client.client_id)})(),
                    FitRes(
                        status=Status(code=Code.OK, message="ok"),
                        parameters=ndarrays_to_parameters(updated),
                        num_examples=n,
                        metrics=metrics,
                    ),
                )
            )

        aggregated, agg_metrics = strategy.aggregate_fit(round_id, fit_results, [])
        assert aggregated is not None
        assert CONFIG_KEY_NAMES in agg_metrics
        assert "global_adapter_interpretation_json" in agg_metrics
        interp = __import__("json").loads(agg_metrics["global_adapter_interpretation_json"])
        assert interp["client_source_scalings_merged"] is False
        assert interp["padded_factor_avg_mathematics_unchanged"] is True
        parameters = aggregated

        # Explicit final-test action after last round
        if round_id == 2:
            eval_cfg = dict(fit_config)
            eval_cfg["final_test"] = True
            for client in clients:
                loss, n_ex, emetrics = client.evaluate(
                    parameters_to_ndarrays(parameters), eval_cfg
                )
                assert emetrics["eval_split"] == "test"
                metrics_to_proto(emetrics)
