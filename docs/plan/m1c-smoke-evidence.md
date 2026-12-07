# M1C integrated smoke evidence

Infrastructure validation only. Not scientific paper evidence.

- Generated (UTC): `2026-12-07T14:33:06.252311+00:00`
- Branch: `fix/m1c-integrated-smoke`
- Checkpoint: `65bde8f9a84ef0113a44518818ea422cea233c02`

## Environment

```json
{
  "python": "3.13.2 (tags/v3.13.2:4f8bb39, Feb  4 2025, 15:23:48) [MSC v.1942 64 bit (AMD64)]",
  "executable": "Z:\\Paper-FedCarbonTuning\\FedCarbonTuning\\.venv-m1a\\Scripts\\python.exe",
  "platform": "win32",
  "torch": "2.15.0+cpu",
  "cuda_available": false,
  "flwr": "1.32.1",
  "peft": "0.22.0",
  "transformers": "5.26.0",
  "cwd": "Z:\\Paper-FedCarbonTuning\\FedCarbonTuning",
  "timestamp_utc": "2026-12-07T14:33:06.252311+00:00"
}
```

## Commands

- `python scripts/run_m1c_smoke.py  # starts API on :8000, SuperLink, 3 SuperNodes, flwr run`
- `API create_app(config_path=tests/fixtures/config, fixed_utc=2024-01-27T10:15:00+00:00)`
- `flower-superlink --insecure --disable-runtime-dependency-installation --control-api-address=0.0.0.0:9093 --fleet-api-address=0.0.0.0:9092`
- `flower-supernode x3 with partition-id=0..2 num-partitions=3`
- `flwr run . local-deployment --stream --run-config Z:\Paper-FedCarbonTuning\FedCarbonTuning\results\m1c_smoke_logs\smoke_run_config.toml`

## Results

- Simulation attempted: `True`
- Simulation success: `False`
- Simulation blocker: `Flower simulation backend requires Ray. On this host (platform=win32, python=3.13.2), Ray is not installed. Flower's flwr[simulation] marker also excludes Ray on win32 for Python >=3.13. Simulation cannot run.`
- Deployment attempted: `True`
- Deployment success: `True`
- Deployment exit code: `0`
- Deployment blocker: `None`
- GPU checks: `skipped (CUDA False)`

## Notes

- Uses tests/fixtures/config synthetic instruction JSON + carbon CSVs only.
- Uses model.backend=tiny_local (no foundation-model download).
- Emission accounting remains fixed_power_estimate with synthetic-test labels.
- GPU training checks skipped on CUDA-unavailable hosts.
- Local Flower deployment smoke completed with exit code 0.
- Observed: 2 rounds, `num_clients=3`, `num_failures=0`, `adapter_exchange_mode=named_schema_verified`, explicit `final_test` after round 2, `metrics_scope=local_pre_aggregation_average`, `padded_factor_avg_mathematics_unchanged=true`, client source scalings not merged.
- Quality distinction: fit metrics are **local pre-aggregation**; evaluate after load is scope-labelled from the transfer report; this smoke does **not** claim paper ROUGE evidence (generation ROUGE was 0.0 on tiny synthetic data).
- Helper wire-path test also passed: `python -m pytest tests/test_m1c_integrated_wire.py -q` (Flower Parameters serde + strategy helpers; not a SuperLink substitute).

## Log tail

```
                    '"base_model.model.model.layers.0.self_attn.v_proj:default": '
[92mINFO [0m:      	                                         '2.0, '
[92mINFO [0m:      	                                         '"base_model.model.model.layers.1.self_attn.q_proj:default": '
[92mINFO [0m:      	                                         '2.0, '
[92mINFO [0m:      	                                         '"base_model.model.model.layers.1.self_attn.v_proj:default": '
[92mINFO [0m:      	                                         '2.0}, "note": "Exchange metadata '
[92mINFO [0m:      	                                         'enables schema validation only; it '
[92mINFO [0m:      	                                         'does not change padded_factor_avg '
[92mINFO [0m:      	                                         'padding or weighted averaging.", '
[92mINFO [0m:      	                                         '"padded_factor_avg_mathematics_unchanged": '
[92mINFO [0m:      	                                         'true, "scaling_interpretation": '
[92mINFO [0m:      	                                         '"Aggregated A/B factors are '
[92mINFO [0m:      	                                         'interpreted under the server/global '
[92mINFO [0m:      	                                         "adapter's PEFT scaling (alpha/r on "
[92mINFO [0m:      	                                         'the global model). Client source '
[92mINFO [0m:      	                                         'scalings are not merged into one '
[92mINFO [0m:      	                                         'authoritative scale."}')],
[92mINFO [0m:      	 'local_pre_aggregation_val_generation_rougeL': [(1, 0.0), (2, 0.0)],
[92mINFO [0m:      	 'metrics_scope': [(1, 'local_pre_aggregation_average'),
[92mINFO [0m:      	                   (2, 'local_pre_aggregation_average')],
[92mINFO [0m:      	 'metrics_scope_note': [(1,
[92mINFO [0m:      	                         'Averaged local client metrics; not global '
[92mINFO [0m:      	                         'aggregated-adapter evaluation'),
[92mINFO [0m:      	                        (2,
[92mINFO [0m:      	                         'Averaged local client metrics; not global '
[92mINFO [0m:      	                         'aggregated-adapter evaluation')],
[92mINFO [0m:      	 'num_clients': [(1, 3), (2, 3)],
[92mINFO [0m:      	 'num_failures': [(1, 0), (2, 0)],
[92mINFO [0m:      	 'num_rank_updates': [(1, 0), (2, 0)],
[92mINFO [0m:      	 'patience_counter': [(1, 0), (2, 0)],
[92mINFO [0m:      	 'rank_distribution_json': [(1, '{"Unknown": 3}'), (2, '{"Unknown": 3}')],
[92mINFO [0m:      	 'round': [(1, 1), (2, 2)],
[92mINFO [0m:      	 'total_carbon_emissions_kg': [(1, 0.00019072033611111113),
[92mINFO [0m:      	                               (2, 0.00025192153055555555)],
[92mINFO [0m:      	 'train_loss': [(1, 3.5937111377716064), (2, 3.593597650527954)],
[92mINFO [0m:      	 'val_generation_rougeL': [(1, 0.0), (2, 0.0)]}
[92mINFO [0m:      	History (metrics, distributed, evaluate):
[92mINFO [0m:      	{'eval_loss': [(1, 3.5936105251312256), (2, 3.5935919284820557)],
[92mINFO [0m:      	 'eval_rougeL': [(1, 0.0), (2, 0.0)],
[92mINFO [0m:      	 'generation_rougeL': [(1, 0.0), (2, 0.0)],
[92mINFO [0m:      	 'metrics_scope': [(1, 'local_pre_aggregation_average'),
[92mINFO [0m:      	                   (2, 'local_pre_aggregation_average')],
[92mINFO [0m:      	 'metrics_scope_note': [(1,
[92mINFO [0m:      	                         'Averaged local client metrics; not global '
[92mINFO [0m:      	                         'aggregated-adapter evaluation'),
[92mINFO [0m:      	                        (2,
[92mINFO [0m:      	                         'Averaged local client metrics; not global '
[92mINFO [0m:      	                         'aggregated-adapter evaluation')]}
[92mINFO [0m:      
[92mINFO [0m:      

```
