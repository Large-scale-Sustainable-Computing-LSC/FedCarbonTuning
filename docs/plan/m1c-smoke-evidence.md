# M1C integrated smoke evidence

Infrastructure validation only. Not scientific paper evidence.

- Generated (UTC): `2026-12-07T14:33:06.252311+00:00`
- Branch: `fix/m1c-integrated-smoke`
- Implementation checkpoint: `65bde8f9a84ef0113a44518818ea422cea233c02`
- Correction checkpoint: `1992605d79cbc54e2e3fa00e08700d874f66d3ed`

## Environment

| Item | Value |
|------|--------|
| Python | 3.13.2 |
| Platform | win32 |
| torch | 2.15.0+cpu |
| CUDA available | false |
| flwr | 1.32.1 |
| peft | 0.22.0 |
| transformers | 5.26.0 |
| Working directory | `<repo-root>` |
| Python executable | `<venv>/Scripts/python.exe` |

## Commands

```bash
python scripts/run_m1c_smoke.py
# starts config API on :8000, flower-superlink, 3× flower-supernode, then:
flwr run . local-deployment --stream --run-config <repo-root>/results/m1c_smoke_logs/smoke_run_config.toml
```

Supporting processes (also launched by the harness):

- API: `create_app(config_path=tests/fixtures/config, fixed_utc=2024-01-27T10:15:00+00:00)`
- `flower-superlink --insecure --disable-runtime-dependency-installation --control-api-address=0.0.0.0:9093 --fleet-api-address=0.0.0.0:9092`
- `flower-supernode` ×3 with `partition-id=0..2 num-partitions=3`

## Results

| Check | Outcome |
|-------|---------|
| Simulation attempted | Yes |
| Simulation success | No |
| Simulation blocker | Ray unavailable on win32 + Python 3.13; `flwr[simulation]` excludes Ray on that combo |
| Deployment attempted | Yes (local SuperLink) |
| Deployment success | Yes (exit code 0) |
| GPU checks | Skipped (CUDA false) |

Observed from the successful SuperLink run:

- 2 federated rounds; 3/3 clients; 0 failures
- `adapter_exchange_mode=named_schema_verified`
- Explicit `final_test` after round 2
- Fit history: `metrics_scope=local_pre_aggregation_average` (correct for local pre-aggregation fit averages)
- Evaluate history had been mis-labelled `local_pre_aggregation_average` in the first checkpoint; corrected aggregation now preserves client `eval_scope` / `eval_split` (see correction checkpoint)
- `padded_factor_avg_mathematics_unchanged=true`; client source scalings not merged
- Generation ROUGE was 0.0 on tiny synthetic data — **not** paper quality evidence

## Rank labels (`{"Unknown": 3}` explanation)

The first smoke reported `rank_distribution_json={"Unknown": 3}` because:

1. Smoke used **homogeneous** LoRA (`model.lora.distribution=homo`) with per-client JSON entries set to `null` (no Type_* pattern).
2. `_get_traditional_rank_type` treated a null per-client config as `Unknown` instead of `Homo`.
3. `Unknown` is **not** a carbon / relative-rank policy category — it only means “no matching named `LORA_RANK_TYPES` bucket.”

**Actual ranks installed in the smoke** (record for verification; not a Type_* claim):

| Setting | Value |
|---------|--------|
| Distribution | `homo` |
| `peft_lora_r` | 4 |
| `peft_lora_alpha` | 8 |
| Scaling (α/r) | 2.0 |
| Target modules | `q_proj`, `v_proj` |
| Baseline / aggregation | `padded_factor_avg` |

Correction: null homogeneous configs are labelled `Homo`; clients also emit `actual_lora_rank_config_json` with the installed module ranks.

## Limitations

- Synthetic fixtures + `model.backend=tiny_local` only; no foundation-model download
- Fixed-power emission accounting with synthetic-test labels
- Ray `local-simulation` not exercised on this host
- Historical Jiang assets / thesis source still missing
- Helper wire-path test is complementary, not a SuperLink substitute:
  `python -m pytest tests/test_m1c_integrated_wire.py -q`

## Compact run excerpt (sanitised)

```
Successfully started run …
Server: Running with 2 rounds, 3 clients, … Carbon-aware: False
Server: Parameter exchange: named_schema_verified
[ROUND 1] Sampled 3 clients for training; num_failures=0
[ROUND 2] Sampled 3 clients for training; num_failures=0
Server: Round 2: explicit final_test action (test split; not used for early stopping)
Run finished 2 round(s) in ~190s
fit metrics_scope: local_pre_aggregation_average (rounds 1–2)
adapter_exchange_mode: named_schema_verified (rounds 1–2)
```
