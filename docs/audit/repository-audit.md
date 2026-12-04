# M0 Repository Audit

**Status:** Static audit accepted. Reproduction (runtime / training) has **not** passed.  
**Preserved baseline:** `bf0618d606d88de50bca6da6e2f40a0d65218b98`  
**Audit scope:** Recovered tree inspection and `py_compile` only. No training or policy code changes in the M0 documentation set.

---

## 1. Recovery and provenance

| Item | Status |
|------|--------|
| Baseline SHA present in history | Confirmed (`bf0618d`) |
| Training / aggregation / carbon-policy code modified during M0 audit docs | No |
| `python -m py_compile` on project modules | **Passed** (syntax only) |
| Runtime import, API, Flower, or training validation | **Not performed** |

### Git history (original authorship)

| Commit | Author | Summary |
|--------|--------|---------|
| `118b7c6` | Xinyu Jiang | Initial commit (`LICENSE`) |
| `92da2c4` | xinyujiang0316 | Application code (“Fresh commit with all updates”) |
| `bf0618d` | xinyujiang0316 | Merge from `https://github.com/xinyujiang0316/flowertune-flexlora` |

License: Apache-2.0 (`LICENSE`). Prompt templates follow Alpaca-style assets (`templates/`, `utils/prompter.py`). Streaming helpers retain upstream attribution in `utils/callbacks.py`.

Continuation maintainer: Adnan Tahir (@atahir2). Continuation does not claim sole original authorship or original-author endorsement.

---

## 2. Repository layout (recovered)

```
LICENSE
pyproject.toml
api/                      # Carbon/dataset configuration API
flowertune_flexlora/      # Flower client/server, models, aggregation
templates/                # Prompt templates
utils/                    # Prompter and helpers
```

**Absent and blocking reproduction:** root runbook (added separately as `README.md` in the docs commit), `config/`, locked environment file, vendored model weights, `results/`, automated tests.

---

## 3. Intended runtime architecture (from code)

1. Run `api/config_api_server.py` with `./config/{client_id}/` CSVs and JSON splits.  
2. Flower server configures active client count via the API.  
3. Flower clients fetch region/dataset/carbon config, train LoRA adapters, report metrics and estimated emissions.  
4. Server aggregates with `model.baseline` (`flexlora` label or `fedavg`).

Defaults in `pyproject.toml` include local Flower simulation, three clients, and `carbon-aware-enabled = false`.

---

## 4. Verification findings

### 4.1 Client identity and data/region mapping

Hardcoded region map in `api/config_api_server.py`:

| client_id | region code | expected CSV name |
|-----------|-------------|-------------------|
| 0 | `AU-NSW` | `AU-NSW_2025_hourly.csv` |
| 1 | `CN` | `CN_2025_hourly.csv` |
| 2 | `US-CAL-LDWP` | `US-CAL-LDWP_2025_hourly.csv` |
| 3 | `NL` | `NL_2025_hourly.csv` |

Expected datasets per client: `local_training_{id}.json`, `local_eval_{id}.json`, `local_test_{id}.json` under `./config/{id}/`.

**Confirmed defect — unstable client identity** in `flowertune_flexlora/client_app.py`:

- `client_id = int(os.getpid()) % num_clients`
- Not a stable Flower node/partition identity
- Collisions can bind the wrong region, dataset, and carbon series

Region→dataset mapping is deterministic only after a correct `client_id` is known.

### 4.2 Aggregation (recovered behaviour vs published FlexLoRA)

Recovered `flexlora_aggregate` in `flowertune_flexlora/aggregation.py`:

- Identifies `lora_A` / `lora_B` factors
- Zero-pads to the maximum rank among clients
- Applies example-count weighted averaging of those factors

This is a **zero-padding factor-averaging** implementation. It does **not**:

- Reconstruct full updates \(W = sBA\)
- Average full \(W\)
- SVD-redistribute ranks to clients

Those steps are part of published FlexLoRA (Bai et al., NeurIPS 2024; [arXiv:2402.11505](https://arxiv.org/abs/2402.11505)). The recovered method therefore **differs** from Bai et al. FlexLoRA despite the `flexlora` name in code/config.

Alignment between this recovered aggregator and any associated manuscript text is **pending formal manuscript verification** against a citable published version (the manuscript is not part of this git tree).

**Additional defect (static):** merged tensors are allocated with `device='cuda'`, so CPU-only aggregation is expected to fail (not runtime-tested).

### 4.3 Rank changes, adapter scaling, parameter transfer

- Carbon-aware path uses PEFT `update_layer(..., init_lora_weights=False)` with configured `peft_lora_alpha`.
- `set_parameters` truncates or zero-pads mismatched ranks.
- Inline comments about rank magnitudes disagree with `LORA_RANK_TYPES` numeric values in places.

**Risk (needs execution):** weight preservation across rank changes; scaling behaviour; slicing max-rank aggregates onto lower-rank clients.

### 4.4 Evaluation

- Local metrics use Hugging Face `Trainer.evaluate` with `np.argmax` over logits (teacher-forced token IDs), not `model.generate`.
- Label ignore index remapped with constant `1829`.
- Default `strategy.fraction_evaluate = 0.0` (no federated evaluate rounds).
- No dedicated server-side global-model generation evaluation path found.

**Confirmed defect relative to generation-based evaluation wording** often used for ROUGE-L instruction metrics: the recovered path is not generation-based. Runtime score quality remains an execution risk.

### 4.5 Fixed-power emissions and measurement boundary

- `ENERGY_PROFILE_WATTS = 100.0` (fixed; noted with a TODO in code).
- Tracking starts before `trainer.train()` and stops after local `trainer.evaluate()` inside `fit`.
- Boundary therefore includes local eval wall time and excludes communication/idle outside that window.
- No hardware power telemetry integration in-repo.

### 4.6 UTC handling, historical replay, trace coverage

Code clocks are inconsistent:

| Location | Clock behaviour |
|----------|-----------------|
| API client config endpoint | `datetime.now(timezone.utc)` |
| Hour-change check | UTC hour |
| Timestamp string for some carbon fetches | local `datetime.now()` without timezone |
| Emission hour segmentation | local `datetime.fromtimestamp` |
| CSV parsing | UTC column `Datetime (UTC)` |

**Confirmed defects:** no configurable historical replay clock in code; mixed local/UTC usage; expected CSV filenames use a `2025` suffix while associated experimental write-ups discussed a 2024 window (see claim map for sourced timestamp). Trace files are missing from the repository.

### 4.7 Dependencies, seeds, checkpoints

- `pyproject.toml` uses `>=` lower bounds only; no lockfile.
- Seeding is minimal (`seed=42` for optional val split only); LoRA distribution sampling is unseeded.
- Optional `ModelSaver` writes adapters when `save_every_round > 0` (default `0`). No restore/resume path found.

### 4.8 Client-count limits and deployment assumptions

- `MAX_CLIENTS = 4` with four hardcoded regions.
- Defaults target single-node Flower simulation (`num-supernodes = 3`, fractional `num-gpus`).
- Strategy requires `min_fit_clients=2`.
- Clients default to `http://localhost:8000`; multi-machine use needs reachable API URL and shared/visible dataset paths. No deployment orchestration is provided.

---

## 5. Confirmed defects vs risks

### Confirmed defects (static)

1. Unstable client identity (`PID % n`).
2. Aggregator named FlexLoRA but implements zero-padding factor-averaging, not Bai et al. FlexLoRA.
3. Evaluation path is not generation-based; federated evaluate disabled by default.
4. No historical replay clock; timezone inconsistency.
5. Missing `config/` datasets and carbon CSVs (see `missing-artifacts.md`).
6. Unpinned dependencies; no checkpoint restore; CUDA hard-coded in aggregation.
7. Hard client cap of four.

### Risks requiring execution

1. Rank-adaptation weight preservation under PEFT `update_layer`.
2. Numerical behaviour of padded factor averaging under heterogeneous ranks.
3. Relationship between argmax-based ROUGE and generation-based scores.
4. Dependency installability across Python/CUDA combinations.
5. Early-stopping quality under current metrics.
6. Carbon-aware rank assignment under a live API with 2/3/4 clients.

---

## 6. Acceptance criteria (M0 documentation)

| Criterion | Required for M0 docs acceptance |
|-----------|----------------------------------|
| Baseline SHA preserved; history not rewritten | Yes |
| Public docs describe recovered behaviour without fabricating results | Yes |
| Aggregator described as zero-padding factor-averaging; Bai et al. difference stated | Yes |
| `py_compile` reported as passed; runtime/training not claimed | Yes |
| Missing artifacts listed without substituting data | Yes |
| Runtime reproduction / training validation | **Out of scope for M0** (not passed) |

---

## 7. Attribution policy for continuation work

- Do not rewrite history at or before `bf0618d`.
- Retain Apache-2.0 and existing third-party notices.
- Prefer documenting gaps over silent dataset or trace substitution.
- Do not invent missing experimental numbers.
