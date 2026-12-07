# Claim–Evidence Map (M0)

**Code evidence baseline:** `bf0618d606d88de50bca6da6e2f40a0d65218b98`  
**External algorithm reference:** FlexLoRA — Bai et al., NeurIPS 2024 ([arXiv:2402.11505](https://arxiv.org/abs/2402.11505))  
**Associated manuscript:** not committed in this repository. Formal manuscript verification against a citable published version remains **pending**.

**Validation note:** `python -m py_compile` on project modules **passed**. Runtime imports, API bring-up, federated simulation, and training validation **have not** been performed. Reproduction has **not** passed.

### Legend

| Label | Meaning |
|-------|---------|
| **Supported** | Recovered code implements the claim |
| **Partial** | Incomplete or conditional support |
| **Unsupported** | Code contradicts or omits the claim |
| **Unverified** | Needs missing artifacts and/or successful runtime reproduction |
| **Defect** | Static contradiction or bug |
| **Risk** | Needs execution to confirm impact |

---

## A. Method and system claims

| Claim (paraphrased) | Evidence in repo | Status |
|---------------------|------------------|--------|
| Flower-based FFT with carbon-aware configuration API | `server_app.py`, `client_app.py`, `api/config_api_server.py` | **Supported** (structure) |
| Dynamic LoRA ranks from relative carbon intensity | `CarbonAwareRankManager` + `modify_lora_layers` | **Partial** (logic present; unstable client id undermines binding) |
| Heterogeneous rank aggregation via zero-padding of LoRA factors | `flexlora_aggregate` | **Supported** as **zero-padding factor-averaging** |
| Aggregation equals published Bai et al. FlexLoRA (reconstruct \(W=sBA\), average, SVD redistribute) | Bai et al. vs `aggregation.py` | **Unsupported / Defect** (different algorithm; naming collision) |
| Aggregator matches associated manuscript text | Manuscript not in git; formal verification pending | **Unverified** (pending manuscript verification) |
| Carbon tracking / emission monitoring | `CarbonEmissionCalculator` | **Partial** (fixed 100 W software estimate) |
| API endpoint surface for carbon, datasets, active clients | FastAPI routes in `config_api_server.py` | **Supported** |
| Historical carbon replay from a fixed UTC timestamp | No replay clock; wall-clock `now` | **Unsupported / Defect** in code |
| Stable client identity → region/data mapping | `PID % num_clients` | **Unsupported / Defect** |
| Reported emission reductions / ROUGE scores from write-ups | No `results/` artifacts in repo | **Unverified** |

### Historical replay timestamp (sourced)

| Timestamp | Source | In recovered code? |
|-----------|--------|--------------------|
| `2024-07-10 18:40` UTC | Associated draft experimental write-up (not in this git repository); cited there as the fixed simulation start for carbon consistency | **No** — code uses current wall clock; treat run-time replay behaviour as unimplemented |

If a citable published manuscript is later attached to the repo, re-verify this timestamp against that version before treating it as authoritative.

---

## B. Experimental setup claims

| Claim (paraphrased) | Evidence | Status |
|---------------------|----------|--------|
| Three clients: AU-NSW, CN, US-CAL-LDWP | `CLIENT_REGIONS` ids 0–2 | **Supported** (codes); data files **missing** |
| Optional fourth region NL | client id 3 | **Supported** in code |
| Model id `datajuicer/LLaMA-1B-dj-refine-150B` | `pyproject.toml` | **Partial** (string present; weights not local) |
| Instruction-tuning partitions per client | JSON loaders expect local files | **Unverified** (partitions absent) |
| Electricity Maps–style hourly CI CSVs | CSV loader schema | **Partial** (loader ready; files absent) |
| Batch 1, grad accum 2, AdamW, cosine LR \(10^{-6}\)→\(10^{-7}\), seq 512, ≤20 rounds, early stop patience 3 | `pyproject.toml` + `EarlyStoppingManager` | **Supported** (defaults) |
| Multi-seed averaged runs | No seed harness | **Unsupported** in tooling |
| A100 / Ubuntu / PyTorch 2.6 / Python 3.10 stack | Not validated here | **Unverified** |
| Power \(P = 100\) W | `ENERGY_PROFILE_WATTS` | **Supported** |
| ROUGE-L on generated text | M1B adds prompt-only `generation_rougeL`; recovered teacher-forced path renamed | **Partial** (helpers + unit tests; not paper-run validated) |
| Global aggregated model evaluation | `evaluate_global_adapter` path added; live server still needs held-out assets | **Partial** (API present; production wiring/assets incomplete) |

---

## C. Technical verification areas

### 1. Stable client identity and data/region mapping

| Finding | Class |
|---------|-------|
| Hardcoded region/CSV/dataset path tables for ids 0–3 | Mapping **Supported** |
| `client_id = os.getpid() % num_clients` | Identity **Defect** |
| Process collisions mis-bind region/data/carbon | **Risk** |

### 2. Aggregator vs published FlexLoRA

| Finding | Class |
|---------|-------|
| Zero-pad + weighted average of `lora_A` / `lora_B` factors | Recovered behaviour **Supported** |
| No full-matrix average + SVD redistribute | Differs from Bai et al. (**Defect** if claiming that method) |
| `device='cuda'` hard-coded | **Defect** on CPU-only hosts (static) |

### 3. Rank changes, scaling, parameter transfer

| Finding | Class |
|---------|-------|
| `update_layer` + truncate/pad `set_parameters` | Mechanism **Partial** |
| Comment vs numeric rank inconsistencies | **Risk** |
| End-to-end correctness across rounds | **Risk** (needs execution) |

### 4. Generation-based and global-model evaluation

| Finding | Class |
|---------|-------|
| Argmax teacher-forced ROUGE path | Historical path retained as `teacher_forced_argmax_rougeL`; generation path added in M1B (**Partial**) |
| Federated evaluate fraction 0 | Default still 0; explicit `evaluate_global_adapter` helper added (**Partial**) |
| Opaque label token constant `1829` | Replaced with explicit pad/0 in teacher-forced helper (**Mitigated** in M1B code path) |

### 5. Fixed-power emissions and boundaries

| Finding | Class |
|---------|-------|
| Fixed 100 W | **Supported** |
| Window = train + local eval wall time in `fit` | Boundary **Supported** (as coded) |
| Hardware power telemetry | **Unsupported** |

### 6. UTC, historical replay, trace coverage

| Finding | Class |
|---------|-------|
| Mixed local/UTC clocks | **Defect** |
| No fixed start timestamp in code | Replay **Defect** |
| Trace files absent; filename year mismatch vs write-ups | **Unverified** / missing |

### 7. Dependencies, seeds, checkpoint restoration

| Finding | Class |
|---------|-------|
| Unpinned `>=` dependencies | Compatibility **Risk** |
| Minimal seeding | Reproducibility **Defect** |
| Optional save without restore | Restore **Unsupported** |

### 8. Client-count limits and multi-machine assumptions

| Finding | Class |
|---------|-------|
| `MAX_CLIENTS = 4` | **Supported** limit |
| Single-node simulation defaults | Multi-machine orchestration **Unsupported** |
| Default `localhost` API URL | Multi-host configuration **Risk** |

---

## D. Smoke-test procedure (minimal; no full training)

**Goal:** Confirm recovery integrity without expensive training or long-lived services.  
**Do not** invent `config/` payloads solely to force a green API test.

### D.1 Static checks used in M0

```bash
git rev-parse HEAD   # expect bf0618d... when auditing the preserved baseline
python -m py_compile \
  api/api_client_integration.py \
  api/config_api_server.py \
  flowertune_flexlora/aggregation.py \
  flowertune_flexlora/client_app.py \
  flowertune_flexlora/dataset.py \
  flowertune_flexlora/models.py \
  flowertune_flexlora/server_app.py \
  utils/callbacks.py \
  utils/prompter.py
```

`py_compile` **passed**. This does **not** constitute runtime or training validation.

### D.2 Recommended next smoke steps (later milestone)

1. Create an isolated Python environment aligned to a supported torch/CUDA (or CPU) stack.  
2. Install dependencies; confirm imports without starting a full federated run.  
3. Assert client identity behaviour (expect current PID-modulo defect until fixed).  
4. Optional aggregation shape unit test on CUDA; skip on CPU until device selection is fixed.  
5. API negative test without fabricated CSVs (expect missing-artifact failure).  
6. Do not run full multi-round FM training as a smoke test.

### D.3 Acceptance criteria

| Check | M0 docs | Reproduction (later) |
|-------|---------|----------------------|
| Baseline ancestry preserved | Required | Required |
| `py_compile` clean | Passed | Still required after code edits |
| Public docs free of fabricated results / private paths | Required | Required |
| Legitimate `config/` checksums recorded | Pending artifacts | Required for carbon claims |
| API healthy with real config | Not done | Required |
| Stable client id → correct region | Not done (defect remains) | Required |
| Aggregation unit test | Not done | Required before trusting heterogeneous runs |
| Training / metric reproduction | **Not passed** | Required to claim experimental reproduction |

---

## E. Blockers before claiming reproduction

1. Missing `config/` carbon traces and client dataset splits.  
2. No historical UTC replay control in code.  
3. Unstable client identities.  
4. CUDA hard-dependency in aggregation; algorithm naming vs Bai et al. must stay explicit.  
5. Evaluation not generation-based; no global eval path.  
6. CUDA-capable environment and pinned dependencies not validated.  
7. No committed result baselines for comparison.
