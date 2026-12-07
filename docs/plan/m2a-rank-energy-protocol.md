# M2A — Rank–energy calibration protocol

**Branch:** `plan/m2a-experiment-readiness`  
**Starts from:** Reviewed M1C tip `837e60039679f7e8218074e2bf8e5d6885b1ac9d`  
**Status:** Correction pending review. **No calibration runs authorised by this document.**

**Attribution:** Rank patterns and reactive carbon-aware LoRA framework — Xinyu Jiang. Predictive-deferral / fixed-threshold thesis contribution — Max Luttikhuizen (source absent; not implemented here). Continuation maintainership — Adnan Tahir.

---

## 1. Premise under test

Do **not** assume that a lower LoRA rank saves energy to reach a common quality target.

This protocol tests whether, under controlled identical work and identical evaluation, the original rank configurations differ in:

1. **Fixed-work** energy and validation quality at a common **actual** token/step budget.  
2. **Quality-targeted** cumulative energy (and wall time) to a **predeclared** validation quality threshold, including runs that never reach it.

Paper claims that treat rank as a carbon lever must cite results from this protocol (or a later reviewed successor), not the premise alone.

---

## 2. Model and LoRA configurations

| Setting | Required value |
|---------|----------------|
| Foundation model id | `datajuicer/LLaMA-1B-dj-refine-150B` (configured default) |
| Model revision | **One verified immutable revision** recorded in a machine-readable manifest and validated by preflight |
| Tokenizer | Same snapshot as the model; listed files + sha256 in the manifest |
| Precision | Configured training precision (`model.torch_dtype`, default `bfloat16`) held constant across ranks |
| Target modules | `q_proj,v_proj,k_proj,o_proj,gate_proj,down_proj,up_proj` |
| LoRA α / scaling | See §2.1 |
| Dropout | Hold `lora_dropout` constant (default **0.05**) |

### 2.1 Alpha and scaling (important)

Original recovered settings hold **constant `peft_lora_alpha`** (default **16**) while ranks change. That **implies changing α/r** across patterns.

| Arm | Policy | Purpose |
|-----|--------|---------|
| **Primary (original)** | Constant α = 16 across R8/R32/R32-128/R128 | Faithful to recovered defaults; α/r changes with r |
| **Sensitivity (separate)** | Constant scaling α/r (adjust α with r) | Isolates rank/capacity from scaling confounds |

Do **not** silently switch to constant scaling in the primary arm. Log installed α, r, and α/r for every run.

### Rank patterns (original `LORA_RANK_TYPES` numerics)

| Label | Pattern | Module ranks |
|-------|---------|--------------|
| **R8** (`Type_0`) | all-8 | q/v/k/o/gate/down/up = **8** |
| **R32** (`Type_3`) | all-32 | all listed modules = **32** |
| **R32/128** (`Type_2`) | mixed | attention q/v/k/o = **32**; MLP gate/down/up = **128** |
| **R128** (`Type_1`) | all-128 | all listed modules = **128** |

Record **installed** PEFT ranks via `actual_lora_rank_config_json` (or equivalent). Prefer numeric installed ranks over Type_* labels (D16).

---

## 3. Controlled constants (must be identical across rank arms)

| Factor | Rule |
|--------|------|
| Client / partition | Single isolated client; same `partition-id` / dataset binding |
| Data | Identical train/eval(/test) split files and example order (manifest hashes) |
| Token / step budget | Identical **actual** completed non-padding tokens **or** identical max optimizer steps |
| Sequence length | Same `train.seq_length` (default **512**) |
| Effective batch | `per_device_train_batch_size × gradient_accumulation_steps` held constant (defaults **1 × 2**) |
| Optimizer / LR schedule | Same optimizer and LR bounds |
| Early stopping | **Disabled** for fixed-work comparisons (early stop that yields unequal work invalidates the comparison) |
| Evaluation protocol | Prompt-only `generation_rougeL` with the same `GenerationEvalConfig` (D10) |
| Software stack | Same pin set as recorded by host preflight |

Any deviation must be logged as a protocol amendment before comparing arms.

---

## 4. Execution isolation and device

| Rule | Rationale |
|------|-----------|
| One client process on one dedicated GPU (`--device cuda:N`) | Avoid shared-GPU contention |
| Torch logical device matched to physical telemetry device (UUID / verified CVD map) | Energy and VRAM must refer to the same device |
| No other training jobs on that GPU during the run | Energy and memory comparability |
| Do **not** attribute per-client energy from concurrent shared-GPU measurements without a validated allocation method | Invalid without allocation method |
| MIG / unknown mappings | Report as unsupported; do not claim readiness |

Calibration is **not** a multi-client federated energy study. Regional carbon traces are **not** required for this single-client protocol unless a run card’s accounting explicitly uses CI.

---

## 5. Warm-up, repeats, order, and seeds

1. **Warm-up (excluded from reported energy):** may initialise CUDA context and run short disposable micro-passes.  
2. **State hygiene (mandatory):** warm-up must **not** leave unrecorded optimiser or model updates in the measured run. Either:  
   - reset model weights, optimiser state, and RNG to the declared post-init seed state after warm-up, **or**  
   - use a **disposable** warm-up model/optimiser instance that is discarded before the measured run.  
3. **Fresh measured state:** each measured run starts from the same base snapshot + freshly initialised LoRA for that pattern.  
4. **Repeats:** at least **N = 3** independent measured runs per rank pattern.  
5. **Seeds:** distinct predeclared seeds per independent run.  
6. **Blocked randomisation:** within each seed block, randomise rank-pattern order.  
7. **Record:** seed, pattern order, device UUID, preflight report path, manifest path/revision.

---

## 6. Measurement and accounting boundaries

### Quantities (required)

| Quantity | Definition |
|----------|------------|
| Active runtime | Wall seconds of the labelled window |
| Energy | Joules integrated over the same window |
| Peak memory | Peak accelerator memory on the **mapped** device (state NVML vs torch metric) |
| Processed tokens | Non-padding tokens in the train window (and separately in eval if counted) |

### Windows (log separately; never conflate)

| Window | Includes | Excludes |
|--------|----------|----------|
| **Training** | Local train only | Eval, idle, communication |
| **Evaluation** | Local generation eval | Train, idle, communication |
| **Total (client local)** | Training + evaluation | Server aggregation, network, barrier wait |

### Energy labelling (mandatory)

| Label | Meaning |
|-------|---------|
| **GPU board energy** | Device/board power integrated via validated GPU telemetry on the mapped UUID |
| **Whole-system / node energy** | Only when a meter is independently shown to cover the whole node |
| **RAPL (component/domain)** | **Not** whole-node unless whole-node coverage is independently established; label domain (pkg/dram/…) |
| **Fixed-power estimate** | `P × duration` (default 100 W) — always labelled **estimate** |

### Telemetry integration protocol

| Topic | Requirement |
|-------|-------------|
| Integration | Trapezoidal (or stated) integration of instantaneous power samples over the window |
| Timestamps | UTC timestamps for sample stream and window open/close; record clock source |
| Sampling gaps | Log gap statistics; if gaps exceed a predeclared tolerance, mark energy **degraded** or invalidate the window |
| CUDA synchronisation | `torch.cuda.synchronize()` (or equivalent) at window **open and close** so host timestamps bound completed device work |
| Missing samples | No silent interpolation across long gaps; declare skip/invalidate policy on the run card |
| Device identity | Every power sample tagged with the mapped GPU UUID |

---

## 7. Quality-versus-energy comparisons

### A. Fixed-work comparison

Equal **actual** token/step budget across patterns (no early-stop truncation). Report:

- Validation `generation_rougeL`  
- **Training** energy (board / RAPL-domain / node / estimate — each labelled)  
- **Evaluation** energy separately  
- Active train runtime, peak memory, tokens  

### B. Quality-target comparison

1. Predeclare the validation quality target before seeing calibration outcomes.  
2. Accumulate until the target is met or the budget cap is hit (`did_not_reach_target`).  
3. **State whether repeated validation cost is included** in the cumulative energy:  
   - `quality_target_energy_includes_repeated_eval` = true/false on every run card.  
4. Always also report **training-only** and **evaluation-only** energy series separately.  
5. Keep non-reaching runs in the summary (reach rate + censored cumulative energy).

### C. Forbidden interpretations

- Inferring federated carbon savings from isolated rank energy without policy context.  
- Claiming lower rank is “greener” from FLOPs proxies alone.  
- Mixing estimate, RAPL-domain, and board joules in one unlabelled series.  
- Treating RAPL as whole-node without coverage proof.

---

## 8. Preconditions

| Gate | Source |
|------|--------|
| Preflight profile `single_client_fixed_work_calibration` (and `measured_gpu_energy` for metered board claims) | `scripts/preflight_m2a.py` + explicit `--manifest` + `--device` |
| Manifest validates model/tokenizer/weights/datasets (traces only if CI accounting used) | `flowertune_flexlora/m2a_manifest.py` |
| Heterogeneous/adaptive smoke gate (before multi-client FM policy runs) | `m2a-experiment-matrix.md` |
| Explicit authorisation for substantial training | Task / review — not implied by push |

---

## 9. Non-goals

- Running calibration on the helper-test CPU workstation  
- Implementing Max’s deferral / WMA / virtual clock  
- Downloading or inventing missing partitions or EM traces  
- Merging to `main` or claiming milestone acceptance by push alone
