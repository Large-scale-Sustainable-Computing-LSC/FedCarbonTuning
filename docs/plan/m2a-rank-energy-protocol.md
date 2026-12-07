# M2A — Rank–energy calibration protocol

**Branch:** `plan/m2a-experiment-readiness`  
**Starts from:** Reviewed M1C tip `837e60039679f7e8218074e2bf8e5d6885b1ac9d`  
**Status:** Protocol checkpoint `ed217fecd77181946a0294fad2e6379f48d3ed76` (pending review). **No calibration runs authorised by this document.**

**Attribution:** Rank patterns and reactive carbon-aware LoRA framework — Xinyu Jiang. Predictive-deferral / fixed-threshold thesis contribution — Max Luttikhuizen (source absent; not implemented here). Continuation maintainership — Adnan Tahir.

---

## 1. Premise under test

Do **not** assume that a lower LoRA rank saves energy to reach a common quality target.

This protocol tests whether, under controlled identical work and identical evaluation, the original rank configurations differ in:

1. **Fixed-work** energy and validation quality at a common token budget.  
2. **Quality-targeted** cumulative energy (and wall time) to a **predeclared** validation quality threshold, including runs that never reach it.

Paper claims that treat rank as a carbon lever must cite results from this protocol (or a later reviewed successor), not the premise alone.

---

## 2. Model and LoRA configurations

| Setting | Required value |
|---------|----------------|
| Foundation model id | `datajuicer/LLaMA-1B-dj-refine-150B` (configured default) |
| Model revision | **One verified immutable Hub (or mirror) revision** recorded in `docs/plan/m2a-source-manifest.md` before any run |
| Tokenizer | Same revision / snapshot as the model; record hash or revision |
| Precision | Configured training precision (`model.torch_dtype`, default `bfloat16`) held constant across ranks |
| Target modules | `q_proj,v_proj,k_proj,o_proj,gate_proj,down_proj,up_proj` |
| LoRA α | Hold `peft_lora_alpha` constant across patterns (default config: **16**) unless a reviewed amendment states otherwise; always log installed α and α/r |
| Dropout | Hold `lora_dropout` constant (default **0.05**) |

### Rank patterns (original `LORA_RANK_TYPES` numerics)

| Label | Pattern | Module ranks |
|-------|---------|--------------|
| **R8** (`Type_0`) | all-8 | q/v/k/o/gate/down/up = **8** |
| **R32** (`Type_3`) | all-32 | all listed modules = **32** |
| **R32/128** (`Type_2`) | mixed | attention q/v/k/o = **32**; MLP gate/down/up = **128** |
| **R128** (`Type_1`) | all-128 | all listed modules = **128** |

Record **installed** PEFT ranks via `actual_lora_rank_config_json` (or equivalent) after adaptation. Prefer numeric installed ranks over Type_* labels when verifying the run (D16).

**Comment debt:** older code comments mentioning max rank **64** are ignored for this protocol; numeric `LORA_RANK_TYPES` values control the patterns.

---

## 3. Controlled constants (must be identical across rank arms)

| Factor | Rule |
|--------|------|
| Client / partition | Single isolated client; same `partition-id` / dataset binding |
| Data | Identical train/eval(/test) split files and example order |
| Token budget | Identical non-padding token budget (or identical max steps derived from that budget) |
| Sequence length | Same `train.seq_length` (default **512**) |
| Effective batch | `per_device_train_batch_size × gradient_accumulation_steps` held constant (defaults **1 × 2**) |
| Optimizer / LR schedule | Same optimizer and LR bounds (defaults AdamW, \(10^{-6}\)→\(10^{-7}\)) |
| Epochs / early stop | Same training schedule knobs; for fixed-work arms disable early stop or freeze patience identically |
| Evaluation protocol | Prompt-only `generation_rougeL` with the same `GenerationEvalConfig` (D10) |
| Software stack | Same Python / torch / CUDA / transformers / peft / flwr pin set as recorded by host preflight |

Any deviation must be logged as a protocol amendment before comparing arms.

---

## 4. Execution isolation

| Rule | Rationale |
|------|-----------|
| One client process on one dedicated GPU for calibration | Avoids concurrent shared-GPU contention |
| No other training jobs on that GPU during the run | Energy and memory comparability |
| Do **not** attribute per-client energy from concurrent shared-GPU measurements without a validated allocation method | Allocation without validation is scientifically invalid (D18) |
| Config API / traces may run on CPU host processes | Must not share the calibrated GPU if they consume material power; prefer local fixture/API on the same machine only when their energy is excluded from board metrics or measured separately |

Calibration is **not** a multi-client federated energy study. Federated policies are covered in `m2a-experiment-matrix.md` after this premise is measured.

---

## 5. Warm-up, repeats, order, and seeds

1. **Warm-up (excluded from reported energy):** one short forward/train micro-pass (or CUDA context init) per process before the measured window; discard its joules and time.  
2. **Fresh state:** each measured run starts from the same base model + freshly initialised LoRA for that pattern (no warm-start across ranks unless a named amendment says otherwise).  
3. **Repeats:** at least **N = 3** independent measured runs per rank pattern (review may raise N).  
4. **Seeds:** each independent run uses a distinct training seed from a predeclared list; record `runtime.seed` and any library seed helpers.  
5. **Blocked randomisation:** within each seed block, randomise the order of rank patterns so order effects do not favour one pattern.  
6. **Record:** seed, pattern order, wall UTC start/stop, driver/GPU id, and preflight report path.

---

## 6. Measurement and accounting boundaries

### Quantities (required)

| Quantity | Definition |
|----------|------------|
| Active runtime | Wall seconds of the labelled window |
| Energy | Joules integrated over the same window |
| Peak memory | Peak accelerator memory allocated/reserved (state which NVML/torch metric) |
| Processed tokens | Count of **non-padding** tokens consumed in the train window (and separately in eval if generation tokens are counted) |

### Windows (log separately; never conflate)

| Window | Includes | Excludes |
|--------|----------|----------|
| **Training** | Local `trainer.train()` (or equivalent) only | Eval, idle, communication |
| **Evaluation** | Local generation eval (and any teacher-forced diagnostics if run) | Train, idle, communication |
| **Total (client local)** | Training + evaluation on the client | Server aggregation, network, cross-client wait |

### Energy labelling (mandatory)

| Label | Meaning |
|-------|---------|
| **GPU board energy** | Device/board power integrated via validated GPU telemetry (e.g. NVML) when available |
| **Whole-system energy** | Node-level meter / RAPL / PDU / similar when available |
| **Fixed-power estimate** | `P × duration` with configured `runtime.assumed-power-w` (default **100 W**) — always labelled **estimate**, never as metered board energy |

Report board and whole-system series as separate columns. Missing telemetry is a **blocker** for metered claims, not a licence to substitute estimates silently.

---

## 7. Quality-versus-energy comparisons

### A. Fixed-work comparison

For each pattern at the common token budget:

- Validation `generation_rougeL` (primary)  
- Training energy (board / system / estimate — each labelled)  
- Active train runtime, peak memory, tokens  

Plot/table quality vs energy; do not rank patterns by energy alone.

### B. Quality-target comparison

1. **Predeclare** the validation quality target **before** looking at calibration outcomes (or freeze it from a disjoint pilot protocol card).  
2. For each pattern, accumulate energy/time until the target is met on the validation schedule, **or** mark **did_not_reach_target** at the budget cap.  
3. Never drop non-reaching runs from the summary; report reach rate and censored cumulative energy.

### C. Forbidden interpretations

- Inferring federated carbon savings from isolated rank energy without policy/scheduling context.  
- Claiming lower rank is “greener” from FLOPs proxies alone.  
- Mixing estimate and board joules in one unlabelled series.

---

## 8. Preconditions (must all hold)

| Gate | Source |
|------|--------|
| GPU-host preflight exit 0 on the **execution** host | `scripts/preflight_m2a.py` |
| Source manifest fields required for the chosen split/model/revision filled or explicitly waived by review | `docs/plan/m2a-source-manifest.md` |
| Heterogeneous/adaptive smoke gate passed (before multi-client FM policy runs; calibration itself is single-client) | `docs/plan/m2a-experiment-matrix.md` |
| Explicit authorisation for substantial training | Task instruction / review — **not** implied by pushing this checkpoint |

---

## 9. Non-goals of this protocol document

- Running the calibration on the helper-test CPU workstation  
- Implementing Max’s deferral / WMA / virtual clock  
- Downloading or inventing missing Natural Instructions partitions or EM traces  
- Merging to `main` or claiming milestone acceptance by push alone
