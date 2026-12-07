# Development Status

**Repository:** [Large-scale-Sustainable-Computing-LSC/FedCarbonTuning](https://github.com/Large-scale-Sustainable-Computing-LSC/FedCarbonTuning)  
**Maintainer (continuation):** Adnan Tahir ([@atahir2](https://github.com/atahir2))  
**Original framework author:** Xinyu Jiang (preserved in git history)  
**Thesis extension author:** Max Luttikhuizen (source not recovered)

This file is the contributor-facing status board. It is **not** an acceptance certificate for experimental reproduction.

---

## Integrated paper objective and scope

Continue carbon-aware federated fine-tuning of foundation models (Flower + LoRA) toward an integrated paper that can:

1. Reproduce / characterise the **original reactive** Jiang framework.  
2. Separately account for the **thesis virtual-time / deferral** extension when source is available.  
3. Run **corrected** experiments with causal forecasts, pre-period thresholds, and explicit predicted-vs-realised carbon accounting.

Out of scope for incomplete milestones: claiming paper-ready emission or ROUGE results without recovered assets and passed runtime reproduction.

---

## Current milestone and review status

| Item | Value |
|------|-------|
| Current milestone | **M1B — trustworthy evaluation and adapter-transfer validation** |
| Review status | **Pending review** (correction checkpoint after first M1B review findings) |
| Implementation branch | `fix/m1b-evaluation-and-transfer` |
| Do not merge to `main` until review acceptance | Yes |
| M1A | **Accepted for runtime foundations only** (`cfe2e4ea56a0c8a796bc97321240c91d0ff72d75`) |

### Document conflict resolved earlier

Prior text said “Do not begin M1B until [M1A] accepted” and listed M1B only as asset recovery. Authorised continuation accepts M1A for **runtime foundations only** and defines **M1B** as evaluation + adapter-transfer work. Asset recovery remains a separate blocker.

---

## Baseline and prerequisite commits

| Reference | SHA | Role |
|-----------|-----|------|
| Original recovered baseline | `bf0618d606d88de50bca6da6e2f40a0d65218b98` | Jiang application code + license merge |
| M0 documentation checkpoint | `a2bd703b57718f16c0a61fffecaecaf64f0b974a` | Public audit/docs on `audit/reproduction-baseline` |
| M1A first checkpoint | `16984fd025404b8da5c5939100176e0d8ed869fb` | Initial runtime foundations |
| M1A correction / accepted runtime foundations | `cfe2e4ea56a0c8a796bc97321240c91d0ff72d75` | Review corrections; M1B start point |
| M1B first checkpoint | `45f2130d7b8129d10b26135e03fc3ca0830a5437` | Initial evaluation + transfer implementation |
| Local baseline tag | `recovered-baseline-bf0618d` | Points at `bf0618d` |

**Outstanding (separate from M1B):** M1A trailer cleanup on `16984fd` via authorised force-with-lease only. Not folded into M1B commits.

---

## Completed implementation (M1A — accepted, runtime foundations only)

Runtime foundation corrections for the **reactive** path only (identity, UTC clock, emissions, `padded_factor_avg`, seeding).  

**Still unvalidated after M1A acceptance:** historical reproduction, real Flower simulation, and GPU training.

---

## Completed implementation (M1B — correction checkpoint)

Trustworthy evaluation + adapter transfer (see `docs/plan/m1b-evaluation-and-transfer.md`), including post-`45f2130` review corrections:

### Evaluation
- Prompt-only generation ROUGE with structural reference separation (prompt builder consumes instruction/input only; no substring rejection rule)
- Decoder-only continuation slicing at `input_ids.shape[1]` (includes left padding); unpadded lengths are metadata only
- Temporary `eval()` during generation with training-mode restore; optional eval seeding restores Torch RNG afterward
- Flower fit/evaluate metrics are Scalar-safe; `generation_config_json` is a JSON string (verified via `flwr.common.serde`)
- Flower `evaluate` defaults to **validation**; test requires explicit `final_test` / `evaluate_on_test` / `eval_split=test`
- Scope labels: local pre-aggregation vs global adapter vs `client_rank_projection_of_global_adapter` (with projection ranks + transfer semantics)
- Teacher-forced variants: `teacher_forced_argmax_rougeL_legacy_1829` (token **1829**) and `…_pad_replacement` (distinct; not claimed comparable)

### Adapter transfer
- Tensor modes: `exact_tensor_transfer` / `zero_padding` / `truncation`
- Effective-update assessment via ``s * B @ A`` (nonzero A/B cases); never claim preservation from shapes alone
- Named schema check detects equal-shaped reordered tensors; Flower positional path labelled `unverified_positional`
- PEFT `update_layer` replaces weights; adaptation failure fails the round
- Relative-rank policy and `padded_factor_avg` mathematics unchanged (no scaling-compensation algorithm)

**Not implemented in M1B:** forecasting, deferral, thesis virtual-time, thesis reproduction, FM-weight training runs.

---

## Review findings and corrections (post-`45f2130`)

| Finding | Correction |
|---------|------------|
| Continuation sliced at unpadded lengths | Slice at padded `input_ids.shape[1]` |
| Substring reference rejection | Removed; structural prompt-builder separation only |
| Generation left model/RNG state dirty | `temporary_eval_mode` + `temporary_torch_rng` |
| Nested generation_config in Flower metrics | `generation_config_json` string; serde-tested |
| `evaluate()` always used test | Default validation; explicit final-test action required |
| Local/global scope after projection | `client_rank_projection_of_global_adapter` + rank/transfer fields |
| `preserves_full_update` from shapes | Replaced with mode + `s*B@A` preservation / unknown |
| Missing source name schema check | Named check required for verified path; positional unverified |
| Pad-token teacher-forced implied as historical | Explicit legacy-1829 vs pad-replacement variants |

---

## Validation categories (do not conflate)

| Category | Status |
|----------|--------|
| Helper / unit tests (`tests/`) | **Passed** (65) on M1B correction stack |
| Application imports (no model download) | **Passed** (`client_app`, `server_app`, `evaluation`, `adapter_transfer`) |
| API-client integration (ASGI TestClient) | **Passed** (existing tests still green) |
| Real Flower simulation (SuperNode / FM train) | **Not run** / **Incomplete** |
| Historical reproduction / GPU paper-comparable stack | **Incomplete** |

---

## Executed validation (M1B correction checkpoint)

### Helper-test stack (`.venv-m1a`)

| Item | Record |
|------|--------|
| Commands | `python -m pytest tests -q`; import `flowertune_flexlora.client_app` / `server_app` / `evaluation` / `adapter_transfer` |
| Environment | Python **3.13.2**; torch **2.15.0+cpu**; flwr **1.32.1**; peft **0.22.0**; evaluate **0.4.6**; pytest **9.2.0**; CUDA **False** |
| Result | **65 passed**; imports OK |
| Fixtures | Synthetic `tests/fixtures/` + tiny local Llama+LoRA in `tests/tiny_causal.py` |
| Skipped | Live Flower simulation; GPU training; HF foundation-model downloads; original private assets; thesis virtual-time |

Unit tests **do not** validate a full training environment or historical experiment reproduction.

---

## Missing assets and blockers

| Blocker | Impact |
|---------|--------|
| Original Jiang experiment `config/` traces + client JSON partitions | Blocks reactive historical reproduction |
| Max Luttikhuizen thesis **source code**, traces, decision/metrics logs, checkpoints | Blocks thesis virtual-time reproduction |
| Full pinned training stack on paper-comparable GPU | Blocks paper-comparable runtime claims |
| Held-out global eval corpus wired into live server rounds | Global eval API exists; production wiring still needs artifacts |

---

## Next permitted step (after M1B review)

**Do not start automatically.** Pending review acceptance of this correction checkpoint. **Do not merge to `main`.**

Candidate next increments (separately reviewed):

1. Wire server-round optional global held-out evaluation once legitimate artifacts exist.  
2. Asset recovery — legitimate reactive `config/` artifacts (checksummed).  
3. M1A trailer cleanup (authorised force-with-lease only).  
4. **M1-T** — only if thesis source revision is recovered.  
5. **M1-C design** — corrected experiment cards.
