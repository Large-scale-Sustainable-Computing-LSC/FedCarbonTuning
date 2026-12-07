# Development Status

**Repository:** [Large-scale-Sustainable-Computing-LSC/FedCarbonTuning](https://github.com/Large-scale-Sustainable-Computing-LSC/FedCarbonTuning)  
**Maintainer (continuation):** Adnan Tahir ([@atahir2](https://github.com/atahir2))  
**Original framework author:** Xinyu Jiang (preserved in git history)  
**Thesis extension author:** Max Luttikhuizen (source not recovered)

This file is the contributor-facing status board. It is **not** an acceptance certificate for experimental reproduction.

---

## Milestone naming (standard)

| ID | Meaning |
|----|---------|
| **M1A** | Runtime foundations |
| **M1B** | Evaluation and adapter-transfer helpers |
| **M1C** | Integrated CPU smoke and verified exchange |

The older planning abbreviation **“M1-C”** is renamed to **corrected experiment design** (paper-continuation planning). It is **not** implemented by milestone M1C.

---

## Instruction precedence

The **latest explicit task instruction** supersedes older development-status wording for that task. Status and decisions are updated to match. Pause only for unresolved **scientific** conflicts or **destructive-action** conflicts (merge/force-push/discard/experiment authorisation). Stale “do not start automatically” lines do not block an explicitly authorised next milestone task.

---

## Integrated paper objective and scope

Continue carbon-aware federated fine-tuning of foundation models (Flower + LoRA) toward an integrated paper that can:

1. Reproduce / characterise the **original reactive** Jiang framework.  
2. Separately account for the **thesis virtual-time / deferral** extension when source is available.  
3. Run **corrected** experiments with causal forecasts, pre-period thresholds, and explicit predicted-vs-realised carbon accounting (**corrected experiment design** track — later).

Out of scope for incomplete milestones: claiming paper-ready emission or ROUGE results without recovered assets and passed runtime reproduction.

---

## Current milestone and review status

| Item | Value |
|------|-------|
| Current milestone | **M1C — integrated CPU smoke and verified exchange** |
| Review status | **Pending review** (correction checkpoint after first M1C review findings) |
| Implementation branch | `fix/m1c-integrated-smoke` |
| Starts from | M1B correction `f0b21bf3f5309a868cfcf90676a9c6fbbb0c3a3b` |
| Do not merge to `main` until review acceptance | Yes |
| M1A | **Accepted** for runtime foundations only (`cfe2e4e`) |
| M1B | **Accepted for integration** (`f0b21bf`) |

---

## Baseline and prerequisite commits

| Reference | SHA | Role |
|-----------|-----|------|
| Original recovered baseline | `bf0618d606d88de50bca6da6e2f40a0d65218b98` | Jiang application code + license merge |
| M0 documentation checkpoint | `a2bd703b57718f16c0a61fffecaecaf64f0b974a` | Public audit/docs |
| M1A accepted runtime foundations | `cfe2e4ea56a0c8a796bc97321240c91d0ff72d75` | Runtime foundations |
| M1B integration baseline | `f0b21bf3f5309a868cfcf90676a9c6fbbb0c3a3b` | M1C start point |
| M1C implementation checkpoint | `65bde8f9a84ef0113a44518818ea422cea233c02` | Verified exchange + SuperLink smoke |
| M1C correction checkpoint | `1992605d79cbc54e2e3fa00e08700d874f66d3ed` | Naming, eval scope labels, evidence sanitise |
| Local baseline tag | `recovered-baseline-bf0618d` | Points at `bf0618d` |

**Outstanding (separate from M1C):** M1A trailer cleanup on `16984fd` via authorised force-with-lease only.

---

## Completed implementation (M1A — runtime foundations)

Reactive-path foundations only (identity, UTC clock, emissions, `padded_factor_avg`, seeding). Historical reproduction and GPU training remain unvalidated.

---

## Completed implementation (M1B — evaluation and adapter-transfer helpers)

Trustworthy evaluation + adapter transfer helpers (see `docs/plan/m1b-evaluation-and-transfer.md`). Accepted for integration into M1C.

---

## Completed implementation (M1C — checkpoint, pending review)

Integrated smoke + verified Flower exchange (see `docs/plan/m1c-integrated-smoke.md`, `docs/plan/m1c-smoke-evidence.md`):

- Named parameter exchange on Flower Config/metrics; legacy positional opt-in only
- Global adapter interpretation under server PEFT α/r; client scalings not merged
- `evaluate_global_adapter` scope gating via transfer report
- SuperLink smoke: 3 clients × 2 rounds, tiny local model, synthetic fixtures
- **Correction:** distributed evaluate metric aggregation preserves client `eval_scope` / `eval_split` (no unconditional `local_pre_aggregation_average` on evaluate)
- **Correction:** smoke evidence sanitised; Unknown rank labels explained; null homo configs labelled `Homo` with `actual_lora_rank_config_json`

**Not implemented by M1C:** forecasting, deferral, thesis reconstruction, **corrected experiment design**, FM-weight training runs.

---

## Validation categories (do not conflate)

| Category | Status |
|----------|--------|
| Helper / unit tests (`tests/`) | Passed on M1C stack (re-run after labelling correction) |
| Integrated wire-path test | Passed |
| Real Flower SuperLink deployment smoke | Passed on helper-test host; Ray simulation blocked (Win+Py3.13) |
| Historical reproduction / GPU paper stack | Incomplete |
| Thesis virtual-time reproduction | Blocked (missing Max source) |

---

## Missing assets and blockers

| Blocker | Impact |
|---------|--------|
| Original Jiang `config/` traces + partitions | Blocks reactive historical reproduction |
| Max Luttikhuizen thesis source/assets | Blocks thesis virtual-time reproduction |
| Paper-comparable GPU stack | Blocks paper-comparable runtime claims |
| Ray / `flwr[simulation]` on Win+Py3.13 | Simulation backend unavailable here |

---

## Next permitted step (after M1C review)

**Do not merge to `main`.** After review acceptance, candidate increments (separately reviewed):

1. Asset recovery — legitimate reactive `config/` artifacts (checksummed).  
2. M1A trailer cleanup (authorised force-with-lease only).  
3. **M1-T** — only if thesis source revision is recovered.  
4. **Corrected experiment design** cards (formerly “M1-C”; not the M1C smoke milestone).  
5. Optional: Ray-capable host re-run via `local-simulation`.
