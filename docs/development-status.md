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
| Current milestone | **M1C — integrated CPU smoke test and verified adapter exchange** |
| Review status | **Pending review** (implementation checkpoint; not milestone acceptance) |
| Implementation branch | `fix/m1c-integrated-smoke` |
| Starts from | M1B correction `f0b21bf3f5309a868cfcf90676a9c6fbbb0c3a3b` |
| Do not merge to `main` until review acceptance | Yes |
| M1A | **Accepted for runtime foundations only** (`cfe2e4ea56a0c8a796bc97321240c91d0ff72d75`) |
| M1B | **Accepted for integration** (helper corrections; unit-tested at `f0b21bf`) — full Flower validation deferred to M1C |

### Document conflict note

Prior text listed M1B as pending review / “do not start next work.” Authorised continuation explicitly started **M1C** from `f0b21bf` and marked M1B helper corrections accepted for integration. Plan-track **M1-C** (corrected experiment cards) remains a separate later track and is **not** this smoke milestone.

---

## Baseline and prerequisite commits

| Reference | SHA | Role |
|-----------|-----|------|
| Original recovered baseline | `bf0618d606d88de50bca6da6e2f40a0d65218b98` | Jiang application code + license merge |
| M0 documentation checkpoint | `a2bd703b57718f16c0a61fffecaecaf64f0b974a` | Public audit/docs on `audit/reproduction-baseline` |
| M1A first checkpoint | `16984fd025404b8da5c5939100176e0d8ed869fb` | Initial runtime foundations |
| M1A correction / accepted runtime foundations | `cfe2e4ea56a0c8a796bc97321240c91d0ff72d75` | Review corrections |
| M1B first checkpoint | `45f2130d7b8129d10b26135e03fc3ca0830a5437` | Initial evaluation + transfer |
| M1B correction / integration baseline | `f0b21bf3f5309a868cfcf90676a9c6fbbb0c3a3b` | M1C start point |
| M1C implementation checkpoint | `65bde8f9a84ef0113a44518818ea422cea233c02` | Verified exchange + SuperLink smoke |
| Local baseline tag | `recovered-baseline-bf0618d` | Points at `bf0618d` |

**Outstanding (separate from M1C):** M1A trailer cleanup on `16984fd` via authorised force-with-lease only. Not folded into M1C commits.

---

## Completed implementation (M1A — accepted, runtime foundations only)

Runtime foundation corrections for the **reactive** path only (identity, UTC clock, emissions, `padded_factor_avg`, seeding).  

**Still unvalidated after M1A acceptance:** historical reproduction and GPU training.

---

## Completed implementation (M1B — accepted for integration)

Trustworthy evaluation + adapter transfer helpers (see `docs/plan/m1b-evaluation-and-transfer.md`). Full Flower validation is an M1C concern.

---

## Completed implementation (M1C — checkpoint, pending review)

Integrated smoke + verified Flower exchange (see `docs/plan/m1c-integrated-smoke.md` and `docs/plan/m1c-smoke-evidence.md`):

### Verified parameter exchange
- Ordered PEFT names + authoritative source rank/scaling snapshot on Flower Config/metrics (`adapter_param_names_json`, `adapter_snapshot_json`)
- Validate metadata against arrays before load/aggregate; reject equal-shaped reorders / incompatible metadata
- Legacy positional mode is explicit opt-in (`allow-unverified-positional`) and labelled unverified
- Metadata does **not** change `padded_factor_avg` mathematics
- Global adapter interpretation uses server/global PEFT α/r; client scalings are not merged/interchanged

### Global evaluation scope
- `evaluate_global_adapter` uses transfer report / `resolve_model_scope`; refuses unverified or heterogeneous claims of full global performance by default
- Caller-supplied rank labels validated against the live model
- Source scalings exposed from snapshot; not inferred as authoritative from the target alone

### Real Flower smoke
- Local SuperLink + 3 SuperNodes deployment (Ray simulation blocked on this Win+Py3.13 host)
- Tiny local causal model (`model.backend=tiny_local`); synthetic fixtures only
- 3 clients × 2 rounds; named exchange; aggregation; evaluate; explicit `final_test`
- Scalar-safe client/server metrics; fixed-power accounting with synthetic-test labels
- TrainingArguments compatibility for transformers 5.x (`group_by_length` → filtered / `train_sampling_strategy`)

**Not implemented in M1C:** forecasting, deferral, thesis reconstruction, FM-weight training runs.

---

## Validation categories (do not conflate)

| Category | Status |
|----------|--------|
| Helper / unit tests (`tests/`) | **Passed** (76) on M1C stack |
| Integrated wire-path test (Flower Parameters serde + client/strategy helpers) | **Passed** (`tests/test_m1c_integrated_wire.py`) |
| Real Flower SuperLink deployment smoke | **Passed** on this host (see evidence); simulation backend **blocked** (no Ray on Win+Py3.13) |
| Historical reproduction / GPU paper-comparable stack | **Incomplete** |
| Thesis virtual-time reproduction | **Blocked** (missing Max source) |

---

## Executed validation (M1C checkpoint)

### Helper-test stack (`.venv-m1a`)

| Item | Record |
|------|--------|
| Commands | `python -m pytest tests -q`; `python scripts/run_m1c_smoke.py` |
| Environment | Python **3.13.2**; torch **2.15.0+cpu**; flwr **1.32.1**; peft **0.22.0**; transformers **5.26.0**; pytest **9.2.0**; CUDA **False** |
| Result | **76 passed**; SuperLink smoke **exit 0** (2 rounds, 3/3 clients, 0 failures, `named_schema_verified`) |
| Fixtures | Synthetic `tests/fixtures/` + `tests/tiny_causal.py` |
| Skipped | Ray simulation; GPU training; HF foundation-model downloads; original private assets; thesis virtual-time |

Unit + smoke tests **do not** validate historical experiment reproduction or paper-comparable FM training.

---

## Missing assets and blockers

| Blocker | Impact |
|---------|--------|
| Original Jiang experiment `config/` traces + client JSON partitions | Blocks reactive historical reproduction |
| Max Luttikhuizen thesis **source code**, traces, decision/metrics logs, checkpoints | Blocks thesis virtual-time reproduction |
| Full pinned training stack on paper-comparable GPU | Blocks paper-comparable runtime claims |
| Ray / `flwr[simulation]` on Win+Py3.13 | Simulation backend unavailable; SuperLink deployment used instead |

---

## Next permitted step (after M1C review)

**Do not start automatically.** Pending review acceptance of this checkpoint. **Do not merge to `main`.**

Candidate next increments (separately reviewed):

1. Asset recovery — legitimate reactive `config/` artifacts (checksummed).  
2. M1A trailer cleanup (authorised force-with-lease only).  
3. **M1-T** — only if thesis source revision is recovered.  
4. **M1-C design** — corrected experiment cards (separate from this smoke milestone).  
5. Optional: Ray-capable host re-run of the same smoke via `local-simulation`.
