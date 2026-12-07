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
| Review status | **Pending review** (implementation checkpoint) |
| Implementation branch | `fix/m1b-evaluation-and-transfer` |
| Do not merge to `main` until review acceptance | Yes |
| M1A | **Accepted for runtime foundations only** (`cfe2e4ea56a0c8a796bc97321240c91d0ff72d75`) |

### Document conflict resolved by this update

Prior text said “Do not begin M1B until [M1A] accepted” and listed M1B only as asset recovery. Authorised continuation accepts M1A for **runtime foundations only** and defines **M1B** as evaluation + adapter-transfer work (this branch). Asset recovery remains a separate blocker for historical reproduction, not a substitute for M1B’s evaluation scope.

---

## Baseline and prerequisite commits

| Reference | SHA | Role |
|-----------|-----|------|
| Original recovered baseline | `bf0618d606d88de50bca6da6e2f40a0d65218b98` | Jiang application code + license merge |
| M0 documentation checkpoint | `a2bd703b57718f16c0a61fffecaecaf64f0b974a` | Public audit/docs on `audit/reproduction-baseline` |
| M1A first checkpoint | `16984fd025404b8da5c5939100176e0d8ed869fb` | Initial runtime foundations |
| M1A correction / accepted runtime foundations | `cfe2e4ea56a0c8a796bc97321240c91d0ff72d75` | Review corrections; **M1B start point** |
| Local baseline tag | `recovered-baseline-bf0618d` | Points at `bf0618d` |

**Outstanding (separate from M1B):** M1A trailer cleanup on `16984fd` (remove automatic Cursor `Co-authored-by`) via the previously authorised force-with-lease procedure only. Do not fold that rewrite into M1B commits.

---

## Completed implementation (M1A — accepted, runtime foundations only)

Runtime foundation corrections for the **reactive** path only:

- Stable Flower client identity (`partition-id` / explicit `client-id`; no PID-modulo)
- Injectable timezone-aware UTC clock (`wall` / `fixed`) with date-aware hour boundaries
- Shared **experiment timestamp** across config / rank / emissions lookups
- Fixed-power emission estimate accounting with finite/nonnegative validation
- Trace/API validation without silent future fill; transactional client activation
- CPU-compatible `padded_factor_avg`; `flexlora` deprecated alias for the **same** method
- Seeding helpers; round metrics report the rank used for the returned update

**Still unvalidated after M1A acceptance:** historical reproduction, real Flower simulation, and GPU training. Helper/unit tests and import checks are not substitutes for those.

---

## Completed implementation (M1B checkpoint)

Trustworthy evaluation + adapter transfer (see `docs/plan/m1b-evaluation-and-transfer.md`):

- Prompt-only generation ROUGE (`generation_rougeL`) with explicit `GenerationEvalConfig`
- References kept out of generation inputs; only continuation tokens decoded/scored
- Recovered teacher-forced argmax metric retained as `teacher_forced_argmax_rougeL` only
- Validation used for local early-stop / selection signals; test reserved for final client evaluate
- Explicit `evaluate_global_adapter` path; averaged local scores labelled `local_pre_aggregation_average`
- Metric weighting skips missing keys; uses `eval_num_examples` / train counts appropriately
- Adapter inspect / save-load / same-rank round trip / heterogeneous truncate-or-pad transfer
- PEFT `update_layer` documented as **weight-replacing**; adaptation failure fails the round
- Rank truncation explicitly does **not** preserve the full LoRA update
- Relative-rank policy and `padded_factor_avg` mathematics preserved

**Not implemented in M1B:** forecasting, deferral, fixed absolute thresholds, thesis virtual-time scheduler, thesis reproduction, FM-weight training runs.

---

## Validation categories (do not conflate)

| Category | Status |
|----------|--------|
| Helper / unit tests (`tests/`) | **Passed** (61) on M1B checkpoint stack |
| Application imports (no model download) | **Not re-run** as a separate isolated install in M1B; M1A evidence retained |
| API-client integration (ASGI TestClient) | **Passed** (existing M1A tests still green) |
| Real Flower simulation (SuperNode / FM train) | **Not run** |
| Historical reproduction / GPU paper-comparable stack | **Incomplete** — marked incomplete |

---

## Executed validation (M1B checkpoint)

### Helper-test stack (`.venv-m1a`)

| Item | Record |
|------|--------|
| Commands | `python -m pip install "evaluate>=0.4.0" "rouge_score>=0.1.2" "datasets>=2.14.0"`; `python -m pytest tests -q` |
| Environment | Python **3.13.2**; torch **2.15.0+cpu**; flwr **1.32.1**; peft **0.22.0**; transformers **5.26.0**; evaluate **0.4.6**; pytest **9.2.0**; CUDA **False** |
| Result | **61 passed** |
| Fixtures | Synthetic labelled inputs under `tests/fixtures/` plus tiny locally constructed Llama+LoRA in `tests/tiny_causal.py` |
| Skipped integrations | Live Flower simulation; GPU training; HF foundation-model downloads; original `config/` / Natural Instructions / Electricity Maps assets; thesis virtual-time |

Unit tests **do not** validate a full training environment or historical experiment reproduction.

---

## Missing assets and blockers

| Blocker | Impact |
|---------|--------|
| Original Jiang experiment `config/` traces + client JSON partitions | Blocks reactive historical reproduction |
| Max Luttikhuizen thesis **source code**, traces, decision/metrics logs, checkpoints | Blocks thesis virtual-time reproduction (**primary thesis blocker**) |
| Full pinned training stack on paper-comparable GPU | Blocks paper-comparable runtime claims |
| Held-out global eval corpus wired into live server rounds | Global eval **API** exists; production server loop still needs explicit held-out artifacts to call it |

---

## Next permitted step (after M1B review)

**Do not start automatically.** Pending review acceptance of this checkpoint. **Do not merge to `main`.**

Candidate next increments (separately reviewed):

1. Wire server-round optional global held-out evaluation once legitimate artifacts exist.  
2. Asset recovery — legitimate reactive `config/` artifacts (checksummed) without fabricating data.  
3. M1A trailer cleanup (authorised force-with-lease only; preserve correction commits).  
4. **M1-T** — only if thesis source revision is recovered.  
5. **M1-C design** — corrected experiment cards (causal forecasts, pre-period thresholds, predicted vs realised CI).

### Acceptance criteria for the *next* implementation PR (illustrative)

- Explicit milestone scope and non-goals stated  
- Tests for new behaviour without FM weight downloads  
- No silent dataset/trace substitution  
- Docs updated in `development-status.md` / `decisions.md`  
- Branch checkpoint only; no merge to `main` without review
