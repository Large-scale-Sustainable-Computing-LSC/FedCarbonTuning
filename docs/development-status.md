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
| Current milestone | **M1A — corrective runtime foundations (reactive)** |
| Review status | **Checkpoint pushed for review — not an accepted milestone** |
| Implementation branch | `fix/m1a-runtime-foundation` |
| Do not merge to `main` until review acceptance | Yes |

---

## Baseline and prerequisite commits

| Reference | SHA | Role |
|-----------|-----|------|
| Original recovered baseline | `bf0618d606d88de50bca6da6e2f40a0d65218b98` | Jiang application code + license merge |
| M0 documentation checkpoint | `a2bd703b57718f16c0a61fffecaecaf64f0b974a` | Public audit/docs on `audit/reproduction-baseline` |
| Local baseline tag | `recovered-baseline-bf0618d` | Points at `bf0618d` |

---

## Completed implementation (M1A)

Runtime foundation corrections for the **reactive** path only:

- Stable Flower client identity (`partition-id` / explicit `client-id`; no PID-modulo)
- Injectable timezone-aware UTC clock (`wall` / `fixed`) with date-aware hour boundaries
- Fixed-power emission estimate accounting (`fixed_power_estimate`, default 100 W) with explicit fields and exception cleanup
- Trace/API validation without silent future fill; transactional client activation
- CPU-compatible `padded_factor_avg`; `flexlora` retained as deprecated alias for the **same** method
- Seeding helpers for Python / NumPy / Torch / rank sampling / dataset shuffle (no full-determinism claim)

**Not implemented in M1A:** forecasting, deferral, fixed absolute thresholds, thesis virtual-time scheduler, generation evaluation, rank-transition redesign, checkpoint restoration.

---

## Executed validation (M1A checkpoint)

| Item | Record |
|------|--------|
| Command | `python -m pytest tests -q` (venv `.venv-m1a`) |
| Environment | Python **3.13.2** (3.10 unavailable on host); torch **2.15.0+cpu**; flwr **1.32.1**; peft **0.22.0**; fastapi **0.165.1**; numpy **2.5.5**; pandas **3.1.2**; scipy **1.18.1**; pytest **9.2.0**; CUDA **False** |
| Result | **25 passed** |
| Fixtures | Labelled synthetic inputs under `tests/fixtures/` only |
| Skipped integrations | Live Flower SuperNode process spawn; full FM training; real Electricity Maps / Natural Instructions artifacts; multi-host deploy; thesis virtual-time runs |

Unit tests **do not** validate a full training environment or historical experiment reproduction. See `docs/plan/m1a-test-matrix.md` and `docs/plan/m1a-environment.md`.

---

## Missing assets and blockers

| Blocker | Impact |
|---------|--------|
| Original Jiang experiment `config/` traces + client JSON partitions | Blocks reactive historical reproduction |
| Max Luttikhuizen thesis **source code**, traces, decision/metrics logs, checkpoints | Blocks thesis virtual-time reproduction (**primary thesis blocker**) |
| Generation-based evaluation + global eval path | Blocks metric protocol alignment with generation-oriented write-ups |
| Full pinned training stack on paper-comparable GPU | Blocks paper-comparable runtime claims |

---

## Next permitted step (after M1A review)

**Do not start automatically.** Pending review acceptance of this checkpoint.

Candidate next increments (separately reviewed):

1. **M1B / asset recovery** — obtain legitimate reactive `config/` artifacts (checksummed) without fabricating data.  
2. **M1-T** — only if thesis source revision is recovered.  
3. **M1-C design** — corrected experiment cards (causal forecasts, pre-period thresholds, predicted vs realised CI).

### Acceptance criteria for the *next* implementation PR (illustrative)

- Explicit milestone scope and non-goals stated  
- Tests for new behaviour without FM weight downloads  
- No silent dataset/trace substitution  
- Docs updated in `development-status.md` / `decisions.md`  
- Branch checkpoint only; no merge to `main` without review
