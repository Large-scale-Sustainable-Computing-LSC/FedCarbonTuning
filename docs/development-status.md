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
| Review status | **Pending review** (correction checkpoint after first review findings) |
| Implementation branch | `fix/m1a-runtime-foundation` |
| Do not merge to `main` until review acceptance | Yes |
| M1B | **Not started** |

---

## Baseline and prerequisite commits

| Reference | SHA | Role |
|-----------|-----|------|
| Original recovered baseline | `bf0618d606d88de50bca6da6e2f40a0d65218b98` | Jiang application code + license merge |
| M0 documentation checkpoint | `a2bd703b57718f16c0a61fffecaecaf64f0b974a` | Public audit/docs on `audit/reproduction-baseline` |
| M1A first checkpoint | `16984fd025404b8da5c5939100176e0d8ed869fb` | Initial runtime foundations |
| Local baseline tag | `recovered-baseline-bf0618d` | Points at `bf0618d` |

---

## Completed implementation (M1A)

Runtime foundation corrections for the **reactive** path only:

- Stable Flower client identity (`partition-id` / explicit `client-id`; no PID-modulo)
- Injectable timezone-aware UTC clock (`wall` / `fixed`) with date-aware hour boundaries
- Shared **experiment timestamp** across config / rank / emissions lookups (client clock; wall by default for live ops)
- Fixed-power emission estimate accounting (`fixed_power_estimate`, default 100 W) with finite/nonnegative validation and exception cleanup
- Trace/API validation without silent future fill; transactional client activation
- CPU-compatible `padded_factor_avg`; `flexlora` retained as deprecated alias for the **same** method
- Seeding helpers for Python / NumPy / Torch / rank sampling / dataset shuffle (no full-determinism claim)
- Round metrics: `current_rank_type` is the rank used for the returned update; startup CI labelled with timestamp/meaning

**Not implemented in M1A:** forecasting, deferral, fixed absolute thresholds, thesis virtual-time scheduler, generation evaluation, rank-transition redesign, checkpoint restoration.

---

## Review findings and corrections (post-`16984fd`)

| Finding | Correction |
|---------|------------|
| `flwr<1.20` vs tested **1.32.1** | Declared `flwr>=1.32.0,<2` (floor matches validated helper stack; `<2` allows 1.x). Isolated install from `pyproject` resolved **1.45.0**; `pip check` clean; `client_app`/`server_app` imported without model downloads. |
| Config used API manager wall clock independently | `GET /client/{id}/config?timestamp=` + `ConfigAPIClient.get_client_config` passes client `experiment_timestamp()`; ranks/emissions use the same helper. |
| `create_client_summary` overwrote round rank | Summary exposes `initial_config_rank_type` + labelled config CI only; client sets `current_rank_type` for the returned update. |
| Identity accepted fractional/bool/conflicting aliases | Strict integer parsing; reject bool/fractional/conflicts; `num-partitions` checked on explicit identity paths. |
| Accounting weak on non-finite inputs / stale success | `require_finite_nonnegative`; intensity-lookup failures clear `last_result`. |

Evidence: helper tests **47 passed** in `.venv-m1a` (flwr **1.32.1**, Python **3.13.2**) and again in isolated `.venv-m1a-review-deps` (flwr **1.45.0**, Python **3.14.3**).

### Validation categories (do not conflate)

| Category | Status |
|----------|--------|
| Helper / unit tests (`tests/`) | **Passed** (47) |
| Application imports (no model download) | **Passed** in isolated env |
| API-client integration (ASGI TestClient + request params) | **Passed** (`test_api_client_timestamp.py`) |
| Real Flower simulation (SuperNode / FM train) | **Not run** |
| Historical reproduction / GPU paper-comparable stack | **Incomplete** — marked incomplete |

---

## Executed validation (M1A correction checkpoint)

### A. Helper-test stack (`.venv-m1a`)

| Item | Record |
|------|--------|
| Command | `python -m pytest tests -q` |
| Environment | Python **3.13.2**; torch **2.15.0+cpu**; flwr **1.32.1**; peft **0.22.0**; fastapi **0.165.1**; pytest **9.2.0**; CUDA **False** |
| Result | **47 passed** |
| Fixtures | Labelled synthetic inputs under `tests/fixtures/` only |

### B. Isolated dependency install (`.venv-m1a-review-deps`)

| Item | Record |
|------|--------|
| Commands | `python -m venv .venv-m1a-review-deps`; `pip install -U pip`; `pip install -e ".[dev]"`; `pip check`; import `flowertune_flexlora.client_app` / `server_app`; `pytest tests -q` |
| Resolved | Python **3.14.3**; flwr **1.45.0**; torch **2.15.0+cpu**; fastapi **0.138.2**; peft **0.22.0**; CUDA **False** |
| `pip check` | No broken requirements |
| Imports | `client_app` / `server_app` OK (no HF downloads) |
| Tests | **47 passed** |
| Failures | None for the above |
| Remaining limitations | Does not exercise live Flower simulation, GPU training, real Electricity Maps / Natural Instructions artifacts, or thesis virtual-time; bitsandbytes stays optional (`[cuda]`) |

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

**Do not start automatically.** Pending review acceptance of this correction checkpoint. **Do not begin M1B** until accepted.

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
