# M2A — Remaining integration coverage and research experiment matrix

**Branch:** `plan/m2a-experiment-readiness`  
**Starts from:** Reviewed M1C tip `837e60039679f7e8218074e2bf8e5d6885b1ac9d`  
**Status:** Correction pending review. **Not execution. Not thesis implementation.**

**Attribution:** Reactive relative ranks — Xinyu Jiang. Predictive deferral / fixed thresholds / virtual-time thesis design — Max Luttikhuizen (source absent). Continuation — Adnan Tahir.

---

## A. What M1C demonstrated (and what it did not)

| Demonstrated (accepted CPU infra scope) | Not demonstrated |
|------------------------------------------|------------------|
| Homogeneous tiny-model SuperLink deploy (3 clients × 2 rounds) | Heterogeneous ranks in a live deployment |
| Named-schema-verified adapter exchange | Adaptive rank **change** for the same client across rounds |
| Helper-level hetero padding / transfer tests | Carbon-aware relative assignment end-to-end in Flower |
| Synthetic fixtures + `tiny_local` | Foundation-model training / GPU energy |

See `docs/plan/m1c-smoke-evidence.md`. Helper tests (`tests/test_aggregation.py`, `tests/test_adapter_transfer.py`, adaptive summary merge) are **not** a substitute for the gate below.

---

## B. Heterogeneous / adaptive-rank smoke gate (required before FM experiments)

**Goal:** Prove live Flower deployment can change and exchange heterogeneous LoRA ranks before spending GPU time on the foundation model.

### B.1 Setup (specification only — do not claim completed)

| Item | Requirement |
|------|-------------|
| Model | `model.backend=tiny_local` (offline; no Hub download) |
| Clients | 3; all must participate every round (`num_failures=0`) |
| Rounds | ≥ 2 |
| Data / CI | Synthetic fixtures; **deterministic** carbon intensities chosen so relative assignment yields distinct `Type_*` patterns |
| Exchange | Default `named_schema_verified` (`allow-unverified-positional=false`) |
| Aggregation | `padded_factor_avg` mathematics unchanged |
| Host | Any host that can run SuperLink (or Ray `local-simulation` if available); record env class |

Suggested CI schedule (illustrative; implementer may pick any deterministic schedule that forces the checks below):

1. Round 1: intensities that assign three different capacity tiers when `n=3` (tertile rule → Type_1 / Type_2 / Type_0).  
2. Round 2: permute intensities so **at least one client** receives a **different** installed rank pattern than in round 1.

### B.2 Pass criteria (all required)

1. **Simultaneous heterogeneous ranks** in at least one round: ≥2 clients with different installed rank patterns (`actual_lora_rank_config_json`).  
2. **Observed rank change:** same `partition-id` shows different installed ranks across two rounds.  
3. **Verified exchange:** fit/evaluate path reports `adapter_exchange_mode=named_schema_verified` for uploads and broadcasts used in the smoke.  
4. **Projection labelling:** after hetero aggregation, global eval / client load uses transfer reports correctly (`client_rank_projection_of_global_adapter` vs justified `global_aggregated_adapter`).  
5. **Participation:** 3/3 clients, zero failures, across all smoke rounds.

### B.3 Non-goals

- Foundation-model download  
- Metered energy claims  
- Thesis deferral behaviour  
- Treating this smoke as paper quality evidence  

**Status as of M2A docs:** **Specified, not executed.**

---

## C. Research tracks (keep separate)

| Track | Target | Blocker |
|-------|--------|---------|
| **Historical M1-R** | Jiang reactive relative ranks, no deferral, LDWP region set | Missing `config/` assets |
| **Historical M1-T** | Max virtual-time / WMA / α / τ / BANC | Missing Max source + assets (D8) |
| **Corrected experiments** | Causal forecasts, pre-period-fitted thresholds, predicted vs realised CI, explicit delay | Requires protocol + assets + auth; **not** implemented in M2A |

Do not label corrected runs as “thesis reproduction” or “Jiang reproduction.”

---

## D. Integrated-paper question → experiment map

| Paper question | Experiment family | Primary contrasts |
|----------------|-------------------|-------------------|
| Does LoRA rank change energy and quality under controlled work? | **Rank–energy calibration** | R8 / R32 / R32/128 / R128 per `m2a-rank-energy-protocol.md` |
| How should capacity be allocated under carbon signals? | **Allocation** | Relative quantiles (Jiang) vs **fixed** thresholds (thesis-style, refit) |
| Should training wait for cleaner hours? | **Scheduling** | No deferral vs **predictive** deferral |
| What is the joint trade-off? | **Quality–carbon–delay** | Same seeds/anchors across allocation × scheduling cells |

---

## E. Corrected experiment matrix (design only)

### E.1 Factors

| Factor | Levels |
|--------|--------|
| Allocation | `relative` (reactive quantiles) · `fixed_threshold` (absolute τ frozen on a **pre-period**) |
| Scheduling | `no_deferral` · `predictive_deferral` (causal forecast only) |
| Capacity controls | See **E.1.1** — distinguish replay vs carbon-independent matching |

**Required cells (minimum):**

1. `relative` × `no_deferral`  
2. `fixed_threshold` × `no_deferral`  
3. `relative` × `predictive_deferral`  
4. `fixed_threshold` × `predictive_deferral`  
5. At least one **Type B** carbon-independent capacity-matched control paired to a carbon-aware cell  
6. Optional **Type A** frozen-schedule replay as a diagnostic, never labelled as carbon-independent  

Include the thesis-reported combination shape (fixed threshold + deferral) as a **corrected** cell only when forecasts are causal and τ are pre-fit — not as silent Max code fidelity.

### E.1.1 Capacity controls (A vs B)

| Type | Definition | What it controls | What it **cannot** establish |
|------|------------|------------------|------------------------------|
| **A. Frozen carbon-aware schedule replay** | Record the per-round per-client rank (and deferral) decisions from a carbon-aware run; replay that **same** schedule with CI inputs ignored at decision time | Confounds from *re-sampling* ranks online; holds capacity trajectory fixed while removing live CI lookups | **Not** carbon-independent capacity matching — the schedule was still **produced by** a carbon-aware policy, so results remain entangled with that policy’s history |
| **B. Carbon-independent capacity matching** | Construct rank allocations **without** using CI, e.g. a **predefined permutation** (or Latin-square / round-robin) of the same multiset of per-round rank slots across clients, or another declared CI-free generator with the same aggregate capacity footprint | Isolates whether observed gains require **carbon-conditioned assignment** versus merely having the same *distribution* of ranks/capacity over time | Does not prove optimality of any particular CI-free generator; does not substitute for Type A when the question is “same trajectory, no live CI” |

**Labelling rule:** never call Type A “carbon-blind” or “carbon-independent.” Use `frozen_carbon_aware_schedule_replay` vs `carbon_independent_capacity_matched` (Type B) explicitly on run cards.

### E.2 Mandatory methodology rules

| Rule | Detail |
|------|--------|
| Pre-evaluation threshold fitting | Fit τ (or other absolute cut-points) on a disjoint **pre-period**; freeze before evaluation window (D21) |
| Causal forecasts | Predictors may use only information available at decision time; **no** future-hour leakage |
| Predicted vs realised CI | Log both; state which drives decisions vs emission accounting |
| Multiple trace anchors | ≥2 distinct UTC anchors (declare list; resolve 18:00 vs 18:40 conflict explicitly per run card) |
| Repeated training runs | ≥3 seeds (or reviewed N) per cell × anchor |
| Metrics | Generation quality (D10); realised emissions (labelled power mode); **barrier delay** / schedule lag as a separate axis — do not fold delay into CO₂ without saying so |
| Accounting vs schedule | Keep accounting duration and simulated/physical schedule fields separate (D3/D4) |

### E.3 Explicitly out of M2A implementation

- Coding WMA / α / W / virtual clock from the thesis PDF  
- Downloading datasets/traces  
- Running the matrix or calibration  
- Claiming readiness from the CPU helper-test host  

---

## F. Sequencing after M2A review acceptance

```text
Asset recovery (checksummed)
    → Heterogeneous/adaptive tiny smoke (gate B)
        → GPU preflight pass on execution host
            → Rank–energy calibration (authorised)
                → Corrected matrix cells (authorised)
M1-T remains blocked until Max source recovery
```

A pushed checkpoint is **not** milestone acceptance. No merge to `main` without explicit review.
