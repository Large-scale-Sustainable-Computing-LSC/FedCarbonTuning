# Source Recovery Report and Revised M1 Plan

**Date:** 2026-03-04  
**Scope:** Reconcile Jiang recovered baseline with Max Luttikhuizen’s thesis extension **before** M1A implementation.  
**Constraints:** M0 remains complete. No training/policy code changes in this step. No commit/push/merge. No substantial training.

---

## A. Source-recovery report

### A.1 What was searched

| Location | Result |
|----------|--------|
| `FedCarbonTuning` git (`main`, `audit/reproduction-baseline`, tag `recovered-baseline-bf0618d`) | Original Jiang recovery only; **no** deferral / WMA / virtual-clock / BANC code |
| Org `Large-scale-Sustainable-Computing-LSC` | Only `FedCarbonTuning` for this line of work; **no** Max thesis repo |
| Public GitHub keyword search (`294.23`, `0.2366`, `US-CAL-BANC` + LoRA/Flower) | **No** matching thesis artifact repo |
| Local supervisory thesis materials (Max) | Thesis **PDFs** only (proposal, draft, final); not part of this git tree |
| Local partner thesis materials | PDFs only; **no** shared code tree |
| Common local project/search locations | **No** thesis implementation checkout |

### A.2 Available artifacts

| Artifact | Available? | Revision / identity | Notes |
|----------|------------|---------------------|-------|
| Thesis PDF (final) | **Yes** (local only; not committed) | *Predictive Carbon-Aware Federated Fine-Tuning…*, Max Luttikhuizen | Keep out of public git (see `.gitignore`) |
| Thesis proposal / draft PDFs | **Yes** (local only; not committed) | Supervisory materials | Documentation only |
| Thesis **source code** | **No** | — | **Primary blocker** for thesis virtual-time reproduction |
| Thesis configs (as code/YAML) | **No** | Parameters recoverable from thesis Table A.1 / §3.7 | Report-only |
| Datasets / carbon traces used by Max | **No** | Regions AU-NSW, CN, US-CAL-BANC; EM hourly | Not in recovered tree |
| Checkpoints | **No** | — | |
| Result / decision JSON logs | **No** | Thesis states per-round JSON decisions + metrics files existed | Not recovered |
| Jiang recovered baseline | **Yes** | `bf0618d606d88de50bca6da6e2f40a0d65218b98` | Reactive framework; wall-clock API; US-CAL-**LDWP** in code |

### A.3 Authorship (preserve)

| Contributor | Role |
|-------------|------|
| **Xinyu Jiang** | Original reactive carbon-aware FFT / Flower + API framework (upstream `flowertune-flexlora`; git history at `bf0618d`) |
| **Max Luttikhuizen** | BSc thesis extension: WMA forecast, training deferral, fixed thresholds, **virtual simulated clock**, standardised duration accounting, per-round decision logs (described in thesis; code not recovered) |
| **Adnan Tahir (@atahir2)** | Continuation lead / maintainer for paper reproduction work |

Do not attribute Max’s deferral/virtual-time design to the Jiang baseline, or vice versa.

### A.4 Features present in thesis text but **absent** from recovered baseline

Confirmed by searching recovered `*.py` (only unrelated “Deferring model creation” string):

- Three-day same-hour WMA forecast (geometric decay 0.5)
- Training deferral with threshold α
- Fixed absolute CI thresholds τ₁, τ₂
- Virtual / simulated clock (not 1:1 wall-clock wait)
- Server-centralised deferral + rank decisions with **per-round JSON logs**
- Region **US-CAL-BANC** (baseline code maps client 2 → **US-CAL-LDWP**)
- Standardised emission duration **T = 0.2366 h** separate from simulated round advance
- Missing-hour fill via nearest hour within 6 h (thesis service behaviour)

### A.5 Blocker statement

**Thesis implementation source is absent.** Thesis virtual-time reproduction and log-faithful re-runs cannot begin until Max’s code (or an authorised export of configs + decision/metrics logs + traces) is recovered. Do **not** reimplement from the PDF alone under the label “thesis reproduction” without labelling it as a reconstruction.

---

## B. Thesis-reported settings (not independently reproduced)

Treat the following as **reported by Max’s thesis** (esp. §3.7 and Table A.1). They are **not** validated facts from a recovered run in this repository.

| Setting | Thesis-reported value |
|---------|----------------------|
| Forecast | 3-day same-hour WMA, geometric decay **0.5** |
| Deferral windows | **W = 24** (default) and **W = 6** (sensitivity) |
| Deferral threshold | **α = 0.1** |
| Fixed rank thresholds | **τ₁ = 294.23**, **τ₂ = 491.20** gCO₂/kWh (tertiles over 26,352 combined hours) |
| Regions | **AU-NSW**, **CN**, **US-CAL-BANC** |
| Anchor | **27 January 2024**; **exact clock time unverified** in text (date only in Table A.1 / §3.7) |
| Power | **P = 100 W** (standardised) |
| Accounting duration | **T = 0.2366 h** (851.8 s) per client-round for emissions |
| Virtual clock advance | **+1 base hour + max client deferral** per completed round |
| Decision placement | Server-side strategy; JSON log per round |
| Missing CI hours | Nearest available hour within **6 h** tolerance (thesis service) |

### Virtual time vs accounting (explicit historical assumption)

Thesis profile is a **simulation**, not a validated physical deployment model:

1. **Simulated round duration** advances the historical replay cursor by `1 hour + max_i(deferral_i)` after each round (FedAvg barrier model).  
2. **Accounting duration** for CE = CI × P × T uses fixed **T = 0.2366 h**, deliberately **separated** from shared-GPU wall-clock and from simulated deferral hours.  
3. Deferral does **not** sleep wall-clock; it **shifts** the lookup timestamp in historical traces.

Do **not** replace this with a 1:1 wall-clock ↔ historical-hour mapping when targeting thesis virtual-time reproduction.

---

## C. Differences vs original Jiang manuscript / recovered baseline

| Topic | Jiang (manuscript / recovered code) | Max thesis (reported) |
|-------|-------------------------------------|------------------------|
| Carbon policy | Reactive ranks from current CI | Predictive deferral + ranks at deferred start time; optional fixed thresholds |
| US region | **US-CAL-LDWP** (code + July write-up) | **US-CAL-BANC** |
| Anchor | **2024-07-10 18:40 UTC** (Jiang write-up; **not implemented** in recovered code) | **2024-01-27** (time-of-day **unverified**) |
| Time model | Wall-clock / `now`-style API usage in recovery | Virtual simulated clock |
| Emission duration | Runtime-window tracking in recovered client calculator | Fixed standardised **T** |
| ROUGE-L scale | Jiang figures ~**0.36–0.42** | Thesis best scores ~**0.855–0.860** |
| Aggregation naming | Zero-pad factor average labeled `flexlora` | Same lineage; still not Bai SVD FlexLoRA |

Absolute emissions and ROUGE are **not** directly comparable across the two without alignment of region, anchor, evaluation protocol, and accounting.

---

## D. Revised M1 plan (three tracks)

Do **not** collapse these into one “reproduction” claim.

### Track M1-R — Original reactive-framework reproduction

**Target:** Jiang recovered baseline behaviour (`bf0618d`), carbon-aware **reactive** ranks, no deferral.

**Requires:** Legitimate `config/` traces + datasets for LDWP/AU-NSW/CN (or documented substitutes), stable client identity fix, UTC/replay control matching Jiang protocol, evaluation protocol clarified (generation vs argmax).

**Clock:** Historical replay for reactive runs may use a **controlled replay clock**, but must be specified separately from Max’s virtual advance rule. Do not silently assume Max’s `1 + max deferral` advance for Jiang-only runs.

**Success:** Runtime smoke + limited reactive runs; no claim of Max feature parity.

### Track M1-T — Thesis virtual-time reproduction

**Target:** Faithful re-run of Max’s six configurations under virtual time.

**Hard blocker:** Missing thesis source, traces, decision logs, checkpoints.

**When unblocked:** Prefer running **Max’s code at a known revision** first. Reconstruct from the PDF only as a last resort, labelled **reconstruction**, with decision-log byte/decision parity checks against any recovered logs.

**Must preserve:** WMA/α/W, τ₁/τ₂, BANC regions, Jan 27 anchor (verify time), P=100 W, T=0.2366 h for CE, simulated advance `1 + max deferral`, JSON decision logs, separation of accounting vs simulated duration.

**Historical assumption label:** “Thesis simulation profile — not a validated physical multi-site deployment.”

### Track — Corrected experiment design (paper continuation)

**Formerly abbreviated “M1-C”.** That label is retired to avoid collision with milestone **M1C** (integrated CPU smoke / verified exchange). This track is **planning only** here and is **not** implemented by M1C.

**Target:** Scientifically tightened experiments for the continuation paper — may build on both lineages but must fix causal and evaluation defects.

**Required corrections (specify in experiment cards):**

1. **Causal forecasts only** — predictors may use information available at decision time; **no** nearest-**future** observation leakage.  
2. **Thresholds fitted before the evaluation period** — freeze τ (or other cut-points) on a pre-period; do not refit on the evaluation window (and do not silently reuse Max’s τ without stating the fit window).  
3. **Explicit missing-data rules** — document imputation/skip policy; **do not** silently use nearest **future** hours; prefer causal fills (e.g. past-only or declare gap).  
4. **Separate predicted vs realised CI** — log both; emissions and rank/deferral audits must state which CI was used for decision vs for accounting.  
5. Keep **accounting duration** and **simulated/physical schedule** as separate logged fields.  
6. State region set, anchor, and whether reactive, deferred, or hybrid policy is under test.

---

## E. Suggested sequencing (no implementation started here)

1. **Recover Max artifacts** (code revision SHA, traces checksums, decision/metrics logs) — gated by Max / supervisors.  
2. **M1-R** identity + replay + missing Jiang `config/` (parallelisable).  
3. **M1-T** only after code recovery; else pause.  
4. **Corrected experiment design** cards after R/T protocols are explicit; then implement corrections without rewriting history of either author’s claims. (Not the M1C smoke milestone.)

---

## F. Acceptance gates before coding M1A

| Gate | Status |
|------|--------|
| M0 static audit accepted | Done |
| Thesis PDF inspected for settings | Done (local) |
| Thesis source revision identified | **Failed — absent** |
| Traces/logs/checkpoints for Max | **Absent** |
| Training code unchanged in this reconciliation | Yes |
| Three-track M1 plan written | Yes (this document) |

## G. Post-M1A status update

M1A (`fix/m1a-runtime-foundation`) corrects **reactive** runtime foundations only.

| Track | After M1A |
|-------|-----------|
| Reactive implementation | Code foundations available; **original experimental assets still missing** |
| Thesis virtual-time reproduction | Still **blocked** by missing source/logs/traces |
| Corrected integrated-paper experiments | Still **planned** (not implemented in M1A) |

See `docs/plan/m1a-runtime-foundation.md`.
