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
| **M2A** | Experiment readiness and rank–energy calibration protocol |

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

**Attribution (preserve):** Xinyu Jiang — original reactive carbon-aware federated LoRA framework; Max Luttikhuizen — predictive-deferral and fixed-threshold thesis contribution; Adnan Tahir — continuation maintainership for the integrated paper. Do not attribute Max’s deferral/virtual-time design to the Jiang baseline, or vice versa.

---

## Current milestone and review status

| Item | Value |
|------|-------|
| Current milestone | **M2A — experiment readiness and rank–energy calibration protocol** |
| Review status | **Pending review** (M2A fail-closed manifest correction; not experiment execution) |
| Implementation branch | `plan/m2a-experiment-readiness` |
| Starts from | M2A tip `6527622102a0dfa892fc7251b7cf82612861bf9c` |
| Do not merge to `main` until review acceptance | Yes |
| M1A | **Accepted** for runtime foundations only (`cfe2e4e`) |
| M1B | **Accepted for integration** (`f0b21bf`) |
| M1C | **Accepted for demonstrated CPU infrastructure scope only** (`837e600`): homogeneous tiny-model SuperLink smoke + verified named exchange; **not** historical reproduction, GPU readiness, or heterogeneous/adaptive-rank evidence |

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
| M1C reviewed tip (M2A start) | `837e60039679f7e8218074e2bf8e5d6885b1ac9d` | Status/evidence SHA record; **accepted for CPU infra scope only** |
| M2A readiness checkpoint | `ed217fecd77181946a0294fad2e6379f48d3ed76` | Protocol, manifest, preflight, matrix |
| M2A readiness SHA record | `a7a902268c7033267894df4d16a8d01d9b3be6af` | Status/plan SHA pointers; **correction starts here** |
| M2A correction checkpoint | `a04af0494af5b78b773488045f7b6cfd52327ff8` | Real manifest validation, profiles, device mapping |
| M2A correction SHA record | `6527622102a0dfa892fc7251b7cf82612861bf9c` | Status pointers; fail-closed validation starts here |
| M2A fail-closed validation checkpoint | `62abcbb1033abea2a7778d5a007541354f741c0b` | Required splits, UTC traces, immutable revisions (**pending review**) |
| Local baseline tag | `recovered-baseline-bf0618d` | Points at `bf0618d` |

**Outstanding (separate from M2A):** M1A trailer cleanup on `16984fd` via authorised force-with-lease only.

---

## Completed implementation (M1A — runtime foundations)

Reactive-path foundations only (identity, UTC clock, emissions, `padded_factor_avg`, seeding). Historical reproduction and GPU training remain unvalidated.

---

## Completed implementation (M1B — evaluation and adapter-transfer helpers)

Trustworthy evaluation + adapter transfer helpers (see `docs/plan/m1b-evaluation-and-transfer.md`). Accepted for integration into M1C.

---

## Completed implementation (M1C — accepted for CPU infrastructure only)

Integrated smoke + verified Flower exchange (see `docs/plan/m1c-integrated-smoke.md`, `docs/plan/m1c-smoke-evidence.md`):

- Named parameter exchange on Flower Config/metrics; legacy positional opt-in only
- Global adapter interpretation under server PEFT α/r; client scalings not merged
- `evaluate_global_adapter` scope gating via transfer report
- SuperLink smoke: 3 clients × 2 rounds, **homogeneous** tiny local model, synthetic fixtures
- Correction: distributed evaluate metric aggregation preserves client `eval_scope` / `eval_split`
- Correction: smoke evidence sanitised; null homo configs labelled `Homo` with `actual_lora_rank_config_json`

**Accepted scope:** demonstrated **homogeneous** tiny-model deployment and verified named exchange on a CPU helper-test host.

**Not claimed by M1C acceptance:** heterogeneous / adaptive-rank federated smoke, foundation-model training, GPU energy readiness, forecasting, deferral, thesis reconstruction, or corrected experiment execution.

---

## In progress (M2A — experiment readiness; correction pending review)

Contributor-facing readiness deliverables (see `docs/plan/m2a-*.md`, `scripts/preflight_m2a.py`, `flowertune_flexlora/m2a_manifest.py`):

1. Rank–energy calibration protocol (premise test; telemetry/warm-up/α clarifications).  
2. Human + **machine-readable** source manifest (real file/hash/shard validation; missing Max/Jiang assets explicit).  
3. Offline host preflight with **readiness profiles** and device-consistent telemetry (no readiness claim from this CPU workstation; waive never promotes calibration ready).  
4. Remaining integration coverage: heterogeneous / adaptive-rank smoke **specification** before FM runs.  
5. Research experiment matrix with Type A vs Type B capacity controls.

**Prior correction:** `a04af0494af5b78b773488045f7b6cfd52327ff8` (profiles/device mapping).  
**Fail-closed follow-up checkpoint:** `62abcbb1033abea2a7778d5a007541354f741c0b` — required clients/splits, UTC hourly traces via `api.trace_validation`, immutable revision rules (D24).

**Tests (helper-test stack):**
- `python -m pytest tests/test_m2a_preflight.py -q` → **32 passed**
- `python -m pytest tests -q` → **109 passed**, 4 warnings (Click/typer deprecation; flexlora alias; pin_memory on CPU)

**Remaining limitations:** no production `config/` or FM weights on this host; GPU readiness still unclaimed; local sha256 does not prove upstream commit binding; thesis source still missing; no substantial training authorised.

**Not implemented by M2A:** substantial training, paid provisioning, thesis extension code, silent data substitution, or claiming GPU/host readiness from the helper-test CPU machine.

---

## Validation categories (do not conflate)

| Category | Status |
|----------|--------|
| Helper / unit tests (`tests/`) | Passed on M1C stack |
| Integrated wire-path test | Passed |
| Real Flower SuperLink deployment smoke | Passed on helper-test host (**homo** tiny model); Ray simulation blocked (Win+Py3.13) |
| Heterogeneous / adaptive-rank deployment smoke | **Not demonstrated** (M2A specifies gate; helpers only so far) |
| Historical reproduction / GPU paper stack | Incomplete |
| Thesis virtual-time reproduction | Blocked (missing Max source) |
| M2A preflight unit tests (manifest/device/profiles) | **32 passed** on helper-test stack |
| Full lightweight `tests/` suite | **109 passed** (4 warnings) on helper-test stack |
| Rank–energy calibration runs | **Not started** (protocol only in M2A) |

---

## Missing assets and blockers

| Blocker | Impact |
|---------|--------|
| Original Jiang `config/` traces + partitions | Blocks reactive historical reproduction and calibrated FM data claims |
| Max Luttikhuizen thesis source/assets | Blocks thesis virtual-time reproduction; M2A must not implement the missing extension |
| Exact Natural Instructions task IDs / split hashes | Manifest records as **unknown / missing** until recovered |
| Verified immutable Hub model revision | Required before FM calibration; not yet recorded from a local snapshot |
| Paper-comparable GPU stack + power telemetry | Blocks paper-comparable energy claims; preflight must pass on the GPU host |
| Ray / `flwr[simulation]` on Win+Py3.13 | Simulation backend unavailable on helper-test host |

---

## Documented conflicts (do not silently resolve)

| Conflict | Resolution for M2A |
|----------|--------------------|
| Status previously listed M1C as pending review; task instruction accepts M1C for CPU infra only | **Accepted:** M1C accepted for demonstrated CPU scope; next work is M2A |
| Jiang write-up anchor `2024-07-10 18:40 UTC` vs config default `2024-07-10T18:00:00+00:00` | Record both; do not pick one silently for paper claims |
| Code CSV names `*_2025_hourly.csv` vs experimental write-ups citing 2024 windows | Manifest keeps names as expected by code; coverage years remain **missing/unknown** |
| Jiang US region **LDWP** vs thesis **BANC** | Keep separate tracks; never merge region sets without labelled substitution |
| Comment “max rank 64” vs `Type_1` numeric ranks of **128** | Prefer `LORA_RANK_TYPES` numerics for calibration patterns |

---

## Next permitted step (after M2A review)

**Do not merge to `main`.** After review acceptance, candidate increments (separately reviewed):

1. Asset recovery — legitimate reactive `config/` artifacts (checksummed) and verified model revision.  
2. Heterogeneous / adaptive-rank smoke on an authorised host (tiny model first).  
3. Rank–energy calibration runs **only** after GPU-host preflight passes and explicit experiment authorisation.  
4. M1A trailer cleanup (authorised force-with-lease only).  
5. **M1-T** — only if thesis source revision is recovered.  
6. Corrected experiment design implementation cards (not the M1C smoke milestone).
