# M1A — Corrective Runtime Foundations (Reactive Framework)

**Branch:** `fix/m1a-runtime-foundation`  
**Base:** M0 commit `a2bd703` (original baseline `bf0618d`)  
**Scope:** Runtime foundation only. No thesis forecasting/deferral/virtual scheduler. No generation eval, rank-transition redesign, or checkpoint restore.

## Track distinction (retained)

| Track | Status after M1A |
|-------|------------------|
| **Reactive implementation** | Runtime foundations corrected in code; **original experimental assets still missing** |
| **Thesis virtual-time reproduction** | Still **blocked** (missing Max source + supporting assets) — see `m1-source-recovery-and-revised-plan.md` |
| **Corrected experiment design** (paper continuation) | **Planned**; not implemented here (distinct from milestone M1C smoke) |

## Behavioural changes vs recovered baseline

1. **Identity:** `partition-id` / explicit `client-id` (Flower Context). PID-modulo removed; no silent substitutes.  
2. **Clock:** Injectable UTC clock (`wall` or `fixed`). Hour checks include calendar date. Physical duration ≠ carbon-trace timestamp ≠ future simulated schedule.  
3. **Emissions:** `fixed_power_estimate` (default 100 W) with explicit fields; UTC hour integration; exception cleanup without recording failed rounds.  
4. **Traces/API:** Validation without future fill; transactional activation; factory for isolated tests.  
5. **Aggregation:** `padded_factor_avg` on CPU/CUDA as available; `flexlora` deprecated alias only.  
6. **Seeding:** Python/NumPy/Torch + rank sampling + dataset shuffle seeds; no full determinism claim.

## Tests

See `tests/` and `docs/plan/m1a-test-matrix.md`.

## Non-goals (explicitly deferred)

Forecasting, deferral, fixed absolute thresholds, thesis virtual clock advance, generation-based evaluation, rank-transition semantics changes, checkpoint restoration.
