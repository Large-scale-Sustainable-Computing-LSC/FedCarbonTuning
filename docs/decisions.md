# Decisions Log

Scientific and implementation decisions for the FedCarbonTuning continuation.  
Distinguish: **original behaviour**, **historical reproduction assumptions**, and **corrected experiment design**.

---

## D1 — Aggregator identity

| Field | Content |
|-------|---------|
| **Decision** | Call the recovered method `padded_factor_avg`. Keep `flexlora` only as a deprecated configuration/API alias for the **same** zero-padding factor-averaging mathematics. |
| **Reason** | Avoid implying Bai et al. SVD FlexLoRA while preserving baseline compatibility. |
| **Original behaviour** | Zero-pad A/B factors and weighted-average (named `flexlora` in recovery). |
| **Historical reproduction** | Must retain that mathematics when claiming reactive baseline fidelity. |
| **Corrected experiments** | May later add a separately named SVD FlexLoRA baseline; never silently remap `flexlora`. |
| **Unresolved** | Formal manuscript wording vs recovered code still pending citable verification. |

## D2 — Client identity

| Field | Content |
|-------|---------|
| **Decision** | Use Flower `node_config['partition-id']` (or explicit `client-id`); reject PID-modulo and refuse silent remapping when `num-partitions ≠ num-clients`. |
| **Reason** | PID-modulo is unstable and breaks region/data binding. |
| **Original behaviour** | `os.getpid() % num_clients` (defect). |
| **Historical reproduction** | Requires stable ids matching intended region tables. |
| **Corrected experiments** | Same stable mapping; document deployment `client-id` overrides. |
| **Unresolved** | End-to-end uniqueness under live multi-process Flower simulation still lightly tested. |

## D3 — Time handling

| Field | Content |
|-------|---------|
| **Decision** | Injectable UTC clock (`wall` / `fixed`). Compare full UTC hour boundaries (date + hour). Keep physical duration, carbon-trace timestamp, and future simulated schedule as separate quantities. |
| **Reason** | Mixed local/UTC clocks corrupted carbon lookups; a clock helper alone must not be marketed as experiment reproduction. |
| **Original behaviour** | Mixed `datetime.now()` / UTC / local `fromtimestamp`. |
| **Historical reproduction assumptions** | Jiang write-ups cite a July 2024 fixed anchor; recovered code did not implement it. Thesis uses virtual advance `1h + max deferral` from a January 2024 anchor — **not** implemented in M1A. |
| **Corrected experiments** | Explicit protocol cards for reactive replay vs thesis virtual time vs corrected schedules. |
| **Unresolved** | Exact thesis anchor clock time (date known; time-of-day unverified). |

## D4 — Emission accounting

| Field | Content |
|-------|---------|
| **Decision** | Default `fixed_power_estimate` at 100 W; expose duration, power, energy, emissions; integrate across UTC hours; clear tracker on failure without recording a completed round. Boundary: client `fit` train + local eval; exclude server/communication/idle. |
| **Reason** | Matches standardised fixed-power intent while making assumptions and failures explicit. |
| **Original behaviour** | Fixed 100 W with wall-clock segments; weak failure hygiene. |
| **Historical reproduction** | Jiang-style runtime window vs thesis standardised `T=0.2366 h` must not be conflated. |
| **Corrected experiments** | May keep fixed power or add metered power later; always label the mode. |
| **Unresolved** | Hardware-metered power not in scope yet. |

## D5 — Trace missing data

| Field | Content |
|-------|---------|
| **Decision** | Validate traces; exact-hour lookup only; no silent neighbour/future fill in the reactive API path. |
| **Reason** | Future fill breaks causal accounting. |
| **Original behaviour** | Exact match required once loaded; little schema validation. |
| **Historical reproduction** | Thesis reported nearest-hour within 6 h — treat as thesis-specific, not reactive default. |
| **Corrected experiments** | Explicit past-only or declared-gap rules; separate predicted vs realised CI. |
| **Unresolved** | Authoritative Electricity Maps exports still missing from the repo. |

## D6 — Rank policy (reactive)

| Field | Content |
|-------|---------|
| **Decision** | Preserve original relative-quantile / tertile / average rank assignment for the reactive path. |
| **Reason** | M1A is runtime foundation only; scientific policy changes need separate review. |
| **Original behaviour** | Relative ranks from current intensities across clients. |
| **Historical reproduction** | Must match that relative rule for Jiang-style runs. |
| **Corrected experiments** | May add fixed absolute thresholds (thesis) or pre-period-fitted thresholds — separately named. |
| **Unresolved** | Comment/code rank magnitude mismatches in older comments remain documentation debt. |

## D7 — Milestone branching and checkpoints

| Field | Content |
|-------|---------|
| **Decision** | Each increment lands on a dedicated branch and may be committed/pushed as a **review checkpoint**; do not merge to `main` or force-push without explicit review acceptance. |
| **Reason** | Preserve recoverable history and authorship while enabling staged review. |
| **Unresolved** | Release/tag policy after multi-milestone acceptance. |

## D8 — Thesis extension handling

| Field | Content |
|-------|---------|
| **Decision** | Do not reimplement thesis deferral/WMA/virtual time under the label “thesis reproduction” until Max’s source (or authorised logs+configs) is recovered; reconstruct only if explicitly labelled. |
| **Reason** | Avoid silent substitution and false fidelity claims. |
| **Unresolved** | Recovery channel and exact code revision SHA. |
