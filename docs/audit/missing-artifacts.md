# Missing Artifacts (M0)

**Policy:** Do not fabricate missing data or silently substitute datasets or carbon traces.  
**Baseline:** `bf0618d606d88de50bca6da6e2f40a0d65218b98`

---

## 1. Blocking artifacts (required by code paths)

| Artifact | Referenced by | Why blocking |
|----------|---------------|--------------|
| Directory `./config/` | `api/config_api_server.py` (`DEFAULT_CONFIG_PATH`) | Required after `set_active_clients` |
| Carbon CSVs `AU-NSW_2025_hourly.csv`, `CN_2025_hourly.csv`, `US-CAL-LDWP_2025_hourly.csv`, `NL_2025_hourly.csv` | `CSV_FILENAMES` | Required columns include `Datetime (UTC)` and `Carbon intensity gCO₂eq/kWh (direct)` |
| `local_training_{id}.json`, `local_eval_{id}.json`, `local_test_{id}.json` | Dataset validation | Missing files raise `FileNotFoundError` |
| Reachable config API (`api-base-url`) | Client and server initialization | Both require API connectivity |
| Base model weights for configured `model.name` | `models.py` / `pyproject.toml` | Runtime download; not vendored |

Without these, Flower client/server initialization cannot complete as implemented.

---

## 2. Experiment assets not in git

| Asset | Role | Repo status |
|-------|------|-------------|
| Natural Instructions–style per-client non-overlapping splits | Training/eval/test heterogeneity | Missing |
| Electricity Maps–style hourly carbon intensity covering the experimental window | Carbon-aware ranks and emission accounting | Missing; filenames suggest `2025` series |
| Historical replay clock implementation | Align carbon series across runs | Missing in code (uses wall-clock `now`) |
| Experimental logs / figures / raw metrics | Result verification | Missing (`results/` absent) |
| Multi-run seed harness / run logs | Reported multi-seed averaging | Missing |
| Environment lock matching a known good stack | Install reproducibility | Missing |

Associated manuscript PDFs are **not** part of this repository and are not committed here.

---

## 3. Soft-missing / optional items

| Item | Notes |
|------|-------|
| `./evaluate/metrics/rouge/rouge.py` | Code falls back to Hub `evaluate.load('rouge')` |
| Saved adapters and round summaries | Created only if `save_every_round > 0` |
| Automated tests / CI | None in recovery |
| Multi-machine orchestration | None provided |
| Separate NOTICE beyond Apache `LICENSE` | Third-party notes remain inline where present |

---

## 4. Naming inconsistencies (do not “fix” by inventing files)

1. Experimental write-ups discuss a **2024** carbon window; code expects `*_2025_hourly.csv` names.
2. Model naming differs between prose (“DataJuicer 1.3B”-style descriptions) and config id `datajuicer/LLaMA-1B-dj-refine-150B` — confirm the exact Hub revision before runs.
3. Comments in carbon rank assignment disagree with numeric ranks in `LORA_RANK_TYPES`.
4. Region `NL` exists in code for a fourth client; three-client experiment descriptions omit it.

---

## 5. M0 deliberately did not

- Download or invent client JSON partitions
- Scrape or substitute carbon CSVs
- Copy private datasets into `config/`
- Start the API or Flower simulation for training
- Claim runtime reproduction success

---

## 6. Recovery checklist (later milestones)

When legitimate artifacts are obtained from original authors or other approved sources:

1. Place traces and splits under `./config/{0..n-1}/` with expected filenames.
2. Verify CSV schema and UTC coverage for the intended replay window.
3. Record checksums of artifacts in a follow-up audit note (no private payload text).
4. Implement or configure a replay clock before claiming carbon reproduction.
5. Add a pinned environment specification matching the execution host.
