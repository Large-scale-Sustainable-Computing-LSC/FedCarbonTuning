# M2A — Data and source manifest

**Branch:** `plan/m2a-experiment-readiness`  
**Starts from:** Reviewed M1C tip `837e60039679f7e8218074e2bf8e5d6885b1ac9d`  
**Status:** Correction pending review. **No downloads or silent substitutions in M2A.**

**Attribution:** Original reactive framework assets — Xinyu Jiang lineage. Thesis assets / BANC / deferral logs — Max Luttikhuizen (**absent**). Continuation maintainership — Adnan Tahir.

**Policy:** Prefer empty/`missing` over fabricated IDs, hashes, or replacements. Synthetic fixtures under `tests/fixtures/` are **not** paper datasets.

### Machine-readable manifest (preflight input)

Human tables below remain the audit view. Preflight requires an explicit JSON manifest (see [`m2a-manifest.example.json`](m2a-manifest.example.json)) supplied via `--manifest`. Validator: `flowertune_flexlora/m2a_manifest.py`.

Required fields when claiming model readiness:

- `model.model_id`, `model.immutable_revision`, `model.local_snapshot_path`
- `model.config_file` path + sha256
- `model.tokenizer_files[]` path + sha256
- Weight index and/or `weight_files[]` with sha256 for **every** shard referenced by the index
- Dataset split paths + sha256
- Trace path/schema/coverage/sha256 when the selected preflight profile requires traces

Do **not** infer readiness from a Hub id appearing in a cache path. Do **not** download missing files from preflight.

---

## 1. Provenance classes

| Class | Meaning |
|-------|---------|
| **recovered** | Present in this git tree at a cited path/SHA |
| **historical_report** | Described in write-up/thesis/PDF; not verified from recovered files |
| **missing_original** | Required for faithful reproduction; not in repo |
| **synthetic_fixture** | Labelled test-only inputs |
| **proposed_replacement** | Candidate substitute — must be review-approved and labelled; **none authorised in M2A** |

---

## 2. Foundation model and tokenizer

| Field | Value | Class |
|-------|-------|-------|
| Configured model id | `datajuicer/LLaMA-1B-dj-refine-150B` | recovered (`pyproject.toml`) |
| Immutable revision / commit SHA | **unknown / missing** — not yet verified from a local snapshot | missing_original |
| Tokenizer revision | **unknown / missing** (must match model revision when recovered) | missing_original |
| Local weights path / checksum | **absent** (not vendored; runtime download only) | missing_original |
| Usage / redistribution | Follow Hub model card + license of the chosen revision; record before download on the GPU host | historical_report / TBD on host |
| Naming note | Prose sometimes says “1.3B”-style; config id is `LLaMA-1B-dj-refine-150B` — treat config id as authoritative until a citable manuscript says otherwise | historical_report conflict |

Do **not** treat an unrecorded floating Hub tip as the calibration revision.

---

## 3. Dataset / task partitions

### 3.1 Required layout (code contract)

Per client id under `./config/{id}/` (see `api/config_api_server.py`):

- `local_training_{id}.json`
- `local_eval_{id}.json`
- `local_test_{id}.json`

| Field | Status |
|-------|--------|
| Task family | Natural Instructions–style instruction tuning (**historical_report** / audit) |
| Exact task IDs | **unknown / missing** — not recorded in recovered tree |
| Split construction / non-overlap rules | **unknown / missing** |
| Per-file SHA-256 | **missing** (files absent) |
| Example counts per split | **missing** |
| Usage restrictions | **unknown** until source corpus license/task cards are attached |

### 3.2 Per-client rows

| client_id | Region (code) | Train/eval/test JSON | Class |
|-----------|---------------|----------------------|-------|
| 0 | AU-NSW | **missing_original** | missing_original |
| 1 | CN | **missing_original** | missing_original |
| 2 | US-CAL-**LDWP** (Jiang / recovered API) | **missing_original** | missing_original |
| 3 | NL (optional 4th) | **missing_original** | missing_original |

### 3.3 Synthetic fixtures (not substitutes)

| Path | Class | Note |
|------|-------|------|
| `tests/fixtures/config/{0,1,2}/local_*.json` | synthetic_fixture | M1A/M1B/M1C tests + smoke only |

**Proposed replacements:** none in M2A.

---

## 4. Carbon-intensity traces

### 4.1 Filenames expected by recovered API

| client_id | Region code | Expected CSV name | Class |
|-----------|-------------|-------------------|-------|
| 0 | AU-NSW | `AU-NSW_2025_hourly.csv` | missing_original |
| 1 | CN | `CN_2025_hourly.csv` | missing_original |
| 2 | US-CAL-LDWP | `US-CAL-LDWP_2025_hourly.csv` | missing_original |
| 3 | NL | `NL_2025_hourly.csv` | missing_original |

### 4.2 Schema / units (code)

| Field | Requirement |
|-------|-------------|
| Timestamp column | `Datetime (UTC)` |
| Intensity column | `Carbon intensity gCO₂eq/kWh (direct)` |
| Units | gCO₂eq/kWh (direct) |
| Lookup rule (reactive) | Exact UTC hour only (D5) — no silent neighbour/future fill |

### 4.3 Coverage and conflicts

| Topic | Status |
|-------|--------|
| Authoritative Electricity Maps export identity | **missing** |
| Time coverage (start/end UTC) | **unknown / missing** |
| SHA-256 of production CSVs | **missing** |
| Filename year `2025` vs write-ups citing **2024** windows | **Documented conflict** — do not rename/invent files to “fix” |
| Jiang US region | **LDWP** (code + July write-up) |
| Thesis US region | **US-CAL-BANC** (**historical_report**; **missing_original** assets) |
| Thesis missing-hour rule (nearest within 6 h) | Thesis-only; **not** reactive default |

### 4.4 Synthetic fixtures (not substitutes)

| Path | Class |
|------|-------|
| `tests/fixtures/config/{0,1,2}/*_*.csv` | synthetic_fixture |

---

## 5. Time anchors (do not silently pick one)

| Anchor | Source | Class |
|--------|--------|-------|
| `2024-07-10 18:40 UTC` | Jiang experimental write-up (not in git) | historical_report |
| `2024-07-10T18:00:00+00:00` | `runtime.fixed_utc_timestamp` default in `pyproject.toml` | recovered (config default) |
| `2024-01-27` (time-of-day **unverified**) | Max thesis Table A.1 / §3.7 | historical_report |
| M1C smoke fixed clock `2024-01-27T10:15:00+00:00` | Smoke harness only | synthetic_fixture protocol |

Calibration and corrected experiments must **state** which anchor is used. Historical Jiang vs thesis tracks remain separate (D21).

---

## 6. Max Luttikhuizen thesis assets

| Asset | Status |
|-------|--------|
| Source code revision SHA | **missing_original** |
| Configs / decision JSON logs / metrics | **missing_original** |
| Thesis traces (AU-NSW, CN, BANC) | **missing_original** |
| Checkpoints | **missing_original** |
| Local thesis PDFs | May exist on maintainer machines; **not** part of this git tree (see `.gitignore`) |

**M2A rule:** do not reimplement deferral/WMA/virtual time under a “thesis reproduction” label (D8, D21).

---

## 7. Jiang original experiment assets (beyond code)

| Asset | Status |
|-------|--------|
| Recovered application code | **recovered** at `bf0618d` (+ M1A/M1B/M1C fixes on topic branches) |
| Production `./config/` tree | **missing_original** |
| Result logs / figures under `results/` | **missing_original** |
| Multi-seed harness logs | **missing_original** |
| Environment lock matching A100 paper stack | **missing_original** |

---

## 8. Energy / host measurement prerequisites (manifest linkage)

Recorded on the **execution** host via preflight local output (gitignored), not claimed from the CPU helper workstation:

| Item | Manifest expectation |
|------|----------------------|
| GPU id / name / VRAM | Host report |
| Driver / CUDA versions | Host report |
| Board power telemetry usable? | Host report (`pass`/`fail`) |
| Whole-system meter available? | Host report (optional but labelled) |
| Dataset/model files present with checksums | Must match this manifest when filled |

---

## 9. Recovery checklist (later, not M2A execution)

1. Obtain authorised partitions and traces; place under `./config/` (gitignored).  
2. Compute SHA-256; paste **hashes only** into a follow-up manifest revision.  
3. Pin and record Hub model+tokenizer revision.  
4. Record license/usage restrictions.  
5. Keep Jiang LDWP vs thesis BANC as separate rows if both are recovered.  
6. Never commit private payloads or silently swap fixtures into `./config/` for paper runs.
