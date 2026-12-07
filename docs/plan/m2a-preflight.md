# M2A — Execution-host preflight

**Branch:** `plan/m2a-experiment-readiness`  
**Status:** Correction pending review. Does **not** claim GPU readiness from the helper-test CPU workstation.

## Copyable commands

```bash
# Diagnostics only (never sets ready_for_fm_calibration=True):
python scripts/preflight_m2a.py --profile diagnostic

# Single-client fixed-work calibration prerequisites (no regional traces required):
python scripts/preflight_m2a.py --profile single_client_fixed_work_calibration \
  --manifest path/to/manifest.json --device cuda:0

# Measured GPU-board energy prerequisites:
python scripts/preflight_m2a.py --profile measured_gpu_energy \
  --manifest path/to/manifest.json --device cuda:0

# Federated carbon-policy prerequisites (datasets + traces):
python scripts/preflight_m2a.py --profile federated_carbon_policy \
  --manifest path/to/manifest.json --device cuda:0
```

Exit `0` only when the **selected profile** is ready. Machine-specific reports under `results/m2a_preflight/` are gitignored.

Manifest template: [`m2a-manifest.example.json`](m2a-manifest.example.json). Validation implementation: `flowertune_flexlora/m2a_manifest.py`.

## Readiness profiles

| Profile | Meaning |
|---------|---------|
| `diagnostic` | Packages/platform checks completed; **never** FM calibration ready |
| `single_client_fixed_work_calibration` | Manifest model+datasets, CUDA, device mapping; traces **not** required unless accounting uses CI |
| `measured_gpu_energy` | Single-client requirements **plus** finite nonnegative board power on the **mapped** device |
| `federated_carbon_policy` | Energy requirements **plus** validated regional traces (schema/coverage/hashes) |

`ready_for_fm_calibration` is True only for non-diagnostic profiles when all **required** checks for that profile **pass**.

### Allow-missing / waive

`--allow-missing-data`, `--allow-missing-board-power`, and `--waive NAME` mark checks as **waived**. Waived required checks remain **unmet** and **block** `ready_for_fm_calibration`. They never promote missing evidence to ready.

## Manifest validation (real files)

The manifest must be supplied explicitly (`--manifest`). Preflight verifies:

- Model id + **immutable** revision (40-char hex) or content-addressed local snapshot digest  
- Config / tokenizer / weight shards (including index-referenced shards) via sha256  
- Required clients/splits for the selected profile (calibration: train+eval; not test unless declared)  
- Trace UTC hourly coverage completeness, intensities, units, and region match when required  

Preflight does **not** infer readiness from a model-id substring in a cache path and does **not** download missing files.

## Device consistency

Pass `--device cuda:N`. Torch’s logical device is matched to the physical telemetry device by **UUID** when available, or by a verified `CUDA_VISIBLE_DEVICES` remapping. VRAM and board power are read for that **same** device. MIG/shared-device and unknown mappings are reported as limitations / failures without claiming readiness. VRAM thresholds are **advisory only**.

## Tests

```bash
python -m pytest tests/test_m2a_preflight.py -q
```
