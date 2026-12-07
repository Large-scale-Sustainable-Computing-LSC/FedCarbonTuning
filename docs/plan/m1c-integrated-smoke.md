# M1C — Integrated CPU smoke test and verified adapter exchange

**Branch:** `fix/m1c-integrated-smoke`  
**Starts from:** M1B correction checkpoint `f0b21bf3f5309a868cfcf90676a9c6fbbb0c3a3b`  
**Status:** Implementation checkpoint `65bde8f9a84ef0113a44518818ea422cea233c02` (not milestone acceptance)  

**Naming:** M1C = integrated CPU smoke and verified exchange. The separate planning track formerly abbreviated “M1-C” is now called **corrected experiment design** and was **not** implemented by this milestone.

## Scope

1. Verified parameter exchange through Flower-compatible serialization (ordered names + source rank/scaling metadata)
2. Correct `evaluate_global_adapter` scope labelling / rejection after unverified or heterogeneous projection
3. Real Flower smoke with 3 clients, 2 rounds, tiny local model, synthetic fixtures
4. TrainingArguments / PEFT compatibility fixes exposed by the smoke stack
5. Evidence + environment recording

## Non-goals

- Forecasting, deferral, thesis virtual-time / reconstruction
- Foundation-model downloads or private asset use
- Changing `padded_factor_avg` mathematics or relative-rank policy
- Merging to `main`, force-push, automatic co-author trailers
- Claiming scientific paper evidence from this smoke

## Design notes

| Topic | Decision |
|-------|----------|
| Default exchange | Named schema verified (`adapter_param_names_json` + `adapter_snapshot_json`) |
| Legacy positional | Explicit opt-in via `allow-unverified-positional=true` only |
| Global adapter scaling | Interpreted under server/global PEFT α/r; client scalings not merged |
| Metadata vs aggregation | Metadata validates schema only; does not change padded-factor maths |
| Smoke model | `model.backend=tiny_local` (offline tiny Llama+LoRA) |
| Smoke data | `tests/fixtures/config` synthetic JSON + carbon CSVs |
| Simulation on Win+Py3.13 | Ray often unavailable; fall back to local SuperLink deployment |

## Reproducible smoke command

```bash
# From repo root, with the helper-test venv activated:
python scripts/run_m1c_smoke.py
```

Evidence is written to `docs/plan/m1c-smoke-evidence.md`.

Helper wire-path test (Flower Parameters serde + client/strategy helpers; not a full SuperLink run):

```bash
python -m pytest tests/test_m1c_integrated_wire.py -q
```
