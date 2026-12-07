# M2A — Execution-host preflight

**Branch:** `plan/m2a-experiment-readiness`  
**Status:** Tooling checkpoint `ed217fecd77181946a0294fad2e6379f48d3ed76` (pending review). Does **not** claim GPU readiness from the helper-test CPU workstation.

## Copyable command

From the repository root on the **eventual GPU execution host**:

```bash
python scripts/preflight_m2a.py
python scripts/preflight_m2a.py --json-out results/m2a_preflight/preflight.json
```

Exit `0` only when required checks pass on **that** host. Exit `1` lists named blockers. Reports under `results/m2a_preflight/` are machine-specific and gitignored.

## What is checked

| Check | Required by default |
|-------|---------------------|
| GPU visible to `torch.cuda` | Yes |
| `nvidia-smi` driver / device inventory | Yes |
| Advisory VRAM floor (16 GiB total) | Yes |
| Board power telemetry readable | Yes (opt-out: `--allow-missing-board-power`) |
| Python packages + `flwr>=1.32,<2` | Yes |
| Free disk space | Yes |
| Production `./config` JSON+CSV for clients 0–2 | Yes |
| Local model snapshot **and** immutable revision recorded | Yes |

Preflight **does not** download models, invent `config/` assets, or start training.

## Diagnostics-only flags

```bash
# Do not use these to claim FM calibration readiness:
python scripts/preflight_m2a.py --allow-missing-data --allow-missing-board-power
```

## Tests

```bash
python -m pytest tests/test_m2a_preflight.py -q
```

Simulated probes cover pass/fail logic; a live CPU-host run is expected to **fail** GPU/data checks.
