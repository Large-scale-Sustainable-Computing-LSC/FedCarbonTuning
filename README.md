# FedCarbonTuning

Recovered implementation of carbon-aware federated fine-tuning of foundation models with heterogeneous LoRA ranks, built on [Flower](https://flower.ai/).

## Purpose

This repository continues work on carbon-aware federated fine-tuning: clients adapt LoRA ranks using carbon-intensity signals from a configuration API, train locally, and return updates for server-side aggregation and emission accounting under a fixed power assumption.

## Current development status

| Milestone | Status |
|-----------|--------|
| **M0** — recovery and static audit | Accepted (`a2bd703` docs on `audit/reproduction-baseline`) |
| **M1A** — runtime foundations | **Accepted for runtime foundations only** (`cfe2e4e` on `fix/m1a-runtime-foundation`); historical reproduction / GPU training still unvalidated |
| **M1B** — evaluation and adapter-transfer helpers | **Accepted for integration** (`f0b21bf`); helper/unit-tested |
| **M1C** — integrated CPU smoke and verified exchange | **Accepted for demonstrated CPU infrastructure only** (`837e600` on `fix/m1c-integrated-smoke`): homogeneous tiny-model SuperLink smoke + verified named exchange; **not** hetero/adaptive, GPU, or paper reproduction |
| **M2A** — experiment readiness / rank–energy protocol | Correction `a04af04` on `plan/m2a-experiment-readiness` from `a7a9022` (real manifest validation, readiness profiles, device mapping; **pending review**; no substantial training) |
| Reproduction (full training / paper assets) | **Not passed** — original experiment artifacts still missing |
| Thesis virtual-time reproduction | **Blocked** — missing Max Luttikhuizen source/assets |
| Corrected experiment design (paper continuation) | Planned via M2A matrix; **not** executed in M2A |

Preserved recovered baseline commit: `bf0618d606d88de50bca6da6e2f40a0d65218b98`  
M0 documentation commit: `a2bd703b57718f16c0a61fffecaecaf64f0b974a`  
M1A accepted runtime-foundations checkpoint: `cfe2e4ea56a0c8a796bc97321240c91d0ff72d75`  
M1B integration baseline: `f0b21bf3f5309a868cfcf90676a9c6fbbb0c3a3b`  
M1C accepted CPU-infrastructure tip: `837e60039679f7e8218074e2bf8e5d6885b1ac9d`

M1A/M1B/M1C tests use **synthetic fixtures** and a tiny locally constructed causal model. They do **not** reproduce historical experiments or paper-comparable foundation-model training. M2A readiness docs do **not** claim GPU-host readiness from the helper-test CPU workstation.

## Recovered implementation (high level)

- `api/` — FastAPI configuration server (carbon intensity, dataset paths, active clients)
- `flowertune_flexlora/` — Flower client/server apps, LoRA model helpers, aggregation
- `templates/`, `utils/` — prompt templates and helpers (Alpaca-style lineage; see file attributions)

Default app settings live in `pyproject.toml` (Flower simulation federation, model name, training hyper-parameters, `carbon-aware-enabled`).

### Aggregator naming (important)

The production method is **`padded_factor_avg`**: zero-padding factor-averaging of heterogeneous `lora_A` / `lora_B` factors (pad to max rank, then weighted average). Configuration key `flexlora` remains a **deprecated alias** for that same method only.

That procedure **differs** from published FlexLoRA (Bai et al., NeurIPS 2024; [arXiv:2402.11505](https://arxiv.org/abs/2402.11505)), which reconstructs full LoRA updates, averages them, and redistributes via SVD.

Any claim that the recovered aggregator matches an associated manuscript should be treated as **pending formal manuscript verification** against a citable published version. See `docs/audit/` and `docs/plan/`.

## Installation limitations

- Dependencies in `pyproject.toml` use unpinned lower bounds only (no lockfile).
- A CUDA-capable PyTorch stack is assumed by several code paths (including aggregation on `cuda`).
- The configuration API expects a local `./config/` tree that is **not** shipped in this recovery.
- Base model weights (default: `datajuicer/LLaMA-1B-dj-refine-150B`) are downloaded at runtime and are not vendored.
- `bitsandbytes` and related stacks typically require a supported Python + NVIDIA environment; prefer an environment close to the original experimental stack (documented in audit notes) before attempting runs.

Do not assume `pip install -e .` alone is sufficient for reproduction.

## Missing data and artifacts

Required for API/client startup and not present in the recovered tree:

- Carbon-intensity CSV traces per client under `./config/`
- Per-client `local_training_*.json`, `local_eval_*.json`, `local_test_*.json` splits
- Prior experiment logs / figures under `results/`

Do **not** silently substitute alternate datasets or traces. See `docs/audit/missing-artifacts.md`.

## Documentation

| Document | Contents |
|----------|----------|
| `docs/audit/repository-audit.md` | Static findings, defects, risks |
| `docs/audit/environment-and-hardware.md` | Environment expectations and audit-host limitations |
| `docs/audit/missing-artifacts.md` | Missing inputs blocking reproduction |
| `docs/audit/claim-evidence-map.md` | Claim vs evidence map and acceptance criteria |
| `docs/plan/m2a-rank-energy-protocol.md` | M2A rank–energy calibration protocol |
| `docs/plan/m2a-source-manifest.md` | Required data/model/trace manifest (gaps explicit) |
| `docs/plan/m2a-experiment-matrix.md` | Adaptive smoke gate + research experiment matrix |
| `docs/plan/m2a-preflight.md` | GPU-host preflight command and blockers |
| `CONTRIBUTING.md` | Contributor workflow |

## Maintainers and attribution

**Current development lead / maintainer (continuation):** Adnan Tahir ([@atahir2](https://github.com/atahir2))

**Original implementation authorship** is preserved in Git history and upstream lineage:

- Primary original author (reactive carbon-aware federated LoRA framework): Xinyu Jiang (`xinyujiang0316`)
- Thesis extension author (predictive deferral / fixed thresholds / virtual time): Max Luttikhuizen — **source not recovered** in this repository
- Upstream merge source recorded in history: `https://github.com/xinyujiang0316/flowertune-flexlora`
- License: Apache-2.0 (`LICENSE`)

This continuation does **not** claim sole original authorship and does **not** imply endorsement by the original authors.

Third-party snippets retain their existing notices (for example, streaming helpers attributed in `utils/callbacks.py`).

## Citation and results

Quantitative emission-reduction or ROUGE claims from associated manuscripts are **unverified** in this repository until missing artifacts are restored and runtime reproduction passes. Do not treat M0 as experimental validation.
