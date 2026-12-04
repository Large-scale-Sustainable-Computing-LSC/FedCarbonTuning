# Contributing

Thank you for helping improve FedCarbonTuning. This project is a **continuation** of an upstream recovered codebase. Please preserve attribution, license, and history.

## Before you start

1. Read `README.md` and `docs/audit/` (especially missing artifacts and known defects).
2. Treat M0 as a **static audit only**. Reproduction has not passed.
3. Do not fabricate datasets, carbon traces, or result numbers.
4. Do not rewrite historical commits or strip original authorship.

## Development lead

Continuation maintainer: **Adnan Tahir** ([@atahir2](https://github.com/atahir2)).

Use the Git identity already configured on your machine for commits. Do not invent author emails.

## Branching

- Preserve recovered baseline: `bf0618d606d88de50bca6da6e2f40a0d65218b98`
- Prefer topic branches off the agreed work branch (currently `audit/reproduction-baseline` for documentation; implementation work should use clearly named branches such as `fix/...` or `feat/...`)
- Keep documentation-only and behaviour-changing commits separable when practical

## What to change carefully

| Area | Guidance |
|------|----------|
| Training / carbon policy / aggregation behaviour | Change only with an explicit milestone goal and tests or audit notes |
| Client identity, UTC/replay clocks, evaluation | Known defect areas — document behaviour changes in `docs/audit/` or a follow-up note |
| `./config/` data | Do not commit full datasets, traces, or credentials; small fixtures under `tests/fixtures/` are preferred when needed |
| Dependencies | Prefer pinned environments for reproduction work; avoid silent major upgrades without notes |

## Local setup (expectations)

1. Use a supported Python version for your PyTorch/CUDA stack (original experiments reported Python 3.10; see audit docs).
2. Create an isolated virtual environment.
3. Install project dependencies from `pyproject.toml` (lockfile work is still open).
4. Provide legitimate `./config/` artifacts before starting the API or Flower apps.
5. Expect CUDA-related failures on CPU-only hosts until device selection is addressed in code.

Static syntax check used in M0:

```bash
python -m py_compile \
  api/api_client_integration.py \
  api/config_api_server.py \
  flowertune_flexlora/aggregation.py \
  flowertune_flexlora/client_app.py \
  flowertune_flexlora/dataset.py \
  flowertune_flexlora/models.py \
  flowertune_flexlora/server_app.py \
  utils/callbacks.py \
  utils/prompter.py
```

`py_compile` success is **not** runtime or training validation.

## Pull requests

- State whether the change is docs-only or behaviour-changing.
- Link related audit findings (defect/risk IDs) when fixing known issues.
- Include how you tested (or explicitly state that runtime tests were not run).
- Do not add credentials, private correspondence, local absolute paths, or large binary weights.
- Keep Apache-2.0 and existing third-party notices intact.

## Reporting issues

Open a GitHub issue with:

- Observed behaviour vs expected behaviour
- Commit SHA
- Environment class (OS family, Python version, GPU/CUDA present or not)
- Whether `./config/` artifacts were available (without pasting private data)

## Attribution

Credit original author **Xinyu Jiang** and upstream `flowertune-flexlora` when discussing provenance. Continuation maintainership by Adnan Tahir does not replace original authorship.
