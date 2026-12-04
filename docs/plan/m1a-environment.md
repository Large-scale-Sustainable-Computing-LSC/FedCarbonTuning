# M1A validated environments

**Note:** These versions were exercised by **lightweight unit / API-client tests** and application **imports** only.  
This does **not** declare a full training environment or historical reproduction validated.

## A. Helper-test stack (`.venv-m1a`)

| Component | Version exercised |
|-----------|-------------------|
| OS | Windows (audit host) |
| Python | **3.13.2** |
| torch | 2.15.0+cpu (`cuda=False`) |
| flwr | **1.32.1** |
| peft | 0.22.0 |
| fastapi | 0.165.1 |
| numpy | 2.5.5 |
| pandas | 3.1.2 |
| scipy | 1.18.1 |
| pytest | 9.2.0 |

```text
.\.venv-m1a\Scripts\python.exe -m pytest tests -q
```

Result: **47 passed**.

## B. Isolated install from declared dependencies (`.venv-m1a-review-deps`)

Commands (exact):

```text
python -m venv .venv-m1a-review-deps
.\.venv-m1a-review-deps\Scripts\python.exe -m pip install -U pip
.\.venv-m1a-review-deps\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv-m1a-review-deps\Scripts\python.exe -m pip check
.\.venv-m1a-review-deps\Scripts\python.exe -c "import flowertune_flexlora.client_app as c; import flowertune_flexlora.server_app as s; print(hasattr(c,'app'), hasattr(s,'app'))"
.\.venv-m1a-review-deps\Scripts\python.exe -m pytest tests -q
```

| Component | Resolved |
|-----------|----------|
| Python | **3.14.3** |
| flwr | **1.45.0** (satisfies `flwr>=1.32.0,<2`) |
| torch | 2.15.0+cpu (`cuda=False`) |
| fastapi | 0.138.2 |
| peft | 0.22.0 |
| `pip check` | No broken requirements |
| Imports | `client_app` / `server_app` OK; no model downloads |
| pytest | **47 passed** |

### Declared range rationale

- Prior `flwr<1.20` conflicted with the exercised **1.32.1** stack.
- Application needs Flower ClientApp/Context + `node_config['partition-id']` (≥1.10).
- Floor set to **1.32.0** to match the validated helper stack; upper bound **&lt;2** keeps 1.x.
- Fresh resolution to **1.45.0** was verified for install/import/helpers; live Flower simulation remains untested.

### Remaining limitations

- No live SuperNode / FM training run.
- No GPU / bitsandbytes validation (`[project.optional-dependencies].cuda`).
- No real Electricity Maps or Natural Instructions artifacts.
- No thesis virtual-time scheduler (out of M1A scope).
