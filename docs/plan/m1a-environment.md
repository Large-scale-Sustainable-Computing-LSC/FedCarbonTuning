# M1A validated unit-test environment

**Note:** These versions were exercised by **lightweight unit tests** only.  
This does **not** declare a full training environment validated.

| Component | Version exercised |
|-----------|-------------------|
| OS | Windows (audit host) |
| Python | **3.13.2** (3.10 not installed on host; targeted where feasible but unavailable) |
| torch | 2.15.0+cpu (`cuda=False`) |
| flwr | 1.32.1 |
| peft | 0.22.0 |
| fastapi | 0.165.1 |
| numpy | 2.5.5 |
| pandas | 3.1.2 |
| scipy | 1.18.1 |
| pytest | 9.2.0 |

Command used:

```text
python -m pytest tests -q
```

Result: **25 passed**.
