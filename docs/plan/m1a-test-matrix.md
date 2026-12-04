# M1A test matrix

| Test module | Exercises production path? | Still untested / out of scope |
|-------------|----------------------------|-------------------------------|
| `test_identity.py` | Yes — `resolve_client_id` used by `client_fn` | Full Flower SuperNode process spawn |
| `test_clock.py` | Yes — clock builders + hour tracker | End-to-end federated historical replay of Jiang runs |
| `test_emissions.py` | Yes — integration math + tracker cleanup API | Live GPU training duration measurement |
| `test_aggregation.py` | Yes — `padded_factor_avg` / alias used by server strategy | Aggregation inside a live Flower round |
| `test_seeding.py` | Yes — `generate_client_lora_configs` | Full train nondeterminism across CUDA kernels |
| `test_trace_and_api.py` | Yes — `create_app` / `ClientConfigManager` / validators | Production Electricity Maps artifacts; multi-host deploy |

Synthetic fixtures under `tests/fixtures/` are **labelled test inputs only**.

`py_compile` / unit tests **do not** validate a full training environment.
