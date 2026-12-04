# M1A test matrix

| Test module | Category | Exercises production path? | Still untested / out of scope |
|-------------|----------|----------------------------|-------------------------------|
| `test_identity.py` | Helper | Yes — `resolve_client_id` used by `client_fn` | Full Flower SuperNode process spawn |
| `test_clock.py` | Helper | Yes — clock builders + hour tracker | End-to-end federated historical replay of Jiang runs |
| `test_emissions.py` | Helper | Yes — integration math + tracker cleanup API | Live GPU training duration measurement |
| `test_aggregation.py` | Helper | Yes — `padded_factor_avg` / alias used by server strategy | Aggregation inside a live Flower round |
| `test_seeding.py` | Helper | Yes — `generate_client_lora_configs` | Full train nondeterminism across CUDA kernels |
| `test_trace_and_api.py` | Helper / API | Yes — `create_app` / `ClientConfigManager` / validators | Production Electricity Maps artifacts; multi-host deploy |
| `test_client_summary_metrics.py` | Helper | Yes — `create_client_summary` merge semantics | Live client `fit` round under Flower |
| `test_api_client_timestamp.py` | API-client integration | Yes — `ConfigAPIClient` request params + shared experiment timestamp via ASGI TestClient | Real HTTP server process; live Flower simulation |

Synthetic fixtures under `tests/fixtures/` are **labelled test inputs only**.

## Explicitly incomplete

| Claim | Status |
|-------|--------|
| Real Flower simulation (SuperNode / federated train) | **Untested** |
| Historical experiment reproduction | **Incomplete** |
| GPU / paper-comparable training validation | **Incomplete** |

`py_compile` / unit tests / ASGI API-client tests **do not** validate a full training environment.
