# Decisions Log

Scientific and implementation decisions for the FedCarbonTuning continuation.  
Distinguish: **original behaviour**, **historical reproduction assumptions**, and **corrected experiment design**.

---

## D1 — Aggregator identity

| Field | Content |
|-------|---------|
| **Decision** | Call the recovered method `padded_factor_avg`. Keep `flexlora` only as a deprecated configuration/API alias for the **same** zero-padding factor-averaging mathematics. |
| **Reason** | Avoid implying Bai et al. SVD FlexLoRA while preserving baseline compatibility. |
| **Original behaviour** | Zero-pad A/B factors and weighted-average (named `flexlora` in recovery). |
| **Historical reproduction** | Must retain that mathematics when claiming reactive baseline fidelity. |
| **Corrected experiments** | May later add a separately named SVD FlexLoRA baseline; never silently remap `flexlora`. |
| **Unresolved** | Formal manuscript wording vs recovered code still pending citable verification. |

## D2 — Client identity

| Field | Content |
|-------|---------|
| **Decision** | Use Flower `node_config['partition-id']` (or explicit `client-id` / `client_id`); reject PID-modulo, fractional values, booleans, and conflicting aliases; refuse silent remapping when `num-partitions ≠ num-clients` on all identity paths. Explicit partition overrides remain deliberate and documented. |
| **Reason** | PID-modulo is unstable and breaks region/data binding; weak parsing accepted unsafe identities. |
| **Original behaviour** | `os.getpid() % num_clients` (defect). |
| **Historical reproduction** | Requires stable ids matching intended region tables. |
| **Corrected experiments** | Same stable mapping; document deployment `client-id` overrides. |
| **Unresolved** | End-to-end uniqueness under live multi-process Flower simulation still lightly tested. |

## D3 — Time handling

| Field | Content |
|-------|---------|
| **Decision** | Injectable UTC clock (`wall` / `fixed`). Compare full UTC hour boundaries (date + hour). Keep physical duration, carbon-trace timestamp, and future simulated schedule as separate quantities. Config, rank queries, and emissions lookups share one **experiment timestamp** from the client clock (passed explicitly to the config API); wall clock remains the default for normal live operation. |
| **Reason** | Mixed local/UTC clocks corrupted carbon lookups; API-manager wall clock independent of a fixed client clock broke historical fixture runs. |
| **Original behaviour** | Mixed `datetime.now()` / UTC / local `fromtimestamp`. |
| **Historical reproduction assumptions** | Jiang write-ups cite a July 2024 fixed anchor; recovered code did not implement it. Thesis uses virtual advance `1h + max deferral` from a January 2024 anchor — **not** implemented in M1A. |
| **Corrected experiments** | Explicit protocol cards for reactive replay vs thesis virtual time vs corrected schedules. |
| **Unresolved** | Exact thesis anchor clock time (date known; time-of-day unverified). |

## D4 — Emission accounting

| Field | Content |
|-------|---------|
| **Decision** | Default `fixed_power_estimate` at 100 W; expose duration, power, energy, emissions; integrate across UTC hours; require finite nonnegative power/duration; clear tracker on failure or intensity-lookup exception without leaving a stale successful result. Boundary: client `fit` train + local eval; exclude server/communication/idle. |
| **Reason** | Matches standardised fixed-power intent while making assumptions and failures explicit. |
| **Original behaviour** | Fixed 100 W with wall-clock segments; weak failure hygiene. |
| **Historical reproduction** | Jiang-style runtime window vs thesis standardised `T=0.2366 h` must not be conflated. |
| **Corrected experiments** | May keep fixed power or add metered power later; always label the mode. |
| **Unresolved** | Hardware-metered power not in scope yet. |

## D5 — Trace missing data

| Field | Content |
|-------|---------|
| **Decision** | Validate traces; exact-hour lookup only; no silent neighbour/future fill in the reactive API path. |
| **Reason** | Future fill breaks causal accounting. |
| **Original behaviour** | Exact match required once loaded; little schema validation. |
| **Historical reproduction** | Thesis reported nearest-hour within 6 h — treat as thesis-specific, not reactive default. |
| **Corrected experiments** | Explicit past-only or declared-gap rules; separate predicted vs realised CI. |
| **Unresolved** | Authoritative Electricity Maps exports still missing from the repo. |

## D6 — Rank policy (reactive)

| Field | Content |
|-------|---------|
| **Decision** | Preserve original relative-quantile / tertile / average rank assignment for the reactive path. Round metrics report the rank actually used for the returned update (`current_rank_type`); startup config rank/CI are separate labelled fields. |
| **Reason** | M1A is runtime foundation only; scientific policy changes need separate review. Overwriting round rank with startup config corrupted metrics. |
| **Original behaviour** | Relative ranks from current intensities across clients. |
| **Historical reproduction** | Must match that relative rule for Jiang-style runs. |
| **Corrected experiments** | May add fixed absolute thresholds (thesis) or pre-period-fitted thresholds — separately named. |
| **Unresolved** | Comment/code rank magnitude mismatches in older comments remain documentation debt. |

## D7 — Milestone branching and checkpoints

| Field | Content |
|-------|---------|
| **Decision** | Each increment lands on a dedicated branch and may be committed/pushed as a **review checkpoint**; do not merge to `main` or force-push without explicit review acceptance. |
| **Reason** | Preserve recoverable history and authorship while enabling staged review. |
| **Unresolved** | Release/tag policy after multi-milestone acceptance. |

## D7b — Task-instruction precedence

| Field | Content |
|-------|---------|
| **Decision** | The latest **explicit task instruction** supersedes older `docs/development-status.md` wording for that task. Update status/decisions to match. Pause only for unresolved scientific conflicts or destructive-action conflicts (merge, force-push, discard, unauthorised expensive experiments). |
| **Reason** | Avoid blocking authorised milestone work on stale “do not start automatically” text after an explicit go-ahead. |
| **Evidence** | M1C started from `f0b21bf` under explicit authorisation while status still listed M1B as pending. |

## D8 — Thesis extension handling

| Field | Content |
|-------|---------|
| **Decision** | Do not reimplement thesis deferral/WMA/virtual time under the label “thesis reproduction” until Max’s source (or authorised logs+configs) is recovered; reconstruct only if explicitly labelled. |
| **Reason** | Avoid silent substitution and false fidelity claims. |
| **Unresolved** | Recovery channel and exact code revision SHA. |

## D9 — Flower dependency range (M1A review correction)

| Field | Content |
|-------|---------|
| **Decision** | Declare `flwr>=1.32.0,<2`. Application requirement is ClientApp/Context + `partition-id` (available since ~1.10); floor raised to **1.32.0** to match the helper-test stack already exercised at **1.32.1**. Upper bound keeps the 1.x line. |
| **Evidence** | Isolated `pip install -e ".[dev]"` resolved **flwr 1.45.0**; `pip check` OK; `client_app`/`server_app` imported without model downloads; helper suite **47 passed** on both 1.32.1 and 1.45.0. |
| **Not claimed** | Full Flower simulation training, GPU validation, or pin-equivalence of every transitive dependency across hosts. |
| **Unresolved** | Whether paper runs should later pin an exact Flower wheel for bit-reproducible environments. |

## D10 — Generation vs teacher-forced evaluation (M1B)

| Field | Content |
|-------|---------|
| **Decision** | Primary quality metric is prompt-only `generation_rougeL` with explicit `GenerationEvalConfig`. Continuations are sliced at padded `input_ids.shape[1]`. Prompts are built from instruction/input only (structural separation; no substring rejection). Generation runs under temporary `eval()` with RNG restore after optional seeding. Teacher-forced scores use explicit variants: `teacher_forced_argmax_rougeL_legacy_1829` (replacement token **1829**) and `teacher_forced_argmax_rougeL_pad_replacement`. These are not claimed comparable to each other or to generation ROUGE. |
| **Reason** | Audit found the recovered path was teacher-forced; first M1B checkpoint also mis-sliced left-padded batches and used a brittle substring leak check. |
| **Original behaviour** | `np.argmax` on trainer logits with opaque label fill `1829`. |
| **Historical reproduction** | Use the legacy-1829 variant only when claiming recovered metric behaviour. |
| **Corrected experiments** | Use generation protocol; document settings (max_new_tokens, sampling, seed). |
| **Evidence** | Helper suite **65 passed**; Flower `serde.metrics_to_proto` round-trip for Scalar metrics. |
| **Unresolved** | Exact generation hyperparameters used in any external manuscript figures. |

## D11 — Validation / test / global metric scope (M1B/M1C)

| Field | Content |
|-------|---------|
| **Decision** | Validation is the default Flower evaluation split and drives early stopping. Test evaluation requires an explicit config action (`final_test` / `evaluate_on_test` / `eval_split=test`). After loading global parameters, scope is `client_rank_projection_of_global_adapter` unless exact same-rank transfer with verified `s*B@A` preservation justifies `global_aggregated_adapter`. **Fit** metric averages that share `eval_scope=local_pre_aggregation` are labelled `local_pre_aggregation_average`. **Distributed evaluate** aggregation must preserve clients’ reported `eval_scope` and `eval_split`; if they differ, report `mixed_evaluation_scopes` / `mixed` explicitly — never unconditionally stamp evaluate results as `local_pre_aggregation_average`. Metric aggregation skips missing keys and weights by relevant eval/train counts. Flower metrics must be Scalar-compatible (`generation_config_json` string). |
| **Reason** | Prevent silent test use, prevent projected adapters being mislabelled as local/full-global, and prevent server evaluate summaries from inheriting fit-only scope labels. |
| **Evidence** | Regression tests in `tests/test_aggregation.py` for uniform projection scope and mixed scope/split aggregation. |
| **Unresolved** | Wiring of production server-round global eval to recovered held-out corpora (assets still missing). |

## D12 — Adapter transfer and PEFT rank changes (M1B)

| Field | Content |
|-------|---------|
| **Decision** | Report tensor modes (`exact_tensor_transfer` / `zero_padding` / `truncation`) separately from effective-update preservation (`s*B@A`). Never claim preservation from shape checks alone; include source/target ranks and scalings. Named source schema checks detect equal-shaped reordered tensors; Flower positional NDArrays transfers are labelled `unverified_positional`. PEFT `update_layer` **replaces** adapter modules. On adaptation failure, fail the federated round. Do **not** introduce silent scaling compensation; `padded_factor_avg` mathematics unchanged. |
| **Reason** | First M1B checkpoint over-claimed `preserves_full_update` from shapes and lacked name/schema guards. |
| **Original behaviour** | Best-effort truncate/pad in `set_parameters`; `modify_lora_layers` used a pre-0.22-style `update_layer` call and swallowed failures as `False`. |
| **Evidence** | Tiny deterministic nonzero A/B `s*B@A` tests; reorder schema rejection; truncation/zero-pad preservation negatives. |
| **Unresolved** | Whether corrected experiments should re-init or warm-start after rank changes under a named policy. |

## D13 — Verified Flower parameter exchange and global adapter interpretation (M1C)

| Field | Content |
|-------|---------|
| **Decision** | Carry ordered PEFT parameter names and authoritative source rank/scaling snapshots through Flower Config/metrics (`adapter_param_names_json`, `adapter_snapshot_json`). Validate metadata against NDArrays before load or aggregate; reject equal-shaped reordered tensors and incompatible metadata. Legacy positional mode is **opt-in only** (`allow-unverified-positional`). After `padded_factor_avg`, the server/global adapter’s ranks and scalings are those of the global PEFT model; client source scalings are recorded for provenance and are **not** merged into one invented scale. Exchange metadata does **not** change padded-factor mathematics. `evaluate_global_adapter` may claim `global_aggregated_adapter` only when the transfer report justifies it; otherwise label projection or reject. |
| **Reason** | M1B helpers existed but the Flower wire path still used unverified positional loads; global eval could over-claim after projection. |
| **Evidence** | Helper suite **76 passed**; `tests/test_m1c_integrated_wire.py`; SuperLink smoke **exit 0** (3 clients × 2 rounds, `named_schema_verified`, explicit `final_test`) on Win+Py3.13 CPU. Ray simulation unavailable on this host. |
| **Unresolved** | Bit-identical smoke on a Ray-capable `local-simulation` host; production wiring of held-out global eval corpora. |

## D14 — TrainingArguments compatibility (M1C)

| Field | Content |
|-------|---------|
| **Decision** | Build `TrainingArguments` by probing the installed transformers signature. Prefer `eval_strategy`; map legacy `group_by_length` to `train_sampling_strategy='group_by_length'` when present; omit unsupported kwargs. |
| **Reason** | transformers **5.26.0** removed `group_by_length` as a direct kwarg; smoke exposed the incompatibility. |
| **Evidence** | Integrated wire test + SuperLink smoke on transformers 5.26.0. |

## D15 — Milestone IDs vs corrected experiment design

| Field | Content |
|-------|---------|
| **Decision** | Standard IDs: **M1A** = runtime foundations; **M1B** = evaluation and adapter-transfer helpers; **M1C** = integrated CPU smoke and verified exchange. The planning track formerly abbreviated **“M1-C”** is named **corrected experiment design** and must not be described as implemented by M1C. |
| **Reason** | Avoid documentation collision between the smoke milestone and later paper-continuation design work. |

## D16 — Traditional rank-type labels vs actual ranks (M1C)

| Field | Content |
|-------|---------|
| **Decision** | `current_rank_type` may be `Homo`, a named `Type_*` from `LORA_RANK_TYPES`, or `Unknown`. `Unknown` is **not** a rank-policy category — it means no named bucket matched. Homogeneous null per-client configs are labelled `Homo`. Always prefer `actual_lora_rank_config_json` (installed PEFT ranks) when verifying what ran. |
| **Reason** | The tiny-model M1C smoke reported `{"Unknown": 3}` under homo+null configs; readers need the real r/α/modules, not an invented Type_*. |
| **Evidence** | Smoke used `distribution=homo`, `peft_lora_r=4`, `peft_lora_alpha=8`, targets `q_proj,v_proj` (see `docs/plan/m1c-smoke-evidence.md`). |

## D17 — M1C acceptance scope (CPU infrastructure only)

| Field | Content |
|-------|---------|
| **Decision** | Accept M1C at reviewed tip `837e60039679f7e8218074e2bf8e5d6885b1ac9d` for **demonstrated homogeneous tiny-model CPU SuperLink deployment and verified named exchange only**. Do not treat that acceptance as GPU readiness, foundation-model validation, heterogeneous/adaptive-rank evidence, or paper-result reproduction. |
| **Reason** | Explicit review instruction supersedes older “pending review” wording (D7b). Smoke evidence used `carbon-aware-enabled=false`, `distribution=homo`, and `model.backend=tiny_local`. |
| **Evidence** | `docs/plan/m1c-smoke-evidence.md`; helper suite + SuperLink exit 0 on Win+Py3.13 CPU. |
| **Unresolved** | Heterogeneous/adaptive-rank deployment smoke still required before foundation-model experiments (M2A gate). |

## D18 — Rank–energy premise (M2A)

| Field | Content |
|-------|---------|
| **Decision** | Treat “lower LoRA rank saves energy to a common quality target” as a **testable premise**, not an assumption. Calibration uses original numeric rank patterns (all-8, all-32, attention-32/MLP-128, all-128) on one verified foundation-model revision with identical data, **actual** token/step budget (no early-stop unequal work), effective batch, precision, and target modules. Primary arm keeps **constant α** (original; α/r changes); constant-scaling is a **separate** sensitivity. Report fixed-work quality-versus-energy **and** quality-target cumulative energy (state whether repeated validation cost is included; always keep train vs eval energy separate). Label GPU-board, RAPL-domain, and whole-node energy separately; RAPL is not whole-node without coverage proof. Synchronise CUDA at window boundaries; declare sampling-gap and missing-sample policy. Do not attribute per-client energy from concurrent shared-GPU measurements without a validated allocation method. |
| **Reason** | Integrated-paper evaluation must not collapse quality, carbon, and delay into an unverified rank→energy shortcut. |
| **Evidence** | Protocol: `docs/plan/m2a-rank-energy-protocol.md`. Patterns from `LORA_RANK_TYPES` / `api/api_client_integration.py`. |
| **Unresolved** | Actual calibration measurements require an authorised GPU host after preflight; not claimed by M2A docs. |

## D19 — Source manifest honesty (M2A)

| Field | Content |
|-------|---------|
| **Decision** | Record required dataset task IDs, splits, hashes, model revision, trace regions, time coverage, units, and usage restrictions in human docs **and** a machine-readable manifest supplied explicitly to preflight. Validate local config/tokenizer/weight shards (including index-referenced shards) and dataset/trace checksums against that manifest. Do **not** infer model readiness from a name in a file path. Do **not** download or silently substitute missing research data in M2A. Keep Max source/assets and original Jiang experiment assets explicitly missing. |
| **Reason** | Silent substitution or path-heuristic “detection” would falsify reproduction and readiness claims. |
| **Evidence** | `docs/plan/m2a-source-manifest.md`; `docs/plan/m2a-manifest.example.json`; `flowertune_flexlora/m2a_manifest.py`. |

## D20 — Heterogeneous / adaptive smoke gate before FM runs (M2A)

| Field | Content |
|-------|---------|
| **Decision** | Before foundation-model experiments, require a small three-client tiny-model deployment that demonstrates (1) simultaneous heterogeneous ranks, (2) at least one observed installed rank change for the same client across rounds under deterministic synthetic CI, (3) named-schema-verified exchange in both directions, (4) correctly labelled projection vs exact transfer, and (5) all-client participation with zero failures. M1C does **not** satisfy this gate. |
| **Reason** | Homogeneous smoke left adaptive carbon-aware rank changes and hetero exchange unproven in a live Flower deployment. |
| **Evidence** | Specified in `docs/plan/m2a-experiment-matrix.md`; helper-level hetero/adaptive tests exist but are not a deployment substitute. |

## D21 — Corrected research matrix vs historical tracks (M2A)

| Field | Content |
|-------|---------|
| **Decision** | Map integrated-paper questions to four comparison axes: rank–energy calibration; relative vs fixed-threshold allocation; no deferral vs predictive deferral; quality–carbon–delay trade-offs. Include fixed-threshold/no-deferral controls. Distinguish capacity controls: **Type A** frozen carbon-aware schedule replay (not carbon-independent) vs **Type B** carbon-independent capacity matching (e.g. predefined permutation of rank slots). Require Type B for the carbon-independence contrast; never label Type A as carbon-blind. Require pre-evaluation threshold fitting, causal forecasts, multiple trace anchors, and repeated training runs. Keep **historical reproduction** (M1-R / M1-T) separate from **corrected experiments**. Do **not** implement the missing thesis extension in M2A. |
| **Reason** | Avoid collapsing Jiang reactive and Max thesis lineages into one unlabelled “reproduction,” and avoid coding deferral from the PDF under a fidelity claim. |
| **Evidence** | `docs/plan/m2a-experiment-matrix.md` §E.1.1; three-track plan in `docs/plan/m1-source-recovery-and-revised-plan.md`; D8. |

## D22 — Preflight readiness profiles (M2A correction)

| Field | Content |
|-------|---------|
| **Decision** | Separate readiness into `diagnostic`, `single_client_fixed_work_calibration`, `measured_gpu_energy`, and `federated_carbon_policy`. Report unmet and waived checks explicitly. Allow-missing/waive flags **never** set `ready_for_fm_calibration=True` when required evidence is missing. Single-client calibration/energy profiles do **not** require regional carbon traces unless accounting uses CI; federated carbon-policy profile does. |
| **Reason** | First M2A preflight conflated diagnostics with calibration readiness and hard-coded `immutable_revision_recorded=False` / path heuristics. |
| **Evidence** | Correction `a04af0494af5b78b773488045f7b6cfd52327ff8`; `scripts/preflight_m2a.py`; `tests/test_m2a_preflight.py` (**20 passed** on helper-test stack). |

## D23 — Device-consistent telemetry (M2A correction)

| Field | Content |
|-------|---------|
| **Decision** | Require an explicit execution device (`cuda:N`). Map Torch logical devices to physical telemetry devices by UUID or verified `CUDA_VISIBLE_DEVICES` remapping. Evaluate VRAM (advisory) and finite nonnegative board power on that same device. Report MIG/shared/unknown mappings without claiming readiness. Advisory VRAM pass does not prove workload fit or kernel success. |
| **Reason** | Board energy and memory must not be read from an unmapped or different GPU than the one executing the workload. |
| **Evidence** | `map_torch_to_physical` + profile checks in `scripts/preflight_m2a.py`; unit tests for UUID mismatch and CVD mapping. |

## D24 — Fail-closed manifest clients/traces/revisions (M2A correction)

| Field | Content |
|-------|---------|
| **Decision** | Selected run/profile declares `expected_client_ids` and `required_splits`. Validate all required clients/splits; reject duplicates, empty split maps, and missing required splits. Calibration profiles require `training`+`eval` only (not `test` unless declared). Trace checks use timezone-aware UTC via `api.trace_validation.validate_carbon_dataframe`: complete hourly bins, duplicates, invalid timestamps, finite nonnegative intensities, supported units, required coverage bounds, region match, and optional forecast lookback — no imputation. Immutable revisions must be 40-char hex commit ids or verified `content_addressed_local_snapshot`; reject placeholders and mutable branch/tag names. Local hashes verify bytes only, not upstream commit binding. |
| **Reason** | Prior M2A validation accepted incomplete datasets, stringy “any row in interval” coverage, and placeholder revisions. |
| **Evidence** | Checkpoint `62abcbb1033abea2a7778d5a007541354f741c0b`; `flowertune_flexlora/m2a_manifest.py`; `tests/test_m2a_preflight.py` (**32 passed**); full lightweight suite **109 passed**. |
