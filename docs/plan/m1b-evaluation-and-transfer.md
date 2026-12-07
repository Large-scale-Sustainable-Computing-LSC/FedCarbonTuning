# M1B — Trustworthy evaluation and adapter-transfer validation

**Branch:** `fix/m1b-evaluation-and-transfer`  
**Starts from:** M1A correction checkpoint `cfe2e4ea56a0c8a796bc97321240c91d0ff72d75`  
**Status:** Correction checkpoint after first review (not milestone acceptance)  
**First checkpoint:** `45f2130d7b8129d10b26135e03fc3ca0830a5437`

## Scope

1. Prompt-only generation evaluation (references held out; continuation-only decode/score)
2. Validation vs test split discipline; explicit local vs global metric labelling
3. Explicit global aggregated-adapter evaluation path
4. Parameter transfer / rank-change semantics with fail-on-adapt
5. Lightweight production-path tests on a tiny locally constructed causal model

## Non-goals

- Forecasting, deferral, thesis virtual-time scheduler
- Thesis reproduction claims
- Foundation-model downloads in unit tests
- Historical Jiang asset recovery / full Flower simulation / GPU paper runs
- Merging to `main`

## Design notes

| Topic | Decision |
|-------|----------|
| Historical argmax ROUGE | Kept as `teacher_forced_argmax_rougeL` only; not reinterpreted as generation ROUGE |
| Generation ROUGE | `generation_rougeL` via `model.generate` with explicit `GenerationEvalConfig` |
| Early stopping signal | Averaged **local pre-aggregation validation** generation ROUGE |
| Global scores | Only via `evaluate_global_adapter` on a supplied held-out set + documented rank config |
| Metric aggregation | Skip missing keys; weight by `eval_num_examples` / train counts as relevant |
| PEFT `update_layer` | **Replaces** adapter modules; prior weights not preserved |
| Rank truncation | Copies `min(rank)` factors only; does **not** preserve the full update |
| Adaptation failure | Fail the federated round; do not report an unapplied rank |

Relative-rank policy and `padded_factor_avg` mathematics are unchanged.
