"""M1B generation-evaluation tests (tiny local model; no FM downloads)."""

from __future__ import annotations

import numpy as np
import pytest

from flowertune_flexlora.evaluation import (
    GENERATION_ROUGE_KEY,
    METRIC_SCOPE_GLOBAL_ADAPTER,
    METRIC_SCOPE_LOCAL_PRE_AGG,
    TEACHER_FORCED_ROUGE_KEY,
    EvaluationError,
    GenerationEvalConfig,
    GenerationExample,
    assert_reference_not_in_prompt,
    compute_teacher_forced_argmax_rouge,
    evaluate_generation_rouge,
    evaluate_global_adapter,
    examples_from_instruction_records,
    generate_continuations,
    slice_continuation_token_ids,
    weighted_metric_average,
)
from tests.tiny_causal import build_tiny_causal_lora
from utils.prompter import Prompter


def test_reference_leakage_rejected():
    with pytest.raises(EvaluationError, match="leaked"):
        assert_reference_not_in_prompt("prompt with secret answer inside", "secret answer")


def test_prompt_only_examples_exclude_reference():
    prompter = Prompter("alpaca")
    records = [
        {"instruction": "say hello", "input": "", "output": "hello world secret"},
    ]
    examples = examples_from_instruction_records(records, prompter=prompter)
    assert "hello world secret" not in examples[0].prompt
    assert examples[0].reference == "hello world secret"


def test_continuation_slicing_and_padding():
    import torch

    # After generate(), sequences are [prompt tokens | new tokens].
    full = torch.tensor(
        [
            [0, 0, 0, 10, 11, 20, 21],
            [0, 0, 12, 13, 14, 22, 23],
        ]
    )
    cont = slice_continuation_token_ids(full, [5, 5])
    assert cont[0] == [20, 21]
    assert cont[1] == [22, 23]


def test_generation_eval_and_teacher_forced_are_distinctly_named():
    model, tok = build_tiny_causal_lora(rank=2, alpha=4, seed=1)
    prompter = Prompter("alpaca")
    examples = examples_from_instruction_records(
        [
            {"instruction": "say hello", "input": "", "output": "hello world"},
            {"instruction": "say foo", "input": "bar", "output": "foo bar"},
        ],
        prompter=prompter,
    )
    cfg = GenerationEvalConfig(max_new_tokens=4, do_sample=False, seed=1)
    report = evaluate_generation_rouge(
        model,
        tok,
        examples,
        cfg,
        scope=METRIC_SCOPE_LOCAL_PRE_AGG,
        split="validation",
        adapter_rank_config={"q_proj": 2, "v_proj": 2},
    )
    assert GENERATION_ROUGE_KEY in report.metrics
    assert TEACHER_FORCED_ROUGE_KEY not in report.metrics
    assert report.scope == METRIC_SCOPE_LOCAL_PRE_AGG
    assert report.generation_config["max_new_tokens"] == 4

    # Teacher-forced path remains separately callable / named.
    logits = np.zeros((2, 3, len(tok)), dtype=np.float32)
    labels = np.array([[1, 2, 3], [2, 3, -100]], dtype=np.int64)
    for b in range(2):
        for t in range(3):
            logits[b, t, labels[b, t] if labels[b, t] != -100 else 0] = 10.0
    tf = compute_teacher_forced_argmax_rouge(tok, logits, labels)
    assert isinstance(tf, float)


def test_global_adapter_eval_path_labelled():
    model, tok = build_tiny_causal_lora(rank=2, alpha=4, seed=2)
    examples = [
        GenerationExample(prompt="### Response:\n", reference="hello world"),
    ]
    metrics = evaluate_global_adapter(
        model,
        tok,
        examples,
        generation_config=GenerationEvalConfig(max_new_tokens=3, seed=2),
        adapter_rank_config={"q_proj": 2, "v_proj": 2},
        held_out_split_label="held_out",
    )
    assert metrics["eval_scope"] == METRIC_SCOPE_GLOBAL_ADAPTER
    assert metrics["global_adapter_evaluation"] is True
    assert GENERATION_ROUGE_KEY in metrics
    assert "not averaged local pre-aggregation metrics" in metrics["note"]


def test_weighted_metric_average_skips_missing_and_uses_eval_counts():
    entries = [
        (100, {"generation_rougeL": 0.5, "eval_num_examples": 2}),
        (100, {"eval_num_examples": 8}),  # missing generation metric
        (100, {"generation_rougeL": 0.8, "eval_num_examples": 8}),
    ]
    out = weighted_metric_average(entries, metric_keys=["generation_rougeL"])
    # Only clients 0 and 2: (0.5*2 + 0.8*8) / 10 = 0.74
    assert out["generation_rougeL"] == pytest.approx(0.74)
    assert "train_loss" not in out


def test_generate_continuations_uses_prompt_only_inputs():
    model, tok = build_tiny_causal_lora(rank=2, alpha=4, seed=3)
    texts, cont_ids, prompt_lens = generate_continuations(
        model,
        tok,
        ["say hello", "say foo"],
        GenerationEvalConfig(max_new_tokens=2, seed=3),
    )
    assert len(texts) == 2
    assert len(cont_ids) == 2
    assert all(len(c) <= 2 for c in cont_ids)
    assert all(p > 0 for p in prompt_lens)
