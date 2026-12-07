"""M1B evaluation regression tests (tiny local model; no FM downloads)."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch
from flwr.common import serde

from flowertune_flexlora.evaluation import (
    GENERATION_ROUGE_KEY,
    LEGACY_IGNORE_REPLACEMENT_TOKEN_ID,
    METRIC_SCOPE_CLIENT_PROJECTION,
    METRIC_SCOPE_GLOBAL_ADAPTER,
    METRIC_SCOPE_LOCAL_PRE_AGG,
    TEACHER_FORCED_LEGACY_1829_KEY,
    TEACHER_FORCED_PAD_REPLACEMENT_KEY,
    GenerationEvalConfig,
    GenerationExample,
    build_prompt_only_text,
    compute_teacher_forced_argmax_rouge,
    evaluate_generation_rouge,
    evaluate_global_adapter,
    examples_from_instruction_records,
    flower_safe_metrics,
    generate_continuations,
    resolve_eval_split,
    resolve_model_scope,
    slice_continuation_token_ids,
    temporary_eval_mode,
    temporary_torch_rng,
    weighted_metric_average,
)
from tests.tiny_causal import build_tiny_causal_lora
from utils.prompter import Prompter


def test_continuation_slice_uses_padded_input_width_not_unpadded_lengths():
    # Left-padded batch: common encoded width is 5; unpadded lengths differ.
    full = torch.tensor(
        [
            [0, 0, 10, 11, 12, 20, 21],  # unpadded prompt len 3
            [0, 13, 14, 15, 16, 22, 23],  # unpadded prompt len 4
        ]
    )
    input_seq_len = 5
    cont = slice_continuation_token_ids(full, input_seq_len)
    assert cont[0] == [20, 21]
    assert cont[1] == [22, 23]
    # Using unpadded lengths would leave input tokens in continuations:
    bad0 = full[0, 3:].tolist()
    assert 12 in bad0  # input token would leak if sliced at unpadded length


def test_production_generate_unequal_left_padded_prompts_no_input_in_continuation():
    model, tok = build_tiny_causal_lora(rank=2, alpha=4, seed=11)
    model.add_module("test_drop", torch.nn.Dropout(0.5))
    model.train()
    prompts = ["say hello", "say foo bar baz"]
    tok.padding_side = "left"
    encoded = tok(prompts, return_tensors="pt", padding=True)
    input_seq_len = int(encoded["input_ids"].shape[1])
    unpadded = encoded["attention_mask"].sum(dim=1).tolist()
    assert unpadded[0] != unpadded[1]

    texts, cont_ids, meta = generate_continuations(
        model,
        tok,
        prompts,
        GenerationEvalConfig(max_new_tokens=3, seed=11),
    )
    assert meta["input_seq_len"] == input_seq_len
    assert meta["unpadded_prompt_lengths"] == unpadded

    # Reconstruct generate output and prove padded-width slice excludes input tokens.
    with torch.inference_mode():
        model.eval()
        out = model.generate(
            **{k: v for k, v in encoded.items()},
            max_new_tokens=3,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )
    model.train()
    shorter = 0 if unpadded[0] < unpadded[1] else 1
    cont = cont_ids[shorter]
    correct = out[shorter, input_seq_len:].tolist()
    wrong = out[shorter, int(unpadded[shorter]) :].tolist()
    assert cont == correct
    assert wrong != correct
    remaining_input = encoded["input_ids"][shorter, int(unpadded[shorter]) :].tolist()
    assert remaining_input  # padded prefix residual exists for the shorter prompt
    assert wrong[: len(remaining_input)] == remaining_input
    assert cont[: len(remaining_input)] != remaining_input
    assert model.training is True


def test_reference_separation_is_structural_not_substring():
    prompter = Prompter("alpaca")
    # Legitimate case: answer text also appears in the instruction.
    records = [
        {
            "instruction": "Choose label: positive or negative. Answer positive",
            "input": "movie was positive overall",
            "output": "positive",
        }
    ]
    examples = examples_from_instruction_records(records, prompter=prompter)
    assert "positive" in examples[0].prompt  # overlap allowed
    assert examples[0].reference == "positive"

    prompt_a = build_prompt_only_text(
        records[0]["instruction"], records[0]["input"], prompter=prompter
    )
    prompt_b = build_prompt_only_text(
        records[0]["instruction"], records[0]["input"], prompter=prompter
    )
    # Changing reference must not change generation inputs.
    other_ref = "negative"
    assert prompt_a == prompt_b
    examples2 = examples_from_instruction_records(
        [{**records[0], "output": other_ref}],
        prompter=prompter,
    )
    assert examples2[0].prompt == examples[0].prompt
    assert examples2[0].reference == other_ref


def test_eval_mode_and_rng_restored_with_dropout():
    model, tok = build_tiny_causal_lora(rank=2, alpha=4, seed=3)
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.7
    model.train()
    assert model.training is True
    before = torch.get_rng_state()
    with temporary_eval_mode(model):
        assert model.training is False
    assert model.training is True
    with temporary_torch_rng(123):
        torch.randn(2)
    after = torch.get_rng_state()
    assert torch.equal(before, after)

    # Production helper restores both eval mode and RNG.
    model.train()
    state_before = torch.get_rng_state()
    generate_continuations(
        model,
        tok,
        ["say hello"],
        GenerationEvalConfig(max_new_tokens=2, seed=99),
    )
    assert model.training is True
    assert torch.equal(state_before, torch.get_rng_state())


def test_flower_metrics_serialization_path():
    metrics = flower_safe_metrics(
        {
            "generation_rougeL": 0.5,
            "eval_num_examples": 2,
            "generation_config_json": GenerationEvalConfig(max_new_tokens=4).to_json(),
            "rank_updated": True,
            "nested": {"a": 1},
        }
    )
    # Must survive Flower metrics_to_proto / metrics_from_proto.
    proto = serde.metrics_to_proto(metrics)
    restored = serde.metrics_from_proto(proto)
    assert restored["generation_rougeL"] == pytest.approx(0.5)
    assert restored["eval_num_examples"] == 2
    assert isinstance(restored["generation_config_json"], str)
    cfg = json.loads(restored["generation_config_json"])
    assert cfg["max_new_tokens"] == 4
    assert "nested" not in restored or "nested_json" in restored
    assert isinstance(restored.get("nested_json", "{}"), str)


def test_resolve_eval_split_requires_explicit_final_test():
    assert resolve_eval_split({}) == "validation"
    assert resolve_eval_split({"current_round": 3}) == "validation"
    assert resolve_eval_split({"final_test": True}) == "test"
    assert resolve_eval_split({"evaluate_on_test": "true"}) == "test"
    assert resolve_eval_split({"eval_split": "test"}) == "test"
    assert resolve_eval_split({"eval_split": "validation"}) == "validation"


def test_resolve_model_scope_for_projection():
    assert (
        resolve_model_scope(loaded_global_parameters=False)
        == METRIC_SCOPE_LOCAL_PRE_AGG
    )
    assert (
        resolve_model_scope(
            loaded_global_parameters=True,
            transfer_report={
                "modes": {"x": "truncation"},
                "effective_update_preservation": "effective_update_not_preserved",
            },
        )
        == METRIC_SCOPE_CLIENT_PROJECTION
    )
    assert (
        resolve_model_scope(
            loaded_global_parameters=True,
            transfer_report={
                "modes": {"x": "exact_tensor_transfer"},
                "effective_update_preservation": "effective_update_preserved",
            },
        )
        == METRIC_SCOPE_GLOBAL_ADAPTER
    )


def test_generation_and_teacher_forced_variants_named():
    model, tok = build_tiny_causal_lora(rank=2, alpha=4, seed=1)
    examples = examples_from_instruction_records(
        [{"instruction": "say hello", "input": "", "output": "hello world"}],
        prompter=Prompter("alpaca"),
    )
    report = evaluate_generation_rouge(
        model,
        tok,
        examples,
        GenerationEvalConfig(max_new_tokens=4, seed=1),
        scope=METRIC_SCOPE_LOCAL_PRE_AGG,
        split="validation",
    )
    assert GENERATION_ROUGE_KEY in report.metrics
    assert TEACHER_FORCED_LEGACY_1829_KEY not in report.metrics

    logits = np.zeros((1, 2, len(tok)), dtype=np.float32)
    labels = np.array([[1, -100]], dtype=np.int64)
    logits[0, 0, 1] = 10.0
    logits[0, 1, 0] = 10.0
    legacy_key, _ = compute_teacher_forced_argmax_rouge(
        tok, logits, labels, variant="legacy_1829"
    )
    pad_key, _ = compute_teacher_forced_argmax_rouge(
        tok, logits, labels, variant="pad_replacement"
    )
    assert legacy_key == TEACHER_FORCED_LEGACY_1829_KEY
    assert pad_key == TEACHER_FORCED_PAD_REPLACEMENT_KEY
    assert LEGACY_IGNORE_REPLACEMENT_TOKEN_ID == 1829


def test_global_adapter_eval_path_labelled():
    model, tok = build_tiny_causal_lora(rank=2, alpha=4, seed=2)
    metrics = evaluate_global_adapter(
        model,
        tok,
        [GenerationExample(prompt="### Response:\n", reference="hello world")],
        generation_config=GenerationEvalConfig(max_new_tokens=3, seed=2),
        adapter_rank_config={"q_proj": 2, "v_proj": 2},
        held_out_split_label="held_out",
    )
    assert metrics["eval_scope"] == METRIC_SCOPE_GLOBAL_ADAPTER
    assert metrics["global_adapter_evaluation"] is True
    assert isinstance(metrics["generation_config_json"], str)


def test_weighted_metric_average_skips_missing_and_uses_eval_counts():
    entries = [
        (100, {"generation_rougeL": 0.5, "eval_num_examples": 2}),
        (100, {"eval_num_examples": 8}),
        (100, {"generation_rougeL": 0.8, "eval_num_examples": 8}),
    ]
    out = weighted_metric_average(entries, metric_keys=["generation_rougeL"])
    assert out["generation_rougeL"] == pytest.approx(0.74)
