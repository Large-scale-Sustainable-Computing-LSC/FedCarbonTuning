"""Trustworthy evaluation helpers for M1B.

Two metric families are kept distinct:

- ``teacher_forced_argmax_rougeL`` — recovered historical path (argmax over
  teacher-forced logits). Do not reinterpret those scores as generation ROUGE.
- ``generation_rougeL`` — prompt-only ``model.generate`` with references held
  out of the generation input; only continuation tokens are decoded/scored.

Metric labels must state whether scores describe local pre-aggregation models
or the aggregated global adapter.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch


METRIC_SCOPE_LOCAL_PRE_AGG = "local_pre_aggregation"
METRIC_SCOPE_GLOBAL_ADAPTER = "global_aggregated_adapter"

TEACHER_FORCED_ROUGE_KEY = "teacher_forced_argmax_rougeL"
GENERATION_ROUGE_KEY = "generation_rougeL"


class EvaluationError(ValueError):
    """Raised when evaluation inputs or protocol are invalid."""


@dataclass(frozen=True)
class GenerationEvalConfig:
    """Explicit, reproducible generation settings."""

    max_new_tokens: int = 64
    do_sample: bool = False
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 0
    num_beams: int = 1
    repetition_penalty: float = 1.0
    pad_token_id: Optional[int] = None
    eos_token_id: Optional[int] = None
    seed: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def generate_kwargs(self, tokenizer) -> Dict[str, Any]:
        pad_id = self.pad_token_id
        if pad_id is None:
            pad_id = getattr(tokenizer, "pad_token_id", None)
            if pad_id is None:
                pad_id = getattr(tokenizer, "eos_token_id", None)
        eos_id = self.eos_token_id
        if eos_id is None:
            eos_id = getattr(tokenizer, "eos_token_id", None)

        kwargs: Dict[str, Any] = {
            "max_new_tokens": int(self.max_new_tokens),
            "do_sample": bool(self.do_sample),
            "num_beams": int(self.num_beams),
            "repetition_penalty": float(self.repetition_penalty),
            "pad_token_id": pad_id,
            "eos_token_id": eos_id,
        }
        if self.do_sample:
            kwargs["temperature"] = float(self.temperature)
            kwargs["top_p"] = float(self.top_p)
            if self.top_k and self.top_k > 0:
                kwargs["top_k"] = int(self.top_k)
        return kwargs


@dataclass
class GenerationExample:
    """Prompt/reference pair with the reference kept out of generation inputs."""

    prompt: str
    reference: str
    example_id: Optional[str] = None


@dataclass
class EvaluationReport:
    """Structured evaluation result with explicit scope labelling."""

    metrics: Dict[str, float]
    num_examples: int
    scope: str
    split: str
    metric_family: str
    generation_config: Optional[Dict[str, Any]] = None
    adapter_rank_config: Optional[Dict[str, int]] = None
    notes: List[str] = field(default_factory=list)

    def as_metrics_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            **self.metrics,
            "eval_num_examples": int(self.num_examples),
            "eval_scope": self.scope,
            "eval_split": self.split,
            "eval_metric_family": self.metric_family,
        }
        if self.generation_config is not None:
            out["generation_config"] = dict(self.generation_config)
        if self.adapter_rank_config is not None:
            out["eval_adapter_rank_config"] = dict(self.adapter_rank_config)
        if self.notes:
            out["eval_notes"] = list(self.notes)
        return out


def build_prompt_only_text(
    instruction: str,
    input_text: str = "",
    *,
    prompter,
) -> str:
    """Build generation prompt without the reference answer."""
    return prompter.generate_prompt(instruction, input_text or None, label=None)


def assert_reference_not_in_prompt(prompt: str, reference: str) -> None:
    """Fail if a non-empty reference appears inside the prompt string."""
    if reference and reference in prompt:
        raise EvaluationError(
            "Reference answer leaked into generation prompt; "
            "prompt-only generation forbids reference text in inputs"
        )


def examples_from_instruction_records(
    records: Sequence[Mapping[str, Any]],
    *,
    prompter,
) -> List[GenerationExample]:
    """Convert instruction/input/output records into prompt-only examples."""
    examples: List[GenerationExample] = []
    for idx, row in enumerate(records):
        instruction = str(row.get("instruction", ""))
        input_text = str(row.get("input", "") or "")
        reference = str(row.get("output", row.get("reference", "")))
        prompt = build_prompt_only_text(instruction, input_text, prompter=prompter)
        assert_reference_not_in_prompt(prompt, reference)
        examples.append(
            GenerationExample(
                prompt=prompt,
                reference=reference,
                example_id=str(row.get("id", idx)),
            )
        )
    return examples


def slice_continuation_token_ids(
    full_sequences: torch.Tensor,
    prompt_lengths: Sequence[int],
) -> List[List[int]]:
    """Keep only newly generated tokens after each prompt."""
    if full_sequences.dim() != 2:
        raise EvaluationError("Expected generate() output shape [batch, seq]")
    if len(prompt_lengths) != full_sequences.shape[0]:
        raise EvaluationError("prompt_lengths must match batch size")

    continuations: List[List[int]] = []
    for row, prompt_len in zip(full_sequences.tolist(), prompt_lengths):
        if prompt_len < 0 or prompt_len > len(row):
            raise EvaluationError(f"Invalid prompt length {prompt_len} for sequence length {len(row)}")
        continuations.append(row[prompt_len:])
    return continuations


def decode_continuations(
    tokenizer,
    continuation_ids: Sequence[Sequence[int]],
    *,
    skip_special_tokens: bool = True,
) -> List[str]:
    return [
        tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)
        for ids in continuation_ids
    ]


def _load_rouge():
    import evaluate

    try:
        return evaluate.load("./evaluate/metrics/rouge/rouge.py")
    except (FileNotFoundError, ImportError, OSError):
        return evaluate.load("rouge")


def compute_rouge_l(predictions: Sequence[str], references: Sequence[str]) -> float:
    if len(predictions) != len(references):
        raise EvaluationError("predictions/references length mismatch")
    if not predictions:
        raise EvaluationError("ROUGE requires at least one example")
    rouge = _load_rouge()
    out = rouge.compute(
        predictions=list(predictions),
        references=list(references),
        use_aggregator=True,
        rouge_types=["rougeL"],
    )
    return float(out["rougeL"])


def teacher_forced_argmax_predictions(
    predictions: np.ndarray,
    label_ids: np.ndarray,
    *,
    ignore_label_id: int = -100,
    replacement_token_id: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Recovered teacher-forced argmax path (historical metric only).

    Replaces ignored labels with ``replacement_token_id`` before decode, matching
    the recovered behaviour of substituting a constant for ``-100``. The constant
    is explicit here (default pad/0) rather than the opaque historical ``1829``.
    """
    labels = np.array(label_ids, copy=True)
    labels[labels == ignore_label_id] = replacement_token_id
    pred_ids = np.argmax(predictions, axis=-1)
    return pred_ids, labels


def compute_teacher_forced_argmax_rouge(
    tokenizer,
    predictions: np.ndarray,
    label_ids: np.ndarray,
    *,
    ignore_label_id: int = -100,
    replacement_token_id: Optional[int] = None,
) -> float:
    """Compute the recovered teacher-forced metric under its own name."""
    if replacement_token_id is None:
        replacement_token_id = getattr(tokenizer, "pad_token_id", 0) or 0
    pred_ids, labels = teacher_forced_argmax_predictions(
        predictions,
        label_ids,
        ignore_label_id=ignore_label_id,
        replacement_token_id=replacement_token_id,
    )
    pred_str = tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
    label_str = tokenizer.batch_decode(labels, skip_special_tokens=True)
    return compute_rouge_l(pred_str, label_str)


@torch.inference_mode()
def generate_continuations(
    model,
    tokenizer,
    prompts: Sequence[str],
    config: GenerationEvalConfig,
    *,
    device: Optional[torch.device] = None,
) -> Tuple[List[str], List[List[int]], List[int]]:
    """Generate continuations from prompt-only inputs."""
    if not prompts:
        raise EvaluationError("No prompts provided for generation")

    if device is None:
        device = next(model.parameters()).device

    if config.seed is not None:
        torch.manual_seed(int(config.seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(config.seed))

    # Left padding is required so prompt_lengths align with generate outputs.
    padding_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "left"
    try:
        encoded = tokenizer(
            list(prompts),
            return_tensors="pt",
            padding=True,
            truncation=True,
        )
        encoded = {k: v.to(device) for k, v in encoded.items()}
        attention = encoded["attention_mask"]
        prompt_lengths = attention.sum(dim=1).tolist()

        gen_kwargs = config.generate_kwargs(tokenizer)
        outputs = model.generate(**encoded, **gen_kwargs)
        continuation_ids = slice_continuation_token_ids(outputs, prompt_lengths)
        texts = decode_continuations(tokenizer, continuation_ids)
        return texts, continuation_ids, prompt_lengths
    finally:
        tokenizer.padding_side = padding_side


def evaluate_generation_rouge(
    model,
    tokenizer,
    examples: Sequence[GenerationExample],
    config: GenerationEvalConfig,
    *,
    scope: str,
    split: str,
    adapter_rank_config: Optional[Dict[str, int]] = None,
    device: Optional[torch.device] = None,
    batch_size: int = 2,
) -> EvaluationReport:
    """Prompt-only generation ROUGE-L with explicit scope/split labelling."""
    if scope not in {METRIC_SCOPE_LOCAL_PRE_AGG, METRIC_SCOPE_GLOBAL_ADAPTER}:
        raise EvaluationError(f"Unknown evaluation scope: {scope}")
    if split not in {"validation", "test", "held_out", "synthetic"}:
        raise EvaluationError(f"Unknown evaluation split label: {split}")
    if not examples:
        raise EvaluationError("Generation evaluation requires examples")

    for ex in examples:
        assert_reference_not_in_prompt(ex.prompt, ex.reference)

    predictions: List[str] = []
    references: List[str] = [ex.reference for ex in examples]
    prompts = [ex.prompt for ex in examples]

    for start in range(0, len(prompts), max(1, batch_size)):
        batch_prompts = prompts[start : start + batch_size]
        texts, _, _ = generate_continuations(
            model, tokenizer, batch_prompts, config, device=device
        )
        predictions.extend(texts)

    score = compute_rouge_l(predictions, references)
    notes = [
        "References were held out of generation inputs.",
        "Only continuation tokens after the prompt were decoded and scored.",
        f"Do not compare directly to historical {TEACHER_FORCED_ROUGE_KEY} scores.",
    ]
    return EvaluationReport(
        metrics={GENERATION_ROUGE_KEY: round(score, 4)},
        num_examples=len(examples),
        scope=scope,
        split=split,
        metric_family="generation",
        generation_config=config.to_dict(),
        adapter_rank_config=adapter_rank_config,
        notes=notes,
    )


def evaluate_global_adapter(
    model,
    tokenizer,
    examples: Sequence[GenerationExample],
    *,
    generation_config: Optional[GenerationEvalConfig] = None,
    adapter_rank_config: Optional[Dict[str, int]] = None,
    held_out_split_label: str = "held_out",
    parameters: Optional[Sequence] = None,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Explicit evaluation path for the aggregated global adapter.

    Callers must supply a held-out dataset and document the evaluation
    rank/configuration. Averaged local client scores must not be substituted.
    """
    if parameters is not None:
        from flowertune_flexlora.models import set_parameters

        set_parameters(model, parameters)
    if generation_config is None:
        generation_config = GenerationEvalConfig()
    if device is None:
        device = next(model.parameters()).device
    model.to(device)
    split = held_out_split_label if held_out_split_label in {
        "validation",
        "test",
        "held_out",
        "synthetic",
    } else "held_out"
    report = evaluate_generation_rouge(
        model,
        tokenizer,
        examples,
        generation_config,
        scope=METRIC_SCOPE_GLOBAL_ADAPTER,
        split=split,
        adapter_rank_config=adapter_rank_config,
        device=device,
    )
    metrics = report.as_metrics_dict()
    metrics["global_adapter_evaluation"] = True
    metrics["note"] = (
        "Scores describe the aggregated global adapter on the supplied held-out set; "
        "they are not averaged local pre-aggregation metrics."
    )
    return metrics


def weighted_metric_average(
    entries: Sequence[Tuple[int, Mapping[str, Any]]],
    metric_keys: Optional[Iterable[str]] = None,
    *,
    example_count_key: str = "eval_num_examples",
) -> Dict[str, float]:
    """Weight metrics by relevant evaluation counts; skip missing keys.

    Unlike treating absent metrics as zero, a metric is aggregated only over
    clients that reported it, using each client's evaluation sample count when
    available (falling back to the tuple's ``num_examples``).
    """
    if not entries:
        return {}

    if metric_keys is None:
        keys = set()
        for _, metrics in entries:
            for key, value in metrics.items():
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    if key in {
                        "client_id",
                        "eval_num_examples",
                        "val_num_examples",
                        "test_num_examples",
                        "train_num_examples",
                    }:
                        continue
                    keys.add(key)
        metric_keys = sorted(keys)

    aggregated: Dict[str, float] = {}
    for key in metric_keys:
        weighted_sum = 0.0
        weight_total = 0
        for num_examples, metrics in entries:
            if key not in metrics:
                continue
            value = metrics[key]
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                continue
            count = metrics.get(example_count_key, num_examples)
            try:
                count_i = int(count)
            except (TypeError, ValueError):
                count_i = int(num_examples)
            if count_i <= 0:
                continue
            weighted_sum += float(value) * count_i
            weight_total += count_i
        if weight_total > 0:
            aggregated[key] = weighted_sum / weight_total
    return aggregated
