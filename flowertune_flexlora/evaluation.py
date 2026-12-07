"""Trustworthy evaluation helpers for M1B.

Two metric families are kept distinct:

- ``teacher_forced_argmax_rougeL`` — recovered historical path (argmax over
  teacher-forced logits). Do not reinterpret those scores as generation ROUGE.
- ``generation_rougeL`` — prompt-only ``model.generate``; references are held
  out structurally (prompt builder never consumes output/reference fields).

Metric labels must state model scope accurately. A client-rank projection of a
global adapter is neither a local pre-aggregation model nor necessarily the
full global adapter.
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch


METRIC_SCOPE_LOCAL_PRE_AGG = "local_pre_aggregation"
METRIC_SCOPE_GLOBAL_ADAPTER = "global_aggregated_adapter"
METRIC_SCOPE_CLIENT_PROJECTION = "client_rank_projection_of_global_adapter"

TEACHER_FORCED_ROUGE_KEY = "teacher_forced_argmax_rougeL"
TEACHER_FORCED_LEGACY_1829_KEY = "teacher_forced_argmax_rougeL_legacy_1829"
TEACHER_FORCED_PAD_REPLACEMENT_KEY = "teacher_forced_argmax_rougeL_pad_replacement"
GENERATION_ROUGE_KEY = "generation_rougeL"

# Recovered historical ignore-label replacement used in the original code path.
LEGACY_IGNORE_REPLACEMENT_TOKEN_ID = 1829

FINAL_TEST_CONFIG_KEYS = ("final_test", "evaluate_on_test", "eval_split")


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

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True)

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
    """Prompt/reference pair; reference is never fed to the prompt builder."""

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
    transfer_semantics: Optional[str] = None

    def as_metrics_dict(self, *, flower_safe: bool = False) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            **self.metrics,
            "eval_num_examples": int(self.num_examples),
            "eval_scope": self.scope,
            "eval_split": self.split,
            "eval_metric_family": self.metric_family,
        }
        if self.generation_config is not None:
            if flower_safe:
                out["generation_config_json"] = json.dumps(
                    self.generation_config, sort_keys=True
                )
            else:
                out["generation_config"] = dict(self.generation_config)
                out["generation_config_json"] = json.dumps(
                    self.generation_config, sort_keys=True
                )
        if self.adapter_rank_config is not None:
            if flower_safe:
                out["eval_adapter_rank_config_json"] = json.dumps(
                    self.adapter_rank_config, sort_keys=True
                )
            else:
                out["eval_adapter_rank_config"] = dict(self.adapter_rank_config)
                out["eval_adapter_rank_config_json"] = json.dumps(
                    self.adapter_rank_config, sort_keys=True
                )
        if self.transfer_semantics is not None:
            out["transfer_semantics"] = self.transfer_semantics
        if self.notes:
            if flower_safe:
                out["eval_notes_json"] = json.dumps(list(self.notes))
            else:
                out["eval_notes"] = list(self.notes)
        return out


def build_prompt_only_text(
    instruction: str,
    input_text: str = "",
    *,
    prompter,
) -> str:
    """Build generation prompt from instruction/input only.

    Never accepts or forwards ``output`` / ``reference`` / ``label`` fields.
    Structural separation is the guarantee; substring overlap with a reference
    is allowed when the answer also appears in instruction/input/labels.
    """
    return prompter.generate_prompt(instruction, input_text or None, label=None)


def examples_from_instruction_records(
    records: Sequence[Mapping[str, Any]],
    *,
    prompter,
) -> List[GenerationExample]:
    """Convert records to prompt-only examples without consuming references."""
    examples: List[GenerationExample] = []
    for idx, row in enumerate(records):
        instruction = str(row.get("instruction", ""))
        input_text = str(row.get("input", "") or "")
        # Reference is read for scoring only; never passed to the prompt builder.
        reference = str(row.get("output", row.get("reference", "")))
        prompt = build_prompt_only_text(instruction, input_text, prompter=prompter)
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
    input_seq_len: int,
) -> List[List[int]]:
    """Slice decoder-only batched generate outputs after the encoded input width.

    For left-padded batches, ``input_ids.shape[1]`` includes the padded prefix.
    Continuations must start at that common width so no input (or pad) tokens
    remain. Unpadded token counts are descriptive metadata only and must not be
    used as the slice index.
    """
    if full_sequences.dim() != 2:
        raise EvaluationError("Expected generate() output shape [batch, seq]")
    if input_seq_len < 0:
        raise EvaluationError(f"Invalid input_seq_len {input_seq_len}")
    if input_seq_len > full_sequences.shape[1]:
        raise EvaluationError(
            f"input_seq_len {input_seq_len} exceeds generated length {full_sequences.shape[1]}"
        )
    return [row[input_seq_len:] for row in full_sequences.tolist()]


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
    """Teacher-forced argmax path with an explicit ignore-label replacement."""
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
    variant: str = "pad_replacement",
) -> Tuple[str, float]:
    """Compute teacher-forced ROUGE under an explicitly named variant.

    Variants
    --------
    ``legacy_1829``
        Recovered historical behaviour using replacement token **1829**.
        Named separately; scores are not claimed directly comparable to
        generation ROUGE or to the pad-replacement variant.
    ``pad_replacement``
        Uses ``tokenizer.pad_token_id`` (or 0). Different variant; do not imply
        historical scores remain directly comparable.
    """
    if variant == "legacy_1829":
        replacement = LEGACY_IGNORE_REPLACEMENT_TOKEN_ID
        key = TEACHER_FORCED_LEGACY_1829_KEY
    elif variant == "pad_replacement":
        if replacement_token_id is None:
            replacement = getattr(tokenizer, "pad_token_id", 0) or 0
        else:
            replacement = int(replacement_token_id)
        key = TEACHER_FORCED_PAD_REPLACEMENT_KEY
    else:
        raise EvaluationError(f"Unknown teacher-forced variant: {variant}")

    pred_ids, labels = teacher_forced_argmax_predictions(
        predictions,
        label_ids,
        ignore_label_id=ignore_label_id,
        replacement_token_id=replacement,
    )
    pred_str = tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
    label_str = tokenizer.batch_decode(labels, skip_special_tokens=True)
    return key, float(compute_rouge_l(pred_str, label_str))


@contextmanager
def temporary_eval_mode(model):
    """Enter ``eval()`` and restore the prior training/eval state afterward."""
    was_training = bool(model.training)
    model.eval()
    try:
        yield
    finally:
        model.train(was_training)


@contextmanager
def temporary_torch_rng(seed: Optional[int]):
    """Optionally seed Torch RNG and always restore prior CPU/CUDA RNG state."""
    if seed is None:
        yield
        return
    cpu_state = torch.get_rng_state()
    cuda_state = None
    if torch.cuda.is_available():
        cuda_state = torch.cuda.get_rng_state_all()
    try:
        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))
        yield
    finally:
        torch.set_rng_state(cpu_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)


@torch.inference_mode()
def generate_continuations(
    model,
    tokenizer,
    prompts: Sequence[str],
    config: GenerationEvalConfig,
    *,
    device: Optional[torch.device] = None,
) -> Tuple[List[str], List[List[int]], Dict[str, Any]]:
    """Generate continuations from prompt-only inputs.

    Returns ``(texts, continuation_ids, meta)`` where ``meta`` includes
    ``input_seq_len`` (slice index) and ``unpadded_prompt_lengths`` (metadata).
    """
    if not prompts:
        raise EvaluationError("No prompts provided for generation")

    if device is None:
        device = next(model.parameters()).device

    padding_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "left"
    try:
        with temporary_eval_mode(model), temporary_torch_rng(config.seed):
            encoded = tokenizer(
                list(prompts),
                return_tensors="pt",
                padding=True,
                truncation=True,
            )
            encoded = {k: v.to(device) for k, v in encoded.items()}
            input_ids = encoded["input_ids"]
            attention = encoded["attention_mask"]
            input_seq_len = int(input_ids.shape[1])
            unpadded_prompt_lengths = attention.sum(dim=1).tolist()

            gen_kwargs = config.generate_kwargs(tokenizer)
            outputs = model.generate(**encoded, **gen_kwargs)
            # Slice at padded encoded width, not unpadded lengths.
            continuation_ids = slice_continuation_token_ids(outputs, input_seq_len)
            texts = decode_continuations(tokenizer, continuation_ids)
            meta = {
                "input_seq_len": input_seq_len,
                "unpadded_prompt_lengths": unpadded_prompt_lengths,
                "batch_size": len(prompts),
            }
            return texts, continuation_ids, meta
    finally:
        tokenizer.padding_side = padding_side


def resolve_eval_split(config: Optional[Mapping[str, Any]]) -> str:
    """Resolve evaluation split from an explicit config action.

    Default is ``validation``. Test-set evaluation requires an explicit action:
    ``final_test=true``, ``evaluate_on_test=true``, or ``eval_split=test``.
    """
    if not config:
        return "validation"
    if str(config.get("eval_split", "")).lower() == "test":
        return "test"
    for key in ("final_test", "evaluate_on_test"):
        value = config.get(key)
        if isinstance(value, bool) and value:
            return "test"
        if isinstance(value, str) and value.lower() in {"1", "true", "yes"}:
            return "test"
        if value in (1, 1.0):
            return "test"
    return "validation"


def resolve_model_scope(
    *,
    loaded_global_parameters: bool,
    transfer_report: Optional[Mapping[str, Any]] = None,
) -> str:
    """Label evaluation scope from whether global params were projected locally."""
    if not loaded_global_parameters:
        return METRIC_SCOPE_LOCAL_PRE_AGG
    if transfer_report is None:
        return METRIC_SCOPE_CLIENT_PROJECTION
    semantics = str(transfer_report.get("effective_update_preservation", "unknown"))
    modes = transfer_report.get("modes", {})
    mode_values = set(modes.values()) if isinstance(modes, dict) else set()
    if (
        mode_values
        and mode_values <= {"exact_tensor_transfer"}
        and semantics == "effective_update_preserved"
    ):
        # Exact same-rank load with verified s*B@A preservation.
        return METRIC_SCOPE_GLOBAL_ADAPTER
    return METRIC_SCOPE_CLIENT_PROJECTION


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
    transfer_semantics: Optional[str] = None,
) -> EvaluationReport:
    """Prompt-only generation ROUGE-L with explicit scope/split labelling."""
    allowed_scopes = {
        METRIC_SCOPE_LOCAL_PRE_AGG,
        METRIC_SCOPE_GLOBAL_ADAPTER,
        METRIC_SCOPE_CLIENT_PROJECTION,
    }
    if scope not in allowed_scopes:
        raise EvaluationError(f"Unknown evaluation scope: {scope}")
    if split not in {"validation", "test", "held_out", "synthetic"}:
        raise EvaluationError(f"Unknown evaluation split label: {split}")
    if not examples:
        raise EvaluationError("Generation evaluation requires examples")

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
        "Generation prompts are built from instruction/input only (structural separation).",
        "Continuations are sliced at encoded input_ids.shape[1] (includes left padding).",
        f"Do not compare directly to historical teacher-forced scores ({TEACHER_FORCED_LEGACY_1829_KEY}).",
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
        transfer_semantics=transfer_semantics,
    )


def _verified_rank_config_from_model(model) -> Dict[str, int]:
    """Derive pattern-key ranks from the live PEFT modules (authoritative)."""
    from peft.tuners.lora.layer import LoraLayer

    ranks: Dict[str, int] = {}
    for module_name, module in model.named_modules():
        if not isinstance(module, LoraLayer):
            continue
        for adapter_name, rank in getattr(module, "r", {}).items():
            # Prefer short target-module suffixes used in configs (q_proj, ...).
            short = module_name.rsplit(".", 1)[-1]
            ranks[short] = int(rank)
            ranks[f"{module_name}:{adapter_name}"] = int(rank)
    return ranks


def validate_adapter_rank_label(
    model,
    adapter_rank_config: Optional[Mapping[str, int]],
) -> None:
    """Validate a caller-supplied rank label against the actual model ranks."""
    if not adapter_rank_config:
        return
    actual = _verified_rank_config_from_model(model)
    for key, claimed in adapter_rank_config.items():
        key_s = str(key)
        matched = [
            v for k, v in actual.items() if k == key_s or key_s in k or k.endswith(key_s)
        ]
        if not matched:
            raise EvaluationError(
                f"adapter_rank_config key {key_s!r} not found on model; "
                f"known={sorted(set(actual))}"
            )
        if any(int(v) != int(claimed) for v in matched):
            raise EvaluationError(
                f"adapter_rank_config[{key_s}]={claimed} mismatches model ranks {matched}"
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
    source_param_names: Optional[Sequence[str]] = None,
    source_snapshot=None,
    allow_unverified_positional: bool = False,
    reject_incompatible_global_eval: bool = True,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Evaluate the aggregated global adapter with accurate scope labelling.

    Full ``global_aggregated_adapter`` scores are only claimed when the transfer
    report justifies it (exact same-rank load with verified ``s*B@A``
    preservation under named schema). Unverified or heterogeneous projections
    are labelled ``client_rank_projection_of_global_adapter`` (or rejected when
    ``reject_incompatible_global_eval`` is True).

    Authoritative source scaling comes only from ``source_snapshot`` when
    provided; the target model's scaling is never treated as the source of
    truth for incoming factors.
    """
    transfer_report: Optional[Dict[str, Any]] = None
    if parameters is not None:
        from flowertune_flexlora.models import set_parameters

        if source_param_names is None and source_snapshot is None and not allow_unverified_positional:
            raise EvaluationError(
                "evaluate_global_adapter refuses unverified positional loads; "
                "pass source_param_names (+ optional source_snapshot) or set "
                "allow_unverified_positional=True explicitly."
            )
        transfer_report = dict(
            set_parameters(
                model,
                parameters,
                source_names=source_param_names,
                source_snapshot=source_snapshot,
            )
        )
        transfer_report["loaded_global_parameters"] = True

    validate_adapter_rank_label(model, adapter_rank_config)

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

    if transfer_report is None:
        # Parameters already resident on the model; treat as exact global only
        # when the caller supplies a matching rank label (validated above) or
        # no rank label (assumes the live model *is* the global adapter).
        scope = METRIC_SCOPE_GLOBAL_ADAPTER
        transfer_semantics = "resident_global_adapter"
    else:
        scope = resolve_model_scope(
            loaded_global_parameters=True,
            transfer_report=transfer_report,
        )
        transfer_semantics = str(
            transfer_report.get("effective_update_preservation", "unknown")
        )
        schema = str(transfer_report.get("schema_mode", ""))
        if scope != METRIC_SCOPE_GLOBAL_ADAPTER:
            if reject_incompatible_global_eval:
                raise EvaluationError(
                    "Refusing to claim full global-adapter performance after "
                    f"incompatible transfer (scope={scope}, schema={schema}, "
                    f"preservation={transfer_semantics}). "
                    "Use the transfer report / projected scope, or disable "
                    "reject_incompatible_global_eval to label as projection."
                )
            # Fall through with projection scope labelling.
        elif schema == "unverified_positional" and reject_incompatible_global_eval:
            raise EvaluationError(
                "Refusing global-adapter claim under unverified_positional schema"
            )

    report = evaluate_generation_rouge(
        model,
        tokenizer,
        examples,
        generation_config,
        scope=scope,
        split=split,
        adapter_rank_config=adapter_rank_config,
        device=device,
        transfer_semantics=transfer_semantics,
    )
    metrics = report.as_metrics_dict(flower_safe=True)
    metrics["global_adapter_evaluation"] = scope == METRIC_SCOPE_GLOBAL_ADAPTER
    metrics["requested_global_adapter_evaluation"] = True
    if transfer_report is not None:
        metrics["transfer_schema_mode"] = str(transfer_report.get("schema_mode", "n/a"))
        metrics["effective_update_preservation"] = str(
            transfer_report.get("effective_update_preservation", "n/a")
        )
        if transfer_report.get("source_ranks") is not None:
            metrics["projection_source_ranks_json"] = json.dumps(
                transfer_report["source_ranks"], sort_keys=True
            )
        if transfer_report.get("target_ranks") is not None:
            metrics["projection_target_ranks_json"] = json.dumps(
                transfer_report["target_ranks"], sort_keys=True
            )
        if transfer_report.get("source_scalings") is not None:
            metrics["source_scalings_json"] = json.dumps(
                transfer_report["source_scalings"], sort_keys=True
            )
        if transfer_report.get("target_scalings") is not None:
            metrics["target_scalings_json"] = json.dumps(
                transfer_report["target_scalings"], sort_keys=True
            )
        metrics["transfer_report_json"] = json.dumps(
            {
                "schema_mode": transfer_report.get("schema_mode"),
                "effective_update_preservation": transfer_report.get(
                    "effective_update_preservation"
                ),
                "modes": transfer_report.get("modes"),
                "source_ranks": transfer_report.get("source_ranks"),
                "target_ranks": transfer_report.get("target_ranks"),
                "source_scalings": transfer_report.get("source_scalings"),
                "target_scalings": transfer_report.get("target_scalings"),
            },
            sort_keys=True,
            default=str,
        )
    if scope == METRIC_SCOPE_GLOBAL_ADAPTER:
        metrics["note"] = (
            "Scores describe the aggregated global adapter on the supplied held-out set; "
            "they are not averaged local pre-aggregation metrics."
        )
    else:
        metrics["note"] = (
            "Scores reflect a projection/transfer of global adapter parameters; "
            "not claimed as full global_aggregated_adapter performance. "
            f"eval_scope={scope}."
        )
    return metrics


def flower_safe_metrics(metrics: Mapping[str, Any]) -> Dict[str, Any]:
    """Coerce a metrics mapping to Flower ``Scalar``-compatible values only."""
    out: Dict[str, Any] = {}
    for key, value in metrics.items():
        if isinstance(value, bool):
            out[key] = value
        elif isinstance(value, (bytes, float, int, str)):
            out[key] = value
        elif isinstance(value, (dict, list, tuple)):
            json_key = key if key.endswith("_json") else f"{key}_json"
            out[json_key] = json.dumps(value)
        elif value is None:
            continue
        else:
            out[key] = str(value)
    return out


def weighted_metric_average(
    entries: Sequence[Tuple[int, Mapping[str, Any]]],
    metric_keys: Optional[Iterable[str]] = None,
    *,
    example_count_key: str = "eval_num_examples",
) -> Dict[str, float]:
    """Weight metrics by relevant evaluation counts; skip missing keys."""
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
