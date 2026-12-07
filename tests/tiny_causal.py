"""Tiny offline causal LM + tokenizer fixtures for M1B production-path tests.

No foundation-model downloads and no original private assets.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
from peft import LoraConfig, get_peft_model
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast


def build_tiny_tokenizer(vocab_tokens: Optional[List[str]] = None) -> PreTrainedTokenizerFast:
    base = ["[PAD]", "[UNK]", "[BOS]", "[EOS]"]
    extras = vocab_tokens or [
        "###",
        "Instruction",
        "Input",
        "Response",
        "Below",
        "is",
        "an",
        "instruction",
        "that",
        "describes",
        "a",
        "task",
        "Write",
        "response",
        "appropriately",
        "completes",
        "the",
        "request",
        "say",
        "hello",
        "world",
        "foo",
        "bar",
        "baz",
        "one",
        "two",
        "three",
        "answer",
        "secret",
        "leak",
        "prompt",
        "only",
    ]
    vocab = {tok: i for i, tok in enumerate(base + extras)}
    tokenizer_model = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    tokenizer_model.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer_model,
        pad_token="[PAD]",
        unk_token="[UNK]",
        bos_token="[BOS]",
        eos_token="[EOS]",
    )
    tok.padding_side = "left"
    return tok


def build_tiny_causal_lora(
    *,
    rank: int = 4,
    alpha: int = 8,
    target_modules: Tuple[str, ...] = ("q_proj", "v_proj"),
    rank_pattern: Optional[Dict[str, int]] = None,
    seed: int = 0,
):
    torch.manual_seed(seed)
    tok = build_tiny_tokenizer()
    config = LlamaConfig(
        vocab_size=len(tok),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=128,
        rms_norm_eps=1e-5,
        pad_token_id=tok.pad_token_id,
        bos_token_id=tok.bos_token_id,
        eos_token_id=tok.eos_token_id,
        use_cache=False,
    )
    base = LlamaForCausalLM(config)
    lora_args = {
        "r": int(rank),
        "lora_alpha": int(alpha),
        "lora_dropout": 0.0,
        "bias": "none",
        "task_type": "CAUSAL_LM",
        "target_modules": list(target_modules),
        "init_lora_weights": True,
    }
    if rank_pattern is not None:
        lora_args["rank_pattern"] = dict(rank_pattern)
    model = get_peft_model(base, LoraConfig(**lora_args))
    model.eval()
    return model, tok
