"""Tiny offline causal LM + tokenizer fixtures for M1B/M1C tests.

No foundation-model downloads and no original private assets.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple, Union

import torch
from omegaconf import DictConfig
from peft import LoraConfig, get_peft_model
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

# Module-level cache so clients/server in one process share the same vocab.
_TINY_TOKENIZER_CACHE: Optional[PreTrainedTokenizerFast] = None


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


def get_cached_tiny_tokenizer() -> PreTrainedTokenizerFast:
    global _TINY_TOKENIZER_CACHE
    if _TINY_TOKENIZER_CACHE is None:
        _TINY_TOKENIZER_CACHE = build_tiny_tokenizer()
    return _TINY_TOKENIZER_CACHE


def build_tiny_base_model(model_cfg: Optional[Union[DictConfig, dict]] = None):
    """Construct a tiny offline Llama base model (no downloads).

    Used when ``model.backend = tiny_local`` for M1C smoke tests.
    """
    cfg = model_cfg or {}
    get = cfg.get if hasattr(cfg, "get") else lambda k, d=None: cfg[k] if k in cfg else d
    tiny = get("tiny", {}) or {}
    tget = tiny.get if hasattr(tiny, "get") else lambda k, d=None: tiny[k] if k in tiny else d

    seed = int(tget("seed", get("seed", 0) or 0))
    torch.manual_seed(seed)
    tok = get_cached_tiny_tokenizer()
    hidden = int(tget("hidden_size", 32))
    layers = int(tget("num_hidden_layers", 2))
    heads = int(tget("num_attention_heads", 4))
    intermediate = int(tget("intermediate_size", max(64, hidden * 2)))
    max_pos = int(tget("max_position_embeddings", 128))
    config = LlamaConfig(
        vocab_size=len(tok),
        hidden_size=hidden,
        intermediate_size=intermediate,
        num_hidden_layers=layers,
        num_attention_heads=heads,
        num_key_value_heads=heads,
        max_position_embeddings=max_pos,
        rms_norm_eps=1e-5,
        pad_token_id=tok.pad_token_id,
        bos_token_id=tok.bos_token_id,
        eos_token_id=tok.eos_token_id,
        use_cache=False,
    )
    return LlamaForCausalLM(config)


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
