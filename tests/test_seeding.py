"""Repeatable seeded LoRA rank assignments (policy sampling only)."""

from flowertune_flexlora.models import generate_client_lora_configs


def test_seeded_normal_distribution_repeatable():
    a = generate_client_lora_configs(3, "normal", seed=123)
    b = generate_client_lora_configs(3, "normal", seed=123)
    c = generate_client_lora_configs(3, "normal", seed=999)
    assert a == b
    assert a != c


def test_seeded_random_distribution_repeatable():
    a = generate_client_lora_configs(4, "random", seed=7)
    b = generate_client_lora_configs(4, "random", seed=7)
    assert a == b
