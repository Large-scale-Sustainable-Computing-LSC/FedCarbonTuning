"""Seeding helpers for reactive-framework runs.

Seeding improves repeatability of rank sampling and dataset shuffles but does
**not** promise complete end-to-end determinism (CUDA, threading, Flower
scheduling, and non-deterministic kernels may still differ).
"""

from __future__ import annotations

import os
import random
from typing import Any, Mapping, Optional

import numpy as np


def resolve_seed(run_config: Optional[Mapping[str, Any]], default: int = 42) -> int:
    if not run_config:
        return default
    for key in ("runtime.seed", "runtime-seed", "seed"):
        if key in run_config and run_config[key] is not None:
            return int(run_config[key])
    return default


def seed_python(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def seed_numpy(seed: int) -> None:
    np.random.seed(seed)


def seed_torch(seed: int) -> None:
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def seed_all(seed: int) -> dict:
    """Seed Python, NumPy, and Torch (if importable).

    Returns a small record of what was applied for logging.
    """
    seed_python(seed)
    seed_numpy(seed)
    seed_torch(seed)
    return {
        "seed": seed,
        "python": True,
        "numpy": True,
        "torch": _torch_available(),
        "determinism_guarantee": False,
        "limitations": (
            "Seeding does not guarantee full federated/CUDA/threading "
            "determinism across machines or Flower worker scheduling."
        ),
    }


def _torch_available() -> bool:
    try:
        import torch  # noqa: F401

        return True
    except ImportError:
        return False


def dataset_shuffle_seed(seed: int, client_id: int = 0) -> int:
    """Derive a per-client shuffle seed while remaining deterministic."""
    return int(seed) + 1009 * int(client_id)
