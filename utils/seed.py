"""Repeatability: one call seeds every random number generator and sets the determinism switches,
and returns a record that goes into the run's output.
"""

from __future__ import annotations

import os
import random

import numpy as np


def seed_everything(seed: int, deterministic: bool = False) -> dict:
    import torch
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError(f"seed must be an integer in [0, 2**32), got {seed!r}")
    if not isinstance(deterministic, bool):
        raise ValueError(f"deterministic must be true or false, got {deterministic!r}")
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)          # also seeds every CUDA device
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic
    torch.use_deterministic_algorithms(deterministic)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return seed_record(seed, deterministic)


def seed_record(seed: int, deterministic: bool) -> dict:
    """What seed_everything set, read back from the libraries (not just echoed)."""
    import torch
    return {
        "seed": seed,
        "deterministic": deterministic,
        "torch_initial_seed": int(torch.initial_seed()),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "torch_deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
        "tf32_cudnn": bool(torch.backends.cudnn.allow_tf32),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
        "seeded": ["python.random", "numpy.random (global)", "torch (CPU and all CUDA devices)"],
    }


def make_generator(seed: int):
    """torch.Generator for a DataLoader (shuffle order) that depends only on ``seed``."""
    import torch
    g = torch.Generator()
    g.manual_seed(seed)
    return g


def seed_worker(worker_id: int) -> None:
    """DataLoader worker_init_fn: seed python/numpy in each worker from torch's per-worker seed."""
    import torch
    s = torch.initial_seed() % 2**32
    random.seed(s)
    np.random.seed(s)
