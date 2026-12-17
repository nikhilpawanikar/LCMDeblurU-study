"""seed_everything: same seed -> same numbers in python, numpy and torch; flags recorded."""

from __future__ import annotations

import os
import random

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from utils.seed import make_generator, seed_everything  # noqa: E402


@pytest.fixture(autouse=True)
def restore_torch_flags():
    saved = (torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic,
             torch.are_deterministic_algorithms_enabled(), os.environ.get("CUBLAS_WORKSPACE_CONFIG"))
    yield
    torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = saved[:2]
    torch.use_deterministic_algorithms(saved[2])
    if saved[3] is None:
        os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)


def draw():
    return (random.random(), float(np.random.rand()), float(torch.rand(1)),
            [p.detach().clone() for p in torch.nn.Linear(4, 3).parameters()])


def test_same_seed_same_numbers_everywhere():
    seed_everything(123)
    a = draw()
    seed_everything(123)
    b = draw()
    assert a[:3] == b[:3]
    assert all(torch.equal(x, y) for x, y in zip(a[3], b[3]))   # weight initialisation repeats
    seed_everything(124)
    c = draw()
    assert a[0] != c[0] and a[1] != c[1] and a[2] != c[2]


def test_record_normal_mode():
    r = seed_everything(42, deterministic=False)
    assert r["seed"] == 42 and r["torch_initial_seed"] == 42
    assert r["cudnn_benchmark"] is True and r["cudnn_deterministic"] is False
    assert r["torch_deterministic_algorithms"] is False
    assert r["tf32_matmul"] is False and r["tf32_cudnn"] is False


def test_record_deterministic_mode():
    r = seed_everything(2024, deterministic=True)
    assert r["cudnn_benchmark"] is False and r["cudnn_deterministic"] is True
    assert r["torch_deterministic_algorithms"] is True
    assert r["cublas_workspace_config"] == ":4096:8"
    assert torch.are_deterministic_algorithms_enabled()


@pytest.mark.parametrize("bad", [-1, 2**32, 1.5, "42", True, None])
def test_bad_seed(bad):
    with pytest.raises(ValueError):
        seed_everything(bad)


def test_bad_deterministic_flag():
    with pytest.raises(ValueError):
        seed_everything(1, deterministic="yes")


def test_generator_repeats_shuffle_order():
    from torch.utils.data import DataLoader
    data = list(range(20))
    order = lambda: [int(x) for x in DataLoader(data, shuffle=True, generator=make_generator(7))]  # noqa: E731
    assert order() == order()
    assert sorted(order()) == data
