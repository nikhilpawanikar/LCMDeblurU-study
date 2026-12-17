"""utils.metrics.ParallelScorer: the same scores as score_frame, in order, in training validation
and in test scoring.
"""

import json

import numpy as np
import pytest

import utils.evaluate as E
from tests.test_train import cfg_for, make_fake_dvd, trainer
from utils import checkpoint as C
from utils import metrics as M
from utils.config import load_config


def frames(n=7):
    r = np.random.default_rng(3)
    out = []
    for i in range(n):
        h, w = (40, 64) if i % 2 else (72, 48)
        g = r.integers(0, 256, (h, w, 3), dtype=np.uint8)
        p = np.clip(g / 255 + r.normal(0, 0.05, g.shape), -0.1, 1.1).astype(np.float32)  # float, out of range
        out.append((p, g))
    return out


@pytest.mark.parametrize("processes", [0, 1, 3])
def test_scores_identical_to_score_frame_and_in_order(processes):
    fr = frames()
    want = [M.score_frame(p, g) for p, g in fr]
    got = []
    with M.ParallelScorer(processes) as sc:
        for i, (p, g) in enumerate(fr):
            got += sc.submit(i, p, g)
            assert len(sc._pending) <= 2 * processes
        got += sc.finish()
    assert [k for k, _ in got] == list(range(len(fr)))
    assert [s for _, s in got] == want          # exact equality, not approx


def test_scoring_processes_do_not_change_the_fingerprint():
    a = load_config("configs/baseline.yaml", ["evaluation.scoring_processes=0"])
    b = load_config("configs/baseline.yaml", ["evaluation.scoring_processes=8"])
    assert C.config_fingerprint(a, 42) == C.config_fingerprint(b, 42)
    assert E.config_differences(a, b) == []


def _per_frame(path):
    return (path / "per_frame.csv").read_text()


def test_training_validation_identical_with_and_without_pool(tmp_path):
    out = {}
    for n in (0, 3):
        root = tmp_path / f"p{n}"
        make_fake_dvd(root)
        cfg = cfg_for(root, extra=["training.epochs=1", f"evaluation.scoring_processes={n}"])
        trainer(root, cfg).run()
        d = root / "out" / "baseline" / "seed42" / "val"
        out[n] = (_per_frame(d / "identity"), _per_frame(d / "epoch_001"))
    assert out[0] == out[3]


def test_test_scoring_with_lpips_identical_with_and_without_pool(tmp_path, monkeypatch):
    monkeypatch.setattr(E, "make_lpips", lambda device, on: M.LPIPS(device, pretrained_backbone=False) if on else None)
    make_fake_dvd(tmp_path)
    res = {}
    import torch
    for n in (0, 2):
        torch.manual_seed(0)    # the random-weight LPIPS network must be the same both times
        cfg = cfg_for(tmp_path, extra=[f"evaluation.scoring_processes={n}"])
        s = E.score_identity(cfg, "test", "cpu", counts_root=tmp_path, log=lambda m: None)
        d = tmp_path / "out" / "identity" / "test"
        res[n] = (_per_frame(d), (d / "frame_meta.csv").read_text(),
                  json.dumps(s["splits"], sort_keys=True))
    assert res[0] == res[2]
    assert "lpips" in res[0][0].splitlines()[0] and res[0][0].splitlines()[1].split(",")[-1] != ""
