"""utils/raft_flow.py: warp direction, confidence formula, RAFT input range (CPU, no download)."""

import math

import numpy as np
import pytest
import torch

from utils import raft_flow as RF
from utils.config import load_config
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def texture(h, w, seed=0):
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 256, (h // 4 + 2, w // 4 + 2, 3)).astype(np.float32)
    big = np.kron(small, np.ones((4, 4, 1)))[:h, :w]
    return big.astype(np.uint8)


def t4(img):
    return torch.from_numpy(img).permute(2, 0, 1)[None].float()


def const_flow(h, w, dx, dy):
    f = torch.zeros(1, 2, h, w)
    f[:, 0], f[:, 1] = dx, dy
    return f


def test_warp_samples_at_x_plus_flow():
    img = texture(24, 32)
    out, inside = RF.warp(t4(img), const_flow(24, 32, 3, -2))
    out = out[0].permute(1, 2, 0).numpy()
    # out(y, x) = img(y - 2, x + 3) wherever that lies inside the frame
    assert np.allclose(out[2:, :-3], img[:-2, 3:], atol=1e-3)   # float grid rounding only
    assert inside[0, 2:, :-3].all() and not inside[0, :2].any() and not inside[0, :, -3:].any()
    assert np.abs(out[:2]).max() < 0.1 and np.abs(out[:, -3:]).max() < 0.1   # padding_mode zeros


def test_direction_ref_to_neighbour_aligns_and_the_reverse_does_not():
    """Content moves right by 4 px from t to j: ref(x) = nbr(x + 4), so F_fwd = +4."""
    tex = texture(24, 48, seed=1)
    ref, nbr = tex[:, 8:40], tex[:, 4:36]           # nbr(x) = ref(x - 4)
    fwd, bwd = const_flow(24, 32, 4, 0), const_flow(24, 32, -4, 0)
    right = RF.from_flows(nbr, fwd[0].permute(1, 2, 0).numpy(), bwd[0].permute(1, 2, 0).numpy())
    wrong = RF.from_flows(nbr, bwd[0].permute(1, 2, 0).numpy(), fwd[0].permute(1, 2, 0).numpy())
    mask = right["inside"] & wrong["inside"]
    assert np.array_equal(right["warped"][:, :-4], ref[:, :-4])
    assert RF.psnr_masked(ref, right["warped"], mask) > 140   # identical (MSE floor)
    assert RF.psnr_masked(ref, wrong["warped"], mask) < RF.psnr_masked(ref, nbr, mask)


def test_confidence_one_for_consistent_flows_and_formula_by_hand():
    nbr = t4(texture(16, 24))
    _, conf, _ = RF.warp_and_confidence(nbr, const_flow(16, 24, 2, 1), const_flow(16, 24, -2, -1))
    assert torch.allclose(conf[0, :-1, :-2], torch.ones(15, 22))
    # inconsistent: F_fwd = (2, 0), F_bwd = (1, 0) -> E = 3, |F_fwd| + |F_bwd| = 3 -> exp(-1)
    _, conf, _ = RF.warp_and_confidence(nbr, const_flow(16, 24, 2, 0), const_flow(16, 24, 1, 0))
    assert conf[0, 5, 5].item() == pytest.approx(math.exp(-3 / (3 + 1e-6)), rel=1e-6)
    # backward flow is sampled at x + F_fwd (reference grid), not at x
    bwd = torch.zeros(1, 2, 16, 24)
    bwd[:, 0, :, 7] = -2.0                     # only column 7 of the neighbour's grid is consistent
    _, conf, _ = RF.warp_and_confidence(nbr, const_flow(16, 24, 2, 0), bwd)
    assert conf[0, 3, 5].item() == pytest.approx(1.0) and conf[0, 3, 7].item() < 0.5


def test_uint8_storage_rounds_and_clamps():
    x = torch.tensor([[[[-3.0, 0.4]], [[0.5, 254.6]], [[255.4, 300.0]]]])
    assert RF.to_uint8_image(x).tolist() == [[[0, 0, 255], [0, 255, 255]]]
    c = torch.tensor([[[0.0, 0.5, 1.0, 0.0019]]])
    assert RF.to_uint8_conf(c).tolist() == [[0, 128, 255, 0]]


def test_flow_config_must_match():
    cfg = load_config(REPO / "configs" / "configC.yaml")
    assert RF.check_flow_config(cfg)["direction"] == "ref_to_neighbour"
    for key, bad in (("direction", "neighbour_to_ref"), ("input_range", [0, 1]), ("confidence_grid", "neighbour")):
        c = load_config(REPO / "configs" / "configC.yaml")
        c["preprocess"]["flow"][key] = bad
        with pytest.raises(RF.FlowError, match=key):
            RF.check_flow_config(c)


@pytest.fixture(scope="module")
def raft():
    from torchvision.models.optical_flow import raft_small
    torch.manual_seed(0)
    return RF.Raft("cpu", model=raft_small(weights=None))


def test_raft_gets_minus_one_to_one_and_returns_stored_formats(raft, monkeypatch):
    seen = []
    orig = raft.transforms

    def spy(a, b):
        x1, x2 = orig(a, b)
        seen.append((float(x1.min()), float(x1.max())))
        return x1, x2
    monkeypatch.setattr(raft, "transforms", spy)
    a = np.zeros((128, 136, 3), np.uint8)
    a[:, 64:] = 255
    out = raft.pair(a, a[:, ::-1].copy())
    assert seen and all(lo == -1.0 and hi == 1.0 for lo, hi in seen)
    assert out["warped"].dtype == np.uint8 and out["warped"].shape == (128, 136, 3)
    assert out["confidence"].dtype == np.uint8 and out["confidence"].shape == (128, 136)
    assert out["flow_fwd"].shape == (128, 136, 2) and out["flow_fwd"].dtype == np.float32
    assert out["device"] == "cpu"


def test_raft_refuses_zero_to_one_input(raft, monkeypatch):
    monkeypatch.setattr(raft, "transforms", lambda a, b: (a.float() / 255, b.float() / 255 + 1.5))
    with pytest.raises(RF.FlowError, match=r"\[-1, 1\]"):
        raft.flow(np.zeros((16, 16, 3), np.uint8), np.zeros((16, 16, 3), np.uint8))


def test_raft_pads_sizes_that_are_not_multiples_of_8(raft):
    a = texture(130, 140)
    f = raft.flow(a, a)
    assert tuple(f.shape) == (1, 2, 130, 140)


def test_raft_same_input_same_output(raft):
    a, b = texture(128, 128, 3), texture(128, 128, 4)
    x, y = raft.pair(a, b), raft.pair(a, b)
    assert np.array_equal(x["warped"], y["warped"]) and np.array_equal(x["confidence"], y["confidence"])
