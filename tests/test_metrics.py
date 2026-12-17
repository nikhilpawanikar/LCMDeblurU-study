"""Metric tests: our PSNR/SSIM must match skimage and an independent implementation, on every DVD
frame size, and must score the saved (rounded uint8) image.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from utils import metrics as M
from utils.config import load_config
from pathlib import Path

skimage_metrics = pytest.importorskip("skimage.metrics")
from scipy.ndimage import gaussian_filter  # noqa: E402  (scipy comes with scikit-image)
from utils.metrics_crosscheck import ssim_reference  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
DVD_SIZES = [(720, 1280), (1080, 1920), (1280, 720)]   # H x W: landscape, C0036/C0041, portrait
SMALL_SIZES = [(64, 96), (96, 64), (11, 11), (37, 53)]


def pair(h, w, seed=0, noise=12):
    rng = np.random.default_rng(seed)
    gt = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    # a smooth-ish image plus noise gives realistic (not near-zero) SSIM values
    gt = gaussian_filter(gt.astype(np.float64), sigma=(2, 2, 0)).round().astype(np.uint8)
    pred = np.clip(gt.astype(np.int16) + rng.integers(-noise, noise + 1, gt.shape), 0, 255).astype(np.uint8)
    return pred, gt


# ----------------------------------------------------------------------------- PSNR

@pytest.mark.parametrize("h,w", DVD_SIZES + SMALL_SIZES)
def test_psnr_matches_skimage_on_all_sizes(h, w):
    p, g = pair(h, w, seed=h + w)
    ours = M.psnr(p, g)
    ref = skimage_metrics.peak_signal_noise_ratio(g, p, data_range=255)
    assert ours == pytest.approx(ref, abs=1e-10)


def test_psnr_hand_values():
    g = np.full((8, 8, 3), 100, np.uint8)
    assert M.psnr(g + 1, g) == pytest.approx(10 * math.log10(255**2), abs=1e-12)   # MSE 1 -> 48.13 dB
    p = g.copy()
    p[0, 0, 0] = 110                                                                 # one value off by 10
    assert M.psnr(p, g) == pytest.approx(10 * math.log10(255**2 / (100 / 192)), abs=1e-12)


def test_psnr_no_uint8_wraparound():
    a, b = np.zeros((4, 4, 3), np.uint8), np.full((4, 4, 3), 255, np.uint8)
    assert M.psnr(a, b) == pytest.approx(0.0, abs=1e-12)    # MSE = 255^2
    assert M.psnr(b, a) == pytest.approx(0.0, abs=1e-12)


def test_psnr_identical_is_inf():
    g = pair(16, 16)[1]
    assert M.psnr(g, g) == math.inf


def test_psnr_is_per_frame_not_pooled():
    """Mean of per-frame PSNR differs from PSNR of the pooled MSE; the protocol uses the former."""
    g = np.full((8, 8, 3), 100, np.uint8)
    frames = [(g + 1, g), (g + 20, g)]
    per_frame = np.mean([M.psnr(p, q) for p, q in frames])
    pooled = 10 * math.log10(255**2 / np.mean([1, 400]))
    assert per_frame != pytest.approx(pooled)
    assert per_frame == pytest.approx((10 * math.log10(255**2) + 10 * math.log10(255**2 / 400)) / 2)


# ----------------------------------------------------------------------------- SSIM

@pytest.mark.parametrize("h,w", DVD_SIZES + SMALL_SIZES)
def test_ssim_matches_skimage_call_and_independent_formula(h, w):
    p, g = pair(h, w, seed=h * 3 + w)
    ours = M.ssim(p, g)
    sk = skimage_metrics.structural_similarity(p, g, gaussian_weights=True, sigma=1.5,
                                               use_sample_covariance=False, data_range=255,
                                               channel_axis=2)
    assert ours == sk
    assert ours == pytest.approx(ssim_reference(p, g), abs=1e-9)
    assert 0.0 < ours < 1.0


def test_ssim_settings_matter():
    """Guards the settings: the skimage defaults give a different number."""
    p, g = pair(64, 96)
    default = skimage_metrics.structural_similarity(p, g, data_range=255, channel_axis=2)
    assert M.ssim(p, g) != pytest.approx(default, abs=1e-4)


def test_ssim_identical_and_symmetric():
    p, g = pair(40, 50)
    assert M.ssim(g, g) == pytest.approx(1.0, abs=1e-12)
    assert M.ssim(p, g) == pytest.approx(M.ssim(g, p), abs=1e-12)


def test_ssim_too_small_frame():
    with pytest.raises(M.MetricError, match="11 x 11"):
        M.ssim(np.zeros((10, 20, 3), np.uint8), np.zeros((10, 20, 3), np.uint8))


# ----------------------------------------------------------------------------- saved image

def test_to_uint8_rounds_clamps_and_roundtrips():
    g = pair(20, 30)[1]
    f32 = g.astype(np.float32) / np.float32(255)            # what the dataloader gives
    assert np.array_equal(M.to_uint8(f32), g)               # exact roundtrip
    x = np.array([[[-0.2, 0.0, 1.3], [0.4 / 255, 0.6 / 255, 254.6 / 255]]])
    assert M.to_uint8(x).tolist() == [[[0, 0, 255], [0, 1, 255]]]


def test_to_uint8_accepts_torch_chw_and_batch_of_one():
    torch = pytest.importorskip("torch")
    g = pair(24, 36)[1]
    t = torch.from_numpy(g.astype(np.float32) / 255).permute(2, 0, 1)
    assert np.array_equal(M.to_uint8(t), g)
    assert np.array_equal(M.to_uint8(t[None]), g)
    with pytest.raises(M.MetricError, match="batch"):
        M.to_uint8(torch.stack([t, t]))


def test_to_uint8_rejects_nan_and_wrong_layout():
    with pytest.raises(M.MetricError, match="NaN"):
        M.to_uint8(np.full((4, 4, 3), np.nan))
    with pytest.raises(M.MetricError, match="H x W x 3"):
        M.to_uint8(np.zeros((3, 16, 16), np.float32))      # channels first numpy
    with pytest.raises(M.MetricError, match="float"):
        M.to_uint8(np.zeros((4, 4, 3), np.int32))


def test_score_frame_scores_the_rounded_image():
    """A float output and its saved uint8 version score exactly the same."""
    p, g = pair(30, 40)
    pf = p.astype(np.float64) / 255 + 0.3 / 255              # rounds back to p
    a, b = M.score_frame(pf, g), M.score_frame(p, g)
    assert a == b
    assert a["height"] == 30 and a["width"] == 40


def test_pair_checks():
    a = np.zeros((16, 16, 3), np.uint8)
    with pytest.raises(M.MetricError, match="differ in size"):
        M.psnr(a, np.zeros((16, 17, 3), np.uint8))
    with pytest.raises(M.MetricError, match="uint8"):
        M.psnr(a.astype(np.float32), a)
    with pytest.raises(M.MetricError, match="H x W x 3"):
        M.ssim(np.zeros((16, 16), np.uint8), np.zeros((16, 16), np.uint8))


def test_padding_then_crop_back_scores_only_real_pixels():
    torch = pytest.importorskip("torch")
    from utils.padding import crop_back, pad_to_multiple
    p, g = pair(1080 // 8, 1920 // 8)                        # 135 x 240: odd height
    t = torch.from_numpy(p.astype(np.float32) / 255).permute(2, 0, 1)[None]
    padded, size = pad_to_multiple(t, 16)
    assert padded.shape[-2:] != t.shape[-2:]
    out = M.to_uint8(crop_back(padded, size))
    assert M.score_frame(out, g) == M.score_frame(p, g)


# ----------------------------------------------------------------------------- recording

def _fill(rec: M.MetricsRecorder):
    rng = np.random.default_rng(1)
    for video, n in (("A", 3), ("B", 1)):
        for t in range(n):
            rec.add("test", video, t, f"{t:05d}.jpg",
                    {"height": 720, "width": 1280, "psnr": float(rng.uniform(20, 35)),
                     "ssim": float(rng.uniform(0.6, 0.95)),
                     "lpips": float(rng.uniform(0.1, 0.4)) if t == 0 else None})


def test_recorder_writes_and_tables_recompute_from_csv(tmp_path):
    rec = M.MetricsRecorder()
    _fill(rec)
    summary = rec.write(tmp_path, extra={"note": "x"})
    for name in ("per_frame.csv", "per_video.csv", "summary.json"):
        assert (tmp_path / name).exists()
    rows = M.read_per_frame_csv(tmp_path / "per_frame.csv")
    assert len(rows) == 4
    again = M.summarise(rows)["test"]["summary"]
    assert again == summary["splits"]["test"]                 # exact: floats written with repr
    s = again
    psnrs = [r["psnr"] for r in rec.rows]
    assert s["psnr_mean_over_frames"] == pytest.approx(np.mean(psnrs))
    assert s["psnr_mean_of_video_means"] == pytest.approx((np.mean(psnrs[:3]) + psnrs[3]) / 2)
    assert s["psnr_mean_over_frames"] != pytest.approx(s["psnr_mean_of_video_means"])  # unequal lengths
    assert s["lpips_frames"] == 2 and s["frames"] == 4 and s["videos"] == 2
    assert summary["definition"]["ssim"].startswith("skimage.metrics.structural_similarity(")
    assert summary["note"] == "x"


def test_summary_counts_infinite_psnr():
    rows = [{"split": "val", "video": "A", "psnr": math.inf, "ssim": 1.0},
            {"split": "val", "video": "A", "psnr": 30.0, "ssim": 0.9}]
    s = M.summarise(rows)["val"]["summary"]
    assert s["psnr_infinite_frames"] == 1 and s["lpips_mean_over_frames"] is None


# ----------------------------------------------------------------------------- config

def test_config_matches_code():
    cfg = load_config(REPO / "configs" / "configC.yaml")
    M.check_config(cfg)
    assert cfg["evaluation"]["extra_metrics"] == ["lpips"]
    bad = load_config(REPO / "configs" / "configC.yaml", ["evaluation.ssim_impl.sigma=1.0"])
    with pytest.raises(M.MetricError, match="ssim_impl"):
        M.check_config(bad)


# ----------------------------------------------------------------------------- LPIPS

@pytest.fixture(scope="module")
def lpips_random():
    pytest.importorskip("lpips")
    return M.LPIPS(device="cpu", pretrained_backbone=False)   # no download in tests


@pytest.mark.parametrize("h,w", [(64, 96), (96, 64), (72, 128)])
def test_lpips_runs_on_any_shape(lpips_random, h, w):
    p, g = pair(h, w)
    assert lpips_random(g, g) == pytest.approx(0.0, abs=1e-7)
    d = lpips_random(p, g)
    assert d > 0 and math.isfinite(d)
    assert lpips_random.record()["net"] == "alex"


def test_lpips_input_range(lpips_random):
    t = lpips_random._tensor(np.array([[[0, 255, 128]]], np.uint8))
    assert t.flatten().tolist() == pytest.approx([-1.0, 1.0, 128 / 127.5 - 1], abs=1e-6)


def test_score_frame_with_lpips(lpips_random):
    p, g = pair(32, 48)
    s = M.score_frame(p, g, lpips_random)
    assert set(s) == {"height", "width", "psnr", "ssim", "lpips"}



def _metric_check_args(root, out, workers=1, lpips=1):
    from tests.test_dvd_dataset import SPLITS, VIDEOS
    args = ["--out", str(out), "--counts-root", str(root), "--workers", str(workers),
            "--lpips-per-video", str(lpips), "--lpips-random-backbone"]
    sets = [f"paths.dvd_root={root / 'dvd'}", "data.frame_source=files"]  # fake DVD has no LMDB
    for split, names in SPLITS.items():
        sets += [f"data.splits.{split}={root / 'splits' / f'dvd_{split}.txt'}",
                 f"data.expected_videos.{split}={len(names)}",
                 f"data.expected_frames.{split}={sum(VIDEOS[v] for v in names)}"]
    for s in sets:
        args += ["--set", s]
    return args


