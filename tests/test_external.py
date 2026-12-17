"""Published-model wrappers (external/) and their scoring (utils/external_eval.py) on fake data,
CPU.
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import scripts.run_external as RX
import utils.evaluate as E
import utils.external_eval as XE
from tests.test_dvd_dataset import VIDEOS, frame_pixels
from tests.test_train import cfg_for, make_fake_dvd
from utils import metrics as M

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "external"))
import ext_common as X  # noqa: E402
import infer_shiftnet as SN  # noqa: E402

TEST_VIDEO = "tstA"
N_TEST = VIDEOS[TEST_VIDEO]


@pytest.fixture(autouse=True)
def random_lpips(monkeypatch):
    monkeypatch.setattr(XE, "make_lpips", lambda device, on: M.LPIPS(device, pretrained_backbone=False) if on else None)


@pytest.fixture
def fake(tmp_path):
    make_fake_dvd(tmp_path)
    return tmp_path


# Index helpers

def test_reflect_index():
    n = 5
    assert [X.reflect_index(i, n) for i in range(-3, 8)] == [3, 2, 1, 0, 1, 2, 3, 4, 3, 2, 1]
    with pytest.raises(X.ExternalError):
        X.reflect_index(0, 1)


@pytest.mark.parametrize("n,L", [(100, 96), (100, 48), (100, 100), (6, 4), (6, 96), (7, 3), (35, 48), (229, 48)])
def test_shiftnet_clips_cover_every_frame_once_or_more(n, L):
    starts = SN.clip_starts(n, L)
    Lc = min(L, n)
    covered = sorted({s + k for s in starts for k in range(Lc)})
    assert covered == list(range(n))
    assert starts[0] == 0 and starts[-1] + Lc == n
    for s in starts:
        idx = SN.clip_input_indices(s, Lc, n)
        assert len(idx) == Lc + 4 and all(0 <= i < n for i in idx)
        assert idx[2:-2] == list(range(s, s + Lc))          # outputs line up with their own frames


def test_shiftnet_authors_layout_on_100_frames():
    # one_len 96 on a 100-frame video: one clip for frames 0..95, then 4..99 for the last 4
    assert SN.clip_starts(100, 96) == [0, 4]
    assert SN.clip_input_indices(0, 96, 100)[:4] == [2, 1, 0, 1]
    assert SN.clip_input_indices(4, 96, 100)[-4:] == [98, 99, 98, 97]


# Wrappers with stand-in networks (subprocess, CPU)

SHIFTNET_STUB = '''
import torch, torch.nn as nn
class GShiftNet(nn.Module):
    def __init__(self, n_features=48, future_frames=1, past_frames=1):
        super().__init__()
        self.w = nn.Parameter(torch.ones(1))
        self.b = nn.Parameter(torch.zeros(1))
        self.p, self.f = past_frames, future_frames
    def forward(self, x):
        # the real GShiftNet calls .view() on its features, which fails on a GPU when the
        # input is not contiguous; the authors feed contiguous tensors
        assert x.is_contiguous(), "input must be contiguous"
        x = x[0]
        return x[self.p:x.shape[0] - self.f] * self.w + self.b
'''

RVRT_MAIN_STUB = '''
def test_video(lq, model, args):
    return model(lq).detach().cpu()
'''
RVRT_NET_STUB = '''
import torch, torch.nn as nn
class RVRT(nn.Module):
    def __init__(self, **kw):
        super().__init__()
        self.w = nn.Parameter(torch.ones(1))
    def forward(self, x):
        assert x.is_contiguous(), "authors feed contiguous tensors"
        return x * self.w
'''


def shiftnet_code(tmp_path, arch="gshift_deblur2.py", bias=0.0):
    """bias 4/255 brings the fake blurry frame (10t) within 1 of its sharp frame (10t+5)."""
    import torch
    code = tmp_path / "Shift-Net"
    d = code / "basicsr" / "models" / "archs"
    d.mkdir(parents=True)
    (d / arch).write_text(SHIFTNET_STUB)
    w = tmp_path / "net_dvd_deblur_small.pth"
    torch.save({"params": {"w": torch.ones(1), "b": torch.full((1,), bias)}}, w)
    return code, w


def rvrt_code(tmp_path):
    import torch
    code = tmp_path / "RVRT"
    (code / "models").mkdir(parents=True)
    (code / "main_test_rvrt.py").write_text(RVRT_MAIN_STUB)
    (code / "models" / "__init__.py").write_text("")
    (code / "models" / "network_rvrt.py").write_text(RVRT_NET_STUB)
    w = tmp_path / "rvrt.pth"
    torch.save({"params": {"w": torch.ones(1)}}, w)
    return code, w


def run_wrapper(script, args):
    r = subprocess.run([sys.executable, str(REPO / "external" / script), *map(str, args)],
                       capture_output=True, text=True, cwd=REPO)
    return r


def assert_outputs_equal_inputs(fake, out, n=N_TEST):
    vno = list(VIDEOS).index(TEST_VIDEO)
    for t in range(n):
        got = np.asarray(Image.open(out / "frames" / TEST_VIDEO / f"{t:05d}.png"))
        assert np.array_equal(got, frame_pixels(vno, t, False)), t
    assert len(list((out / "frames" / TEST_VIDEO).iterdir())) == n


@pytest.mark.parametrize("one_len", [4, 96, 2])
def test_shiftnet_wrapper_restores_every_frame_in_order(fake, tmp_path, one_len):
    code, w = shiftnet_code(tmp_path)
    out = tmp_path / f"o{one_len}"
    r = run_wrapper("infer_shiftnet.py", ["--variant", "s", "--code", code, "--weights", w, "--out", out,
                                          "--dvd-root", fake / "dvd", "--split-file", fake / "splits" / "dvd_test.txt",
                                          "--device", "cpu", "--fp32", "--one-len", one_len])
    assert r.returncode == 0, r.stderr
    assert_outputs_equal_inputs(fake, out)
    rec = json.loads((out / "inference.json").read_text())
    assert rec["status"] == "finished" and rec["frames_written"] == N_TEST and rec["parameters"] == 2
    assert rec["settings"]["one_len"] == one_len and rec["settings"]["authors_one_len"] == 96
    assert len(rec["weights"]["sha256"]) == 64 and rec["videos"][TEST_VIDEO]["clip_starts"][-1] + min(one_len, N_TEST) == N_TEST


def test_shiftnet_wrapper_refuses_output_inside_repo(fake, tmp_path):
    code, w = shiftnet_code(tmp_path)
    r = run_wrapper("infer_shiftnet.py", ["--variant", "s", "--code", code, "--weights", w,
                                          "--out", REPO / "outputs_x", "--dvd-root", fake / "dvd",
                                          "--split-file", fake / "splits" / "dvd_test.txt", "--device", "cpu"])
    assert r.returncode == 2 and "inside the repo" in r.stderr
    assert not (REPO / "outputs_x").exists()


def test_rvrt_wrapper_restores_every_frame_in_order(fake, tmp_path):
    code, w = rvrt_code(tmp_path)
    out = tmp_path / "rv"
    r = run_wrapper("infer_rvrt.py", ["--code", code, "--weights", w, "--out", out, "--dvd-root", fake / "dvd",
                                      "--split-file", fake / "splits" / "dvd_test.txt", "--device", "cpu"])
    assert r.returncode == 0, r.stderr
    assert_outputs_equal_inputs(fake, out)
    rec = json.loads((out / "inference.json").read_text())
    assert rec["settings"]["tile"] == [0, 256, 256] and rec["settings"]["tile_overlap"] == [2, 20, 20]


def test_wrapper_frames_per_video_limit(fake, tmp_path):
    code, w = shiftnet_code(tmp_path)
    out = tmp_path / "lim"
    r = run_wrapper("infer_shiftnet.py", ["--variant", "s", "--code", code, "--weights", w, "--out", out,
                                          "--dvd-root", fake / "dvd", "--split-file", fake / "splits" / "dvd_test.txt",
                                          "--device", "cpu", "--frames-per-video", 3])
    assert r.returncode == 0, r.stderr
    assert_outputs_equal_inputs(fake, out, n=3)


# Scoring

def write_outputs(root, name, frames=None, shift=0, noise=3, limit=None):
    """Fake method output: sharp frame + small noise, written as the wrapper would."""
    folder = root / "out" / "external" / name
    vno = list(VIDEOS).index(TEST_VIDEO)
    n = limit or N_TEST
    rng = np.random.default_rng(0)
    for t in (frames if frames is not None else range(n)):
        src = min(max(t + shift, 0), n - 1)
        img = frame_pixels(vno, src, True).astype(np.int16) + rng.integers(-noise, noise + 1, (*frame_pixels(0, 0, True).shape,))
        X.write_png(folder / "frames" / TEST_VIDEO / f"{t:05d}.png", np.clip(img, 0, 255).astype(np.uint8))
    X.write_json(folder / "inference.json", {"status": "finished", "settings": {"frames_per_video_limit": limit}})
    return folder


def score(root, name, **kw):
    cfg = cfg_for(root, "baseline.yaml")
    kw.setdefault("visuals", None)
    return XE.score_external(cfg, name, device="cpu", counts_root=root, log=lambda m: None, **kw)


def test_scores_equal_an_independent_recomputation(fake):
    folder = write_outputs(fake, "shiftnet_s")
    res = score(fake, "shiftnet_s")
    rows = M.read_per_frame_csv(folder / "eval" / "test" / "per_frame.csv")
    vno = list(VIDEOS).index(TEST_VIDEO)
    assert [int(r["frame"]) for r in rows] == list(range(N_TEST))
    for r in rows:
        t = int(r["frame"])
        out = np.asarray(Image.open(folder / "frames" / TEST_VIDEO / f"{t:05d}.png"))
        gt = frame_pixels(vno, t, True)
        assert float(r["psnr"]) == pytest.approx(M.psnr(out, gt))
        assert float(r["ssim"]) == pytest.approx(M.ssim(out, gt))
    s = json.loads((folder / "eval" / "test" / "summary.json").read_text())
    assert s["status"] == "finished" and s["all_frames"] and s["frames_scored"] == N_TEST
    assert s["shift_check"]["all_ok"] and s["shift_check"]["videos"][TEST_VIDEO]["pairs"] == N_TEST - 1
    assert s["inner_frames"]["frames"] == N_TEST - 4
    inner = [float(r["psnr"]) for r in rows if 2 <= int(r["frame"]) <= N_TEST - 3]
    assert s["inner_frames"]["psnr_mean_over_frames"] == pytest.approx(np.mean(inner))
    assert s["external_model"]["label"] == "Shift-Net-s" and res["experiment"] == "external:shiftnet_s"
    assert all(r["lpips"] != "" for r in rows)


def test_frame_order_mistake_is_caught(fake):
    write_outputs(fake, "shiftnet_s", shift=1, noise=0)
    with pytest.raises(E.EvalError, match="frame-order check failed"):
        score(fake, "shiftnet_s")
    s = json.loads((fake / "out" / "external" / "shiftnet_s" / "eval" / "test" / "summary.json").read_text())
    assert s["status"] == "shift_check_failed"


def test_missing_and_extra_frames_are_refused(fake):
    write_outputs(fake, "rvrt", frames=range(N_TEST - 1))
    with pytest.raises(E.EvalError, match="1 frames missing"):
        score(fake, "rvrt")
    write_outputs(fake, "rvrt")
    X.write_png(fake / "out" / "external" / "rvrt" / "frames" / TEST_VIDEO / "00099.png", np.zeros((2, 2, 3), np.uint8))
    with pytest.raises(E.EvalError, match="not expected frames"):
        score(fake, "rvrt")


def test_wrong_size_is_refused(fake):
    folder = write_outputs(fake, "rvrt")
    X.write_png(folder / "frames" / TEST_VIDEO / "00002.png", np.zeros((4, 4, 3), np.uint8))
    with pytest.raises(E.EvalError, match="external output is uint8"):
        score(fake, "rvrt")


def test_needs_finished_inference_record_and_test_split(fake):
    folder = write_outputs(fake, "rvrt")
    X.write_json(folder / "inference.json", {"status": "running", "settings": {}})
    with pytest.raises(E.EvalError, match="not finished"):
        score(fake, "rvrt")
    (folder / "inference.json").unlink()
    with pytest.raises(E.EvalError, match="inference.json is missing"):
        score(fake, "rvrt")
    with pytest.raises(E.EvalError, match="test split only"):
        score(fake, "rvrt", split="val")
    with pytest.raises(E.EvalError, match="unknown model"):
        score(fake, "edvr")


def test_smoke_limits_need_smoke_name_and_matching_inference(fake):
    write_outputs(fake, "shiftnet_s", limit=3)
    with pytest.raises(E.EvalError, match="smoke"):
        score(fake, "shiftnet_s", frames_per_video=3)
    write_outputs(fake, "smoke_shiftnet_s", limit=3)
    res = score(fake, "smoke_shiftnet_s", frames_per_video=3, lpips=False)
    assert res["frames_scored"] == 3 and res["frame_limit"] == "first3pervideo"
    write_outputs(fake, "smoke_rvrt", limit=None)
    with pytest.raises(E.EvalError, match="frames_per_video=None"):
        score(fake, "smoke_rvrt", frames_per_video=3, lpips=False)


def test_visuals_for_chosen_frames_only(fake):
    folder = write_outputs(fake, "shiftnet_s")
    score(fake, "shiftnet_s", visuals=[(TEST_VIDEO, 4), ("IMG_0030", 34)])   # IMG_0030 is not in the fake data
    vis = folder / "eval" / "test" / "PRIVATE_visuals"
    assert (vis / "README_PRIVATE.txt").exists() and [p.name for p in vis.glob("*.png")] == ["tstA_00004.png"]
    assert XE.QUALITATIVE_FRAMES == [("IMG_0030", 34), ("IMG_0033", 30), ("720p_240fps_2", 70),
                                     ("IMG_0021", 41), ("IMG_0037", 16)]


def test_model_list_matches_the_wrappers():
    for name, info in XE.EXTERNAL_MODELS.items():
        assert (REPO / info["script"]).exists(), name
    assert SN.VARIANTS["s"][1] == XE.EXTERNAL_MODELS["shiftnet_s"]["weights_file"]
    assert SN.VARIANTS["plus"][1] == XE.EXTERNAL_MODELS["shiftnet_plus"]["weights_file"]


# Runner

def test_runner_runs_inference_then_scores(fake, tmp_path):
    code, w = shiftnet_code(tmp_path, bias=4 / 255)
    sets = [x for s in [f"paths.dvd_root={fake / 'dvd'}", f"paths.outputs_root={fake / 'out'}",
                        f"data.splits.test={fake / 'splits' / 'dvd_test.txt'}", "data.expected_videos.test=1",
                        f"data.expected_frames.test={N_TEST}", "data.frame_source=files"] for x in ("--set", s)]
    args = ["--model", "shiftnet_s", "--python", sys.executable, "--code", str(code), "--weights", str(w),
            "--device", "cpu", "--frames-per-video", "4", "--no-lpips", "--allow-dirty", "--skip-tests",
            "--counts-root", str(fake), *sets, "--extra", "--fp32"]
    rc = RX.main(args)
    assert rc == 0
    folder = fake / "out" / "external" / "smoke_shiftnet_s"
    s = json.loads((folder / "eval" / "test_first4pervideo" / "summary.json").read_text())
    assert s["status"] == "finished" and s["frames_scored"] == 4
    assert json.loads((folder / "inference.json").read_text())["settings"]["precision"] == "fp32"
    runs = sorted((fake / "out" / "runs").iterdir())
    st = json.loads((runs[-1] / "status.json").read_text())
    assert st["status"] == "ok" and [x["name"] for x in st["steps"]] == ["inference", "score"]
    # a second inference into the same folder is refused; --skip-inference scores again
    assert RX.main(args) == 1
    assert RX.main([a for a in args if a not in ("--extra", "--fp32")] + ["--skip-inference"]) == 0
