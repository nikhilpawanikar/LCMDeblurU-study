"""RVRT (Liang et al., NeurIPS 2022), DVD model, on the DVD test videos, inference only."""

from __future__ import annotations

import argparse
import sys
import time
from argparse import Namespace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ext_common as X  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
TASK = "004_RVRT_videodeblurring_DVD_16frames"
WEIGHTS_URL = f"https://github.com/JingyunLiang/RVRT/releases/download/v0.0/{TASK}.pth"
# main_test_rvrt.prepare_model_dataset, task 004 (commit a5d406c)
NET_KWARGS = dict(upscale=1, clip_size=2, img_size=[2, 64, 64], window_size=[2, 8, 8], num_blocks=[1, 2, 1],
                  depths=[2, 2, 2], embed_dims=[192, 192, 192], num_heads=[6, 6, 6],
                  inputconv_groups=[1, 3, 3, 3, 3, 3], deformable_groups=12, attention_heads=12,
                  attention_window=[3, 3], cpu_cache_length=100)
TEST_ARGS = dict(scale=1, window_size=[2, 8, 8], nonblind_denoising=False)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    X.common_args(ap)
    ap.add_argument("--tile", type=int, nargs=3, default=[0, 256, 256],
                    help="frames, height, width per test call (authors' DVD README: 0 256 256)")
    ap.add_argument("--tile-overlap", type=int, nargs=3, default=[2, 20, 20])
    a = ap.parse_args(argv)

    code, out = Path(a.code).expanduser(), Path(a.out).expanduser()
    X.check_outside(out, REPO)
    if not (code / "main_test_rvrt.py").exists():
        raise X.ExternalError(f"no main_test_rvrt.py in {code}: is --code the RVRT repository?")
    sys.path.insert(0, str(code))     # RVRT's own packages: models, utils, data
    import torch
    import main_test_rvrt as RT       # noqa: E402  (compiles the CUDA op on first import)
    from models.network_rvrt import RVRT  # noqa: E402

    videos = X.read_split(a.split_file)
    if a.videos:
        missing = sorted(set(a.videos) - set(videos))
        if missing:
            raise X.ExternalError(f"videos not in the split: {missing}")
        videos = [v for v in videos if v in a.videos]
    weights = Path(a.weights).expanduser()
    device = torch.device(a.device)
    net = RVRT(**NET_KWARGS)
    state = torch.load(weights, map_location="cpu")
    net.load_state_dict(state["params"] if "params" in state else state, strict=True)
    net = net.to(device).eval()
    targs = Namespace(tile=list(a.tile), tile_overlap=list(a.tile_overlap), **TEST_ARGS)

    rec = X.Recorder(out, {
        "model": "RVRT", "task": TASK, "weights_url": WEIGHTS_URL,
        "code": {"path": str(code), **X.git_commit(code)},
        "weights": {"path": str(weights), "sha256": X.sha256_file(weights)},
        "parameters": X.count_parameters(net),
        "settings": {"tile": list(a.tile), "tile_overlap": list(a.tile_overlap), **TEST_ARGS,
                     "net_kwargs": NET_KWARGS, "precision": "fp32 (as the authors)",
                     "temporal_ends": "authors' code (whole video in one call, reflection pad to an even length)",
                     "frames_per_video_limit": a.frames_per_video, "input_reader": "Pillow, uint8 RGB",
                     "output_rounding": "rint(clamp(0,1)*255), PNG"},
        "split_file": str(a.split_file), "dvd_root": str(a.dvd_root), "videos_requested": videos,
        "environment": X.environment(device), "argv": sys.argv,
    })
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t_all = time.perf_counter()
    with torch.no_grad():
        for v in videos:
            files = X.list_frames(a.dvd_root, v, a.blurry_subdir)
            if a.frames_per_video:
                files = files[: a.frames_per_video]
            frames = np.stack([X.read_rgb(p) for p in files])           # T,H,W,3 uint8
            n, h, w = frames.shape[:3]
            lq = torch.from_numpy(frames).permute(0, 3, 1, 2).contiguous().float().div_(255.0).unsqueeze(0).to(device)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t = time.perf_counter()
            y = RT.test_video(lq, net, targs)                           # 1,T,3,H,W on the CPU
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            net_s = time.perf_counter() - t
            if tuple(y.shape) != (1, n, 3, h, w):
                raise X.ExternalError(f"{v}: output shape {tuple(y.shape)}, expected {(1, n, 3, h, w)}")
            y = y[0].float().clamp_(0, 1).permute(0, 2, 3, 1).numpy()
            for k, p in enumerate(files):
                X.write_png(out / "frames" / v / f"{p.stem}.png", X.to_uint8(y[k]))
            rec.video(v, frames=n, height=h, width=w, net_seconds=round(net_s, 3))
            print(f"{v}: {n} frames, {1000 * net_s / n:.1f} ms/frame", flush=True)
            del lq, y
    extra = {"wall_seconds": round(time.perf_counter() - t_all, 2)}
    if device.type == "cuda":
        extra["peak_gpu_allocated_mib"] = round(torch.cuda.max_memory_allocated(device) / 2**20, 1)
    rec.finish(**extra)
    print(f"done: {rec.data['frames_written']} frames, {rec.data['net_ms_per_frame']} ms/frame -> {out}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except X.ExternalError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        raise SystemExit(2)
