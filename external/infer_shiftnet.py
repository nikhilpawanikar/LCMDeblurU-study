"""Shift-Net+ / Shift-Net-s (Li et al., CVPR 2023) on the DVD test videos, inference only."""

from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ext_common as X  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
VARIANTS = {
    # variant: (arch file, authors' DVD weights file name, authors' one_len for DVD, name)
    "plus": ("gshift_deblur1.py", "net_dvd_deblur.pth", 48, "Shift-Net+"),
    "s": ("gshift_deblur2.py", "net_dvd_deblur_small.pth", 96, "Shift-Net-s"),
}
PAST = FUTURE = 2
SIZE_MULTIPLE = 4


def load_arch(code: Path, arch_file: str):
    path = code / "basicsr" / "models" / "archs" / arch_file
    if not path.exists():
        raise X.ExternalError(f"no {path}: is --code the Shift-Net repository?")
    spec = importlib.util.spec_from_file_location(f"shiftnet_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.GShiftNet


def clip_starts(n: int, one_len: int) -> list[int]:
    """Start frames of the output windows [s, s+L) that cover 0..n-1; the last one ends at n."""
    L = min(one_len, n)
    starts = list(range(0, n - L + 1, L))
    if starts[-1] + L < n:
        starts.append(n - L)
    return starts


def clip_input_indices(s: int, L: int, n: int) -> list[int]:
    """Frame indices fed for outputs s..s+L-1: 2 before, 2 after, reflected at the ends."""
    return [X.reflect_index(i, n) for i in range(s - PAST, s + L + FUTURE)]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    X.common_args(ap)
    ap.add_argument("--variant", required=True, choices=sorted(VARIANTS))
    ap.add_argument("--one-len", type=int, default=None,
                    help="output frames per forward call (default: the authors' value; lower only if out of memory)")
    ap.add_argument("--fp32", action="store_true", help="run in fp32 instead of the authors' fp16 (recorded)")
    a = ap.parse_args(argv)

    import torch
    import torch.nn.functional as F

    arch_file, weights_name, authors_len, label = VARIANTS[a.variant]
    one_len = a.one_len or authors_len
    code, out = Path(a.code).expanduser(), Path(a.out).expanduser()
    X.check_outside(out, REPO)
    weights = Path(a.weights).expanduser()
    if weights.name != weights_name:
        print(f"WARNING: weights file is {weights.name}; the authors' DVD file for {label} is {weights_name}")
    videos = X.read_split(a.split_file)
    if a.videos:
        missing = sorted(set(a.videos) - set(videos))
        if missing:
            raise X.ExternalError(f"videos not in the split: {missing}")
        videos = [v for v in videos if v in a.videos]

    device = torch.device(a.device)
    GShiftNet = load_arch(code, arch_file)
    net = GShiftNet(future_frames=FUTURE, past_frames=PAST)
    state = torch.load(weights, map_location="cpu")
    net.load_state_dict(state["params"] if "params" in state else state, strict=True)
    dtype = torch.float32 if a.fp32 else torch.float16
    net = net.to(device=device, dtype=dtype).eval()

    rec = X.Recorder(out, {
        "model": label, "variant": a.variant, "task": "DVD video deblurring, inference only",
        "code": {"path": str(code), **X.git_commit(code), "arch_file": arch_file},
        "weights": {"path": str(weights), "sha256": X.sha256_file(weights), "authors_file_name": weights_name},
        "parameters": X.count_parameters(net),
        "settings": {"one_len": one_len, "authors_one_len": authors_len, "past_frames": PAST,
                     "future_frames": FUTURE, "precision": "fp32" if a.fp32 else "fp16 (as the authors)",
                     "size_multiple": SIZE_MULTIPLE, "spatial_padding": "reflect, cropped back",
                     "temporal_ends": "reflection (frame -1 = frame 1); authors skip the first and last 2 frames",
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
            n = len(files)
            frames = [X.read_rgb(p) for p in files]
            h, w = frames[0].shape[:2]
            if any(f.shape != frames[0].shape for f in frames):
                raise X.ExternalError(f"{v}: frames differ in size")
            done = [False] * n
            net_s = 0.0
            starts = clip_starts(n, one_len)
            L = min(one_len, n)
            for s in starts:
                idx = clip_input_indices(s, L, n)
                # contiguous NCHW like the authors (np.ascontiguousarray): channels-last input makes
                # torch keep channels-last features, and GShiftNet.channel_shift uses .view()
                x = torch.from_numpy(np.stack([frames[i] for i in idx])).permute(0, 3, 1, 2).contiguous()
                x = x.to(device=device, dtype=torch.float32).div_(255.0)
                ph, pw = (-h) % SIZE_MULTIPLE, (-w) % SIZE_MULTIPLE
                if ph or pw:
                    x = F.pad(x, (0, pw, 0, ph), mode="reflect")
                x = x.to(dtype).unsqueeze(0)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                t = time.perf_counter()
                y = net(x)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                net_s += time.perf_counter() - t
                if y.shape[0] != L:
                    raise X.ExternalError(f"{v}: clip of {len(idx)} frames gave {y.shape[0]} outputs, expected {L}")
                y = y[:, :, :h, :w].float().clamp_(0, 1).permute(0, 2, 3, 1).cpu().numpy()
                for k in range(L):
                    t_out = s + k
                    if done[t_out]:
                        continue
                    X.write_png(out / "frames" / v / f"{files[t_out].stem}.png", X.to_uint8(y[k]))
                    done[t_out] = True
                del x, y
            if not all(done):
                raise X.ExternalError(f"{v}: frames not restored: {[i for i, d in enumerate(done) if not d]}")
            rec.video(v, frames=n, height=h, width=w, clips=len(starts), clip_starts=starts,
                      net_seconds=round(net_s, 3))
            print(f"{v}: {n} frames, {len(starts)} clips, {1000 * net_s / n:.1f} ms/frame", flush=True)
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
