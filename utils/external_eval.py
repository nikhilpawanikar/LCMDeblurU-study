"""Scoring published models' outputs on the DVD test set with our scorer."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import numpy as np

from utils.evaluate import (EvalError, _utc, _write_json, check_private_location, frame_indices,
                            frame_limit_tag, make_lpips, score_split, split_folder)

# Published models we rescore. Published PSNR = the authors' own DVD number (sanity check only).
EXTERNAL_MODELS = {
    "shiftnet_s": {"label": "Shift-Net-s", "paper": "Li et al., CVPR 2023", "script": "external/infer_shiftnet.py",
                   "script_args": ["--variant", "s"], "weights_file": "net_dvd_deblur_small.pth",
                   "published_psnr": 34.18, "licence": "no licence file in the repository (research use only)",
                   "code_url": "https://github.com/dasongli1/Shift-Net"},
    "shiftnet_plus": {"label": "Shift-Net+", "paper": "Li et al., CVPR 2023", "script": "external/infer_shiftnet.py",
                      "script_args": ["--variant", "plus"], "weights_file": "net_dvd_deblur.pth",
                      "published_psnr": 34.69, "licence": "no licence file in the repository (research use only)",
                      "code_url": "https://github.com/dasongli1/Shift-Net"},
    "rvrt": {"label": "RVRT", "paper": "Liang et al., NeurIPS 2022", "script": "external/infer_rvrt.py",
             "script_args": [], "weights_file": "004_RVRT_videodeblurring_DVD_16frames.pth",
             "published_psnr": 34.30, "licence": "CC-BY-NC 4.0",
             "code_url": "https://github.com/JingyunLiang/RVRT"},
}

# Test frames used in the qualitative figures (0-based index = file name number).
QUALITATIVE_FRAMES = [("IMG_0030", 34), ("IMG_0033", 30), ("720p_240fps_2", 70), ("IMG_0021", 41), ("IMG_0037", 16)]
INNER_EDGE = 2   # frames left out at each end for the "inner frames" score


def external_dir(cfg: dict, name: str) -> Path:
    return Path(cfg["paths"]["outputs_root"]) / "external" / name


def identity_cfg(cfg: dict) -> dict:
    """The config with neighbours switched off: only the reference frame and the sharp frame are
    read.
    """
    return {**cfg, "model": {**cfg["model"], "neighbours": {**cfg["model"]["neighbours"], "mode": "none", "top_k": 0},
                             "use_warping": False, "use_gating": False}}


class ExternalFrames:
    """The saved outputs of one method: <root>/<video>/<stem>.png, exactly the expected set."""

    def __init__(self, root: Path, expected: dict[str, list[str]]):
        self.root = Path(root)
        if not self.root.is_dir():
            raise EvalError(f"no output folder {self.root}")
        problems = []
        extra_videos = sorted(p.name for p in self.root.iterdir() if p.is_dir() and p.name not in expected)
        if extra_videos:
            problems.append(f"videos that are not being scored: {extra_videos}")
        for video, files in expected.items():
            want = {Path(f).stem + ".png" for f in files}
            folder = self.root / video
            have = {p.name for p in folder.iterdir() if p.is_file()} if folder.is_dir() else set()
            missing, extra = sorted(want - have), sorted(have - want)
            if missing:
                problems.append(f"{video}: {len(missing)} frames missing, e.g. {missing[:5]}")
            if extra:
                problems.append(f"{video}: {len(extra)} files that are not expected frames, e.g. {extra[:5]}")
        if problems:
            raise EvalError(f"{self.root} does not hold exactly the frames to score:\n  " + "\n  ".join(problems))

    def __call__(self, video: str, frame: int, file: str) -> np.ndarray:
        from PIL import Image
        p = self.root / video / (Path(file).stem + ".png")
        with Image.open(p) as im:
            im.load()
            if im.mode != "RGB":
                raise EvalError(f"{p}: image mode {im.mode}, expected RGB")
            return np.asarray(im, dtype=np.uint8).copy()


def read_inference_record(folder: Path, frames_per_video: int | None) -> dict:
    p = folder / "inference.json"
    if not p.exists():
        raise EvalError(f"{p} is missing: run the model through external/infer_*.py (scripts/run_external.py)")
    rec = json.loads(p.read_text("utf-8"))
    if rec.get("status") != "finished":
        raise EvalError(f"{p}: inference status is {rec.get('status')!r}, not finished")
    limit = (rec.get("settings") or {}).get("frames_per_video_limit")
    if limit != frames_per_video:
        raise EvalError(f"inference ran with frames_per_video={limit}, scoring asks for {frames_per_video}")
    return rec


def inner_frame_scores(rows: list[dict], edge: int = INNER_EDGE) -> dict:
    """Mean over frames edge .. N-1-edge of every video (N = frames scored in that video)."""
    n: dict[str, int] = {}
    for r in rows:
        n[r["video"]] = max(n.get(r["video"], 0), int(r["frame"]) + 1)
    keep = [r for r in rows if edge <= int(r["frame"]) <= n[r["video"]] - 1 - edge]
    out = {"frames": len(keep), "rule": f"frames {edge} .. N-{edge + 1} of every video (Shift-Net's own script "
                                        "scores these on 100-frame videos)"}
    for m in ("psnr", "ssim", "lpips"):
        vals = [float(r[m]) for r in keep if r.get(m) not in (None, "")]
        out[f"{m}_mean_over_frames"] = statistics.fmean(vals) if vals else None
    return out


def score_external(cfg: dict, name: str, split: str = "test", device: str = "auto", lpips: bool = True,
                   frames_per_video: int | None = None, visuals: list[tuple[str, int]] | None = QUALITATIVE_FRAMES,
                   counts_root: Path | None = None, num_workers: int = 0, folder: Path | None = None,
                   log=print) -> dict:
    """Score <outputs_root>/external/<name>/frames with our metrics; returns summary.json's
    content.
    """
    from utils import metrics as M
    from utils.compute import pick_device

    if split != "test":
        raise EvalError("published models are scored on the test split only: they were trained on DVD's 61 "
                        "training videos, which include our 4 validation videos")
    M.check_config(cfg)
    tag = frame_limit_tag(None, frames_per_video)
    if (tag or not lpips) and not name.startswith("smoke"):
        raise EvalError("frame limits and no-LPIPS are for smoke tests only (name must start with 'smoke')")
    if not tag and name not in EXTERNAL_MODELS:
        raise EvalError(f"unknown model {name!r}; known: {sorted(EXTERNAL_MODELS)}")
    folder = Path(folder) if folder else external_dir(cfg, name)
    check_private_location(folder)
    inf = read_inference_record(folder, frames_per_video)
    device = pick_device(device)

    from dataloaders.dvd import DVDEvalDataset
    base = identity_cfg(cfg)
    ds = DVDEvalDataset(base, split, counts_root=counts_root)
    idx = frame_indices(ds, None, frames_per_video)
    expected: dict[str, list[str]] = {}
    scored = set()
    for i in idx:
        vi, t = ds.items[i]
        v = ds.videos[vi]
        expected.setdefault(v.name, []).append(v.blurry[t].name)
        scored.add((v.name, t))
    frames = ExternalFrames(folder / "frames", expected)
    vis = None
    if visuals:
        names = {v.name for v in ds.videos}
        vis = [(v, f) for v, f in visuals if v in names]       # the fake test data has other videos
        missing = [f"{v}:{f}" for v, f in vis if (v, f) not in scored]
        if missing and not tag:
            raise EvalError(f"qualitative frames {missing} are not among the frames scored")
        vis = [(v, f) for v, f in vis if (v, f) in scored]
    del ds

    out_dir = folder / "eval" / split_folder(split, tag)
    check_private_location(out_dir)
    info = EXTERNAL_MODELS.get(name.removeprefix("smoke_"), {})
    log(f"scoring {info.get('label', name)} outputs on {split} ({len(idx)} frames) from {folder / 'frames'}")
    summary = score_split(base, split, None, device, out_dir, make_lpips(device, lpips), idx, counts_root,
                          num_workers=num_workers, visuals=vis, log=log, external=frames)
    rows = M.read_per_frame_csv(out_dir / "per_frame.csv")
    result = {**summary, "status": "finished", "time_utc": _utc(), "experiment": f"external:{name}",
              "external_model": {"name": name, **info}, "inference": inf, "frame_limit": tag or None,
              "inner_frames": inner_frame_scores(rows), "protocol_version": cfg.get("protocol_version"),
              "note": "Published model, released DVD weights, inference only. Trained by its authors on "
                      "DVD's 61 training videos (incl. our 4 validation videos, none of the 10 test videos). "
                      "Inference speed is from inference.json, on the GPU that ran it, not the reference GPU."}
    if not summary["shift_check"]["all_ok"]:
        result["status"] = "shift_check_failed"
        _write_json(out_dir / "summary.json", result)
        bad = [v for v, r in summary["shift_check"]["videos"].items() if not r["ok"]]
        raise EvalError(f"frame-order check failed for {bad}: an output matches a neighbouring sharp frame "
                        f"better than its own (see {out_dir / 'summary.json'})")
    _write_json(out_dir / "summary.json", result)
    s = summary["splits"][split]
    lp = f", LPIPS {s['lpips_mean_over_frames']:.4f}" if s.get("lpips_mean_over_frames") is not None else ""
    inner = result["inner_frames"]["psnr_mean_over_frames"]
    inner_txt = f"{inner:.4f} dB" if inner is not None else "n/a (videos too short)"
    log(f"{info.get('label', name)} {split}: PSNR {s['psnr_mean_over_frames']:.4f} dB, "
        f"SSIM {s['ssim_mean_over_frames']:.4f}{lp} over {s['frames']} frames; inner frames PSNR "
        f"{inner_txt}; published PSNR {info.get('published_psnr', 'n/a')} (their protocol) -> {out_dir}")
    return result
