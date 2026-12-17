"""Image quality metrics for DVD."""

from __future__ import annotations

import csv
import json
import math
from importlib import metadata
from pathlib import Path
from typing import Iterable

import numpy as np

# The exact SSIM call. Kept here and checked against configs/defaults.yaml
# (check_config), so the code and the config cannot drift apart.
SSIM_KWARGS = {"gaussian_weights": True, "sigma": 1.5, "use_sample_covariance": False,
               "data_range": 255, "channel_axis": 2}
LPIPS_NET = "alex"
LPIPS_VERSION = "0.1"
MAX_VALUE = 255.0

DEFINITION = {
    "scored_image": "clamp to [0,1], x255, round half to even (numpy.rint), uint8, RGB, HxWx3, "
                    "native size, no border crop",
    "psnr": "own: 10*log10(255^2/MSE), MSE in float64 over all pixels and 3 channels of one frame; "
            "identical frames = +inf",
    "ssim": "skimage.metrics.structural_similarity(" +
            ", ".join(f"{k}={v!r}" for k, v in SSIM_KWARGS.items()) + ")",
    "lpips": f"lpips package, net={LPIPS_NET}, version={LPIPS_VERSION}, inputs uint8 mapped to [-1,1] "
             "(optional extra)",
    "aggregate": "per frame; split score = mean over all frames; per-video means also reported",
}


class MetricError(ValueError):
    """Images that cannot be scored under the protocol (wrong shape, type, ...)."""


# Converting network output to the saved image

def to_uint8(img) -> np.ndarray:
    """Float image in [0, 1] (H x W x 3 numpy, or 3 x H x W / 1 x 3 x H x W torch tensor) -> the
    saved uint8 H x W x 3 image: clamp to [0, 1], x255, round. uint8 input is returned unchanged
    (as H x W x 3).
    """
    if hasattr(img, "detach"):  # torch tensor: to CPU numpy, channels last
        t = img.detach()
        if t.ndim == 4:
            if t.shape[0] != 1:
                raise MetricError(f"expected one image, got a batch of {t.shape[0]}")
            t = t[0]
        if t.ndim != 3 or t.shape[0] != 3:
            raise MetricError(f"tensor must be 3 x H x W, got {tuple(t.shape)}")
        img = t.permute(1, 2, 0).cpu().numpy()
    img = np.asarray(img)
    if img.ndim != 3 or img.shape[2] != 3:
        raise MetricError(f"image must be H x W x 3 (RGB), got shape {img.shape}")
    if img.dtype == np.uint8:
        return img
    if not np.issubdtype(img.dtype, np.floating):
        raise MetricError(f"expected a float image in [0, 1] or uint8, got {img.dtype}")
    if not np.all(np.isfinite(img)):
        raise MetricError("image contains NaN or inf")
    return np.rint(np.clip(img.astype(np.float64), 0.0, 1.0) * MAX_VALUE).astype(np.uint8)


def _check_pair(pred: np.ndarray, gt: np.ndarray) -> None:
    for name, a in (("prediction", pred), ("ground truth", gt)):
        if not isinstance(a, np.ndarray) or a.dtype != np.uint8:
            raise MetricError(f"{name} must be a uint8 numpy array (use to_uint8 first), "
                              f"got {getattr(a, 'dtype', type(a))}")
        if a.ndim != 3 or a.shape[2] != 3:
            raise MetricError(f"{name} must be H x W x 3 (RGB), got shape {a.shape}")
    if pred.shape != gt.shape:
        raise MetricError(f"prediction {pred.shape} and ground truth {gt.shape} differ in size "
                          "(crop the padded output back first, utils/padding.crop_back)")


# Metrics on one frame (uint8 H x W x 3)

def psnr(pred: np.ndarray, gt: np.ndarray) -> float:
    _check_pair(pred, gt)
    diff = pred.astype(np.float64) - gt.astype(np.float64)
    mse = float(np.mean(diff * diff))
    if mse == 0.0:
        return math.inf
    return 10.0 * math.log10(MAX_VALUE * MAX_VALUE / mse)


def ssim(pred: np.ndarray, gt: np.ndarray) -> float:
    from skimage.metrics import structural_similarity
    _check_pair(pred, gt)
    if min(pred.shape[:2]) < 11:
        raise MetricError(f"SSIM needs frames of at least 11 x 11 pixels, got {pred.shape[:2]}")
    return float(structural_similarity(pred, gt, **SSIM_KWARGS))


class LPIPS:
    """LPIPS scorer (optional). Built once, then called per frame."""

    def __init__(self, device: str = "cpu", pretrained_backbone: bool = True):
        import torch
        try:
            import lpips
        except ImportError as e:
            raise MetricError("LPIPS needs the 'lpips' package (pinned in requirements.txt)") from e
        self.torch = torch
        self.device = device
        self.pretrained_backbone = pretrained_backbone
        self.model = lpips.LPIPS(net=LPIPS_NET, version=LPIPS_VERSION,
                                 pnet_rand=not pretrained_backbone, verbose=False).to(device).eval()

    def _tensor(self, img: np.ndarray):
        t = self.torch.from_numpy(np.ascontiguousarray(img)).to(self.device)
        return (t.permute(2, 0, 1)[None].float() / 127.5) - 1.0   # uint8 0..255 -> [-1, 1]

    def __call__(self, pred: np.ndarray, gt: np.ndarray) -> float:
        _check_pair(pred, gt)
        with self.torch.no_grad():
            return float(self.model(self._tensor(pred), self._tensor(gt)).item())

    def record(self) -> dict:
        return {"net": LPIPS_NET, "version": LPIPS_VERSION, "device": self.device,
                "pretrained_backbone": self.pretrained_backbone}


def score_frame(pred, gt, lpips_scorer: LPIPS | None = None) -> dict:
    """All metrics for one frame. ``pred`` may be float in [0, 1] or uint8; ``gt`` likewise."""
    p, g = to_uint8(pred), to_uint8(gt)
    out = {"height": int(p.shape[0]), "width": int(p.shape[1]),
           "psnr": psnr(p, g), "ssim": ssim(p, g)}
    if lpips_scorer is not None:
        out["lpips"] = lpips_scorer(p, g)
    return out


# Scoring many frames in parallel processes

def _score_in_worker(pred: np.ndarray, gt: np.ndarray) -> dict:
    return score_frame(pred, gt)


class ParallelScorer:
    """PSNR and SSIM of many frames in parallel processes, returned in submission order."""

    def __init__(self, processes: int = 0):
        from collections import deque
        self.processes = max(0, int(processes))
        self._pending = deque()
        self._pool = None
        if self.processes > 0:
            import multiprocessing as mp
            from concurrent.futures import ProcessPoolExecutor
            # spawn, not fork: the caller may already hold CUDA and torch threads.
            self._pool = ProcessPoolExecutor(self.processes, mp_context=mp.get_context("spawn"))

    def submit(self, key, pred, gt) -> list:
        p, g = to_uint8(pred), to_uint8(gt)
        if self._pool is None:
            self._pending.append((key, score_frame(p, g)))
        else:
            self._pending.append((key, self._pool.submit(_score_in_worker, p, g)))
        return self._drain(limit=2 * self.processes)

    def finish(self) -> list:
        """Wait for every frame still being scored; results in submission order."""
        return self._drain(limit=0)

    def _drain(self, limit: int) -> list:
        out = []
        while self._pending:
            key, f = self._pending[0]
            is_future = hasattr(f, "result")
            if len(self._pending) <= limit and is_future and not f.done():
                break
            self._pending.popleft()
            out.append((key, f.result() if is_future else f))
        return out

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


# Recording per-frame values and summarising them

FRAME_FIELDS = ["split", "video", "frame", "file", "height", "width", "psnr", "ssim", "lpips"]
METRICS = ("psnr", "ssim", "lpips")


def _mean(values: list[float]) -> float | None:
    return float(np.mean(values)) if values else None


def summarise(rows: Iterable[dict]) -> dict:
    """Per-video and per-split tables from per-frame rows (dicts or rows read from the CSV)."""
    by_split: dict[str, dict[str, list[dict]]] = {}
    for r in rows:
        by_split.setdefault(str(r["split"]), {}).setdefault(str(r["video"]), []).append(r)

    def val(r, m):
        v = r.get(m)
        return None if v in (None, "") else float(v)

    out = {}
    for split, videos in by_split.items():
        per_video, split_vals = {}, {m: [] for m in METRICS}
        for video, frames in videos.items():
            entry = {"frames": len(frames)}
            for m in METRICS:
                vals = [v for v in (val(r, m) for r in frames) if v is not None]
                split_vals[m] += vals
                entry[m] = _mean(vals)
                entry[f"{m}_frames"] = len(vals)
            per_video[video] = entry
        s = {"videos": len(videos), "frames": sum(len(f) for f in videos.values())}
        for m in METRICS:
            s[f"{m}_mean_over_frames"] = _mean(split_vals[m])
            s[f"{m}_frames"] = len(split_vals[m])
            vmeans = [e[m] for e in per_video.values() if e[m] is not None]
            s[f"{m}_mean_of_video_means"] = _mean(vmeans)
        s["psnr_infinite_frames"] = sum(1 for v in split_vals["psnr"] if math.isinf(v))
        out[split] = {"summary": s, "per_video": per_video}
    return out


def package_versions() -> dict:
    vers = {}
    for name in ("scikit-image", "numpy", "lpips", "torch", "torchvision"):
        try:
            vers[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            vers[name] = None
    return vers


class MetricsRecorder:
    """Collect per-frame scores, then write per_frame.csv, per_video.csv and summary.json."""

    def __init__(self):
        self.rows: list[dict] = []

    def add(self, split: str, video: str, frame: int, file: str, scores: dict) -> None:
        row = {"split": split, "video": video, "frame": int(frame), "file": file}
        row.update({k: scores.get(k) for k in FRAME_FIELDS[4:]})
        self.rows.append(row)

    def write(self, out_dir: str | Path, extra: dict | None = None) -> dict:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "per_frame.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FRAME_FIELDS)
            w.writeheader()
            for r in self.rows:
                w.writerow({k: ("" if r.get(k) is None else
                                (repr(r[k]) if isinstance(r[k], float) else r[k])) for k in FRAME_FIELDS})
        tables = summarise(self.rows)
        with open(out_dir / "per_video.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["split", "video", "frames", "psnr", "ssim", "lpips", "lpips_frames"])
            for split, t in tables.items():
                for video, e in t["per_video"].items():
                    w.writerow([split, video, e["frames"], e["psnr"], e["ssim"], e["lpips"], e["lpips_frames"]])
        summary = {"definition": DEFINITION, "packages": package_versions(),
                   "splits": {s: t["summary"] for s, t in tables.items()}, **(extra or {})}
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=1), "utf-8")
        return summary


def read_per_frame_csv(path: str | Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# Config check

def check_config(cfg: dict) -> None:
    """Refuse to score if the config's metric settings differ from this module."""
    ev = cfg["evaluation"]
    want = {"color_space": "rgb", "bit_depth": 8, "border_crop": 0,
            "psnr_impl": {"name": "own_numpy", "to_uint8": "round"},
            "ssim_impl": {"name": "skimage.metrics.structural_similarity", **SSIM_KWARGS},
            "lpips_impl": {"name": "lpips", "net": LPIPS_NET, "version": LPIPS_VERSION}}
    for key, value in want.items():
        if ev.get(key) != value:
            raise MetricError(f"evaluation.{key} = {ev.get(key)!r}, but utils/metrics.py implements "
                              f"{value!r}; change both together (and bump the protocol version)")
