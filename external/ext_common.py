"""Shared helpers for running published models (inference only) on the DVD test videos."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


class ExternalError(RuntimeError):
    pass


def reflect_index(i: int, n: int) -> int:
    """Index i (may be < 0 or >= n) mapped into 0..n-1 by reflection without repeating the edge."""
    if n < 2:
        raise ExternalError(f"a video needs at least 2 frames for reflection, got {n}")
    period = 2 * (n - 1)
    i = i % period
    return i if i < n else period - i


def read_split(split_file: str | Path) -> list[str]:
    names = [ln.strip() for ln in Path(split_file).read_text("utf-8").splitlines()]
    names = [n for n in names if n and not n.startswith("#")]
    if len(set(names)) != len(names):
        raise ExternalError(f"{split_file} lists a video twice")
    return names


def list_frames(dvd_root: str | Path, video: str, blurry_subdir: str = "input") -> list[Path]:
    folder = Path(dvd_root).expanduser() / video / blurry_subdir
    if not folder.is_dir():
        raise ExternalError(f"no frame folder {folder}")
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if not files:
        raise ExternalError(f"no frames in {folder}")
    if len({p.stem for p in files}) != len(files):
        raise ExternalError(f"{folder}: two frames share a file stem")
    return files


def read_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        im.load()
        if im.mode != "RGB":
            raise ExternalError(f"{path}: image mode {im.mode}, expected RGB")
        return np.asarray(im, dtype=np.uint8).copy()


def to_uint8(img01: np.ndarray) -> np.ndarray:
    """float HxWx3 in [0, 1] (clamped here) -> uint8, rounding as utils/metrics.to_uint8."""
    return np.rint(np.clip(img01.astype(np.float64), 0.0, 1.0) * 255.0).astype(np.uint8)


def write_png(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.png")
    Image.fromarray(img).save(tmp, format="PNG")
    os.replace(tmp, path)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def git_commit(folder: str | Path) -> dict:
    def run(args):
        r = subprocess.run(["git", *args], cwd=folder, capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else None
    status = run(["status", "--porcelain"])
    return {"commit": run(["rev-parse", "HEAD"]), "remote": run(["remote", "get-url", "origin"]),
            "dirty": bool(status) if status is not None else None,
            "changed_files": status.splitlines()[:20] if status else []}


def check_outside(folder: Path, repo: Path) -> None:
    """Private DVD frames must never be written inside the LCMDeblurU repo."""
    try:
        Path(folder).resolve().relative_to(Path(repo).resolve())
    except ValueError:
        return
    raise ExternalError(f"{folder} is inside the repo; outputs must stay outside it (private DVD frames)")


def environment(device) -> dict:
    import torch
    env = {"python": sys.version.split()[0], "python_executable": sys.executable,
           "platform": platform.platform(), "torch": torch.__version__,
           "cuda_available": torch.cuda.is_available(), "device": str(device)}
    if str(device).startswith("cuda"):
        env["gpu"] = torch.cuda.get_device_name(device)
        env["cuda"] = torch.version.cuda
        env["cudnn"] = torch.backends.cudnn.version()
    return env


def utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1, default=str), "utf-8")
    os.replace(tmp, path)


class Recorder:
    """inference.json: status 'running' until finish(); per-video timings."""

    def __init__(self, out: Path, info: dict):
        self.path = Path(out) / "inference.json"
        self.data = {"status": "running", "started_utc": utc(), **info, "videos": {}}
        write_json(self.path, self.data)

    def video(self, name: str, **items) -> None:
        self.data["videos"][name] = items
        write_json(self.path, self.data)

    def finish(self, **items) -> None:
        vids = self.data["videos"].values()
        frames = sum(v["frames"] for v in vids)
        net_s = sum(v["net_seconds"] for v in vids)
        self.data.update(status="finished", ended_utc=utc(), frames_written=frames,
                         net_seconds_total=round(net_s, 3),
                         net_ms_per_frame=round(1000 * net_s / frames, 3) if frames else None, **items)
        write_json(self.path, self.data)


def count_parameters(net) -> int:
    return int(sum(p.numel() for p in net.parameters()))


def common_args(ap) -> None:
    ap.add_argument("--code", required=True, help="the model's cloned repository")
    ap.add_argument("--weights", required=True, help="the released DVD weights file")
    ap.add_argument("--out", required=True, help="output folder (outside the repo)")
    ap.add_argument("--dvd-root", required=True, help="folder with one sub-folder per DVD video")
    ap.add_argument("--split-file", required=True, help="splits/dvd_test.txt")
    ap.add_argument("--blurry-subdir", default="input")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--frames-per-video", type=int, default=None,
                    help="smoke test only: the first N frames of every video, treated as the whole video")
    ap.add_argument("--videos", nargs="*", default=None, help="smoke test only: a subset of the split's videos")
