"""Find DVD frame files on disk, in a fixed and checked order."""

from __future__ import annotations

import re
from pathlib import Path

IMAGE_EXTS = (".png", ".jpg", ".jpeg")
_NUM = re.compile(r"^(\d+)$")


class FrameListError(ValueError):
    """Raised when a frame folder is missing, empty or ambiguous."""


def list_frames(folder: str | Path) -> list[Path]:
    """Image files in ``folder``, sorted by frame number."""
    folder = Path(folder)
    if not folder.is_dir():
        raise FrameListError(f"Frame folder not found: {folder}")
    files = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    if not files:
        raise FrameListError(f"No image files ({', '.join(IMAGE_EXTS)}) in {folder}")
    numbered = []
    for p in files:
        m = _NUM.match(p.stem)
        if not m:
            raise FrameListError(f"Frame name is not a number: {p.name} in {folder}")
        numbered.append((int(m.group(1)), p))
    numbered.sort()
    nums = [n for n, _ in numbered]
    if len(nums) != len(set(nums)):
        raise FrameListError(f"Two files share a frame number in {folder}")
    return [p for _, p in numbered]


def video_frames(cfg: dict, video: str, kind: str = "blurry") -> list[Path]:
    """Sorted frame files of one DVD video. ``kind`` is 'blurry' or 'sharp'."""
    if kind not in ("blurry", "sharp"):
        raise ValueError(f"kind must be 'blurry' or 'sharp', got {kind!r}")
    sub = cfg["data"]["blurry_subdir"] if kind == "blurry" else cfg["data"]["sharp_subdir"]
    return list_frames(Path(cfg["paths"]["dvd_root"]) / video / sub)


# Per-video frame counts: splits/<dataset>_counts_{train,test}.txt
COUNT_FILES = {"train": "train", "val": "train", "train_full": "train", "test": "test"}


def counts_path(cfg: dict, split: str, counts_root: Path | None = None) -> Path:
    from utils.config import REPO_ROOT
    name = f"{cfg['data']['dataset']}_counts_{COUNT_FILES[split]}.txt"
    return (counts_root or REPO_ROOT) / "splits" / name


def read_frame_counts(path: str | Path) -> dict[str, tuple[int, int]]:
    """splits/<dataset>_counts_*.txt: lines '<video> <n_blurry> <n_sharp>'."""
    counts = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 3:
                raise FrameListError(f"{path}: bad line {line!r}")
            counts[parts[0]] = (int(parts[1]), int(parts[2]))
    return counts
