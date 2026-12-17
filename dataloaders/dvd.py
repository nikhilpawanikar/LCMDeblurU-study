"""DVD datasets for training and for full-frame evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
from PIL import Image

from dataloaders.dvd_files import FrameListError, counts_path, read_frame_counts, video_frames
from utils.config import REPO_ROOT, find_todos, read_split

try:  # torch is only needed to use the datasets with a DataLoader
    from torch.utils.data import Dataset as _Base
except ImportError:  # pragma: no cover
    _Base = object

TRAIN_SPLITS = ("train", "train_full")
EVAL_SPLITS = ("val", "test")
TRAIN_SAMPLINGS = ("frame",)
ZERO_FILL = -1  # neighbour index reported for a zero-filled slot

WarpFn = Callable[[str, int, list, np.ndarray, list], list]


class DatasetError(ValueError):
    """The data on disk, the split files, the record or the config do not agree."""


# Videos of a split

@dataclass
class VideoFrames:
    name: str
    blurry: list[Path]
    sharp: list[Path]
    neighbours: list[list[int]] = field(default_factory=list)  # per reference frame

    @property
    def n(self) -> int:
        return len(self.blurry)


def load_split_videos(cfg: dict, split: str, counts_root: Path | None = None) -> list[VideoFrames]:
    """Frame files of every video in a split, with all count and name checks."""
    splits = cfg["data"]["splits"]
    if split not in splits:
        raise DatasetError(f"Unknown split {split!r}; config has {list(splits)}")
    counts_file = counts_path(cfg, split, counts_root)
    counts = read_frame_counts(counts_file)
    videos = []
    for name in read_split(splits[split]):
        try:
            blurry = video_frames(cfg, name, "blurry")
            sharp = video_frames(cfg, name, "sharp")
        except FrameListError as e:
            raise DatasetError(f"{split}/{name}: {e}") from e
        if [p.name for p in blurry] != [p.name for p in sharp]:
            raise DatasetError(f"{split}/{name}: blurry and sharp folders hold different file names")
        if name not in counts:
            raise DatasetError(f"{split}/{name}: not listed in {counts_file.name}")
        if counts[name] != (len(blurry), len(sharp)):
            raise DatasetError(f"{split}/{name}: {len(blurry)} blurry / {len(sharp)} sharp frames on disk, "
                               f"{counts_file.name} says {counts[name][0]} / {counts[name][1]}")
        videos.append(VideoFrames(name, blurry, sharp))
    total = sum(v.n for v in videos)
    expected = cfg["data"].get("expected_frames", {}).get(split)
    if expected is not None and total != expected:
        raise DatasetError(f"split {split!r} has {total} frames on disk, protocol expects {expected}")
    return videos


# Neighbour indices

def adjacent_neighbours(t: int, n: int, missing_fill: str) -> list[int]:
    """[t-1, t+1], with the video ends filled by reflection or zeros (ZERO_FILL)."""
    if n < 2:
        raise DatasetError(f"a video needs at least 2 frames for adjacent neighbours, has {n}")
    if not 0 <= t < n:
        raise DatasetError(f"frame {t} is outside a video of {n} frames")
    out = []
    for j in (t - 1, t + 1):
        if 0 <= j < n:
            out.append(j)
        elif missing_fill == "reflection":
            out.append(2 * t - j)  # t-1 -> t+1 at frame 0; t+1 -> t-1 at frame n-1
        elif missing_fill == "zeros":
            out.append(ZERO_FILL)
        else:
            raise DatasetError(f"model.neighbours.missing_fill = {missing_fill!r}")
    return out


def check_neighbours(video: str, t: int, n: int, picks: Sequence[int], top_k: int) -> None:
    if len(picks) != top_k:
        raise DatasetError(f"{video} frame {t}: {len(picks)} neighbours, config top_k is {top_k}")
    for j in picks:
        if j == t:
            raise DatasetError(f"{video} frame {t}: the reference frame is listed as its own neighbour")
        if j != ZERO_FILL and not 0 <= j < n:
            raise DatasetError(f"{video} frame {t}: neighbour {j} is outside the video (0..{n - 1})")


def attach_neighbours(cfg: dict, videos: list[VideoFrames], selection_dir: str | Path | None = None) -> None:
    """Fill videos[i].neighbours for every reference frame, from the config's mode."""
    nb = cfg["model"]["neighbours"]
    mode, top_k = nb["mode"], int(nb["top_k"])
    if mode == "semantic":
        from utils import neighbours as N
        record = Path(selection_dir) if selection_dir else N.default_record_dir(cfg)
        for v in videos:
            try:
                rec = N.load_video_selection(record, v.name, cfg, [p.name for p in v.blurry])
            except N.SelectionError as e:
                raise DatasetError(f"{v.name}: {e}") from e
            v.neighbours = [list(map(int, fr["chosen"])) for fr in rec["frames"]]
    elif mode == "adjacent":
        if top_k != 2:
            raise DatasetError(f"adjacent mode means t-1 and t+1, so top_k must be 2, got {top_k}")
        v_fill = nb["missing_fill"]
        for v in videos:
            v.neighbours = [adjacent_neighbours(t, v.n, v_fill) for t in range(v.n)]
    elif mode == "none":
        for v in videos:
            v.neighbours = [[] for _ in range(v.n)]
    else:
        raise DatasetError(f"model.neighbours.mode = {mode!r}")
    for v in videos:
        if len(v.neighbours) != v.n:
            raise DatasetError(f"{v.name}: neighbours for {len(v.neighbours)} of {v.n} frames")
        for t, picks in enumerate(v.neighbours):
            check_neighbours(v.name, t, v.n, picks, top_k)


# Reading and cropping

def read_rgb(path: Path) -> np.ndarray:
    """uint8 HxWx3. Anything that is not a readable RGB image is an error."""
    try:
        with Image.open(path) as im:
            im.load()
            if im.mode != "RGB":
                raise DatasetError(f"{path}: image mode {im.mode}, expected RGB")
            arr = np.asarray(im, dtype=np.uint8).copy()
    except DatasetError:
        raise
    except Exception as e:  # PIL raises many types for truncated or broken files
        raise DatasetError(f"cannot read frame {path}: {e}") from e
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise DatasetError(f"{path}: array shape {arr.shape}, expected HxWx3")
    return arr


def to_float(img: np.ndarray) -> np.ndarray:
    """uint8 HxWx3 -> float32 HxWx3 in [0, 1]. x255 and rounding gives the uint8 back exactly."""
    return img.astype(np.float32) / np.float32(255.0)


def crop_position(h: int, w: int, size: int, seed: int, epoch: int, index: int) -> tuple[int, int]:
    """Top-left corner of a size x size crop, uniform over all valid positions."""
    if h < size or w < size:
        raise DatasetError(f"frame {h}x{w} is smaller than the crop size {size}")
    rng = np.random.default_rng([seed, epoch, index])
    return int(rng.integers(0, h - size + 1)), int(rng.integers(0, w - size + 1))


AUGMENT_KEYS = ("hflip", "vflip", "rot90")


def augment_draw(augment: dict, seed: int, epoch: int, index: int) -> dict:
    """One draw per sample: which of the enabled transforms to apply."""
    if set(augment) != set(AUGMENT_KEYS) or not all(isinstance(augment[k], bool) for k in AUGMENT_KEYS):
        raise DatasetError(f"training.augment must set {AUGMENT_KEYS} to true/false, got {augment!r}")
    coins = np.random.default_rng([seed, epoch, index, 1]).random(len(AUGMENT_KEYS)) < 0.5
    return {k: bool(augment[k] and c) for k, c in zip(AUGMENT_KEYS, coins)}


def apply_augment(img: np.ndarray, draw: dict) -> np.ndarray:
    """HxWxC patch: left-right flip, then upside-down flip, then transpose (90 degree turn)."""
    if draw["hflip"]:
        img = img[:, ::-1]
    if draw["vflip"]:
        img = img[::-1, :]
    if draw["rot90"]:
        img = img.transpose(1, 0, 2)
    return img


def _chw(images: Sequence[np.ndarray]) -> np.ndarray:
    """Stack HxWx3 images into one (3*len, H, W) float32 array."""
    return np.ascontiguousarray(np.concatenate(images, axis=2).transpose(2, 0, 1), dtype=np.float32)


# Datasets

class _DVDBase(_Base):
    def __init__(self, cfg: dict, split: str, selection_dir: str | Path | None,
                 warp: WarpFn | None, counts_root: Path | None):
        todos = find_todos({k: cfg[k] for k in ("data", "model", "training", "paths")})
        if todos:
            raise DatasetError(f"config has undecided values: {todos}")
        if cfg["model"].get("use_warping") and warp is None:
            raise DatasetError(
                "this config uses warping (model.use_warping: true) but no warp function was given; "
                "the flow stage is not built yet, so it cannot be trained or evaluated")
        if warp is not None and not cfg["model"].get("use_warping"):
            raise DatasetError("a warp function was given but model.use_warping is false")
        self.cfg = cfg
        self.split = split
        self.warp = warp
        self.top_k = int(cfg["model"]["neighbours"]["top_k"])
        self.videos = load_split_videos(cfg, split, counts_root)
        self.frame_source = cfg["data"].get("frame_source", "files")
        self.frames = None
        if self.frame_source == "lmdb":
            from dataloaders.frame_lmdb import FrameLMDB, FrameLMDBError
            try:
                self.frames = FrameLMDB(cfg["paths"]["dvd_frames_lmdb"])
                self.frames.check_covers(self.videos, cfg)
            except FrameLMDBError as e:
                raise DatasetError(f"data.frame_source is lmdb: {e}") from e
        elif self.frame_source != "files":
            raise DatasetError(f"data.frame_source = {self.frame_source!r}, expected files or lmdb")
        attach_neighbours(cfg, self.videos, selection_dir)
        # (video position, frame index) for every frame, video order then frame order.
        self.items = [(vi, t) for vi, v in enumerate(self.videos) for t in range(v.n)]

    def __len__(self) -> int:
        return len(self.items)

    @property
    def in_channels(self) -> int:
        return 3 * (1 + self.top_k)

    def _read(self, v: VideoFrames, kind: str, t: int) -> np.ndarray:
        """uint8 HxWx3 of frame t, from the files or from the frame LMDB (same pixels)."""
        path = v.blurry[t] if kind == "blurry" else v.sharp[t]
        if self.frames is None:
            return read_rgb(path)
        from dataloaders.frame_lmdb import FrameLMDBError
        try:
            return self.frames.read(kind, v.name, path.name)
        except FrameLMDBError as e:
            raise DatasetError(str(e)) from e

    def _full_frames(self, index: int):
        """Reference, neighbours (warped if configured) and target as float32 HxWx3."""
        vi, t = self.items[index]
        v = self.videos[vi]
        picks = v.neighbours[t]
        ref = to_float(self._read(v, "blurry", t))
        tgt = to_float(self._read(v, "sharp", t))
        h, w = ref.shape[:2]
        if tgt.shape != ref.shape:
            raise DatasetError(f"{v.name} frame {t}: blurry {ref.shape[:2]} and sharp {tgt.shape[:2]} differ")
        nbs = []
        for j in picks:
            if j == ZERO_FILL:
                nbs.append(np.zeros_like(ref))
                continue
            img = to_float(self._read(v, "blurry", j))
            if img.shape != ref.shape:
                raise DatasetError(f"{v.name}: frame {j} is {img.shape[:2]}, reference {t} is {(h, w)}")
            nbs.append(img)
        if self.warp is not None:
            real = [k for k, j in enumerate(picks) if j != ZERO_FILL]
            warped = self.warp(v.name, t, [picks[k] for k in real], ref, [nbs[k] for k in real])
            if len(warped) != len(real):
                raise DatasetError(f"warp returned {len(warped)} images for {len(real)} neighbours")
            for k, img in zip(real, warped):
                if img.shape != ref.shape:
                    raise DatasetError(f"warp changed the image size for {v.name} frame {t}")
                nbs[k] = np.asarray(img, dtype=np.float32)
        meta = {"video": v.name, "frame": t, "file": v.blurry[t].name,
                "neighbours": np.asarray(picks, dtype=np.int64), "index": index}
        return ref, nbs, tgt, meta


class DVDTrainDataset(_DVDBase):
    """Random training patches, one sample per training frame (data.train_sampling: frame)."""

    def __init__(self, cfg: dict, split: str = "train", seed: int | None = None,
                 selection_dir: str | Path | None = None, warp: WarpFn | None = None,
                 counts_root: Path | None = None):
        if split not in TRAIN_SPLITS:
            raise DatasetError(f"training uses {TRAIN_SPLITS}, not {split!r} (test is never trained on)")
        sampling = cfg["data"].get("train_sampling")
        if sampling not in TRAIN_SAMPLINGS:
            raise DatasetError(f"data.train_sampling = {sampling!r}, this loader supports {TRAIN_SAMPLINGS}")
        super().__init__(cfg, split, selection_dir, warp, counts_root)
        self.crop = int(cfg["training"]["crop_size"])
        self.seed = int(cfg["seed"] if seed is None else seed)
        self.augment = dict(cfg["training"]["augment"])
        augment_draw(self.augment, 0, 0, 0)  # checks the setting now, not at the first sample
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        """Call once per epoch, before iterating, so crops change between epochs."""
        self.epoch = int(epoch)

    def __getitem__(self, index: int) -> dict:
        ref, nbs, tgt, meta = self._full_frames(index)
        h, w = ref.shape[:2]
        top, left = crop_position(h, w, self.crop, self.seed, self.epoch, index)
        draw = augment_draw(self.augment, self.seed, self.epoch, index)
        # crop first (after any warp), then the same flips/rotation for every image
        cut = lambda a: apply_augment(a[top:top + self.crop, left:left + self.crop], draw)  # noqa: E731
        meta.update(crop_top=top, crop_left=left, epoch=self.epoch, **{f"aug_{k}": v for k, v in draw.items()})
        return {"input": _chw([cut(ref)] + [cut(n) for n in nbs]), "target": _chw([cut(tgt)]), **meta}

    def sampling_summary(self) -> list[dict]:
        """Each video's frames and share of an epoch's samples (for the run log)."""
        total = len(self)
        return [{"video": v.name, "frames": v.n, "share": v.n / total} for v in self.videos]


class DVDEvalDataset(_DVDBase):
    """Every frame of a val or test split at native resolution, in order. Use batch_size=1."""

    def __init__(self, cfg: dict, split: str, selection_dir: str | Path | None = None,
                 warp: WarpFn | None = None, counts_root: Path | None = None):
        if split not in EVAL_SPLITS:
            raise DatasetError(f"evaluation uses {EVAL_SPLITS}, not {split!r}")
        if cfg["training"].get("val_mode") != "full_frame":
            raise DatasetError("training.val_mode must be full_frame")
        super().__init__(cfg, split, selection_dir, warp, counts_root)

    def __getitem__(self, index: int) -> dict:
        ref, nbs, tgt, meta = self._full_frames(index)
        return {"input": _chw([ref] + nbs), "target": _chw([tgt]), **meta}


def eval_loader(ds: DVDEvalDataset, num_workers: int = 0, batch_size: int = 1):
    """DataLoader for evaluation: batch 1 (DVD frame sizes differ), frames in order, no shuffle."""
    if batch_size != 1:
        raise DatasetError("evaluation needs batch_size=1: DVD has 1280x720, 1920x1080 and portrait "
                           "720x1280 videos, which cannot share a batch")
    from torch.utils.data import DataLoader
    return DataLoader(ds, batch_size=1, shuffle=False, num_workers=num_workers)
