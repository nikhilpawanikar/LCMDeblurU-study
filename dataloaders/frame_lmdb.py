"""DVD frames in one LMDB as raw uint8 pixels."""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from importlib import metadata
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np

FORMAT = "raw_uint8_hwc_rgb"
FORMAT_VERSION = 1
MANIFEST_KEY = b"__manifest__"
KINDS = ("blurry", "sharp")


class FrameLMDBError(ValueError):
    """The LMDB is missing, incomplete, or does not match the frames on disk."""


def frame_key(kind: str, video: str, file_name: str) -> bytes:
    if kind not in KINDS:
        raise FrameLMDBError(f"kind must be one of {KINDS}, got {kind!r}")
    stem = Path(file_name).stem
    if "/" in video or not video or not stem:
        raise FrameLMDBError(f"bad video or frame name: {video!r} {file_name!r}")
    return f"{kind}/{video}/{stem}".encode("utf-8")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def manifest_fingerprint(manifest: dict) -> str:
    return hashlib.sha256(json.dumps(manifest, sort_keys=True).encode("utf-8")).hexdigest()


def _lmdb():
    try:
        import lmdb
    except ImportError as e:  # pragma: no cover
        raise FrameLMDBError("the 'lmdb' package is not installed (pip install -r requirements.txt)") from e
    return lmdb


# Which videos and frames

def split_videos(cfg: dict, splits: Sequence[str] = ("train", "val", "test", "train_full"),
                 counts_root: Path | None = None):
    """{split: [VideoFrames]} with all the dataloader's count and name checks, and the unique
    videos over all splits (a video in two splits must list the same files in both).
    """
    from dataloaders.dvd import load_split_videos

    by_split = {s: load_split_videos(cfg, s, counts_root) for s in splits}
    unique: dict[str, object] = {}
    for vids in by_split.values():
        for v in vids:
            if v.name in unique:
                if [p.name for p in unique[v.name].blurry] != [p.name for p in v.blurry]:
                    raise FrameLMDBError(f"{v.name}: different frame files in two splits")
                continue
            unique[v.name] = v
    return by_split, list(unique.values())


def _decode(path: Path) -> tuple[np.ndarray, str, int]:
    """Pixels exactly as the dataloader reads them, plus source sha256 and size."""
    from dataloaders.dvd import read_rgb

    return read_rgb(path), sha256_file(path), path.stat().st_size


def _job(item):
    kind, path = item
    arr, src_sha, size = _decode(path)
    return kind, path, arr, src_sha, size, hashlib.sha256(arr.tobytes()).hexdigest()


# Build

def estimate_bytes(videos) -> int:
    """Bytes of raw pixels (reads one frame per video for its size)."""
    from PIL import Image

    total = 0
    for v in videos:
        with Image.open(v.blurry[0]) as im:
            w, h = im.size
        total += 2 * v.n * h * w * 3
    return total


def build_frame_lmdb(cfg: dict, out_path: str | Path, splits: Sequence[str] = ("train", "val", "test", "train_full"),
                     workers: int = 4, counts_root: Path | None = None,
                     log: Callable[[str], None] = print, check_space: bool = True) -> dict:
    """Decode every frame of every video in ``splits`` once and store the raw pixels."""
    lmdb = _lmdb()
    out_path = Path(out_path)
    partial = out_path.with_name(out_path.name + ".partial")
    if out_path.exists():
        raise FrameLMDBError(f"{out_path} already exists; delete it yourself first if you mean to rebuild")
    if partial.exists():
        raise FrameLMDBError(f"{partial} exists (an earlier build stopped part way); delete it first")
    by_split, videos = split_videos(cfg, splits, counts_root)
    need = estimate_bytes(videos)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(out_path.parent).free
    log(f"{len(videos)} videos, {sum(v.n for v in videos)} frames x 2 kinds, "
        f"raw pixels {need / 1e9:.2f} GB; free space {free / 1e9:.1f} GB")
    if check_space and free < need * 1.1 + (1 << 30):
        raise FrameLMDBError(f"not enough disk: need about {need * 1.1 / 1e9:.1f} GB, free {free / 1e9:.1f} GB")

    manifest = {
        "format": FORMAT,
        "format_version": FORMAT_VERSION,
        "created_utc": _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat(),
        "decoder": {"function": "dataloaders.dvd.read_rgb", "Pillow": metadata.version("Pillow"),
                    "numpy": np.__version__},
        "dvd_root": str(cfg["paths"]["dvd_root"]),
        "blurry_subdir": cfg["data"]["blurry_subdir"],
        "sharp_subdir": cfg["data"]["sharp_subdir"],
        "splits": {s: {"videos": [v.name for v in vids], "frames": sum(v.n for v in vids)}
                   for s, vids in by_split.items()},
        "videos": {},
    }
    env = lmdb.open(str(partial), map_size=int(need * 1.1) + (1 << 30), subdir=True,
                    meminit=False, readahead=False, max_dbs=0)
    done = 0
    total = sum(v.n for v in videos)
    try:
        with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
            for v in videos:
                items = [(k, p) for t in range(v.n) for k, p in (("blurry", v.blurry[t]), ("sharp", v.sharp[t]))]
                frames = {p.name: {"name": p.name} for p in v.blurry}
                shape = None
                with env.begin(write=True) as txn:
                    for kind, path, arr, src_sha, size, raw_sha in pool.map(_job, items):
                        if shape is None:
                            shape = arr.shape
                        elif arr.shape != shape:
                            raise FrameLMDBError(f"{v.name}/{kind}/{path.name}: size {arr.shape[:2]}, "
                                                 f"other frames of the video are {shape[:2]}")
                        key = frame_key(kind, v.name, path.name)
                        if not txn.put(key, arr.tobytes(), overwrite=False):
                            raise FrameLMDBError(f"duplicate key {key!r}")
                        frames[path.name].update({f"{kind}_bytes": size, f"{kind}_sha256": src_sha,
                                                  f"{kind}_raw_sha256": raw_sha})
                manifest["videos"][v.name] = {"height": int(shape[0]), "width": int(shape[1]),
                                              "frames": [frames[p.name] for p in v.blurry]}
                done += v.n
                log(f"  {v.name}: {v.n} frames, {shape[1]}x{shape[0]}  ({done}/{total})")
        with env.begin(write=True) as txn:
            txn.put(MANIFEST_KEY, json.dumps(manifest, sort_keys=True).encode("utf-8"))
        env.sync(True)
    finally:
        env.close()
    os.rename(partial, out_path)
    log(f"written: {out_path}  manifest fingerprint {manifest_fingerprint(manifest)}")
    return manifest


# Read

# One read-only environment per path and process; a forked DataLoader worker
# reopens its own.
_ENVS: dict[str, tuple[int, bool, object]] = {}


def _open_env(path: Path, readahead: bool = False):
    key = str(path.resolve())
    pid = os.getpid()
    entry = _ENVS.get(key)
    if entry is not None and entry[0] == pid and entry[1] == readahead:
        return entry[2]
    if entry is not None:  # inherited through fork, or opened with the other readahead setting
        try:
            entry[2].close()
        except Exception:  # noqa: BLE001
            pass
    env = _lmdb().open(key, readonly=True, lock=False, readahead=readahead, meminit=False, subdir=True)
    _ENVS[key] = (pid, readahead, env)
    return env


def _close_env(path: Path) -> None:
    entry = _ENVS.pop(str(path.resolve()), None)
    if entry is not None and entry[0] == os.getpid():
        entry[2].close()


class FrameLMDB:
    """Read-only access, opened lazily per process (safe with DataLoader workers)."""

    def __init__(self, path: str | Path, readahead: bool = True):
        self.path = Path(path)
        # OS readahead on: each frame is one 2.8-6.2 MB block, so reads are much faster.
        self.readahead = bool(readahead)
        if not (self.path / "data.mdb").is_file():
            raise FrameLMDBError(f"no frame LMDB at {self.path} (build it with scripts/run_frame_lmdb.py)")
        self.manifest = self._read_manifest()
        if self.manifest.get("format") != FORMAT or self.manifest.get("format_version") != FORMAT_VERSION:
            raise FrameLMDBError(f"{self.path}: format {self.manifest.get('format')} "
                                 f"v{self.manifest.get('format_version')}, expected {FORMAT} v{FORMAT_VERSION}")
        self.fingerprint = manifest_fingerprint(self.manifest)

    def _open(self):
        return _open_env(self.path, self.readahead)

    def close(self) -> None:
        """Close this process's handle (any FrameLMDB of the same path reopens it when it next
        reads).
        """
        _close_env(self.path)

    def _read_manifest(self) -> dict:
        with self._open().begin() as txn:
            raw = txn.get(MANIFEST_KEY)
        if raw is None:
            raise FrameLMDBError(f"{self.path}: no manifest (incomplete build?)")
        return json.loads(bytes(raw).decode("utf-8"))

    def shape(self, video: str) -> tuple[int, int, int]:
        try:
            m = self.manifest["videos"][video]
        except KeyError:
            raise FrameLMDBError(f"video {video!r} is not in the frame LMDB {self.path}") from None
        return int(m["height"]), int(m["width"]), 3

    def read(self, kind: str, video: str, file_name: str) -> np.ndarray:
        """uint8 HxWx3, a private copy (safe to modify)."""
        key = frame_key(kind, video, file_name)
        shape = self.shape(video)
        with self._open().begin(buffers=True) as txn:
            buf = txn.get(key)
            if buf is None:
                raise FrameLMDBError(f"{self.path}: missing frame {key.decode()}")
            if len(buf) != shape[0] * shape[1] * 3:
                raise FrameLMDBError(f"{key.decode()}: {len(buf)} bytes, expected {shape[0]}x{shape[1]}x3")
            return np.frombuffer(buf, dtype=np.uint8).reshape(shape).copy()

    def keys(self) -> list[bytes]:
        with self._open().begin() as txn:
            return [bytes(k) for k in txn.cursor().iternext(keys=True, values=False)]

    def check_covers(self, videos: Iterable, cfg: dict | None = None) -> None:
        """Refuse unless every video's frame files (names and sizes) match the manifest."""
        if cfg is not None:
            for key, want in (("blurry_subdir", cfg["data"]["blurry_subdir"]),
                              ("sharp_subdir", cfg["data"]["sharp_subdir"])):
                if self.manifest.get(key) != want:
                    raise FrameLMDBError(f"frame LMDB was built with {key}={self.manifest.get(key)!r}, "
                                         f"config has {want!r}")
        for v in videos:
            m = self.manifest["videos"].get(v.name)
            if m is None:
                raise FrameLMDBError(f"video {v.name} is not in the frame LMDB {self.path}")
            names = [f["name"] for f in m["frames"]]
            if names != [p.name for p in v.blurry]:
                raise FrameLMDBError(f"{v.name}: frame files on disk differ from the frame LMDB "
                                     f"({len(names)} in LMDB, {v.n} on disk)")
            for f, b, s in zip(m["frames"], v.blurry, v.sharp):
                if b.stat().st_size != f["blurry_bytes"] or s.stat().st_size != f["sharp_bytes"]:
                    raise FrameLMDBError(f"{v.name}/{f['name']}: file size on disk differs from when "
                                         "the frame LMDB was built (file changed?)")


# Verify

def verify_frame_lmdb(cfg: dict, path: str | Path, splits: Sequence[str] = ("train", "val", "test", "train_full"),
                      workers: int = 4, counts_root: Path | None = None,
                      log: Callable[[str], None] = print) -> dict:
    """Full check of a built LMDB against the frames on disk. Returns a summary dict with "pass";
    never raises for a data mismatch (it is reported).
    """
    db = FrameLMDB(path)
    m = db.manifest
    by_split, videos = split_videos(cfg, splits, counts_root)
    errors: list[str] = []
    rows = []

    # 1. keys: exactly the expected set
    expected = {MANIFEST_KEY}
    for v in videos:
        for kind in KINDS:
            expected.update(frame_key(kind, v.name, p.name) for p in (v.blurry if kind == "blurry" else v.sharp))
    actual = set(db.keys())
    missing, extra = sorted(expected - actual), sorted(actual - expected)
    for k in missing[:20]:
        errors.append(f"missing key {k.decode()}")
    for k in extra[:20]:
        errors.append(f"extra key {k.decode()}")
    if len(missing) > 20 or len(extra) > 20:
        errors.append(f"... {len(missing)} missing and {len(extra)} extra keys in total")
    if set(m["videos"]) != {v.name for v in videos}:
        errors.append(f"manifest videos differ from the split videos: "
                      f"only in LMDB {sorted(set(m['videos']) - {v.name for v in videos})}, "
                      f"only on disk {sorted({v.name for v in videos} - set(m['videos']))}")

    # 2. per split: videos and frame counts against the manifest and the protocol
    split_rows = {}
    for s, vids in by_split.items():
        want = cfg["data"].get("expected_frames", {}).get(s)
        in_lmdb = sum(len(m["videos"].get(v.name, {}).get("frames", [])) for v in vids)
        ms = m["splits"].get(s, {})
        ok = (in_lmdb == sum(v.n for v in vids) and (want is None or in_lmdb == want)
              and ms.get("videos") == [v.name for v in vids] and ms.get("frames") == in_lmdb)
        split_rows[s] = {"videos": len(vids), "frames_in_lmdb": in_lmdb, "expected_frames": want, "ok": ok}
        if not ok:
            errors.append(f"split {s}: {in_lmdb} frames in LMDB, protocol expects {want}, "
                          f"manifest lists {ms.get('frames')}")

    # 3. every frame: stored pixels == freshly decoded file, hashes == manifest
    done, total = 0, sum(v.n for v in videos)
    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
        for v in videos:
            mv = m["videos"].get(v.name)
            row = {"video": v.name, "frames": v.n, "width": None, "height": None,
                   "pixels_equal": 0, "problems": 0}
            if mv is None:
                row["problems"] = v.n
                rows.append(row)
                continue
            row.update(width=mv["width"], height=mv["height"])
            mframes = {f["name"]: f for f in mv["frames"]}
            items = [(k, p) for t in range(v.n) for k, p in (("blurry", v.blurry[t]), ("sharp", v.sharp[t]))]
            per_frame_ok: dict[str, bool] = {}
            for kind, p, arr, src_sha, size, raw_sha in pool.map(_job, items):
                ok = True
                f = mframes.get(p.name)
                try:
                    stored = db.read(kind, v.name, p.name)
                except FrameLMDBError as e:
                    errors.append(str(e))
                    stored, ok = None, False
                if stored is not None and (stored.shape != arr.shape or not np.array_equal(stored, arr)):
                    n_diff = int(np.count_nonzero(stored != arr)) if stored.shape == arr.shape else -1
                    errors.append(f"{kind}/{v.name}/{p.name}: stored pixels differ from the file "
                                  f"({'size differs' if n_diff < 0 else f'{n_diff} values differ'})")
                    ok = False
                if stored is not None and f is not None and \
                        hashlib.sha256(stored.tobytes()).hexdigest() != f.get(f"{kind}_raw_sha256"):
                    errors.append(f"{kind}/{v.name}/{p.name}: stored pixels' sha256 differs from the manifest")
                    ok = False
                if f is None or f.get(f"{kind}_sha256") != src_sha or f.get(f"{kind}_bytes") != size:
                    errors.append(f"{kind}/{v.name}/{p.name}: source file differs from when the LMDB was built")
                    ok = False
                if f is not None and raw_sha != f.get(f"{kind}_raw_sha256"):
                    errors.append(f"{kind}/{v.name}/{p.name}: decoding the file now gives other pixels than "
                                  "at build time (decoder changed?)")
                    ok = False
                per_frame_ok[(kind, p.name)] = ok
            row["pixels_equal"] = sum(per_frame_ok.values())
            row["problems"] = 2 * v.n - row["pixels_equal"]
            rows.append(row)
            done += v.n
            log(f"  {v.name}: {row['pixels_equal']}/{2 * v.n} images identical  ({done}/{total})")

    images = sum(2 * v.n for v in videos)
    identical = sum(r["pixels_equal"] for r in rows)
    sizes: dict[str, int] = {}
    for r in rows:
        if r["width"]:
            k = f"{r['width']}x{r['height']}"
            sizes[k] = sizes.get(k, 0) + 1
    return {
        "pass": not errors and identical == images and not missing and not extra,
        "lmdb": str(db.path),
        "fingerprint": db.fingerprint,
        "videos": len(videos),
        "images_checked": images,
        "images_identical": identical,
        "keys_expected": len(expected),
        "keys_in_lmdb": len(actual),
        "keys_missing": len(missing),
        "keys_extra": len(extra),
        "splits": split_rows,
        "frame_sizes_videos": sizes,
        "decoder_at_build": m.get("decoder"),
        "decoder_now": {"Pillow": metadata.version("Pillow"), "numpy": np.__version__},
        "errors": errors[:200],
        "n_errors": len(errors),
        "per_video": rows,
    }
