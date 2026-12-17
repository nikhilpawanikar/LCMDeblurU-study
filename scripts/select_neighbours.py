"""Compute CLIP embeddings of DVD blurry frames and write the neighbour selection record."""

from __future__ import annotations

import argparse
import platform
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from dataloaders.dvd_files import counts_path, read_frame_counts, video_frames  # noqa: E402
from utils.datasets import resolve_counts_root  # noqa: E402
from utils import compute as C  # noqa: E402
from utils import neighbours as N  # noqa: E402
from utils.config import find_todos, load_config, read_split  # noqa: E402




def git_state() -> dict:
    def run(*a):
        try:
            return subprocess.run(["git", *a], cwd=REPO, capture_output=True, text=True,
                                  check=True).stdout.strip()
        except Exception:  # noqa: BLE001
            return None
    status = run("status", "--porcelain")
    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(status) if status is not None else None}


def load_rgb(path: Path, resize, interpolation: str) -> Image.Image:
    with Image.open(path) as im:
        im = im.convert("RGB")
        im.load()
    if resize is None:
        return im
    if interpolation != "inter_area":
        raise SystemExit(f"Only resize_interpolation inter_area is implemented, got {interpolation!r}")
    import cv2  # only needed when a resize is set
    h, w = resize
    arr = cv2.resize(np.asarray(im), (w, h), interpolation=cv2.INTER_AREA)
    return Image.fromarray(arr)


class ClipEncoder:
    """CLIP image encoder. ``transform`` is CPU data work, ``forward`` the network only."""

    def __init__(self, settings: dict, device: str, threads: int | None):
        import open_clip
        import torch
        if threads:
            torch.set_num_threads(threads)
        self.torch = torch
        self.device = device
        self.float32 = C.set_float32_exact(device)
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            settings["clip_model"], pretrained=settings["clip_pretrained"], device=device)
        self.model.eval()
        self.versions = {"torch": torch.__version__, "open_clip": open_clip.__version__,
                         "torch_threads": torch.get_num_threads(), "device": device, **self.float32}
        self.transform_repr = repr(self.preprocess)
        size = self.model.visual.image_size
        size = size if isinstance(size, (tuple, list)) else (size, size)
        example = torch.zeros(1, 3, *size, device=device)
        self.cost = C.model_cost(
            f"CLIP {settings['clip_model']} image encoder ({settings['clip_pretrained']})",
            self.model.visual, self.model.encode_image, example,
            role="preprocessing (neighbour selection), run once per frame, not part of the U-Net")

    def transform(self, images: list[Image.Image]):
        return self.torch.stack([self.preprocess(im) for im in images]).to(self.device)

    def forward(self, x) -> np.ndarray:
        with self.torch.no_grad():
            f = self.model.encode_image(x)
        return f.float().cpu().numpy().astype(np.float32)  # normalised later, in float32


def embed_video(files: list[Path], encoder, batch: int, settings: dict, interpolation,
                meter: C.Meter) -> np.ndarray:
    """Embeddings of all frames; data time and network time go to ``meter``."""
    out = []
    for i in range(0, len(files), batch):
        chunk = files[i:i + batch]
        with meter.data():
            ims = [N.prepare_for_clip(load_rgb(p, settings["resize"], interpolation), settings)
                   for p in chunk]
            x = encoder.transform(ims) if hasattr(encoder, "transform") else ims
        with meter.network(len(chunk)):
            out.append(encoder.forward(x) if hasattr(encoder, "forward") else encoder(x))
    return np.concatenate(out, axis=0)


def main(argv=None, encoder=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/configA.yaml")
    ap.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                    help="config override, e.g. preprocess.clip.image_mode=centre_crop")
    ap.add_argument("--splits", default="train,val", help="comma list of split names from data.splits")
    ap.add_argument("--out", default=None, help="record folder (default: from paths.outputs_root)")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--device", default="auto", help="auto (GPU if available), cpu, cuda, cuda:1, ...")
    ap.add_argument("--compute-json", default=None,
                    help="write timing, FLOPs and memory of this run to this file")
    ap.add_argument("--stage-name", default="select", help="name of this stage in --compute-json")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--limit-videos", type=int, default=None, help="smoke test: first N videos only")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--no-hash-frames", action="store_true", help="skip sha256 of each frame file")
    ap.add_argument("--counts-root", default=None, help=argparse.SUPPRESS)  # tests only
    args = ap.parse_args(argv)

    cfg = load_config(args.config, args.overrides)
    if cfg["model"]["neighbours"]["mode"] != "semantic":
        raise SystemExit(f"{args.config}: model.neighbours.mode is "
                         f"{cfg['model']['neighbours']['mode']!r}; use a semantic config (A or C)")
    settings = N.selection_settings(cfg)
    shash = N.settings_hash(settings)
    out = Path(args.out).expanduser().resolve() if args.out else N.default_record_dir(cfg)
    todos = [k for k in find_todos(cfg) if k == "preprocess.resize"]
    print(f"settings hash: {shash[:12]}   CLIP image mode: {settings['clip_image_mode']}   record: {out}")
    if todos:
        print("note: preprocess.resize is still a TODO, frames are used at native resolution. "
              "If it is later set to a size, the hash changes and this must be re-run.")

    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    videos: list[tuple[str, str]] = []
    for s in splits:
        if s not in cfg["data"]["splits"]:
            raise SystemExit(f"Unknown split {s!r}; config has {list(cfg['data']['splits'])}")
        videos += [(s, v) for v in read_split(cfg["data"]["splits"][s])]
    if args.limit_videos:
        videos = videos[: args.limit_videos]

    if encoder is None:
        device = C.pick_device(args.device)
        print(f"device: {device}")
        encoder = ClipEncoder(settings, device, args.threads)
    device = getattr(encoder, "device", "cpu")
    meter = C.Meter(device)
    provenance = {
        "git": git_state(), "config_file": cfg["_meta"]["config_file"],
        "python": platform.python_version(), "numpy": np.__version__,
        "pillow": Image.__version__, "clip_transform": getattr(encoder, "transform_repr", None),
        **getattr(encoder, "versions", {}),
    }

    done = set()
    if (out / "manifest.json").exists():
        m = N.read_manifest(out)
        if m["settings_sha256"] != shash:
            raise SystemExit(f"{out} holds a record with other settings; pass another --out")
        done = set(m["videos"])

    t0 = time.time()
    frames_seen = 0
    for i, (split, v) in enumerate(videos, 1):
        if v in done and not args.overwrite:
            print(f"[{i}/{len(videos)}] {v}: already in the record, skipped")
            continue
        files = video_frames(cfg, v, "blurry")
        sharp = video_frames(cfg, v, "sharp")
        counts_file = counts_path(cfg, split, resolve_counts_root(cfg, args.counts_root))
        counts = read_frame_counts(counts_file).get(v)
        if counts is None or counts != (len(files), len(sharp)):
            raise SystemExit(f"{v}: found {len(files)} blurry / {len(sharp)} sharp frames, "
                             f"{counts_file} says {counts}")
        if [p.name for p in files] != [p.name for p in sharp]:
            raise SystemExit(f"{v}: blurry and sharp frame names differ")
        emb = embed_video(files, encoder, args.batch_size, settings,
                          cfg["preprocess"]["resize_interpolation"], meter)
        fhash = None if args.no_hash_frames else [N.sha256_file(p) for p in files]
        rec = N.build_video_record(v, [p.name for p in files], fhash, emb, settings,
                                   provenance | {"split": split})
        N.write_video_record(out, rec, emb)
        N.load_video_selection(out, v, cfg, [p.name for p in files])  # read back and check
        frames_seen += len(files)
        rate = frames_seen / max(time.time() - t0, 1e-9)
        print(f"[{i}/{len(videos)}] {v} ({split}): {len(files)} frames, {rate:.1f} frames/s")

    if args.compute_json:
        compute = {"stages": {args.stage_name: meter.summary()},
                   "models": [encoder.cost] if hasattr(encoder, "cost") else [],
                   "record": str(out)}
        if hasattr(encoder, "cost"):
            compute["device"] = C.device_info(device) | getattr(encoder, "float32", {})
        C.write_json(args.compute_json, compute)
        print(f"compute: {args.compute_json}")

    m = N.read_manifest(out)
    print(f"record has {len(m['videos'])} videos, "
          f"{sum(x['n_frames'] for x in m['videos'].values())} frames: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
