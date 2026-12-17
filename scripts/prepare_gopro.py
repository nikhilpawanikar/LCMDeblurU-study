"""Lay out the unzipped GoPro dataset the way the loaders read it, and check it (CPU)."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from utils.config import load_config, read_split  # noqa: E402
from utils.datasets import counts_root_for  # noqa: E402

DEFAULT_CONFIG = "configs/gopro/baseline.yaml"
OFFICIAL = {"train_full": "train", "test": "test"}   # split -> folder of GOPRO_Large


class PrepareError(RuntimeError):
    pass


def plan_links(cfg: dict, source: Path) -> dict[str, Path]:
    """sequence -> the official folder it must link to."""
    want: dict[str, Path] = {}
    for split, folder in OFFICIAL.items():
        for seq in read_split(cfg["data"]["splits"][split]):
            if seq in want:
                raise PrepareError(f"{seq} is in both the training and the test split files")
            want[seq] = source / folder / seq
    for folder in OFFICIAL.values():
        on_disk = {p.name for p in (source / folder).iterdir() if p.is_dir()} if (source / folder).is_dir() else set()
        extra = sorted(on_disk - {s for s, t in want.items() if t.parent.name == folder})
        if extra:
            raise PrepareError(f"{source / folder} holds sequences that no split file lists: {extra}")
    missing = [str(t) for t in want.values() if not t.is_dir()]
    if missing:
        raise PrepareError(f"{len(missing)} sequence folder(s) not found, e.g. {missing[:3]}. "
                           f"Unzip GOPRO_Large.zip into {source} first.")
    return want


def make_links(root: Path, want: dict[str, Path], check_only: bool, log=print) -> dict:
    made, ok, wrong = [], [], []
    if not root.exists():
        if check_only:
            raise PrepareError(f"{root} does not exist (run without --check-only to create the links)")
        root.mkdir(parents=True)
    for seq, target in sorted(want.items()):
        link = root / seq
        rel = Path(os.path.relpath(target, root))
        if link.is_symlink() or link.exists():
            if link.is_symlink() and Path(os.readlink(link)) == rel:
                ok.append(seq)
            else:
                wrong.append(f"{link} (expected a link to {rel})")
            continue
        if check_only:
            wrong.append(f"{link} is missing")
            continue
        link.symlink_to(rel, target_is_directory=True)
        made.append(seq)
    extra = sorted(p.name for p in root.iterdir() if p.name not in want)
    if extra:
        wrong.append(f"{root} holds entries that are not GoPro sequences of the split files: {extra}")
    if wrong:
        raise PrepareError("; ".join(wrong))
    log(f"links: {len(made)} made, {len(ok)} already correct, in {root}")
    return {"made": made, "already_correct": ok}


def check_with_loader(cfg: dict, log=print) -> dict:
    from dataloaders.dvd import DatasetError, load_split_videos
    counts_root = counts_root_for(cfg)
    out = {}
    for split in ("train", "val", "test", "train_full"):
        try:
            vids = load_split_videos(cfg, split, counts_root)
        except DatasetError as e:
            raise PrepareError(f"{split}: {e}") from e
        out[split] = {"videos": len(vids), "frames": sum(v.n for v in vids)}
        log(f"{split}: {out[split]['videos']} sequences, {out[split]['frames']} frames "
            f"(expected {cfg['data']['expected_frames'][split]}) OK")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--source", default=None, help="the unzipped GOPRO_Large folder (default: dvd_root's parent)")
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args(argv)
    cfg = load_config(REPO / a.config if not Path(a.config).is_absolute() else a.config)
    if cfg["data"]["dataset"] != "gopro":
        print(f"ERROR: {a.config} is not a GoPro config (data.dataset = {cfg['data']['dataset']!r})", file=sys.stderr)
        return 2
    root = Path(cfg["paths"]["dvd_root"])
    source = Path(a.source).expanduser() if a.source else root.parent
    try:
        want = plan_links(cfg, source)
        make_links(root, want, a.check_only)
        check_with_loader(cfg)
    except PrepareError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    print("GoPro layout: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
