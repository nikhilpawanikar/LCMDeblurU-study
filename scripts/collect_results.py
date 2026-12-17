"""Copy the result files behind the paper's tables and figures into results/."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

CONFIGS = ["baseline", "adjacent_control", "configA", "configB", "configC", "configC_no_gating"]
SEEDS = [42, 123, 2024]
EXTERNAL = ["shiftnet_s", "rvrt"]
SCORE_FILES = ["per_frame.csv", "per_video.csv"]
TABLE_FILES = ["results_table.md", "results_table.csv", "per_video.csv", "per_frame_seed_mean.csv",
               "paired_comparisons.csv"]


def latest(folder: Path) -> Path | None:
    runs = sorted(p for p in folder.glob("*/") if (p / "results_table.md").is_file()) if folder.is_dir() else []
    return runs[-1] if runs else None


def plan(out: Path) -> list[tuple[Path, str]]:
    """(source, destination relative to results/) for every file to copy."""
    items = []

    def scores(src: Path, dst: str):
        items.extend((src / f, f"{dst}/{f}") for f in SCORE_FILES)

    def tables(root: Path, dst: str):
        run = latest(root / "test_results")
        if run is None:
            raise SystemExit(f"no finished test summary under {root / 'test_results'}")
        items.extend((run / f, f"{dst}/{f}") for f in TABLE_FILES if (run / f).is_file())

    # DVD: trained and tested on DVD, three seeds
    scores(out / "identity" / "test", "dvd/blurry_input")
    for c in CONFIGS:
        for s in SEEDS:
            scores(out / c / f"seed{s}" / "eval" / "test", f"dvd/{c}/seed{s}")
            items.append((out / c / f"seed{s}" / "history.csv", f"dvd/{c}/seed{s}/history.csv"))
    tables(out, "dvd/summary")
    for m in EXTERNAL:
        scores(out / "external" / m / "eval" / "test", f"dvd/published/{m}")

    # GoPro: trained and tested on GoPro, seed 42
    g = out / "gopro"
    scores(g / "identity" / "test", "gopro/blurry_input")
    for c in CONFIGS:
        scores(g / c / "seed42" / "eval" / "test", f"gopro/{c}/seed42")
        items.append((g / c / "seed42" / "history.csv", f"gopro/{c}/seed42/history.csv"))
    tables(g, "gopro/summary")

    # Zero-shot: trained on DVD, tested on GoPro
    z = g / "zeroshot_dvd"
    for c in CONFIGS:
        for s in SEEDS:
            scores(z / c / f"seed{s}" / "eval" / "test", f"gopro_zeroshot/{c}/seed{s}")
    tables(z, "gopro_zeroshot/summary")

    # CLIP picks (per reference frame; embeddings are left out)
    for root, dst in ((out, "dvd"), (g, "gopro")):
        for rec in sorted((root / "neighbour_selection").glob("*/")):
            for f in sorted((rec / "videos").glob("*.csv")):
                items.append((f, f"{dst}/clip_picks/{rec.name}/{f.name}"))
    return items


def check_text(path: Path) -> None:
    text = path.read_text("utf-8", errors="replace")
    for bad in ("/home/", "/teamspace/", "/root/"):
        if bad in text:
            raise SystemExit(f"{path} contains a local path ({bad}); not copied")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--outputs", default="~/outputs")
    ap.add_argument("--dest", default=str(REPO / "results"))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    out, dest = Path(a.outputs).expanduser(), Path(a.dest)

    items = plan(out)
    missing = [str(s) for s, _ in items if not s.is_file()]
    if missing:
        print("missing files:\n  " + "\n  ".join(missing), file=sys.stderr)
        return 1
    for src, _ in items:
        check_text(src)
    print(f"{len(items)} files")
    if a.dry_run:
        return 0

    listing = {}
    for src, rel in items:
        dst = dest / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        listing[rel] = hashlib.sha256(dst.read_bytes()).hexdigest()
    (dest / "checksums.json").write_text(json.dumps(listing, indent=1, sort_keys=True) + "\n", "utf-8")
    print(f"copied to {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
