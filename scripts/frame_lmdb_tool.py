"""Build or verify the DVD frame LMDB (raw uint8 pixels). CPU is enough."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from dataloaders import frame_lmdb as F  # noqa: E402
from dataloaders.dvd import read_rgb  # noqa: E402
from utils.datasets import resolve_counts_root  # noqa: E402
from utils.config import load_config  # noqa: E402


def default_workers() -> int:
    import os
    return max(1, min(4, os.cpu_count() or 1))


def read_speed(cfg: dict, lmdb_path: Path, videos, n: int = 200, seed: int = 0) -> dict:
    """ms per frame: LMDB read vs decoding the file, on the same random frames."""
    rng = np.random.default_rng(seed)
    picks = []
    for _ in range(n):
        v = videos[int(rng.integers(len(videos)))]
        picks.append((v, int(rng.integers(v.n))))
    db = F.FrameLMDB(lmdb_path)
    t0 = time.perf_counter()
    for v, t in picks:
        read_rgb(v.blurry[t])
    t_file = (time.perf_counter() - t0) / n * 1000
    t0 = time.perf_counter()
    for v, t in picks:
        db.read("blurry", v.name, v.blurry[t].name)
    t_lmdb = (time.perf_counter() - t0) / n * 1000
    db.close()
    return {"frames": n, "ms_per_frame_file_decode": round(t_file, 3), "ms_per_frame_lmdb": round(t_lmdb, 3),
            "note": "single process; LMDB times depend on whether the pages are already in RAM"}


def write_report(out: Path, s: dict) -> None:
    lines = [
        "# DVD frame LMDB verification", "",
        f"**Overall: {'PASS' if s['pass'] else 'FAIL'}**", "",
        f"- LMDB: `{s['lmdb']}` ({s.get('lmdb_gb', '?')} GB on disk)",
        f"- Manifest fingerprint: `{s['fingerprint']}`",
        f"- Videos: {s['videos']}; images checked (blurry + sharp): {s['images_checked']}, "
        f"identical to the decoded file: {s['images_identical']}",
        f"- Keys: expected {s['keys_expected']}, in LMDB {s['keys_in_lmdb']}, "
        f"missing {s['keys_missing']}, extra {s['keys_extra']}",
        f"- Frame sizes (videos per WxH): {s['frame_sizes_videos']}",
        f"- Decoder at build: {s['decoder_at_build']}; now: {s['decoder_now']}",
        "", "## Splits", "", "| split | videos | frames in LMDB | protocol | ok |", "|---|---|---|---|---|",
    ]
    for name, r in s["splits"].items():
        lines.append(f"| {name} | {r['videos']} | {r['frames_in_lmdb']} | {r['expected_frames']} | "
                     f"{'yes' if r['ok'] else 'NO'} |")
    if "speed" in s:
        sp = s["speed"]
        lines += ["", "## Read speed", "",
                  f"{sp['frames']} random blurry frames, one process: decode file "
                  f"{sp['ms_per_frame_file_decode']} ms/frame, LMDB {sp['ms_per_frame_lmdb']} ms/frame ({sp['note']})."]
    lines += ["", "## Errors", ""]
    lines += [f"- {e}" for e in s["errors"]] or ["none"]
    if s["n_errors"] > len(s["errors"]):
        lines.append(f"- ... {s['n_errors'] - len(s['errors'])} more")
    lines += ["", "Per-video results: per_video.csv"]
    (out / "report.md").write_text("\n".join(lines) + "\n", "utf-8")


def dir_gb(path: Path) -> float:
    return round(sum(p.stat().st_size for p in path.glob("*.mdb")) / 1e9, 2)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["build", "verify"])
    ap.add_argument("--out", required=True, help="folder for the reports (the run folder)")
    ap.add_argument("--config", default="configs/baseline.yaml")
    ap.add_argument("--set", action="append", default=[], help="config override key=value (tests)")
    ap.add_argument("--counts-root", default=None, help=argparse.SUPPRESS)  # tests only
    ap.add_argument("--workers", type=int, default=default_workers(),
                    help="decoding threads (default: up to 4)")
    ap.add_argument("--speed-frames", type=int, default=200)
    ap.add_argument("--no-space-check", action="store_true", help=argparse.SUPPRESS)  # tests only
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_config(REPO / args.config, args.set)
    lmdb_path = Path(cfg["paths"]["dvd_frames_lmdb"])
    counts_root = resolve_counts_root(cfg, args.counts_root)   # dataset's own counts (utils/datasets.py)
    t0 = time.perf_counter()

    if args.action == "build":
        try:
            manifest = F.build_frame_lmdb(cfg, lmdb_path, workers=args.workers, counts_root=counts_root,
                                          check_space=not args.no_space_check)
        except (F.FrameLMDBError, ValueError) as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return 1
        (out / "build_manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True), "utf-8")
        print(f"build took {time.perf_counter() - t0:.0f} s; {dir_gb(lmdb_path)} GB on disk")
        return 0

    try:
        s = F.verify_frame_lmdb(cfg, lmdb_path, workers=args.workers, counts_root=counts_root)
    except (F.FrameLMDBError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        s = {"pass": False, "error": str(e)}
        (out / "summary.json").write_text(json.dumps(s, indent=1), "utf-8")
        (out / "report.md").write_text(f"# DVD frame LMDB verification\n\n**Overall: FAIL**\n\n{e}\n", "utf-8")
        return 1
    s["lmdb_gb"] = dir_gb(lmdb_path)
    if args.speed_frames > 0:
        _, videos = F.split_videos(cfg, counts_root=counts_root)
        s["speed"] = read_speed(cfg, lmdb_path, videos, args.speed_frames)
    s["seconds"] = round(time.perf_counter() - t0, 1)
    with open(out / "per_video.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(s["per_video"][0]) if s["per_video"] else ["video"])
        w.writeheader()
        w.writerows(s["per_video"])
    (out / "summary.json").write_text(json.dumps({k: v for k, v in s.items() if k != "per_video"},
                                                 indent=1, default=str), "utf-8")
    write_report(out, s)
    print(f"verify: {'PASS' if s['pass'] else 'FAIL'}  ({s['images_identical']}/{s['images_checked']} images "
          f"identical, {s['keys_missing']} keys missing, {s['keys_extra']} extra, {s['n_errors']} errors, "
          f"{s['seconds']} s)")
    for e in s["errors"][:20]:
        print(f"  {e}")
    return 0 if s["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
