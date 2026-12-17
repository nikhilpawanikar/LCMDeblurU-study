"""Measure the CLIP neighbour picks stored in a selection record (train/val only)."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from dataloaders.dvd_files import video_frames  # noqa: E402
from utils import neighbour_stats as S  # noqa: E402
from utils import neighbours as N  # noqa: E402
from utils.config import load_config, read_split  # noqa: E402

ALLOWED_SPLITS = ("train", "val", "train_full")


def sharpness_for(files) -> list[float]:
    out = []
    for p in files:
        with Image.open(p) as im:
            out.append(S.laplacian_variance(np.asarray(im.convert("RGB"))))
    return out


def _f(x, nd=4):
    return "n/a" if x is None else f"{x:.{nd}f}"


def _r(d):
    return "n/a" if not d else f"{100 * d['rate']:.1f}% ({d['count']} of {d['n']})"


def report_md(summary: dict, splits, record: Path, top_k: int, radius: int, table) -> str:
    s = summary
    L = [f"# CLIP neighbour selection: measurements ({', '.join(splits)})", "",
         f"Record: `{record}`  ",
         f"Settings hash: `{s['settings_sha256'][:12]}`  ",
         f"{s['n_videos']} videos, {s['n_reference_frames']} reference frames "
         f"({s['n_interior_frames']} not at a video's first or last frame). "
         f"top_k = {top_k}, radius = {radius}.", "",
         "Frames in one video are strongly related, so per-frame rates overstate how much "
         "evidence there is; see the per-video table.", "",
         "## How often CLIP picks the adjacent frames", "",
         f"- Picks exactly {{t-1, t+1}} (interior frames): {_r(s['exact_adjacent'])}",
         f"- At least one pick is t-1 or t+1: {_r(s['at_least_one_adjacent'])}",
         f"- Both picks on the same side of t: {_r(s['same_side'])}", "",
         "Share of all picks by distance |offset|:", "",
         "| abs offset | " + " | ".join(str(a) for a in s["abs_offset_share"]) + " |",
         "|---" * (len(s["abs_offset_share"]) + 1) + "|",
         "| share | " + " | ".join(f"{100 * v:.1f}%" for v in s["abs_offset_share"].values()) + " |", "",
         "Signed offsets (count of picks): " + ", ".join(
             f"{o:+d}: {c}" for o, c in s["offset_histogram"].items() if c), "",
         "## Similarity spread (cosine, float32)", "",
         "| quantity | p5 | p25 | median | p75 | p95 |", "|---|---|---|---|---|---|"]
    for name, d in s["similarity"].items():
        if d:
            L.append(f"| {name} | " + " | ".join(f"{d[f'p{p}']:.5g}" for p in S.PERCENTILES) + " |")
    L += ["", "Mean similarity by distance: " + ", ".join(
        f"{a}: {_f(d['mean'])}" for a, d in s["mean_similarity_by_abs_offset"].items()), "",
        "## Ties and numeric precision", "",
        f"Margin = similarity of the last pick minus the best frame not picked "
        f"({s['ties']['n']} frames with a frame left over).", "",
        f"- Exact ties in float32: {s['ties']['exact_float32']}"]
    for t in S.TIE_THRESHOLDS:
        L.append(f"- Margin below {t:g}: {s['ties'][f'margin_below_{t:g}']}")
    for mode, d in s.get("picks_change_if_computed_in", {}).items():
        L.append(f"- Picks change if computed with {mode}: {_r(d)}")
    if "sharpness" in s:
        sh = s["sharpness"]
        L += ["", "## Sharpness of the picks", "", f"Measure: {sh['measure']}.", "",
              f"- Where the picks are not exactly t-1/t+1, picks sharper than t-1/t+1 "
              f"(mean of each pair): "
              f"{_r(sh['picks_sharper_than_adjacent_when_picks_differ'])}",
              f"- Median log(sharpness picks / sharpness t+-1) there: "
              f"{_f((sh['log_ratio_picks_vs_adjacent_when_picks_differ'] or {}).get('p50'))}",
              f"- Picks sharper than the reference frame: {_r(sh['picks_sharper_than_reference'])}",
              f"- Mean sharpness rank of a pick among its window (0 blurriest, 1 sharpest, 0.5 = chance): "
              f"{_f((sh['pick_sharpness_rank_in_window'] or {}).get('mean'), 3)}"]
    if "comparison" in s:
        c = s["comparison"]
        L += ["", f"## Compared with {', '.join(c['other_overrides'])}", "",
              f"Other record: `{c['other_record']}`", "",
              f"- Same frames picked: {_r(c['same_set'])}",
              "- Frames shared between the two pick sets: " + ", ".join(
                  f"{k} shared: {n}" for k, n in c["overlap_counts"].items()),
              f"- Other record picks exactly {{t-1, t+1}}: {_r(c['other_exact_adjacent'])}",
              f"- Other record mean abs offset: {_f((c['other_mean_abs_offset'] or {}).get('mean'), 3)}",
              "- Same frames picked, per video: " + ", ".join(
                  f"{v} {100 * x:.0f}%" for v, x in c["per_video_same_set"].items())]
    L += ["", "## Per video", "",
          "| video | frames | exact t+-1 | mean abs offset | median margin | margins < 1e-5 | picks sharper than t+-1 |",
          "|---|---|---|---|---|---|---|"]
    for r in table:
        L.append(f"| {r['video']} | {r['n_frames']} | {_f(r['exact_adjacent_rate'], 3)} | "
                 f"{r['mean_abs_offset']} | {r['median_margin']:.2e} | {r['near_ties_1e-5']} | "
                 f"{_f(r['picks_sharper_than_adjacent_rate'], 3)} |")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/configA.yaml")
    ap.add_argument("--splits", default="train,val")
    ap.add_argument("--record", default=None, help="record folder (default: from the config)")
    ap.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                    help="config override for the main record")
    ap.add_argument("--compare-set", dest="compare", action="append", default=[], metavar="KEY=VALUE",
                    help="also compare with the record made with this override, "
                         "e.g. preprocess.clip.image_mode=centre_crop")
    ap.add_argument("--no-sharpness", action="store_true")
    args = ap.parse_args(argv)

    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    bad = [s for s in splits if s not in ALLOWED_SPLITS]
    if bad:
        raise SystemExit(f"Refusing splits {bad}: analysis runs on {ALLOWED_SPLITS} only, never test.")

    cfg = load_config(args.config, args.overrides)
    cmp_cfg = load_config(args.config, [*args.overrides, *args.compare]) if args.compare else None
    cmp_record = N.default_record_dir(cmp_cfg) if cmp_cfg else None
    if cmp_record is not None:
        N.read_manifest(cmp_record)  # fail early if the comparison record does not exist
    record = Path(args.record).expanduser().resolve() if args.record else N.default_record_dir(cfg)
    manifest = N.read_manifest(record)
    st = manifest["settings"]
    test_videos = set(read_split(cfg["data"]["splits"]["test"]))

    rows = []
    cmp_rows = []
    videos = []
    for s in splits:
        videos += read_split(cfg["data"]["splits"][s])
    videos = list(dict.fromkeys(videos))
    leaked = test_videos & set(videos)
    if leaked:
        raise SystemExit(f"Split lists contain test videos {sorted(leaked)}")
    missing = [v for v in videos if v not in manifest["videos"]]
    if missing:
        raise SystemExit(f"{len(missing)} videos are not in the record yet, e.g. {missing[:3]}. "
                         f"Run scripts/select_neighbours.py first.")
    for s in splits:
        exp = cfg["data"]["expected_frames"].get(s)
        got = sum(manifest["videos"][v]["n_frames"] for v in read_split(cfg["data"]["splits"][s]))
        if exp is not None and exp != got:
            raise SystemExit(f"split {s}: {got} frames in the record, protocol says {exp}")
    for i, v in enumerate(videos, 1):
        files = video_frames(cfg, v, "blurry")
        rec = N.load_video_selection(record, v, cfg, [p.name for p in files])
        emb = N.load_embeddings(record, v)
        lv = None if args.no_sharpness else sharpness_for(files)
        rows += S.frame_rows(rec, emb, lv)
        if cmp_record is not None:
            other = N.load_video_selection(cmp_record, v, cmp_cfg, [p.name for p in files])
            cmp_rows += S.compare_picks(rec, other)
        print(f"[{i}/{len(videos)}] {v}", file=sys.stderr)

    summary = S.summarise(rows, st["radius"], st["top_k"])
    summary["settings_sha256"] = manifest["settings_sha256"]
    summary["settings"] = st
    summary["splits"] = splits
    if cmp_record is not None:
        summary["comparison"] = S.summarise_comparison(cmp_rows, st["top_k"]) | {
            "other_record": str(cmp_record), "other_overrides": args.compare,
            "other_settings_sha256": N.read_manifest(cmp_record)["settings_sha256"]}
    table = S.per_video(rows)

    out = record / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str), "utf-8")
    with open(out / "per_video.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    cols = [k for k in rows[0] if k != "sim_by_abs_offset"]
    with open(out / "per_frame.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (" ".join(map(str, r[k])) if isinstance(r[k], list) else r[k]) for k in cols})
    md = report_md(summary, splits, record, st["top_k"], st["radius"], table)
    (out / "report.md").write_text(md, "utf-8")
    print(md)
    print(f"written: {out}/report.md, summary.json, per_video.csv, per_frame.csv", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
