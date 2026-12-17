"""Test tables (mean ± std over seeds) and figures 1 to 5 from eval.py's results (CPU is
fine).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from utils import eval_plots as P  # noqa: E402
from utils import results as R  # noqa: E402
from utils import stats as S  # noqa: E402
from utils.config import load_config  # noqa: E402
from utils.evaluate import frame_limit_tag  # noqa: E402


def summarise(outputs_root: Path, experiments: list[str], seeds: list[int], out: Path, split: str = "test",
              frame_limit: str = "", allow_partial: bool = False, b: str = "configB", c: str = "configC",
              extra_cost: dict | None = None) -> dict:
    data = R.collect(outputs_root, experiments, seeds, split, frame_limit, allow_partial)
    t = R.tables(data)
    files = R.write(data, t, out)
    comparisons = S.compare(t["per_video"])
    if comparisons:
        R._csv(out / "paired_comparisons.csv", comparisons)
        with open(out / "results_table.md", "a", encoding="utf-8") as f:
            f.write("\n" + S.markdown(comparisons))
    exps = list(data["runs"])
    col = P.colours(exps)
    figures, skipped = {}, {}
    for name, fn in (("1_gain_per_video", lambda: P.gain_per_video(t["per_video"], out, col)),
                     ("2_psnr_per_frame", lambda: P.psnr_per_frame(t["per_frame"], exps, out, col)),
                     ("3_gain_vs_blur", lambda: P.gain_vs_blur(t["per_frame"], exps, out, col)),
                     ("4_accuracy_vs_cost", lambda: P.accuracy_vs_cost(t["overall"], out, col, extra_cost))):
        figures[name] = [str(p) for p in fn()]
    rows, reason = R.c_minus_b(data, b, c)
    if rows is None:
        skipped["5_c_minus_b_by_distance"] = reason
    else:
        figures["5_c_minus_b_by_distance"] = [str(p) for p in P.c_minus_b_by_distance(rows, b, c, out)]
        R._csv(out / "5_c_minus_b_per_frame.csv", rows)
    offs, src = R.pick_offsets(data)
    if offs is None:
        skipped["6_pick_offsets"] = src
    else:
        figures["6_pick_offsets"] = [str(p) for p in P.pick_offset_histogram(offs, src, out)]
    (out / "figures.json").write_text(json.dumps({"figures": figures, "skipped": skipped}, indent=1), "utf-8")
    return {"comparisons": comparisons, "files": [str(f) for f in files], "figures": figures, "skipped": skipped, "out": str(out)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--experiments", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=None, help="default: final_seeds (42 123 2024)")
    ap.add_argument("--split", default="test", choices=["test", "val"])
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "defaults.yaml"),
                    help="only used for paths.outputs_root and final_seeds")
    ap.add_argument("--set", dest="overrides", action="append", default=[])
    ap.add_argument("--max-frames", type=int, default=None, help="read smoke-test scores of this frame limit")
    ap.add_argument("--frames-per-video", type=int, default=None, help="read smoke-test scores of this frame limit")
    ap.add_argument("--allow-partial", action="store_true", help="tables say which seeds are missing")
    ap.add_argument("--b", default="configB", help="experiment used as B in figure 5")
    ap.add_argument("--c", default="configC", help="experiment used as C in figure 5")
    ap.add_argument("--extra-cost", default=None,
                    help="JSON {experiment: {gflops, ms}} of CLIP/RAFT preprocessing, for figure 4")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    cfg = load_config(a.config, a.overrides)
    root = Path(cfg["paths"]["outputs_root"])
    seeds = a.seeds or list(cfg["final_seeds"])
    out = Path(a.out) if a.out else root / "test_results" / time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    extra = json.loads(Path(a.extra_cost).read_text("utf-8")) if a.extra_cost else None
    try:
        res = summarise(root, a.experiments, seeds, out, a.split, frame_limit_tag(a.max_frames, a.frames_per_video),
                        a.allow_partial, a.b, a.c, extra)
    except R.ResultsError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    print((out / "results_table.md").read_text("utf-8"))
    for k, v in res["skipped"].items():
        print(f"figure {k} skipped: {v}")
    print(f"written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
