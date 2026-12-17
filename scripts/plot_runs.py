"""Overlay training curves of several configs, mean +/- std over seeds (CPU is fine)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from utils.config import load_config  # noqa: E402
from utils.plots import plot_overlay, read_run  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--experiments", nargs="+", required=True, help="experiment names (folders in outputs_root)")
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "defaults.yaml"),
                    help="only used for paths.outputs_root and final_seeds")
    ap.add_argument("--set", dest="overrides", action="append", default=[])
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    cfg = load_config(a.config, a.overrides)
    root = Path(cfg["paths"]["outputs_root"])
    seeds = a.seeds or list(cfg["final_seeds"])
    runs, used = {}, {}
    for exp in a.experiments:
        for s in seeds:
            d = root / exp / f"seed{s}"
            if (d / "history.json").exists():
                runs.setdefault(exp, []).append(read_run(d))
                used.setdefault(exp, []).append(str(d))
        if exp not in runs:
            print(f"WARNING: no runs found for {exp} under {root}", file=sys.stderr)
    if not runs:
        print("ERROR: nothing to plot", file=sys.stderr)
        return 1
    out = Path(a.out) if a.out else root / "plots" / time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    files = plot_overlay(runs, out)
    (out / "runs.json").write_text(json.dumps(used, indent=1), "utf-8")
    for f in files:
        print(f)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
