"""Progress of training runs, read from their own files (CPU or GPU; changes nothing)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from scripts.run_training import plan_runs  # noqa: E402
from utils.runlock import locked_by  # noqa: E402


def _json(path: Path):
    try:
        return json.loads(path.read_text("utf-8"))
    except (OSError, ValueError):
        return None


def run_state(outputs: str | Path) -> dict:
    out = Path(outputs)
    status = _json(out / "status.json") or {}
    hist = _json(out / "history.json") or []
    pid = locked_by(out)
    done = len(hist)
    total = status.get("epochs")
    s = status.get("status")
    if s == "finished":
        state = "finished"
    elif pid:
        state = f"running (pid {pid})"
    elif s == "failed":
        state = "failed (see train.log)"
    elif s == "running" or done:
        state = f"stopped after epoch {done}"
    else:
        state = "not started"
    ep = sorted(h["epoch_s"] for h in hist if h.get("epoch_s"))
    best = status.get("best") or {}
    return {"state": state, "running": bool(pid), "finished": s == "finished", "epochs_done": done,
            "epochs": total, "last_epoch_s": hist[-1].get("epoch_s") if hist else None,
            "median_epoch_s": ep[len(ep) // 2] if ep else None,
            "last_val_psnr": hist[-1].get("val_psnr") if hist else None,
            "best_epoch": best.get("epoch"), "best_val_psnr": best.get("val_psnr")}


def _f(v, fmt):
    return "-" if v is None else format(v, fmt)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, required=True)
    ap.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--credits-per-hour", type=float, default=5.39)
    a = ap.parse_args(argv)
    rows = []
    print(f"{'run':<26} {'state':<30} {'epochs':>7} {'last s':>7} {'median s':>8} "
          f"{'val PSNR':>9} {'best (epoch)':>14}")
    for r in plan_runs(a.configs, a.seeds, a.overrides):
        st = run_state(r["outputs"])
        rows.append(st)
        ep = f"{st['epochs_done']}/{st['epochs'] or '?'}"
        best = "-" if st["best_val_psnr"] is None else f"{st['best_val_psnr']:.4f} ({st['best_epoch']})"
        print(f"{r['experiment'] + ' seed ' + str(r['seed']):<26} {st['state']:<30} {ep:>7} "
              f"{_f(st['last_epoch_s'], '.0f'):>7} {_f(st['median_epoch_s'], '.0f'):>8} "
              f"{_f(st['last_val_psnr'], '.4f'):>9} {best:>14}")
    left = [s for s in rows if not s["finished"]]
    if not left:
        print("\nAll runs finished.")
        return 0
    known = [s for s in left if s["median_epoch_s"] and s["epochs"]]
    if known:
        secs = max((s["epochs"] - s["epochs_done"]) * s["median_epoch_s"] for s in known)
        print(f"\nTime left (runs side by side, median epoch time): about {secs / 3600:.1f} h "
              f"= {secs / 3600 * a.credits_per_hour:.1f} credits at {a.credits_per_hour}/h "
              f"({len(left)} run(s) not finished, {sum(s['running'] for s in left)} running now)")
    else:
        print(f"\n{len(left)} run(s) not finished; no epoch has ended yet, so no time estimate.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
