"""Score one published model's saved outputs on the DVD test set with our metrics."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from utils.config import load_config  # noqa: E402
from utils.evaluate import EvalError  # noqa: E402
from utils.external_eval import external_dir, score_external  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/baseline.yaml",
                    help="any experiment config: only paths, data and evaluation settings are used")
    ap.add_argument("--name", required=True, help="shiftnet_s, shiftnet_plus, rvrt (or smoke_<model>)")
    ap.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--frames-per-video", type=int, default=None, help="smoke test only")
    ap.add_argument("--no-lpips", action="store_true", help="smoke test only")
    ap.add_argument("--no-visuals", action="store_true", help="skip the 5 PRIVATE qualitative panels")
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--counts-root", default=None, help=argparse.SUPPRESS)  # test suite only
    a = ap.parse_args(argv)
    cfg = load_config(a.config, a.overrides)
    folder = external_dir(cfg, a.name)
    folder.mkdir(parents=True, exist_ok=True)
    log_file = open(folder / "score.log", "a", encoding="utf-8")

    def log(msg: str) -> None:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        print(line, flush=True)
        log_file.write(line + "\n")
        log_file.flush()

    kw = {} if not a.no_visuals else {"visuals": None}
    try:
        score_external(cfg, a.name, "test", a.device, not a.no_lpips, a.frames_per_video,
                       num_workers=a.num_workers, log=log,
                       counts_root=Path(a.counts_root) if a.counts_root else None, **kw)
    except EvalError as e:
        log(f"ERROR: {e}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
