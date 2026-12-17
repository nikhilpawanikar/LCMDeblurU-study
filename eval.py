"""Score one trained run on the DVD test set (GPU)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.config import load_config, run_dirs  # noqa: E402
from utils.evaluate import EvalError, evaluate_run, score_identity  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Score one LCMDeblurU run on the DVD test set.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=None, help="the run's seed (not needed with --identity)")
    ap.add_argument("--identity", action="store_true",
                    help="score the blurry input itself (no model) into <outputs_root>/identity/<split>/")
    ap.add_argument("--split", default="test", choices=["test", "val"])
    ap.add_argument("--checkpoint", default="best",
                    help="best (default; the only choice for test), or last / an epoch number on val")
    ap.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--visuals", nargs="?", const="default", default=None, metavar="VIDEO:FRAME,...",
                    help="PRIVATE error maps and crops (default: the middle frame of every video)")
    ap.add_argument("--no-deterministic", action="store_true",
                    help="allow non-deterministic GPU kernels (default: deterministic scoring)")
    ap.add_argument("--allow-dirty", action="store_true", help="debug only: allow uncommitted code")
    ap.add_argument("--max-frames", type=int, default=None, help="smoke test only")
    ap.add_argument("--frames-per-video", type=int, default=None, help="smoke test only")
    ap.add_argument("--no-lpips", action="store_true", help="smoke test only")
    ap.add_argument("--bench", type=int, nargs=2, default=None, metavar=("WARMUP", "REPEATS"),
                    help="timing calls (default 10 50 on GPU, 2 5 on CPU)")
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--code-match", default="network_code", choices=["network_code", "exact_commit", "config_only"],
                    help="how the training commit is checked; config_only for weights trained elsewhere")
    ap.add_argument("--data-config", default=None,
                    help="score ZERO-SHOT on this config's dataset (the same experiment on another dataset, "
                         "e.g. configs/gopro/configB.yaml); test split only")
    a = ap.parse_args(argv)
    if not a.identity and a.seed is None:
        ap.error("--seed is required (or --identity)")
    overrides = list(a.overrides) + ([f"seed={a.seed}"] if a.seed is not None else [])
    cfg = load_config(a.config, overrides)
    data_cfg = None
    if a.data_config:
        if a.identity or a.split != "test":
            ap.error("--data-config scores a trained run on the test split (use --config <data config> "
                     "--identity --set paths.outputs_root=... for the blurry-input row)")
        data_cfg = load_config(a.data_config, overrides)
    if a.identity:
        log_dir = Path(cfg["paths"]["outputs_root"]) / "identity"
    else:
        log_dir = run_dirs(cfg, a.seed)["outputs"]
        if data_cfg is not None:
            from utils.datasets import zeroshot_outputs_root
            log_dir = zeroshot_outputs_root(cfg, data_cfg) / cfg["experiment"]["name"] / f"seed{a.seed}"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = open(log_dir / "eval.log", "a", encoding="utf-8")

    def log(msg: str) -> None:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        print(line, flush=True)
        log_file.write(line + "\n")
        log_file.flush()

    try:
        if a.identity:
            score_identity(cfg, a.split, a.device, not a.no_lpips, a.max_frames, a.frames_per_video,
                           num_workers=a.num_workers, log=log)
        else:
            evaluate_run(cfg, a.seed, a.split, a.device, a.checkpoint, not a.no_lpips, a.max_frames,
                         a.frames_per_video, deterministic=not a.no_deterministic, allow_dirty=a.allow_dirty,
                         visuals=a.visuals, bench=tuple(a.bench) if a.bench else None,
                         num_workers=a.num_workers, log=log, data_cfg=data_cfg,
                         code_mode=a.code_match)
    except EvalError as e:
        log(f"ERROR: {e}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
