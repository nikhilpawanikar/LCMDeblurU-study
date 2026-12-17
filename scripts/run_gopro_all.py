"""The whole GoPro experiment in one logged command (one GPU)."""

from __future__ import annotations

import argparse
import signal
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from utils.config import load_config  # noqa: E402
from utils.runlog import Run, RunError  # noqa: E402

NAMES = ["baseline", "adjacent_control", "configA", "configB", "configC", "configC_no_gating"]
GOPRO = [f"configs/gopro/{n}.yaml" for n in NAMES]
DVD = [f"configs/{n}.yaml" for n in NAMES[:-1]] + ["configs/configC_no_gating.yaml"]
GOPRO_SEEDS = ["42"]
DVD_SEEDS = ["42", "123", "2024"]
STAGES = ["prep", "train", "eval", "zeroshot"]


def plan_steps(py: str = sys.executable, start: str = "prep", skip_tests: bool = False,
               device: str = "auto", skip_scored: bool = False) -> list[tuple[str, list[str]]]:
    if start not in STAGES:
        raise ValueError(f"--from must be one of {STAGES}")
    quiet = ["--skip-tests"]
    resume = ["--skip-scored"] if skip_scored else []
    stages = {
        "prep": [py, "scripts/run_gopro_prep.py", "--device", device, *quiet],
        "train": [py, "scripts/run_training.py", "--configs", *GOPRO, "--seeds", *GOPRO_SEEDS,
                  "--device", device, *quiet],
        "eval": [py, "scripts/run_eval.py", "--configs", *GOPRO, "--seeds", *GOPRO_SEEDS,
                 "--device", device, *quiet, *resume],
        "zeroshot": [py, "scripts/run_eval.py", "--configs", *DVD, "--seeds", *DVD_SEEDS,
                     "--data-configs", *GOPRO, "--device", device, *quiet, *resume],
    }
    steps = [] if skip_tests else [("tests", [py, "-m", "pytest", "-q"])]
    steps += [(s, stages[s]) for s in STAGES[STAGES.index(start):]]
    return steps


def cuda_available() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def main(argv=None, python: str = sys.executable) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="start", default="prep", choices=STAGES, help="first stage to run")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and stop (changes nothing)")
    ap.add_argument("--allow-dirty", action="store_true", help="debug only (recorded)")
    ap.add_argument("--skip-scored", action="store_true",
                    help="eval/zeroshot: skip runs already scored (continue after a stopped session)")
    ap.add_argument("--skip-tests", action="store_true", help=argparse.SUPPRESS)   # test suite only
    a = ap.parse_args(argv)
    steps = plan_steps(python, a.start, a.skip_tests, a.device, a.skip_scored)
    if a.dry_run:
        print("Plan (each stage stops the run if it fails):")
        for i, (name, cmd) in enumerate(steps, 1):
            print(f"  {i}. {name:<9} {' '.join(cmd[1:])}")
        print(f"GPU {'found' if cuda_available() else 'NOT found'}")
        return 0
    if a.device == "auto" and not cuda_available():
        print("ERROR: no CUDA GPU found. A GPU is needed.",
              file=sys.stderr)
        return 1
    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, signal.SIG_IGN)     # closing the terminal does not stop it
    cfg = load_config(REPO / GOPRO[0])
    try:
        run = Run("gopro_all", cfg["paths"]["outputs_root"], REPO, allow_dirty=a.allow_dirty,
                  argv=[sys.argv[0], *(argv if argv is not None else sys.argv[1:])])
    except RunError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    run.note(dataset="gopro", start=a.start, gopro_configs=GOPRO, gopro_seeds=GOPRO_SEEDS,
             zeroshot_dvd_configs=DVD, zeroshot_dvd_seeds=DVD_SEEDS)
    try:
        for name, cmd in steps:
            run.step(name, [*cmd, *(["--allow-dirty"] if a.allow_dirty and name != "tests" else [])])
    except RunError as e:
        run.fail(str(e))
        print(f"\nERROR: {e}\nRun folder: {run.dir}\nFix the cause, then start again with "
              f"--from <the stage that failed>.", file=sys.stderr)
        return 1
    run.finish()
    root = Path(cfg["paths"]["outputs_root"])
    print(f"\nGoPro experiment finished.\n  GoPro-trained results: {root / 'test_results'}\n"
          f"  Zero-shot DVD results: {root / 'zeroshot_dvd' / 'test_results'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
