"""One command to build and verify the DVD frame LMDB, logged (CPU is enough)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from utils.config import load_config  # noqa: E402
from utils.runlog import Run, RunError  # noqa: E402

DEFAULT_CONFIG = "configs/baseline.yaml"


def plan(run_dir: Path, py: str = sys.executable, skip_tests: bool = False, verify_only: bool = False,
         workers: int | None = None, config: str = DEFAULT_CONFIG) -> list[tuple[str, list[str]]]:
    extra = ["--out", str(run_dir), "--config", config] + (["--workers", str(workers)] if workers else [])
    steps = [] if skip_tests else [("tests", [py, "-m", "pytest", "-q"])]
    if not verify_only:
        steps.append(("build", [py, "scripts/frame_lmdb_tool.py", "build", *extra]))
    steps.append(("verify", [py, "scripts/frame_lmdb_tool.py", "verify", *extra]))
    return steps


def main(argv=None, python: str = sys.executable) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--allow-dirty", action="store_true",
                    help="run even with uncommitted changes (recorded in environment.json)")
    ap.add_argument("--verify-only", action="store_true", help="check an existing LMDB, do not build")
    ap.add_argument("--workers", type=int, default=None, help="decoding threads (default: up to 4)")
    ap.add_argument("--config", default=DEFAULT_CONFIG,
                    help="any config of the dataset (its paths and splits are used), e.g. configs/gopro/baseline.yaml")
    ap.add_argument("--skip-tests", action="store_true", help=argparse.SUPPRESS)  # for the test suite only
    args = ap.parse_args(argv)
    cfg = load_config(REPO / args.config)
    try:
        run = Run("frame_lmdb", cfg["paths"]["outputs_root"], REPO,
                  allow_dirty=args.allow_dirty, argv=[sys.argv[0], *(argv or sys.argv[1:])])
    except RunError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    run.note(lmdb=cfg["paths"]["dvd_frames_lmdb"], verify_only=args.verify_only, dataset=cfg["data"]["dataset"])
    try:
        for name, cmd in plan(run.dir, python, args.skip_tests, args.verify_only, args.workers, args.config):
            run.step(name, cmd)
    except RunError as e:
        run.fail(str(e))
        print(f"\nERROR: {e}\nRun folder: {run.dir}", file=sys.stderr)
        return 1
    run.finish()
    print(f"Report: {run.dir / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
