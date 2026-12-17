"""Everything GoPro needs before training, in one logged command (GPU)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from utils.config import load_config  # noqa: E402
from utils.runlog import Run, RunError  # noqa: E402

BASE = "configs/gopro/baseline.yaml"
CLIP = "configs/gopro/configC.yaml"
WARPING = ["configs/gopro/configB.yaml", "configs/gopro/configC.yaml", "configs/gopro/configC_no_gating.yaml"]


def plan_steps(run_dir: Path, py: str = sys.executable, skip_tests: bool = False, device: str = "auto",
               lmdb_exists: bool = False) -> list[tuple[str, list[str]]]:
    rs = lambda cmd, *more: [py, "scripts/raft_store.py", cmd, "--configs", *WARPING, *more]  # noqa: E731
    lm = lambda cmd: [py, "scripts/frame_lmdb_tool.py", cmd, "--config", BASE,    # noqa: E731
                      "--out", str(run_dir / "lmdb")]
    steps = [] if skip_tests else [("tests", [py, "-m", "pytest", "-q"])]
    steps.append(("prepare", [py, "scripts/prepare_gopro.py", "--config", BASE]))
    if not lmdb_exists:
        steps.append(("lmdb_build", lm("build")))
    steps += [
        ("lmdb_verify", lm("verify")),
        ("clip", [py, "scripts/select_neighbours.py", "--config", CLIP, "--splits", "train,val,test",
                  "--device", device, "--compute-json", str(run_dir / "compute_clip.json"), "--stage-name", "clip"]),
        ("raft_plan", rs("plan", "--json", str(run_dir / "plan.json"))),
        ("raft_build", rs("build", "--device", device, "--compute-json", str(run_dir / "compute_raft.json"))),
        ("raft_check", rs("check", "--device", device, "--report-dir", str(run_dir), "--spot", "24")),
    ]
    return steps


def main(argv=None, python: str = sys.executable) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--skip-tests", action="store_true", help=argparse.SUPPRESS)   # test suite only
    a = ap.parse_args(argv)
    cfg = load_config(REPO / BASE)
    lmdb_exists = Path(cfg["paths"]["dvd_frames_lmdb"]).exists()
    try:
        run = Run("gopro_prep", cfg["paths"]["outputs_root"], REPO, allow_dirty=a.allow_dirty,
                  argv=[sys.argv[0], *(argv if argv is not None else sys.argv[1:])])
    except RunError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    run.note(dataset="gopro", lmdb=cfg["paths"]["dvd_frames_lmdb"],
             lmdb_build="skipped: the LMDB already exists (verified below)" if lmdb_exists else "built")
    try:
        for name, cmd in plan_steps(run.dir, python, a.skip_tests, a.device, lmdb_exists):
            run.step(name, cmd)
    except RunError as e:
        run.fail(str(e))
        print(f"\nERROR: {e}\nRun folder: {run.dir}", file=sys.stderr)
        return 1
    run.finish()
    print(f"GoPro preparation finished. Store check: {run.dir / 'store_check.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
