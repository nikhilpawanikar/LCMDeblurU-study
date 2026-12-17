"""Run one published DVD model on the test videos and score it with our metrics, logged."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from utils.config import load_config  # noqa: E402
from utils.external_eval import EXTERNAL_MODELS, external_dir  # noqa: E402
from utils.runlog import Run, RunError  # noqa: E402


def main(argv=None, python: str = sys.executable) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=sorted(EXTERNAL_MODELS))
    ap.add_argument("--python", dest="ext_python", default=None,
                    help="the model's own Python (its environment); needed unless --skip-inference")
    ap.add_argument("--code", default=None, help="the model's cloned repository")
    ap.add_argument("--weights", default=None, help="the released DVD weights file")
    ap.add_argument("--config", default="configs/baseline.yaml",
                    help="any experiment config: only paths, data and evaluation settings are used")
    ap.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[],
                    help="anything after --extra goes to the inference script (e.g. --extra --one-len 48)")
    ap.add_argument("--skip-inference", action="store_true")
    ap.add_argument("--frames-per-video", type=int, default=None, help="smoke test only")
    ap.add_argument("--no-lpips", action="store_true", help="smoke test only")
    ap.add_argument("--allow-dirty", action="store_true", help="debug only (recorded)")
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--skip-tests", action="store_true", help=argparse.SUPPRESS)  # test suite only
    ap.add_argument("--counts-root", default=None, help=argparse.SUPPRESS)  # test suite only
    a = ap.parse_args(argv)
    smoke = bool(a.frames_per_video)
    if a.no_lpips and not smoke:
        ap.error("--no-lpips is a smoke option and needs --frames-per-video")
    if not a.skip_inference and not (a.ext_python and a.code and a.weights):
        ap.error("--python, --code and --weights are needed to run inference (or --skip-inference)")
    cfg = load_config(a.config, a.overrides)
    name = f"smoke_{a.model}" if smoke else a.model
    folder = external_dir(cfg, name)
    info = EXTERNAL_MODELS[a.model]
    if not a.skip_inference and (folder / "frames").exists():
        print(f"ERROR: {folder / 'frames'} already exists. Delete that folder to run inference again, "
              "or pass --skip-inference to score the frames already there.", file=sys.stderr)
        return 1
    try:
        run = Run(f"external_{a.model}", cfg["paths"]["outputs_root"], REPO, allow_dirty=a.allow_dirty,
                  argv=[sys.argv[0], *(argv if argv is not None else sys.argv[1:])])
    except RunError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    run.note(model=a.model, label=info["label"], output_folder=str(folder), smoke=smoke,
             ext_python=a.ext_python, code=a.code, weights=a.weights)
    try:
        if not a.skip_tests:
            run.step("tests", [python, "-m", "pytest", "-q"])
        if not a.skip_inference:
            cmd = [a.ext_python, info["script"], *info["script_args"], "--code", a.code, "--weights", a.weights,
                   "--out", str(folder), "--dvd-root", cfg["paths"]["dvd_root"],
                   "--split-file", cfg["data"]["splits"]["test"], "--blurry-subdir", cfg["data"]["blurry_subdir"],
                   "--device", a.device]
            if a.frames_per_video:
                cmd += ["--frames-per-video", str(a.frames_per_video)]
            run.step("inference", [*cmd, *a.extra])
        cmd = [python, "scripts/score_external.py", "--config", a.config, "--name", name,
               "--num-workers", str(a.num_workers), *[x for o in a.overrides for x in ("--set", o)]]
        if a.frames_per_video:
            cmd += ["--frames-per-video", str(a.frames_per_video)]
        if a.no_lpips:
            cmd.append("--no-lpips")
        if a.counts_root:
            cmd += ["--counts-root", a.counts_root]
        if smoke:
            cmd.append("--no-visuals")
        run.step("score", cmd)
    except RunError as e:
        run.fail(str(e))
        print(f"\nERROR: {e}\nRun folder: {run.dir}", file=sys.stderr)
        return 1
    summary = folder / "eval" / ("test" if not a.frames_per_video else f"test_first{a.frames_per_video}pervideo") \
        / "summary.json"
    if summary.exists():
        run.save_file(summary, f"summary_{name}.json")
    run.finish()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
