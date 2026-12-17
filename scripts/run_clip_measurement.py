"""One command for the CLIP neighbour measurement, logged for audit (GPU if available)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from utils import compute as C  # noqa: E402
from utils import neighbours as N  # noqa: E402
from utils.config import load_config  # noqa: E402
from utils.runlog import Run, RunError  # noqa: E402

CROP = "preprocess.clip.image_mode=centre_crop"


SELECT_STEPS = ("smoke_test", "select_full_frame", "select_centre_crop")


def plan(config: str, py: str = sys.executable, skip_tests: bool = False, run_dir: Path | None = None,
         device: str = "auto") -> list[tuple[str, list[str]]]:
    def sel(name, *extra):
        cmd = [py, "scripts/select_neighbours.py", "--config", config, "--device", device, *extra]
        if run_dir is not None:
            cmd += ["--compute-json", str(run_dir / f"compute_{name}.json"), "--stage-name", name]
        return (name, cmd)
    steps = [] if skip_tests else [("tests", [py, "-m", "pytest", "-q"])]
    return steps + [
        sel("smoke_test", "--splits", "val", "--limit-videos", "1"),
        sel("select_full_frame", "--splits", "train,val"),
        sel("select_centre_crop", "--splits", "train,val", "--set", CROP),
        ("analyse", [py, "scripts/analyse_neighbours.py", "--config", config,
                     "--splits", "train,val", "--compare-set", CROP]),
    ]


def collect_compute(run, total_wall_s: float) -> dict:
    """Merge the per-step compute files with the step wall times into one compute.json."""
    out: dict = {"stages": {}, "models": [], "device": {}}
    for name in SELECT_STEPS:
        p = run.dir / f"compute_{name}.json"
        if not p.exists():
            continue
        c = json.loads(p.read_text("utf-8"))
        out["stages"].update(c.get("stages", {}))
        for m in c.get("models", []):
            if m["name"] not in {x["name"] for x in out["models"]}:
                out["models"].append(m)
        out["device"] = out["device"] or c.get("device", {})
    out["step_wall_s"] = {s["name"]: s.get("seconds") for s in run.steps}
    out["total_wall_s"] = round(total_wall_s, 1)
    return out


def main(argv=None, python: str = sys.executable) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/configA.yaml")
    ap.add_argument("--device", default="auto", help="auto (GPU if available), cpu or cuda")
    ap.add_argument("--allow-dirty", action="store_true",
                    help="run even with uncommitted changes (recorded in environment.json)")
    ap.add_argument("--skip-tests", action="store_true", help=argparse.SUPPRESS)  # for the test suite only
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    crop_cfg = load_config(args.config, [CROP])
    full_dir, crop_dir = N.default_record_dir(cfg), N.default_record_dir(crop_cfg)
    try:
        run = Run("clip_measurement", cfg["paths"]["outputs_root"], REPO,
                  allow_dirty=args.allow_dirty, argv=[sys.argv[0], *(argv or sys.argv[1:])])
    except RunError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    run.note(config=args.config,
             record_full_frame=str(full_dir),
             settings_sha256_full_frame=N.settings_hash(N.selection_settings(cfg)),
             record_centre_crop=str(crop_dir),
             settings_sha256_centre_crop=N.settings_hash(N.selection_settings(crop_cfg)))
    t0 = time.perf_counter()
    try:
        for name, cmd in plan(args.config, python, args.skip_tests, run.dir, args.device):
            run.step(name, cmd)
        compute = collect_compute(run, time.perf_counter() - t0)
        C.write_json(run.dir / "compute.json", compute)
        run.save_file(full_dir / "analysis" / "summary.json")
        report = (full_dir / "analysis" / "report.md").read_text("utf-8")
        (run.dir / "report.md").write_text(report + "\n" + C.markdown_section(compute), "utf-8")
    except (RunError, OSError) as e:
        run.fail(str(e))
        print(f"\nERROR: {e}\nRun folder: {run.dir}", file=sys.stderr)
        return 1
    run.finish()
    print(f"Report: {run.dir / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
