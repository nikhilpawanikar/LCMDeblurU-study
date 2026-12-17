"""One logged command per RAFT stage (GPU). Everything goes to
<paths.outputs_root>/runs/<UTC time>_raft_<stage>/ (utils/runlog.py).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from utils.config import load_config  # noqa: E402
from utils.runlog import Run, RunError  # noqa: E402

MEASURE_VIDEOS = "C0036,IMG_0049,IMG_0008"
CLIP_CONFIG = "configs/configC.yaml"


def plan_steps(stage: str, run_dir: Path, py: str = sys.executable, skip_tests: bool = False,
               device: str = "auto", extra: list[str] | None = None, skip_clip: bool = False) -> list:
    extra = list(extra or [])
    vids = ["--videos", MEASURE_VIDEOS] if stage == "measure" else []
    rs = lambda cmd, *more: [py, "scripts/raft_store.py", cmd, *vids, *extra, *more]  # noqa: E731
    steps = [] if skip_tests else [("tests", [py, "-m", "pytest", "-q"])]
    if stage == "measure" and not skip_clip:
        steps.append(("clip_test", [py, "scripts/select_neighbours.py", "--config", CLIP_CONFIG,
                                    "--splits", "train,val,test", "--device", device,
                                    "--compute-json", str(run_dir / "compute_clip_test.json"),
                                    "--stage-name", "clip_test"]))
    steps += [
        ("plan", rs("plan", "--json", str(run_dir / "plan.json"))),
        ("build", rs("build", "--device", device, "--compute-json", str(run_dir / "compute.json"))),
        ("check", rs("check", "--device", device, "--report-dir", str(run_dir),
                     "--spot", "6" if stage == "measure" else "24")),
    ]
    return steps


def report(run_dir: Path, stage: str, credits_per_hour: float) -> str:
    plan = json.loads((run_dir / "plan.json").read_text("utf-8"))
    comp = json.loads((run_dir / "compute.json").read_text("utf-8"))
    check = json.loads((run_dir / "store_check.json").read_text("utf-8"))
    b = comp["stages"]["raft_store_build"]
    est = plan["estimate"]
    used = b.get("store_bytes_used") or check.get("bytes_used")
    ratio = used / est["total_bytes"] if est["total_bytes"] else float("nan")
    L = [f"# RAFT store: {stage}", "", f"Store: `{plan['store']}`", "",
         f"Checks: **{'PASS' if check['pass'] else 'FAIL'}** (details in store_check.md)", "",
         "## Size", "",
         f"- This store: {plan['counts']['pairs_unique']} pairs in {plan['counts']['videos']} videos; "
         f"{used / 1e9:.2f} GB on disk, estimate was {est['total_gb']} GB (ratio {ratio:.3f}).",
         f"- Free disk before: {plan['resources']['disk_free_gb']} GB; RAM {plan['resources']['ram_total_gb']} GB "
         f"total, {plan['resources']['ram_available_gb']} GB available."]
    full = plan.get("full_store")
    if full:
        fg = full["estimate"]["total_bytes"] * ratio / 1e9
        L += [f"- FULL store (all videos): {full['counts']['pairs_unique']} pairs "
              f"({json.dumps(full['counts']['pairs_per_config'])}; shared pairs stored once: "
              f"{full['counts']['pairs_shared_saved']}); estimate {full['estimate']['total_gb']} GB, "
              f"**about {fg:.1f} GB** using the measured ratio."]
    ms = b.get("ms_per_pair_median")
    L += ["", "## Time and memory", "",
          f"- RAFT + warp + confidence per pair (median): {ms} ms; with reading and writing: "
          f"{b.get('s_per_pair_incl_io')} s per pair; wall time {b.get('wall_s')} s.",
          f"- Peak GPU memory by frame size (MiB): {json.dumps(b.get('peak_gpu_allocated_mib_by_frame_size'))}.",
          f"- Pairs that ran out of GPU memory and were done on the CPU: {b.get('cpu_fallback_pairs')}."]
    if full and b.get("s_per_pair_incl_io"):
        hours = full["counts"]["pairs_unique"] * b["s_per_pair_incl_io"] / 3600
        L += [f"- Full run estimate: about {hours:.1f} h, about {hours * credits_per_hour:.1f} credits at "
              f"{credits_per_hour}/h (from this run's speed; the 1080p video is slower than the rest, so "
              "this is on the high side)."]
    for m in comp.get("models", []):
        L += [f"- {m['name']}: {m['parameters']:,} parameters; {m['gflops_per_frame']} GFLOPs per call "
              f"(one direction) at {m['input_shape'][3]}x{m['input_shape'][2]}; {m['gflops_per_pair']} GFLOPs per "
              "pair (two directions). Preprocessing cost, reported apart from the U-Net."]
    dev = comp.get("device", {})
    L += ["", f"Device: {dev.get('gpu_name') or dev.get('device')}; torch {dev.get('torch')}.", ""]
    return "\n".join(L) + "\n"


def main(argv=None, python: str = sys.executable) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True, choices=["measure", "full"])
    ap.add_argument("--device", default="auto")
    ap.add_argument("--credits-per-hour", type=float, default=0.79, help="for the time estimate (L4: 0.79)")
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--skip-tests", action="store_true", help=argparse.SUPPRESS)   # test suite only
    ap.add_argument("--skip-clip", action="store_true", help=argparse.SUPPRESS)    # test suite only
    ap.add_argument("--extra", action="append", default=[], help=argparse.SUPPRESS)  # test suite only
    a = ap.parse_args(argv)
    cfg = load_config(REPO / CLIP_CONFIG)
    try:
        run = Run(f"raft_{a.stage}", cfg["paths"]["outputs_root"], REPO, allow_dirty=a.allow_dirty,
                  argv=[sys.argv[0], *(argv if argv is not None else sys.argv[1:])])
    except RunError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    extra = [x for e in a.extra for x in e.split(" ")]
    t0 = time.perf_counter()
    try:
        for name, cmd in plan_steps(a.stage, run.dir, python, a.skip_tests, a.device, extra, a.skip_clip):
            run.step(name, cmd)
        text = report(run.dir, a.stage, a.credits_per_hour)
        (run.dir / "report.md").write_text(text, "utf-8")
        run.note(total_wall_s=round(time.perf_counter() - t0, 1))
    except (RunError, OSError, KeyError, json.JSONDecodeError) as e:
        run.fail(str(e))
        print(f"\nERROR: {e}\nRun folder: {run.dir}", file=sys.stderr)
        return 1
    run.finish()
    print(text)
    print(f"Report: {run.dir / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
