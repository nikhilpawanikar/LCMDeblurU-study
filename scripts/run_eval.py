"""Score trained runs on the DVD test set and build the tables and figures, logged (GPU)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from utils.config import load_config  # noqa: E402
from utils.datasets import zeroshot_outputs_root  # noqa: E402
from utils.evaluate import frame_limit_tag, split_folder  # noqa: E402
from utils.runlog import Run, RunError  # noqa: E402


def already_scored(cfg: dict, outputs_root: Path, seed: int, folder: str) -> bool:
    """True if this run's scores in `folder` are finished and newer than its best.pt."""
    from utils.config import run_dirs
    out_cfg = {**cfg, "paths": {**cfg["paths"], "outputs_root": str(outputs_root)}}
    summ = run_dirs(out_cfg, seed)["outputs"] / "eval" / folder / "summary.json"
    best = run_dirs(cfg, seed)["checkpoints"] / "best.pt"
    try:
        done = json.loads(summ.read_text("utf-8")).get("status") == "finished"
    except (OSError, ValueError):
        return False
    return done and (not best.exists() or summ.stat().st_mtime > best.stat().st_mtime)


def main(argv=None, python: str = sys.executable) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, required=True)
    ap.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--visuals", nargs="?", const="default", default=None,
                    help="PRIVATE error maps and crops for every run (never publish)")
    ap.add_argument("--allow-dirty", action="store_true", help="debug only (recorded)")
    ap.add_argument("--allow-partial", action="store_true", help="summary even if some seeds are missing")
    ap.add_argument("--split", default="test", choices=["test", "val"],
                    help="val: check that eval reproduces training's validation score (val_check)")
    ap.add_argument("--max-frames", type=int, default=None, help="smoke test only")
    ap.add_argument("--frames-per-video", type=int, default=None, help="smoke test only")
    ap.add_argument("--no-lpips", action="store_true", help="smoke test only")
    ap.add_argument("--bench", type=int, nargs=2, default=None, metavar=("WARMUP", "REPEATS"))
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--code-match", default=None, choices=["network_code", "exact_commit", "config_only"])
    ap.add_argument("--data-configs", nargs="+", default=None,
                    help="zero-shot: score the runs of --configs on these configs' dataset (same order)")
    ap.add_argument("--skip-scored", action="store_true",
                    help="skip runs whose scores on this split are finished and newer than their best.pt "
                         "(continue after a stopped session; the summary still covers all runs)")
    ap.add_argument("--skip-tests", action="store_true", help=argparse.SUPPRESS)  # test suite only
    a = ap.parse_args(argv)
    cfgs = [load_config(c, a.overrides) for c in a.configs]
    names = [c["experiment"]["name"] for c in cfgs]
    if len(set(names)) != len(names):
        raise SystemExit(f"ERROR: an experiment is listed twice: {names}")
    root = Path(cfgs[0]["paths"]["outputs_root"])
    ident_cfg = a.configs[0]
    root_set: list[str] = []
    if a.data_configs:
        if len(a.data_configs) != len(a.configs):
            raise SystemExit("ERROR: --data-configs needs one data config per --configs entry, in the same order")
        if a.split != "test":
            raise SystemExit("ERROR: zero-shot scoring is for the test split only")
        dcfgs = [load_config(c, a.overrides) for c in a.data_configs]
        for c, d in zip(cfgs, dcfgs):
            if c["experiment"]["name"] != d["experiment"]["name"]:
                raise SystemExit(f"ERROR: {d['_meta']['config_file']} is experiment {d['experiment']['name']!r}, "
                                 f"expected {c['experiment']['name']!r} (same order as --configs)")
        roots = {str(zeroshot_outputs_root(c, d)) for c, d in zip(cfgs, dcfgs)}
        if len(roots) != 1:
            raise SystemExit(f"ERROR: the configs give different zero-shot folders: {sorted(roots)}")
        root = Path(roots.pop())
        ident_cfg = a.data_configs[0]
        root_set = ["--set", f"paths.outputs_root={root}"]
    tag = frame_limit_tag(a.max_frames, a.frames_per_video)
    common = [x for o in a.overrides for x in ("--set", o)] + ["--split", a.split, "--device", a.device,
                                                               "--num-workers", str(a.num_workers)]
    limits = []
    for flag, v in (("--max-frames", a.max_frames), ("--frames-per-video", a.frames_per_video)):
        if v:
            limits += [flag, str(v)]
    summary_limits = list(limits)
    if a.no_lpips:
        limits.append("--no-lpips")
    try:
        run = Run("eval_zeroshot" if a.data_configs else "eval", root, REPO, allow_dirty=a.allow_dirty,
                  argv=[sys.argv[0], *(argv if argv is not None else sys.argv[1:])])
    except RunError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    out = root / "test_results" / time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    run.note(experiments=names, seeds=a.seeds, frame_limit=tag or None, results=str(out))
    try:
        if not a.skip_tests:
            run.step("tests", [python, "-m", "pytest", "-q"])
        ident = root / "identity" / split_folder(a.split, tag) / "summary.json"
        done = ident.exists() and json.loads(ident.read_text("utf-8")).get("status") == "finished"
        if done:
            print(f"== identity row already scored: {ident.parent}")
            run.note(identity="already scored", identity_dir=str(ident.parent))
        else:
            run.step("identity", [python, "eval.py", "--config", ident_cfg, "--identity", *common, *root_set,
                                  *limits])
        for i, (cpath, name) in enumerate(zip(a.configs, names)):
            for s in a.seeds:
                if a.skip_scored and already_scored(cfgs[i], root, s, split_folder(a.split, tag)):
                    print(f"== {name} seed {s} already scored, skipped")
                    run.note(**{f"skipped_{name}_seed{s}": "already scored"})
                    continue
                cmd = [python, "eval.py", "--config", cpath, "--seed", str(s), *common, *limits]
                if a.data_configs:
                    cmd += ["--data-config", a.data_configs[i]]
                if a.visuals:
                    cmd += ["--visuals", a.visuals]
                if a.allow_dirty:
                    cmd.append("--allow-dirty")
                if a.code_match:
                    cmd += ["--code-match", a.code_match]
                if a.bench:
                    cmd += ["--bench", *map(str, a.bench)]
                run.step(f"{name}_seed{s}", cmd)
        cmd = [python, "scripts/summarise_test.py", "--config", ident_cfg, "--experiments", *names,
               "--seeds", *map(str, a.seeds), "--out", str(out), "--split", a.split,
               *[x for o in a.overrides if o.startswith("paths.") for x in ("--set", o)], *root_set,
               *summary_limits]
        if a.allow_partial:
            cmd.append("--allow-partial")
        run.step("summary", cmd)
    except RunError as e:
        run.fail(str(e))
        print(f"\nERROR: {e}\nRun folder: {run.dir}", file=sys.stderr)
        return 1
    if (out / "results_table.md").exists():
        run.save_file(out / "results_table.md")
    run.finish()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
