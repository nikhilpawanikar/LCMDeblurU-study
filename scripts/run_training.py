"""Train several runs at once on one GPU, logged for audit (GPU)."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from utils.config import load_config, run_dirs  # noqa: E402
from utils.monitor import Monitor  # noqa: E402
from utils.runlock import locked_by  # noqa: E402
from utils.runlog import Run, RunError  # noqa: E402


def workers_per_run(n_runs: int, cpus: int | None = None, cap: int = 16) -> int:
    cpus = cpus or os.cpu_count() or 1
    return max(1, min(cap, (cpus - 2) // max(n_runs, 1)))


def plan_runs(configs: list[str], seeds: list[int], overrides: list[str]) -> list[dict]:
    runs, seen = [], set()
    for c in configs:
        cfg = load_config(c, overrides)
        for s in seeds:
            name = cfg["experiment"]["name"]
            if (name, s) in seen:
                raise SystemExit(f"ERROR: {name} seed {s} listed twice")
            seen.add((name, s))
            runs.append({"config": c, "seed": s, "experiment": name,
                         "outputs": str(run_dirs(cfg, s)["outputs"])})
    return runs


def already_finished(r: dict) -> bool:
    p = Path(r["outputs"]) / "status.json"
    try:
        return json.loads(p.read_text("utf-8")).get("status") == "finished"
    except (OSError, ValueError):
        return False


def cuda_available() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001
        return False


def ignore_hangup() -> None:
    """Closing the terminal sends SIGHUP; ignore it here and (inherited) in every train.py."""
    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, signal.SIG_IGN)


def run_result(r: dict) -> dict:
    """Best val PSNR and epoch times of one run, from its own files (None if missing)."""
    out = Path(r["outputs"])
    res: dict = {}
    try:
        hist = json.loads((out / "history.json").read_text("utf-8"))
    except (OSError, ValueError):
        hist = []
    ep = sorted(h["epoch_s"] for h in hist if h.get("epoch_s"))
    res["epochs_done"] = len(hist)
    res["epoch_s_median"] = ep[len(ep) // 2] if ep else None
    try:
        best = json.loads((out / "summary.json").read_text("utf-8"))["best"]
        res["best_epoch"], res["best_val_psnr"] = best["epoch"], best["val_psnr"]
    except (OSError, ValueError, KeyError):
        pass
    return res


def launch(run: Run, runs: list[dict], train_args: list[str], python: str = sys.executable) -> list[dict]:
    procs = []
    for i, r in enumerate(runs, start=len(run.steps) + 1):
        log = run.dir / f"{i:02d}_{r['experiment']}_seed{r['seed']}.log"
        cmd = [python, "train.py", "--config", r["config"], "--seed", str(r["seed"]), *train_args]
        with open(run.dir / "commands.sh", "a", encoding="utf-8") as f:
            f.write(f"\n# parallel {i}: {r['experiment']} seed {r['seed']}\n"
                    f"cd {shlex.quote(str(REPO))} && {shlex.join(cmd)} > {log.name} 2>&1 &\n")
        lf = open(log, "w", encoding="utf-8")
        lf.write(f"$ {shlex.join(cmd)}\n")
        lf.flush()
        p = subprocess.Popen(cmd, cwd=REPO, stdout=lf, stderr=subprocess.STDOUT,
                             env=dict(os.environ, PYTHONUNBUFFERED="1"))
        procs.append((r, p, lf, log, time.time()))
        print(f"== started {r['experiment']} seed {r['seed']} (pid {p.pid}), log {log}", flush=True)
    results = []
    for r, p, lf, log, t0 in procs:
        code = p.wait()
        lf.close()
        res = {**r, "exit_code": code, "seconds": round(time.time() - t0, 1), "log": log.name,
               **run_result(r)}
        results.append(res)
        print(f"== {r['experiment']} seed {r['seed']} ended with exit code {code} after {res['seconds']} s",
              flush=True)
    return results


def main(argv=None, python: str = sys.executable) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, required=True)
    ap.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--workers-per-run", type=int, default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--allow-dirty", action="store_true", help="debug only (recorded)")
    ap.add_argument("--max-train-batches", type=int, default=None, help="smoke test only")
    ap.add_argument("--max-val-frames", type=int, default=None, help="smoke test only")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and stop (changes nothing)")
    ap.add_argument("--monitor-every", type=float, default=30.0, help="seconds between GPU/CPU samples")
    ap.add_argument("--skip-tests", action="store_true", help=argparse.SUPPRESS)  # test suite only
    a = ap.parse_args(argv)
    runs = plan_runs(a.configs, a.seeds, a.overrides)
    todo = [r for r in runs if not already_finished(r)]
    for r in runs:
        if r not in todo:
            print(f"== {r['experiment']} seed {r['seed']} already finished, not started again")
    if not todo:
        print("Nothing to do: every run has finished.")
        return 0
    w = a.workers_per_run or workers_per_run(len(todo))
    smoke = bool(a.max_train_batches or a.max_val_frames)
    gpu = cuda_available()
    busy = [(r, pid) for r in todo if (pid := locked_by(r["outputs"]))]
    if a.dry_run:
        print(f"Plan: {len(todo)} run(s) at once, {w} DataLoader workers each, "
              f"GPU {'found' if gpu else 'NOT found'}, device {a.device}")
        for r in todo:
            last = Path(run_dirs(load_config(r["config"], a.overrides), r["seed"])["checkpoints"]) / "last.pt"
            state = ("RUNNING NOW" if any(b is r for b, _ in busy) else
                     "resumes from last.pt" if last.exists() else "starts at epoch 1")
            print(f"  {r['experiment']:<16} seed {r['seed']:<5} {state:<22} {r['outputs']}")
        return 0
    if busy:
        for r, pid in busy:
            print(f"ERROR: {r['experiment']} seed {r['seed']} is already training (pid {pid}); "
                  "this launch would train it twice", file=sys.stderr)
        return 1
    if a.device == "auto" and not smoke and not gpu:
        print("ERROR: no CUDA GPU found. Real training runs on the GPU: switch to a "
              "RTX PRO 6000 first (or pass --device cpu on purpose).", file=sys.stderr)
        return 1
    ignore_hangup()
    train_args = [*[x for o in a.overrides for x in ("--set", o)], "--set", f"training.num_workers={w}",
                  "--device", a.device]
    if a.allow_dirty:
        train_args.append("--allow-dirty")
    for flag, v in (("--max-train-batches", a.max_train_batches), ("--max-val-frames", a.max_val_frames)):
        if v:
            train_args += [flag, str(v)]
    cfg = load_config(a.configs[0], a.overrides)
    try:
        run = Run("training", cfg["paths"]["outputs_root"], REPO, allow_dirty=a.allow_dirty,
                  argv=[sys.argv[0], *(argv if argv is not None else sys.argv[1:])])
    except RunError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    run.note(runs=todo, workers_per_run=w, cpu_count=os.cpu_count(), parallel=len(todo))
    try:
        if not a.skip_tests:
            run.step("tests", [python, "-m", "pytest", "-q"])
    except RunError as e:
        run.fail(str(e))
        print(f"\nERROR: {e}\nRun folder: {run.dir}", file=sys.stderr)
        return 1
    print(f"== {len(todo)} runs start now. Closing the terminal does not stop them. Progress: "
          f"python scripts/training_status.py --configs {' '.join(a.configs)} "
          f"--seeds {' '.join(map(str, a.seeds))}", flush=True)
    with Monitor(run.dir / "monitor.csv", every=a.monitor_every):
        results = launch(run, todo, train_args, python)
    (run.dir / "parallel_runs.json").write_text(json.dumps(results, indent=1), "utf-8")
    run.note(results=results)
    failed = [r for r in results if r["exit_code"] != 0]
    if failed:
        run.fail(f"{len(failed)} of {len(results)} runs failed: " +
                 ", ".join(f"{r['experiment']} seed {r['seed']}" for r in failed))
        print(f"\nERROR: {len(failed)} run(s) failed; see the logs in {run.dir}", file=sys.stderr)
        return 1
    run.finish()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
