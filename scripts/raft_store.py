"""Build and check the precomputed RAFT store (build and spot check need the GPU)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from utils import compute as C  # noqa: E402
from utils import flow_checks as FC  # noqa: E402
from utils import flow_store as S  # noqa: E402
from utils.config import load_config  # noqa: E402
from utils.datasets import resolve_counts_root  # noqa: E402

FLOP_FRAME = (720, 1280)


def load_plan(a) -> S.Plan:
    cfgs = [load_config(REPO / c if not Path(c).is_absolute() else c, a.overrides) for c in a.configs]
    only = [v.strip() for v in a.videos.split(",") if v.strip()] if a.videos else None
    counts_root = resolve_counts_root(cfgs[0], a.counts_root)   # dataset's own counts (utils/datasets.py)
    return S.Plan(cfgs, a.selection_dir, counts_root, only, a.flow_sample_refs)


def store_path(a, plan: S.Plan) -> Path:
    if a.out:
        return Path(a.out).expanduser()
    return S.default_store_path(plan.base, plan.identity_hash, "_measure" if plan.partial else "")


def make_raft(device: str):
    from utils.raft_flow import Raft
    return Raft(C.pick_device(device))


def raft_cost(raft, frame=FLOP_FRAME) -> dict:
    """Parameters and FLOPs of ONE RAFT call (one direction) on a frame of ``frame`` (H, W)."""
    import torch
    from utils.raft_flow import NUM_FLOW_UPDATES
    h, w = frame
    x = torch.zeros(1, 3, h, w, device=raft.device)
    cost = C.model_cost("RAFT-Small (torchvision, C_T_V2)", raft.model,
                        lambda z: raft.model(z, z, num_flow_updates=NUM_FLOW_UPDATES), x,
                        role="preprocessing (optical flow, run once before training)")
    cost["note"] = (f"one RAFT call = one direction, {NUM_FLOW_UPDATES} flow updates; a pair needs two "
                    f"(ref->nbr and nbr->ref), so per pair = 2 x this; frame {w}x{h}")
    cost["gflops_per_pair"] = round(2 * cost["flops_per_frame"] / 1e9, 4)
    return cost


def cmd_plan(a) -> int:
    plan = load_plan(a)
    out = store_path(a, plan)
    res = S.resources(plan, out.parent)
    info = {"store": str(out), "identity_hash": plan.identity_hash, "clip_record": plan.clip_fp,
            "frames": plan.frames_fp, "needs": plan.needs, "counts": plan.counts(),
            "estimate": plan.bytes_estimate(), "resources": res}
    if plan.partial:
        # what the full store would need, from the same per-pair sizes
        full = S.Plan(plan.cfgs, a.selection_dir, resolve_counts_root(plan.base, a.counts_root), None,
                      a.flow_sample_refs)
        info["full_store"] = {"counts": full.counts(), "estimate": full.bytes_estimate()}
    print(json.dumps({k: info[k] for k in ("store", "counts", "resources")}, indent=1))
    if "full_store" in info:
        print(f"full store (all videos): {info['full_store']['counts']['pairs_unique']} pairs, "
              f"{info['full_store']['estimate']['total_gb']} GB")
    if a.json:
        C.write_json(a.json, info)
    if not res["disk_ok"]:
        print(f"ERROR: not enough free disk at {out.parent}: need {res['need_free_gb_incl_margin']} GB, "
              f"have {res['disk_free_gb']} GB", file=sys.stderr)
        return 1
    return 0


def cmd_build(a) -> int:
    plan = load_plan(a)
    out = store_path(a, plan)
    raft = make_raft(a.device)
    measure: dict = {}
    t0 = time.perf_counter()
    S.build_store(plan, out, raft, check_space=not a.no_space_check, measure=measure)
    wall = time.perf_counter() - t0
    if a.compute_json:
        cost = None if a.no_flops else raft_cost(raft, tuple(a.flop_frame))
        n = plan.counts()["pairs_unique"]
        comp = {"device": C.device_info(raft.device), "models": [cost] if cost else [],
                "stages": {"raft_store_build": {**measure, "wall_s": round(wall, 1), "pairs": n,
                                                "s_per_pair_incl_io": round(wall / max(n, 1), 4)}},
                "store": str(out), "bytes_per_pair_measured": round(measure.get("store_bytes_used", 0) / max(n, 1)),
                **C.peak_memory(raft.device)}
        C.write_json(a.compute_json, comp)
    return 0


def cmd_check(a) -> int:
    plan = load_plan(a)
    out = store_path(a, plan)
    store = S.FlowStore(out)
    raft = None if a.spot == 0 else make_raft(a.device)
    res = FC.run_checks(store, plan, raft, hashes=not a.no_hashes, spot_n=a.spot, selection_dir=a.selection_dir)
    res["bytes_used"] = store.bytes_used()
    res["counts"] = plan.counts()
    if a.report_dir:
        d = Path(a.report_dir)
        d.mkdir(parents=True, exist_ok=True)
        C.write_json(d / "store_check.json", res)
        (d / "store_check.md").write_text(FC.report_md(res), "utf-8")
    print(FC.report_md(res))
    print("RESULT:", "PASS" if res["pass"] else "FAIL")
    return 0 if res["pass"] else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["plan", "build", "check"])
    ap.add_argument("--configs", nargs="+", default=list(S.NEEDS_CONFIGS))
    ap.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                    help="override applied to every config")
    ap.add_argument("--videos", default=None, help="comma list: a measurement store of these videos only")
    ap.add_argument("--out", default=None, help="store folder (default: from paths.lmdb_root and the identity hash)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--flow-sample-refs", type=int, default=S.FLOW_SAMPLE_REFS,
                    help="reference frames per video whose raw flows are kept (direction test, figures)")
    ap.add_argument("--json", default=None, help="plan: write the plan here")
    ap.add_argument("--compute-json", default=None, help="build: write timing, FLOPs and memory here")
    ap.add_argument("--flop-frame", type=int, nargs=2, default=list(FLOP_FRAME), metavar=("H", "W"))
    ap.add_argument("--no-flops", action="store_true", help=argparse.SUPPRESS)  # tests
    ap.add_argument("--no-space-check", action="store_true", help=argparse.SUPPRESS)  # tests
    ap.add_argument("--no-hashes", action="store_true", help="check: skip the sha256 of every stored pair")
    ap.add_argument("--spot", type=int, default=24, help="check: pairs recomputed with live RAFT (0 = none)")
    ap.add_argument("--report-dir", default=None, help="check: write store_check.json/.md here")
    ap.add_argument("--selection-dir", default=None, help=argparse.SUPPRESS)  # tests
    ap.add_argument("--counts-root", default=None, help=argparse.SUPPRESS)  # tests
    a = ap.parse_args(argv)
    try:
        return {"plan": cmd_plan, "build": cmd_build, "check": cmd_check}[a.command](a)
    except S.StoreError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
