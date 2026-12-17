"""Checks of a built RAFT store."""

from __future__ import annotations

import hashlib
import json
import random
from typing import Callable, Sequence

import numpy as np

from utils import flow_store as S
from utils import raft_flow as RF

NO_MOTION_PX = 0.5
NO_MOTION_DB = 0.05
SPOT_MAX_FRAC_OVER_1 = 1e-3


def coverage(store: S.FlowStore, plan: S.Plan, selection_dir=None) -> dict:
    rows = [S.check_coverage(store, c, plan.videos, selection_dir) for c in plan.cfgs]
    keys = store.keys()
    stored = {k for k in keys if k.startswith(b"warp/")}
    expected = {S.pair_key("warp", v.name, v.blurry[t].name, v.blurry[j].name)
                for v in plan.videos for t, j in plan.pairs[v.name]}
    extra = sorted(stored - expected)
    by_split = {}
    for s in S.SPLITS:
        vids = [v for v in plan.videos if plan.split[v.name] == s]
        by_split[s] = {c["experiment"]["name"]: S.check_coverage(store, c, vids, selection_dir)["missing"]
                       for c in plan.cfgs}
    ok = all(r["missing"] == 0 for r in rows) and not extra and len(stored) == len(expected)
    return {"pass": ok, "per_config": rows, "missing_by_split": by_split,
            "pairs_expected": len(expected), "pairs_stored": len(stored),
            "extra_pairs": len(extra), "extra_examples": [k.decode() for k in extra[:10]]}


def integrity(store: S.FlowStore, plan: S.Plan, log: Callable[[str], None] = print) -> dict:
    bad, n = [], 0
    for v in plan.videos:
        rec = store.video(v.name)
        for p in rec["pairs"]:
            w, c = store.read_pair(v.name, p["ref_file"], p["nbr_file"])
            n += 1
            if hashlib.sha256(w.tobytes()).hexdigest() != p["warp_sha256"] or \
                    hashlib.sha256(c.tobytes()).hexdigest() != p["conf_sha256"]:
                bad.append(f"{v.name} {p['ref_file']}->{p['nbr_file']}")
        log(f"  integrity {v.name}: {rec['n_pairs']} pairs")
    return {"pass": not bad, "pairs_hashed": n, "mismatches": len(bad), "examples": bad[:20]}


def direction(store: S.FlowStore, plan: S.Plan, log: Callable[[str], None] = print) -> dict:
    videos, failed, rebuild_bad = [], [], []
    for v in plan.videos:
        rec = store.video(v.name)
        rows = []
        for p in rec["pairs"]:
            if not p["flow_sample"]:
                continue
            t, j = p["ref"], p["nbr"]
            ref, nbr = plan.reader.read(v, t), plan.reader.read(v, j)
            warped, conf = store.read_pair(v.name, p["ref_file"], p["nbr_file"])
            fwd, bwd = store.read_flows(v.name, p["ref_file"], p["nbr_file"])
            again = RF.from_flows(nbr, fwd, bwd)
            dw = int(np.abs(again["warped"].astype(int) - warped.astype(int)).max())
            dc = int(np.abs(again["confidence"].astype(int) - conf.astype(int)).max())
            if dw > 1 or dc > 1:
                rebuild_bad.append(f"{v.name} {p['ref_file']}->{p['nbr_file']} (warp {dw}, conf {dc})")
            wrong = RF.from_flows(nbr, bwd, fwd)      # the old bug: backward flow used as forward
            mask = again["inside"] & wrong["inside"]
            mag = np.linalg.norm(fwd, axis=2)
            rows.append({"ref": t, "nbr": j, "offset": j - t,
                         "psnr_unwarped": RF.psnr_masked(ref, nbr, mask),
                         "psnr_warped": RF.psnr_masked(ref, warped, mask),
                         "psnr_reversed_flow": RF.psnr_masked(ref, wrong["warped"], mask),
                         "mask_frac": round(float(mask.mean()), 4),
                         "median_flow_px": round(float(np.median(mag)), 3)})
        if not rows:
            failed.append(f"{v.name}: no flow sample stored")
            videos.append({"video": v.name, "verdict": "no sample"})
            continue
        gains = [r["psnr_warped"] - r["psnr_unwarped"] for r in rows if np.isfinite(r["psnr_warped"] - r["psnr_unwarped"])]
        gain = float(np.mean(gains)) if gains else float("nan")
        rev = float(np.mean([r["psnr_reversed_flow"] - r["psnr_unwarped"] for r in rows]))
        med = float(np.median([r["median_flow_px"] for r in rows]))
        if gain > 0:
            verdict = "pass"
        elif med < NO_MOTION_PX and abs(gain) < NO_MOTION_DB:
            verdict = "no motion"
        else:
            verdict = "FAIL"
            failed.append(f"{v.name}: warped is {-gain:.3f} dB worse than unwarped")
        videos.append({"video": v.name, "split": plan.split[v.name], "pairs": len(rows),
                       "gain_db_warped_vs_unwarped": round(gain, 4),
                       "gain_db_reversed_vs_unwarped": round(rev, 4),
                       "median_flow_px": round(med, 3), "verdict": verdict, "pairs_detail": rows})
        log(f"  direction {v.name}: warped {gain:+.2f} dB, reversed flow {rev:+.2f} dB vs unwarped "
            f"(median flow {med:.2f} px) -> {verdict}")
    ok = not failed and not rebuild_bad
    return {"pass": ok, "videos": videos, "failures": failed, "rebuild_from_flows_mismatch": rebuild_bad[:20],
            "videos_pass": sum(r["verdict"] == "pass" for r in videos),
            "videos_no_motion": sum(r["verdict"] == "no motion" for r in videos),
            "videos_fail": sum(r["verdict"] == "FAIL" for r in videos),
            "rule": f"pass if mean PSNR gain of warped over unwarped > 0 dB; 'no motion' if median flow "
                    f"< {NO_MOTION_PX} px and |gain| < {NO_MOTION_DB} dB; PSNR over pixels whose source "
                    "lies inside the frame for both the correct and the reversed flow"}


def spot_check(store: S.FlowStore, plan: S.Plan, raft, n: int = 24, seed: int = 0,
               log: Callable[[str], None] = print) -> dict:
    allp = [(v, p) for v in plan.videos for p in store.video(v.name)["pairs"]]
    rng = random.Random(seed)
    chosen, seen = [], set()
    for v, p in rng.sample(allp, len(allp)):            # one per frame size first
        size = plan.sizes[v.name]
        if size not in seen:
            seen.add(size)
            chosen.append((v, p))
    rest = [x for x in allp if x not in chosen]
    chosen += rng.sample(rest, max(0, min(n - len(chosen), len(rest))))
    rows, bad = [], []
    for v, p in chosen:
        live = raft.pair(plan.reader.read(v, p["ref"]), plan.reader.read(v, p["nbr"]))
        w, c = store.read_pair(v.name, p["ref_file"], p["nbr_file"])
        dw = np.abs(live["warped"].astype(int) - w.astype(int))
        dc = np.abs(live["confidence"].astype(int) - c.astype(int))
        row = {"video": v.name, "ref_file": p["ref_file"], "nbr_file": p["nbr_file"],
               "size": f"{plan.sizes[v.name][1]}x{plan.sizes[v.name][0]}", "device": live["device"],
               "warp_max_diff": int(dw.max()), "warp_frac_over_1": float((dw > 1).mean()),
               "conf_max_diff": int(dc.max()), "conf_frac_over_1": float((dc > 1).mean()),
               "identical": bool(dw.max() == 0 and dc.max() == 0)}
        rows.append(row)
        if row["warp_frac_over_1"] > SPOT_MAX_FRAC_OVER_1 or row["conf_frac_over_1"] > SPOT_MAX_FRAC_OVER_1:
            bad.append(row)
        log(f"  spot {v.name} {p['ref_file']}->{p['nbr_file']}: max diff warp {row['warp_max_diff']}, "
            f"conf {row['conf_max_diff']}")
    return {"pass": not bad and bool(rows), "pairs": len(rows), "identical": sum(r["identical"] for r in rows),
            "rule": f"fail if more than {SPOT_MAX_FRAC_OVER_1:.1%} of a pair's values differ by more than 1",
            "failures": bad, "rows": rows}


def report_md(result: dict) -> str:
    """A short Markdown report of a check run (no images; DVD frames show people)."""
    L = ["# RAFT store check", "", f"Store: `{result.get('store')}`", "",
         f"Overall: **{'PASS' if result.get('pass') else 'FAIL'}**", ""]
    for name in ("coverage", "integrity", "direction", "spot_check"):
        r = result.get(name)
        if r is None:
            L.append(f"- {name}: not run")
            continue
        L.append(f"- {name}: **{'pass' if r['pass'] else 'FAIL'}**")
    cov = result.get("coverage")
    if cov:
        L += ["", "## Coverage", "", "| config | pairs checked | missing |", "|---|---:|---:|"]
        L += [f"| {r['config']} | {r['pairs_checked']} | {r['missing']} |" for r in cov["per_config"]]
        L += ["", f"Missing by split: `{json.dumps(cov['missing_by_split'])}`; "
                  f"pairs stored {cov['pairs_stored']}, expected {cov['pairs_expected']}, extra {cov['extra_pairs']}."]
    d = result.get("direction")
    if d:
        L += ["", "## Direction test (real frames, every video)", "", d["rule"], "",
              f"{d['videos_pass']} pass, {d['videos_no_motion']} no motion, {d['videos_fail']} fail.", "",
              "| video | split | pairs | warped vs unwarped (dB) | reversed flow vs unwarped (dB) | median flow (px) | verdict |",
              "|---|---|---:|---:|---:|---:|---|"]
        for r in d["videos"]:
            if "pairs" in r:
                L.append(f"| {r['video']} | {r['split']} | {r['pairs']} | {r['gain_db_warped_vs_unwarped']:+.3f} | "
                         f"{r['gain_db_reversed_vs_unwarped']:+.3f} | {r['median_flow_px']:.2f} | {r['verdict']} |")
        if d["rebuild_from_flows_mismatch"]:
            L += ["", f"Stored warp differs from re-warping the stored flows: {d['rebuild_from_flows_mismatch']}"]
    s = result.get("spot_check")
    if s:
        L += ["", "## Spot check against live RAFT", "", s["rule"], "",
              f"{s['pairs']} pairs, {s['identical']} bit-identical.", "",
              "| video | pair | size | device | warp max diff | conf max diff |", "|---|---|---|---|---:|---:|"]
        L += [f"| {r['video']} | {r['ref_file']}->{r['nbr_file']} | {r['size']} | {r['device']} | "
              f"{r['warp_max_diff']} | {r['conf_max_diff']} |" for r in s["rows"]]
    return "\n".join(L) + "\n"


def run_checks(store: S.FlowStore, plan: S.Plan, raft=None, hashes: bool = True, spot_n: int = 24,
               selection_dir=None, log: Callable[[str], None] = print,
               only: Sequence[str] = ("coverage", "integrity", "direction", "spot_check")) -> dict:
    out = {"store": str(store.path), "identity_hash": store.manifest["identity_hash"],
           "manifest_fingerprint": store.fingerprint}
    S.check_identity(store, plan.identity, plan.identity_hash)
    if "coverage" in only:
        log("coverage ...")
        out["coverage"] = coverage(store, plan, selection_dir)
    if hashes and "integrity" in only:
        log("integrity (sha256 of every stored pair) ...")
        out["integrity"] = integrity(store, plan, log)
    if "direction" in only:
        log("direction test on real frames ...")
        out["direction"] = direction(store, plan, log)
    if raft is not None and "spot_check" in only:
        log("spot check against live RAFT ...")
        out["spot_check"] = spot_check(store, plan, raft, spot_n, log=log)
    out["pass"] = all(out[k]["pass"] for k in ("coverage", "integrity", "direction", "spot_check") if k in out)
    return out
