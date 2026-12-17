"""Statistics about semantic neighbour picks, read from a selection record."""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np

from utils import neighbours as N

TIE_THRESHOLDS = (1e-6, 1e-5, 1e-4)
PERCENTILES = (5, 25, 50, 75, 95)


def laplacian_variance(rgb: np.ndarray) -> float:
    """Variance of the 4-neighbour Laplacian of the grey image (uint8 RGB in, 0-255 scale)."""
    a = np.asarray(rgb)
    if a.ndim != 3 or a.shape[2] < 3:
        raise ValueError(f"expected an RGB image (H, W, 3), got shape {a.shape}")
    g = a[..., 0].astype(np.float64) * 0.299 + a[..., 1] * 0.587 + a[..., 2] * 0.114
    lap = g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:] - 4.0 * g[1:-1, 1:-1]
    return float(lap.var())


def _picks_under(emb: np.ndarray, radius: int, excl: bool, k: int, mode: str) -> list[set[int]]:
    e = N.normalise(emb)
    if mode == "float64":
        sim = N.similarity_matrix(e.astype(np.float64), dtype=np.float64)
    elif mode == "float16_embeddings":      # stored as float16, compared in float32
        sim = N.similarity_matrix(e.astype(np.float16).astype(np.float32), dtype=np.float32)
    elif mode == "float16_all":             # stored and compared in float16
        sim = N.similarity_matrix(e.astype(np.float16), dtype=np.float16)
    else:
        raise ValueError(mode)
    return [set(c) for c in N.select(N.rank_from_similarity(sim, radius, excl), k)]


PRECISION_MODES = ("float64", "float16_embeddings", "float16_all")


def frame_rows(rec: dict, emb: np.ndarray | None = None, lapvar: Iterable[float] | None = None
               ) -> list[dict]:
    """One row per reference frame of one video."""
    st = rec["settings"]
    k, radius, excl = st["top_k"], st["radius"], st["exclude_reference"]
    n = rec["n_frames"]
    lv = None if lapvar is None else np.asarray(list(lapvar), dtype=np.float64)
    if lv is not None and lv.shape[0] != n:
        raise ValueError(f"{rec['video']}: {lv.shape[0]} sharpness values for {n} frames")
    alt = {}
    if emb is not None:
        for mode in PRECISION_MODES:
            alt[mode] = _picks_under(emb, radius, excl, k, mode)

    rows = []
    for fr in rec["frames"]:
        t, chosen, offs = fr["ref"], fr["chosen"], fr["offsets"]
        sims_all = [s for _, s in fr["ranked"]]
        rest = sims_all[k:]
        interior = 1 <= t <= n - 2
        adj = {j for j in (t - 1, t + 1) if 0 <= j < n}
        row = {
            "video": rec["video"], "ref": t, "n_frames": n,
            "chosen": chosen, "offsets": offs,
            "interior": interior,
            "exact_adjacent": (set(chosen) == {t - 1, t + 1}) if (interior and k == 2) else None,
            "contains_all_adjacent": adj <= set(chosen),
            "n_adjacent_picked": sum(1 for o in offs if abs(o) == 1),
            "max_abs_offset": max(abs(o) for o in offs),
            "mean_abs_offset": float(np.mean([abs(o) for o in offs])),
            "same_side": (all(o < 0 for o in offs) or all(o > 0 for o in offs)) if k >= 2 else None,
            "sim_top1": sims_all[0],
            "sim_topk": sims_all[k - 1],
            "sim_rest_mean": float(np.mean(rest)) if rest else None,
            "sim_min": sims_all[-1],
            "margin": fr["margin"],
            "sim_by_abs_offset": {},
        }
        for j, s in fr["ranked"]:
            row["sim_by_abs_offset"].setdefault(abs(j - t), []).append(s)
        for mode, picks in alt.items():
            row[f"changes_{mode}"] = picks[t] != set(chosen)
        if lv is not None:
            cands = [j for j, _ in fr["ranked"]]
            s_pick = float(np.mean(lv[chosen]))
            row["sharp_ref"] = float(lv[t])
            row["sharp_picks"] = s_pick
            row["picks_sharper_than_ref"] = s_pick > lv[t]
            if interior:
                s_adj = float(np.mean(lv[[t - 1, t + 1]]))
                row["sharp_adjacent"] = s_adj
                row["log_ratio_picks_vs_adjacent"] = (
                    math.log(s_pick / s_adj) if s_pick > 0 and s_adj > 0 else None)
            pct = []
            for j in chosen:
                others = [c for c in cands if c != j]
                if others:
                    lower = sum(1 for c in others if lv[c] < lv[j])
                    equal = sum(1 for c in others if lv[c] == lv[j])
                    pct.append((lower + 0.5 * equal) / len(others))
            row["sharp_rank_pct"] = float(np.mean(pct)) if pct else None
        rows.append(row)
    return rows


def _pct(values) -> dict | None:
    v = np.asarray([x for x in values if x is not None], dtype=np.float64)
    if v.size == 0:
        return None
    return {f"p{p}": float(np.percentile(v, p)) for p in PERCENTILES} | {
        "mean": float(v.mean()), "n": int(v.size)}


def _rate(values) -> dict | None:
    v = [bool(x) for x in values if x is not None]
    if not v:
        return None
    return {"rate": sum(v) / len(v), "count": sum(v), "n": len(v)}


def summarise(rows: list[dict], radius: int, top_k: int) -> dict:
    out: dict = {"n_reference_frames": len(rows),
                 "n_videos": len({r["video"] for r in rows}),
                 "n_interior_frames": sum(r["interior"] for r in rows)}
    out["exact_adjacent"] = _rate(r["exact_adjacent"] for r in rows)
    out["contains_all_adjacent"] = _rate(r["contains_all_adjacent"] for r in rows)
    out["at_least_one_adjacent"] = _rate(r["n_adjacent_picked"] >= 1 for r in rows)
    out["same_side"] = _rate(r["same_side"] for r in rows)

    hist = {o: 0 for o in range(-radius, radius + 1) if o != 0}
    for r in rows:
        for o in r["offsets"]:
            hist[o] = hist.get(o, 0) + 1
    out["offset_histogram"] = hist
    total = sum(hist.values()) or 1
    abs_hist: dict[int, int] = {}
    for o, c in hist.items():
        abs_hist[abs(o)] = abs_hist.get(abs(o), 0) + c
    out["abs_offset_share"] = {a: abs_hist[a] / total for a in sorted(abs_hist)}
    out["max_abs_offset"] = _pct(r["max_abs_offset"] for r in rows)

    out["similarity"] = {
        "top1": _pct(r["sim_top1"] for r in rows),
        f"top{top_k}": _pct(r["sim_topk"] for r in rows),
        "rest_mean": _pct(r["sim_rest_mean"] for r in rows),
        "min_in_window": _pct(r["sim_min"] for r in rows),
        "margin_last_pick_vs_next": _pct(r["margin"] for r in rows),
        f"gap_top{top_k}_vs_rest_mean": _pct(
            (r["sim_topk"] - r["sim_rest_mean"]) if r["sim_rest_mean"] is not None else None
            for r in rows),
    }
    by_off: dict[int, list[float]] = {}
    for r in rows:
        for a, ss in r["sim_by_abs_offset"].items():
            by_off.setdefault(int(a), []).extend(ss)
    out["mean_similarity_by_abs_offset"] = {
        a: {"mean": float(np.mean(v)), "n": len(v)} for a, v in sorted(by_off.items())}

    margins = [r["margin"] for r in rows if r["margin"] is not None]
    out["ties"] = {"exact_float32": sum(1 for m in margins if m == 0.0),
                   **{f"margin_below_{t:g}": sum(1 for m in margins if m < t) for t in TIE_THRESHOLDS},
                   "n": len(margins)}
    for mode in PRECISION_MODES:
        key = f"changes_{mode}"
        if rows and key in rows[0]:
            out.setdefault("picks_change_if_computed_in", {})[mode] = _rate(r[key] for r in rows)

    if rows and "sharp_picks" in rows[0]:
        inter = [r for r in rows if r.get("sharp_adjacent") is not None]
        not_adj = [r for r in inter if r["exact_adjacent"] is False]
        out["sharpness"] = {
            "measure": "variance of Laplacian, grey BT.601, blurry input, native resolution",
            "picks_sharper_than_adjacent_when_picks_differ": _rate(
                r["sharp_picks"] > r["sharp_adjacent"] for r in not_adj),
            "log_ratio_picks_vs_adjacent_when_picks_differ": _pct(
                r["log_ratio_picks_vs_adjacent"] for r in not_adj),
            "picks_sharper_than_reference": _rate(r["picks_sharper_than_ref"] for r in rows),
            "pick_sharpness_rank_in_window": _pct(r["sharp_rank_pct"] for r in rows),
        }
    return out


def per_video(rows: list[dict]) -> list[dict]:
    vids: dict[str, list[dict]] = {}
    for r in rows:
        vids.setdefault(r["video"], []).append(r)
    table = []
    for v, rs in sorted(vids.items()):
        ex = _rate(r["exact_adjacent"] for r in rs)
        sharp = _rate(r["sharp_picks"] > r["sharp_adjacent"] for r in rs
                      if r.get("sharp_adjacent") is not None)
        table.append({
            "video": v, "n_frames": rs[0]["n_frames"],
            "exact_adjacent_rate": None if ex is None else round(ex["rate"], 4),
            "mean_abs_offset": round(float(np.mean([r["mean_abs_offset"] for r in rs])), 3),
            "median_margin": float(np.median([r["margin"] for r in rs if r["margin"] is not None])),
            "near_ties_1e-5": sum(1 for r in rs if r["margin"] is not None and r["margin"] < 1e-5),
            "picks_sharper_than_adjacent_rate": None if sharp is None else round(sharp["rate"], 4),
        })
    return table


def compare_picks(rec_a: dict, rec_b: dict) -> list[dict]:
    """Per reference frame: do two records (e.g. full frame vs centre crop) pick the same frames?"""
    if rec_a["video"] != rec_b["video"] or rec_a["frame_files"] != rec_b["frame_files"]:
        raise ValueError(f"records are for different frames: {rec_a['video']} vs {rec_b['video']}")
    n = rec_a["n_frames"]
    rows = []
    for fa, fb in zip(rec_a["frames"], rec_b["frames"]):
        t = fa["ref"]
        a, b = set(fa["chosen"]), set(fb["chosen"])
        interior = 1 <= t <= n - 2
        rows.append({
            "video": rec_a["video"], "ref": t,
            "same_set": a == b,
            "overlap": len(a & b),
            "b_exact_adjacent": (b == {t - 1, t + 1}) if (interior and len(b) == 2) else None,
            "b_mean_abs_offset": float(np.mean([abs(o) for o in fb["offsets"]])),
        })
    return rows


def summarise_comparison(rows: list[dict], top_k: int) -> dict:
    return {
        "same_set": _rate(r["same_set"] for r in rows),
        "overlap_counts": {k: sum(1 for r in rows if r["overlap"] == k) for k in range(top_k + 1)},
        "other_exact_adjacent": _rate(r["b_exact_adjacent"] for r in rows),
        "other_mean_abs_offset": _pct(r["b_mean_abs_offset"] for r in rows),
        "per_video_same_set": {
            v: _rate(r["same_set"] for r in rows if r["video"] == v)["rate"]
            for v in sorted({r["video"] for r in rows})},
    }
