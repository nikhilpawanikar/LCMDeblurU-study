"""Paired comparisons between configs on the test set: effect size and significance."""

from __future__ import annotations

import math

import numpy as np

DEFAULT_PAIRS = [
    ("configC", "configC_no_gating"),   # take-away: gating
    ("configC", "configA"),             # take-away: warping + gating
    ("configC", "configB"),             # take-away: CLIP picks vs t-1/t+1
    ("adjacent_control", "baseline"),   # do plain neighbours help?
    ("configA", "baseline"),
    ("configB", "baseline"),
    ("configC", "baseline"),
    ("configC_no_gating", "baseline"),
    # Added after training and before any test score was seen (Holm family 8 -> 10).
    ("configA", "adjacent_control"),    # CLIP picks vs t-1/t+1, both stacked unwarped
    ("configB", "adjacent_control"),    # t-1/t+1: warp + gating vs plain stacking
]
LOWER_IS_BETTER = {"lpips"}


def paired(x: list[float], y: list[float], lower_is_better: bool = False) -> dict:
    from scipy import stats
    a, b = np.asarray(x, float), np.asarray(y, float)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("paired comparison needs two equal-length lists")
    d = a - b
    n = len(d)
    out = {"n": n, "mean_diff": float(d.mean()) if n else None, "std_diff": None, "ci95_low": None,
           "ci95_high": None, "cohens_dz": None, "t": None, "p_ttest": None, "p_wilcoxon": None,
           "favour_first": int(((d < 0) if lower_is_better else (d > 0)).sum()), "ties": int((d == 0).sum())}
    if n < 2:
        return out
    sd = float(d.std(ddof=1))
    out["std_diff"] = sd
    half = float(stats.t.ppf(0.975, n - 1)) * sd / math.sqrt(n)
    out["ci95_low"], out["ci95_high"] = out["mean_diff"] - half, out["mean_diff"] + half
    if sd > 0:
        out["cohens_dz"] = out["mean_diff"] / sd
        r = stats.ttest_rel(a, b)
        out["t"], out["p_ttest"] = float(r.statistic), float(r.pvalue)
    if np.any(d != 0):
        out["p_wilcoxon"] = float(stats.wilcoxon(a, b).pvalue)
    return out


def holm(pvalues: list[float | None]) -> list[float | None]:
    """Holm-Bonferroni adjusted p-values (None stays None)."""
    idx = [i for i, p in enumerate(pvalues) if p is not None]
    m = len(idx)
    order = sorted(idx, key=lambda i: pvalues[i])
    adj = [None] * len(pvalues)
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, min(1.0, (m - k) * pvalues[i]))
        adj[i] = running
    return adj


def compare(per_video: list[dict], pairs=DEFAULT_PAIRS, metrics=("psnr", "ssim", "lpips")) -> list[dict]:
    """per_video rows from utils.results.tables: experiment, video, <metric>_mean (seed mean)."""
    exps = {r["experiment"] for r in per_video}
    rows = []
    for m in metrics:
        block = []
        for a, b in pairs:
            if a not in exps or b not in exps:
                continue
            va = {r["video"]: r[f"{m}_mean"] for r in per_video if r["experiment"] == a}
            vb = {r["video"]: r[f"{m}_mean"] for r in per_video if r["experiment"] == b}
            videos = [v for v in va if v in vb and va[v] is not None and vb[v] is not None
                      and math.isfinite(va[v]) and math.isfinite(vb[v])]
            if not videos:
                continue
            res = paired([va[v] for v in videos], [vb[v] for v in videos], m in LOWER_IS_BETTER)
            block.append({"metric": m, "first": a, "second": b, "unit": "test video (seed mean)", **res})
        for r, p in zip(block, holm([r["p_ttest"] for r in block])):
            r["p_ttest_holm"] = p
        for r, p in zip(block, holm([r["p_wilcoxon"] for r in block])):
            r["p_wilcoxon_holm"] = p
        rows += block
    return rows


def markdown(rows: list[dict]) -> str:
    if not rows:
        return ""
    fmt = lambda v, d: "n/a" if v is None else f"{v:.{d}f}"  # noqa: E731
    L = ["## Paired comparisons (unit: test video, n = number of videos)", "",
         "| metric | comparison | mean diff [95% CI] | Cohen's d_z | paired t p (Holm) | Wilcoxon p (Holm) | "
         "videos favouring first |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        dg = 3 if r["metric"] == "psnr" else 4
        L.append(f"| {r['metric']} | {r['first']} vs {r['second']} | {fmt(r['mean_diff'], dg)} "
                 f"[{fmt(r['ci95_low'], dg)}, {fmt(r['ci95_high'], dg)}] | {fmt(r['cohens_dz'], 2)} | "
                 f"{fmt(r['p_ttest'], 4)} ({fmt(r.get('p_ttest_holm'), 4)}) | "
                 f"{fmt(r['p_wilcoxon'], 4)} ({fmt(r.get('p_wilcoxon_holm'), 4)}) | {r['favour_first']}/{r['n']} |")
    L += ["", "Each difference is first minus second for one test video (mean over its frames, averaged over "
          "seeds). Cohen's d_z = mean / std (ddof=1) of the paired differences. Holm correction over the "
          "comparisons of the same metric, fixed in advance. LPIPS: lower is better, so a negative difference "
          "favours the first config.", ""]
    return "\n".join(L)
