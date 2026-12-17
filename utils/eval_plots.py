"""Test-set figures (numbers only, never images, so they may be shared)."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
FIXED = {"baseline": 0, "configA": 1, "adjacent_control": 2, "configB": 3, "configC": 4, "configC_no_gating": 5}
GREY = "#8a8a8a"
DISTANCE_BINS = [(1, 1, "1 (= t±1)"), (2, 2, "2"), (3, 3, "3"), (4, 5, "4-5"), (6, 10**6, "6+")]


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.alpha": 0.25, "lines.linewidth": 1.5, "font.size": 9})
    return plt


def colours(experiments: list[str]) -> dict[str, str]:
    used, out = {FIXED[e] for e in experiments if e in FIXED}, {}
    free = [i for i in range(len(PALETTE)) if i not in used]
    for e in experiments:
        if e in FIXED:
            out[e] = PALETTE[FIXED[e] % len(PALETTE)]
        else:
            if not free:
                raise ValueError("more than 8 experiments in one figure; split them over figures")
            out[e] = PALETTE[free.pop(0)]
    return out


def _save(fig, out: Path, name: str, rows: list[dict] | None, plt) -> list[Path]:
    paths = []
    for ext in ("png", "pdf"):
        p = out / f"{name}.{ext}"
        fig.savefig(p, dpi=200, bbox_inches="tight")
        paths.append(p)
    plt.close(fig)
    if rows:
        p = out / f"{name}.csv"
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        paths.append(p)
    return paths


def gain_per_video(per_video: list[dict], out: Path, col: dict) -> list[Path]:
    plt = _plt()
    exps = list(dict.fromkeys(r["experiment"] for r in per_video))
    videos = list(dict.fromkeys(r["video"] for r in per_video))
    order = sorted(videos, key=lambda v: next(r["blurry_psnr"] for r in per_video if r["video"] == v))
    width = 0.8 / len(exps)
    fig, ax = plt.subplots(figsize=(max(7, 0.9 * len(videos) + 2), 4))
    rows = []
    for k, e in enumerate(exps):
        sel = [next(r for r in per_video if r["video"] == v and r["experiment"] == e) for v in order]
        x = np.arange(len(order)) + (k - (len(exps) - 1) / 2) * width
        m = [r["psnr_gain_mean"] for r in sel]
        s = [r["psnr_gain_std"] or 0.0 for r in sel]
        ax.bar(x, m, width * 0.9, yerr=s, color=col[e], label=e, capsize=2, error_kw={"lw": 0.8})
        rows += [{"experiment": e, "video": r["video"], "blurry_psnr": r["blurry_psnr"],
                  "gain_mean_db": r["psnr_gain_mean"], "gain_std_db": r["psnr_gain_std"]} for r in sel]
    ax.axhline(0, color="#444444", lw=0.8)
    ax.set_xticks(np.arange(len(order)))
    ax.set_xticklabels([f"{v}\n({next(r['blurry_psnr'] for r in per_video if r['video'] == v):.1f} dB)"
                        for v in order], fontsize=7)
    ax.set(ylabel="PSNR gain over blurry input (dB)",
           title="Gain per test video, most to least blurry (blurry-input PSNR in brackets)")
    ax.legend(fontsize=8, ncol=min(len(exps), 6), loc="lower center", bbox_to_anchor=(0.5, 1.07), frameon=False)
    return _save(fig, out, "1_gain_per_video", rows, plt)


def psnr_per_frame(per_frame: list[dict], exps: list[str], out: Path, col: dict) -> list[Path]:
    plt = _plt()
    videos = list(dict.fromkeys(r["video"] for r in per_frame))
    n = len(videos)
    cols = min(n, 2)
    rws = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rws, cols, figsize=(11, 2.1 * rws), squeeze=False)
    for ax, v in zip(axes.flat, videos):
        fr = [r for r in per_frame if r["video"] == v]
        t = [r["frame"] for r in fr]
        ax.plot(t, [r["blurry_psnr"] for r in fr], color=GREY, ls="--", lw=1.2, label="blurry input")
        for e in exps:
            ax.plot(t, [r[f"{e}_psnr"] for r in fr], color=col[e], label=e)
        ax.set_title(v, fontsize=8)
        ax.set_ylabel("PSNR (dB)", fontsize=7)
    for ax in list(axes.flat)[n:]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("frame")
    h, lab = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=min(len(lab), 6), fontsize=8, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle("PSNR along each test video (mean over seeds)", y=1.03)
    fig.tight_layout()
    rows = [{k: r[k] for k in ("video", "frame", "blurry_psnr", *[f"{e}_psnr" for e in exps])} for r in per_frame]
    return _save(fig, out, "2_psnr_per_frame", rows, plt)


def gain_vs_blur(per_frame: list[dict], exps: list[str], out: Path, col: dict) -> list[Path]:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = np.array([r["blurry_psnr"] for r in per_frame], dtype=float)
    finite = np.isfinite(x)
    lo, hi = np.floor(x[finite].min()), np.ceil(x[finite].max())
    edges = np.arange(lo, hi + 1, 1.0) if hi > lo else np.array([lo, lo + 1])
    rows = []
    for e in exps:
        g = np.array([r[f"{e}_psnr"] for r in per_frame], dtype=float) - x
        ok = finite & np.isfinite(g)
        ax.scatter(x[ok], g[ok], s=8, alpha=0.25, color=col[e], edgecolors="none")
        centres, means = [], []
        for a, b in zip(edges[:-1], edges[1:]):
            m = ok & (x >= a) & (x < b if b < edges[-1] else x <= b)
            if m.sum():
                centres.append((a + b) / 2)
                means.append(float(g[m].mean()))
                rows.append({"experiment": e, "blurry_psnr_from": a, "blurry_psnr_to": b, "frames": int(m.sum()),
                             "mean_gain_db": float(g[m].mean())})
        ax.plot(centres, means, color=col[e], marker="o", ms=4, label=f"{e} (mean per 1 dB bin)")
    ax.axhline(0, color="#444444", lw=0.8)
    ax.set(xlabel="blurry input PSNR (dB); lower = more blur", ylabel="PSNR gain (dB)",
           title="Gain per frame against how blurry the frame was (mean over seeds)")
    ax.legend(fontsize=8)
    return _save(fig, out, "3_gain_vs_blur", rows, plt)


def accuracy_vs_cost(overall: list[dict], out: Path, col: dict, extra_cost: dict | None = None) -> list[Path]:
    """extra_cost: {experiment: {"gflops": x, "ms": y}} for CLIP/RAFT preprocessing, drawn as a
    second, hollow point (full pipeline) when given.
    """
    plt = _plt()
    runs = [r for r in overall if r["experiment"] != "blurry input"]
    ident = next((r for r in overall if r["experiment"] == "blurry input"), None)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    rows = []
    for r in runs:
        e = r["experiment"]
        y, ys = r["psnr"]["mean"], r["psnr"]["std"] or 0.0
        xs = {"gflops": r["gflops_per_1280x720_frame"], "ms": r["ms_per_frame"]["mean"]}
        ex = (extra_cost or {}).get(e) or {}
        ex = {k: v for k, v in ex.items() if v}   # 0 = no preprocessing: no second point
        for ax, key in zip(axes, ("gflops", "ms")):
            if xs[key] is None:
                continue
            ax.errorbar([xs[key]], [y], yerr=[ys], fmt="o", ms=7, color=col[e], capsize=3)
            ax.annotate(e, (xs[key], y), textcoords="offset points", xytext=(6, 4), fontsize=7)
            if key in ex:
                ax.errorbar([xs[key] + ex[key]], [y], yerr=[ys], fmt="o", ms=7, mfc="none", color=col[e],
                            capsize=3)
        rows.append({"experiment": e, "psnr_mean": y, "psnr_std": r["psnr"]["std"], "unet_gflops": xs["gflops"],
                     "unet_ms_per_frame": xs["ms"], "extra_gflops": ex.get("gflops"), "extra_ms": ex.get("ms")})
    for ax, lab in zip(axes, ("GFLOPs per 1280x720 frame", "ms per 1280x720 frame (median)")):
        if ident and ident["psnr"]["mean"] is not None:
            ax.axhline(ident["psnr"]["mean"], color=GREY, ls="--", lw=1, label="blurry input")
            ax.legend(fontsize=7, loc="lower right")
        ax.set(xlabel=lab, ylabel="test PSNR (dB)")
    note = ("filled = U-Net only, hollow = with CLIP/RAFT preprocessing" if extra_cost
            else "U-Net only, CLIP/RAFT preprocessing not included")
    fig.suptitle(f"Accuracy against cost ({note}); error bars = std over seeds")
    fig.tight_layout()
    return _save(fig, out, "4_accuracy_vs_cost", rows, plt)


def c_minus_b_by_distance(rows: list[dict], b: str, c: str, out: Path) -> list[Path]:
    plt = _plt()
    groups, table = [], []
    for lo, hi, lab in DISTANCE_BINS:
        d = [r["c_minus_b_db"] for r in rows if r["pick_distance"] is not None and lo <= r["pick_distance"] <= hi
             and r["c_minus_b_db"] is not None]
        if not d:
            continue
        a = np.asarray(d)
        se = float(a.std(ddof=1) / np.sqrt(len(a))) if len(a) > 1 else None
        groups.append((lab, a))
        table.append({"pick_distance": lab, "frames": len(a), "mean_c_minus_b_db": float(a.mean()),
                      "median_c_minus_b_db": float(np.median(a)), "std_db": float(a.std(ddof=1)) if len(a) > 1 else None,
                      "ci95_low": float(a.mean() - 1.96 * se) if se is not None else None,
                      "ci95_high": float(a.mean() + 1.96 * se) if se is not None else None})
    fig, ax = plt.subplots(figsize=(7, 4.2))
    if groups:
        ax.boxplot([g for _, g in groups], showfliers=False, widths=0.5,
                   medianprops={"color": "#191919"}, boxprops={"color": "#666666"})
        for i, (lab, g) in enumerate(groups, start=1):
            jitter = np.random.default_rng(i).uniform(-0.15, 0.15, len(g))
            ax.scatter(i + jitter, g, s=6, alpha=0.25, color=PALETTE[FIXED["configC"]], edgecolors="none")
            ax.plot([i], [g.mean()], marker="D", ms=6, color="#191919")
        ax.set_xticks(range(1, len(groups) + 1))
        ax.set_xticklabels([f"{lab}\nn={len(g)}" for lab, g in groups])
    ax.axhline(0, color="#444444", lw=0.8)
    ax.set(xlabel=f"largest distance of {c}'s CLIP picks from frame t (frames)",
           ylabel=f"{c} PSNR minus {b} PSNR (dB)",
           title=f"Does semantic selection help? Per test frame, mean over seeds (diamond = mean)")
    return _save(fig, out, "5_c_minus_b_by_distance", table, plt)


def pick_offset_histogram(rows: list[dict], source: str, out: Path) -> list[Path]:
    """Figure 6: how far the CLIP picks are from the reference frame (signed offset)."""
    plt = _plt()
    offs = [r["offset"] for r in rows]
    lo, hi = min(offs), max(offs)
    counts = {o: offs.count(o) for o in range(lo, hi + 1)}
    n = len(offs)
    adj = sum(1 for o in offs if abs(o) == 1)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    xs = list(counts)
    ax.bar(xs, [100 * counts[x] / n for x in xs], color=PALETTE[FIXED.get(source, 4)], width=0.8)
    ax.set(xlabel="offset of the picked neighbour (frames, picked minus reference)",
           ylabel="share of picks (%)", xticks=[x for x in xs if x % 2 == 0 or abs(x) == 1])
    ax.set_title(f"CLIP picks of {source}: {n} picks, {100 * adj / n:.1f}% at t-1 or t+1", fontsize=9)
    fig.tight_layout()
    table = [{"offset": x, "picks": counts[x], "share_pct": round(100 * counts[x] / n, 3)} for x in xs]
    return _save(fig, out, "6_pick_offsets", table, plt)
