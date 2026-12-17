"""Training curves: one figure per run, and overlays of configs and seeds."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def read_run(out_dir: str | Path) -> dict:
    out_dir = Path(out_dir)
    hist = json.loads((out_dir / "history.json").read_text("utf-8"))
    ident = None
    p = out_dir / "val" / "identity" / "summary.json"
    if p.exists():
        s = json.loads(p.read_text("utf-8"))["splits"]["val"]
        ident = {"psnr": s["psnr_mean_over_frames"], "ssim": s["ssim_mean_over_frames"]}
    return {"history": hist, "identity": ident}


def plot_run(out_dir: str | Path, title: str | None = None) -> list[Path]:
    """curves.png and curves.pdf for one run folder."""
    plt = _plt()
    out_dir = Path(out_dir)
    run = read_run(out_dir)
    h, ident = run["history"], run["identity"]
    ep = [r["epoch"] for r in h]
    val = [r for r in h if r.get("val_psnr") is not None]
    best = max(val, key=lambda r: (r["val_psnr"], -r["epoch"])) if val else None

    fig, ax = plt.subplots(2, 2, figsize=(10, 7))
    ax[0, 0].plot(ep, [r["train_l1"] for r in h], marker="o", ms=3)
    ax[0, 0].set(title="Training L1 loss (mean over epoch)", xlabel="epoch", ylabel="L1")
    for a, key, name in ((ax[0, 1], "val_psnr", "PSNR (dB)"), (ax[1, 0], "val_ssim", "SSIM")):
        a.plot([r["epoch"] for r in val], [r[key] for r in val], marker="o", ms=3, label="network")
        if ident:
            a.axhline(ident[key[4:]], ls="--", c="grey", label="blurry input")
        if best:
            a.plot([best["epoch"]], [best[key]], marker="*", ms=14, c="C3", ls="none",
                   label=f"best val PSNR (epoch {best['epoch']})")
        a.set(title=f"Validation {name}, full frames", xlabel="epoch", ylabel=name)
        a.legend(fontsize=8)
    ax[1, 1].step(ep, [r["lr"] for r in h], where="post")
    ax[1, 1].set(title="Learning rate", xlabel="epoch", ylabel="lr", yscale="log")
    for a in ax.flat:
        a.grid(alpha=0.3)
    fig.suptitle(title or out_dir.name)
    fig.tight_layout()
    paths = [out_dir / "curves.png", out_dir / "curves.pdf"]
    for p in paths:
        fig.savefig(p, dpi=150)
    plt.close(fig)
    return paths


def mean_std_by_epoch(histories: list[list[dict]], key: str) -> tuple[list[int], np.ndarray, np.ndarray, list[int]]:
    """Per epoch: mean and std (ddof=1 if >1 run) of ``key`` over runs that have it."""
    epochs = sorted({r["epoch"] for h in histories for r in h if r.get(key) is not None})
    means, stds, counts = [], [], []
    for e in epochs:
        v = [r[key] for h in histories for r in h if r["epoch"] == e and r.get(key) is not None]
        means.append(float(np.mean(v)))
        stds.append(float(np.std(v, ddof=1)) if len(v) > 1 else 0.0)
        counts.append(len(v))
    return epochs, np.array(means), np.array(stds), counts


def plot_overlay(runs: dict[str, list[dict]], out_dir: str | Path) -> list[Path]:
    """runs: experiment -> list of read_run() results (one per seed)."""
    plt = _plt()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written, rows = [], []
    for key, label in (("val_psnr", "Validation PSNR (dB)"), ("val_ssim", "Validation SSIM"),
                       ("train_l1", "Training L1 loss")):
        fig, a = plt.subplots(figsize=(7, 4.5))
        for i, (exp, rs) in enumerate(runs.items()):
            ep, m, s, n = mean_std_by_epoch([r["history"] for r in rs], key)
            if not ep:
                continue
            a.plot(ep, m, c=f"C{i}", label=f"{exp} (n={max(n)})")
            a.fill_between(ep, m - s, m + s, color=f"C{i}", alpha=0.2)
            rows += [(exp, key, e, mm, ss, nn) for e, mm, ss, nn in zip(ep, m, s, n)]
        idents = [r["identity"][key[4:]] for rs in runs.values() for r in rs
                  if key.startswith("val") and r["identity"]]
        if idents:
            a.axhline(float(np.mean(idents)), ls="--", c="grey", label="blurry input")
        a.set(xlabel="epoch", ylabel=label, title=f"{label}: mean ± std over seeds")
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
        fig.tight_layout()
        for ext in ("png", "pdf"):
            p = out_dir / f"overlay_{key}.{ext}"
            fig.savefig(p, dpi=150)
            written.append(p)
        plt.close(fig)
    with open(out_dir / "overlay_table.csv", "w", encoding="utf-8") as f:
        f.write("experiment,metric,epoch,mean,std,runs\n")
        for r in rows:
            f.write(",".join(map(str, r)) + "\n")
    written.append(out_dir / "overlay_table.csv")
    return written
