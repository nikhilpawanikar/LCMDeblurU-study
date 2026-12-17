"""Test results across configs and seeds: mean ± std tables (numbers only, safe to share)."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

from utils.evaluate import split_folder
from utils.metrics import read_per_frame_csv

SEED_STD_DDOF = 1
METRICS = ("psnr", "ssim", "lpips")


class ResultsError(RuntimeError):
    pass


def seed_stats(values: list[float]) -> dict:
    v = [float(x) for x in values if x is not None]
    if not v:
        return {"mean": None, "std": None, "n": 0, "values": []}
    std = float(np.std(v, ddof=SEED_STD_DDOF)) if len(v) > SEED_STD_DDOF else None
    return {"mean": float(np.mean(v)), "std": std, "n": len(v), "values": v}


def _read_eval(folder: Path) -> dict:
    s = folder / "summary.json"
    if not s.is_file():
        raise FileNotFoundError(folder)
    summary = json.loads(s.read_text("utf-8"))
    if summary.get("status") != "finished":
        raise ResultsError(f"{folder}: evaluation status is {summary.get('status')!r}, not finished")
    rows = read_per_frame_csv(folder / "per_frame.csv")
    meta_p = folder / "frame_meta.csv"
    meta = read_per_frame_csv(meta_p) if meta_p.is_file() else []
    return {"folder": str(folder), "summary": summary, "rows": rows, "meta": meta}


def _frame_keys(rows: list[dict]) -> list[tuple[str, int]]:
    return [(r["video"], int(r["frame"])) for r in rows]


def collect(outputs_root: str | Path, experiments: list[str], seeds: list[int], split: str = "test",
            frame_limit: str = "", allow_partial: bool = False) -> dict:
    root = Path(outputs_root)
    folder = split_folder(split, frame_limit)
    try:
        ident = _read_eval(root / "identity" / folder)
    except FileNotFoundError:
        raise ResultsError(f"no blurry-input scores at {root / 'identity' / folder}; "
                           f"run: python eval.py --config <any config> --identity") from None
    keys = _frame_keys(ident["rows"])
    if not frame_limit and not ident["summary"].get("all_frames"):
        raise ResultsError("the identity row did not score every frame of the split")
    runs, missing = {}, []
    versions = {ident["summary"].get("protocol_version")}
    for exp in experiments:
        for s in seeds:
            d = root / exp / f"seed{s}" / "eval" / folder
            try:
                r = _read_eval(d)
            except FileNotFoundError:
                missing.append(f"{exp} seed {s}")
                continue
            if _frame_keys(r["rows"]) != keys:
                raise ResultsError(f"{d} scored other frames than the blurry-input row "
                                   f"({len(r['rows'])} vs {len(keys)} frames); re-run eval.py")
            if not frame_limit and not r["summary"].get("all_frames"):
                raise ResultsError(f"{d} did not score every frame of the split")
            if r["summary"].get("checkpoint", {}).get("checkpoint") != "best":
                raise ResultsError(f"{d} was not scored with best.pt")
            versions.add(r["summary"].get("protocol_version"))
            runs.setdefault(exp, {})[s] = r
    if missing and not allow_partial:
        raise ResultsError("missing evaluations: " + ", ".join(missing) +
                           " (run eval.py for them, or pass --allow-partial; partial tables say so)")
    if len(versions) != 1:
        raise ResultsError(f"results come from different protocol versions: {sorted(map(str, versions))}")
    if not runs:
        raise ResultsError("no evaluated runs found")
    return {"split": split, "frame_limit": frame_limit or None, "identity": ident, "runs": runs,
            "missing": missing, "seeds_requested": list(seeds), "protocol_version": versions.pop()}


def _f(v):
    return None if v in (None, "") else float(v)


def _mean(vals):
    vals = [v for v in vals if v is not None]
    return float(np.mean(vals)) if vals else None


def _bench(summary: dict, key: str):
    return (summary.get("benchmark") or {}).get(key)


def tables(data: dict) -> dict:
    split = data["split"]
    ident_s = data["identity"]["summary"]["splits"][split]
    overall = [{"experiment": "blurry input", "seeds": None,
                **{m: {"mean": ident_s.get(f"{m}_mean_over_frames"), "std": None, "n": 1} for m in METRICS},
                "frames": ident_s["frames"]}]
    for exp, by_seed in data["runs"].items():
        sums = {s: r["summary"] for s, r in by_seed.items()}
        row = {"experiment": exp, "seeds": sorted(by_seed), "frames": next(iter(sums.values()))["splits"][split]["frames"]}
        for m in METRICS:
            row[m] = seed_stats([sm["splits"][split].get(f"{m}_mean_over_frames") for sm in sums.values()])
        any_s = next(iter(sums.values()))
        row["parameters"] = any_s["cost"]["parameters"]
        row["gflops_per_1280x720_frame"] = any_s["cost"]["gflops_per_frame"]
        row["ms_per_frame"] = seed_stats([_bench(sm, "ms_per_frame_median") for sm in sums.values()])
        row["fps"] = seed_stats([_bench(sm, "fps") for sm in sums.values()])
        row["peak_gpu_allocated_mib"] = _mean([_bench(sm, "peak_gpu_allocated_mib") for sm in sums.values()])
        row["devices"] = sorted({(sm.get("device") or {}).get("gpu_name") or (sm.get("device") or {}).get("device")
                                 for sm in sums.values()})
        row["best_epochs"] = {s: sm["checkpoint"]["epoch"] for s, sm in sums.items()}
        overall.append(row)

    # per video
    ident_video: dict[str, dict] = {}
    for r in data["identity"]["rows"]:
        ident_video.setdefault(r["video"], []).append(r)
    ivm = {v: {m: _mean([_f(r.get(m)) for r in rows]) for m in METRICS} for v, rows in ident_video.items()}
    per_video = []
    for exp, by_seed in data["runs"].items():
        for v in ivm:
            row = {"experiment": exp, "video": v, "blurry_psnr": ivm[v]["psnr"], "blurry_ssim": ivm[v]["ssim"],
                   "blurry_lpips": ivm[v]["lpips"]}
            for m in METRICS:
                vals = [_mean([_f(x.get(m)) for x in r["rows"] if x["video"] == v]) for r in by_seed.values()]
                st = seed_stats(vals)
                row[f"{m}_mean"], row[f"{m}_std"], row["seeds"] = st["mean"], st["std"], st["n"]
            gains = seed_stats([_mean([_f(x["psnr"]) for x in r["rows"] if x["video"] == v]) - ivm[v]["psnr"]
                                for r in by_seed.values()])
            row["psnr_gain_mean"], row["psnr_gain_std"] = gains["mean"], gains["std"]
            per_video.append(row)

    # per frame (mean over seeds)
    per_frame = []
    idx = {(r["video"], int(r["frame"])): i for i, r in enumerate(data["identity"]["rows"])}
    for (v, t), i in idx.items():
        ir = data["identity"]["rows"][i]
        row = {"video": v, "frame": t, "blurry_psnr": _f(ir["psnr"]), "blurry_ssim": _f(ir["ssim"]),
               "blurry_lpips": _f(ir.get("lpips"))}
        for exp, by_seed in data["runs"].items():
            for m in METRICS:
                row[f"{exp}_{m}"] = _mean([_f(r["rows"][i].get(m)) for r in by_seed.values()])
        per_frame.append(row)
    return {"overall": overall, "per_video": per_video, "per_frame": per_frame}


def _pm(st: dict, digits: int) -> str:
    if st is None or st.get("mean") is None:
        return "n/a"
    if st.get("std") is None:
        return f"{st['mean']:.{digits}f}"
    return f"{st['mean']:.{digits}f} ± {st['std']:.{digits}f}"


def markdown(data: dict, t: dict) -> str:
    split = data["split"]
    L = [f"# DVD {split} results (Evaluation Protocol v{data['protocol_version']})", ""]
    if data["frame_limit"]:
        L += [f"**SMOKE TEST: only {data['frame_limit']} frames. Not a result.**", ""]
    if data["missing"]:
        L += [f"**PARTIAL: missing {', '.join(data['missing'])}.**", ""]
    L += ["| Method | seeds | PSNR (dB) | SSIM | LPIPS (lower is better) | Params | GFLOPs per 1280x720 frame | "
          "U-Net ms/frame | U-Net FPS |", "|---|---|---|---|---|---|---|---|---|"]
    for r in t["overall"]:
        if r["experiment"] == "blurry input":
            L.append(f"| blurry input | n/a | {_pm(r['psnr'], 2)} | {_pm(r['ssim'], 4)} | {_pm(r['lpips'], 4)} "
                     f"| n/a | n/a | n/a | n/a |")
            continue
        L.append(f"| {r['experiment']} | {r['psnr']['n']} | {_pm(r['psnr'], 2)} | {_pm(r['ssim'], 4)} | "
                 f"{_pm(r['lpips'], 4)} | {r['parameters']:,} | {r['gflops_per_1280x720_frame']:.1f} | "
                 f"{_pm(r['ms_per_frame'], 2)} | {_pm(r['fps'], 1)} |")
    devices = sorted({d for r in t["overall"] for d in (r.get("devices") or []) if d})
    L += ["", f"Mean ± sample std (ddof={SEED_STD_DDOF}) over seeds {data['seeds_requested']}. Each seed's value is "
          f"the mean over all {t['overall'][0]['frames']} frames, scored on 8-bit RGB at native size with no border "
          "crop. Checkpoint: best validation PSNR. LPIPS: AlexNet, v0.1.",
          f"Timing: U-Net only, one 1280x720 frame, batch 1, median of repeated calls, on {', '.join(devices) or 'n/a'}; "
          "CLIP and RAFT are not included (reported separately). FLOPs: torch FlopCounterMode, 1 multiply-add = 2 FLOPs.",
          "", "## Per video: PSNR gain over the blurry input (dB, mean ± std over seeds)", ""]
    exps = list(data["runs"])
    videos = list(dict.fromkeys(r["video"] for r in t["per_video"]))
    L += ["| video | blurry PSNR | " + " | ".join(exps) + " |", "|---|---|" + "---|" * len(exps)]
    for v in videos:
        cells = []
        for e in exps:
            r = next(x for x in t["per_video"] if x["video"] == v and x["experiment"] == e)
            cells.append(_pm({"mean": r["psnr_gain_mean"], "std": r["psnr_gain_std"]}, 2))
        bp = next(x for x in t["per_video"] if x["video"] == v)["blurry_psnr"]
        L.append(f"| {v} | {bp:.2f} | " + " | ".join(cells) + " |")
    return "\n".join(L) + "\n"


def _csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields = list(rows[0])
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: (repr(v) if isinstance(v, float) else v) for k, v in r.items()})


def write(data: dict, t: dict, out_dir: str | Path) -> list[Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    flat = []
    for r in t["overall"]:
        for m in (*METRICS, "ms_per_frame", "fps"):
            st = r.get(m)
            if isinstance(st, dict):
                flat.append({"experiment": r["experiment"], "metric": m, "mean": st["mean"], "std": st.get("std"),
                             "n": st.get("n"), "per_seed": json.dumps(dict(zip(r.get("seeds") or [], st.get("values", []))))})
    _csv(out / "results_table.csv", flat)
    _csv(out / "per_video.csv", t["per_video"])
    _csv(out / "per_frame_seed_mean.csv", t["per_frame"])
    (out / "results_table.md").write_text(markdown(data, t), "utf-8")
    sources = {"identity": data["identity"]["folder"],
               "runs": {e: {s: r["folder"] for s, r in by.items()} for e, by in data["runs"].items()}}
    (out / "results.json").write_text(json.dumps(
        {"split": data["split"], "frame_limit": data["frame_limit"], "protocol_version": data["protocol_version"],
         "seeds_requested": data["seeds_requested"], "missing": data["missing"], "std_ddof": SEED_STD_DDOF,
         "overall": t["overall"], "sources": sources}, indent=1, default=str), "utf-8")
    return [out / n for n in ("results_table.md", "results_table.csv", "per_video.csv",
                              "per_frame_seed_mean.csv", "results.json")]


def pick_distances(meta: list[dict]) -> dict[tuple[str, int], int | None]:
    """(video, frame) -> largest |neighbour - frame| of the neighbours the run used (None: no
    neighbours).
    """
    out = {}
    for r in meta:
        t = int(r["frame"])
        nb = [int(j) for j in str(r.get("neighbours") or "").split() if int(j) >= 0]
        out[(r["video"], t)] = max(abs(j - t) for j in nb) if nb else None
    return out


def pick_offsets(data: dict, experiments=("configC", "configA")) -> tuple[list[dict] | None, str]:
    """Signed offsets (neighbour - reference frame) of the CLIP picks on the scored split, one row
    per (frame, neighbour slot), from the first of ``experiments`` that has frame_meta.csv.
    """
    for e in experiments:
        metas = [r["meta"] for r in (data["runs"].get(e) or {}).values() if r["meta"]]
        if not metas:
            continue
        rows = []
        for r in metas[0]:
            t = int(r["frame"])
            for k, j in enumerate(int(x) for x in str(r.get("neighbours") or "").split()):
                if j >= 0:
                    rows.append({"video": r["video"], "frame": t, "slot": k, "neighbour": j, "offset": j - t})
        if rows:
            return rows, e
    return None, f"none of {list(experiments)} has frame_meta.csv with CLIP neighbours"


def c_minus_b(data: dict, b: str, c: str) -> tuple[list[dict] | None, str | None]:
    """Per frame: C's PSNR minus B's (each the mean over seeds) and C's CLIP pick distance."""
    for name in (b, c):
        if name not in data["runs"]:
            return None, f"no {data.get('split', 'test')} evaluation of {name} yet"
    metas = [pick_distances(r["meta"]) for r in data["runs"][c].values() if r["meta"]]
    if not metas:
        return None, f"{c} has no frame_meta.csv with its neighbours"
    if any(m != metas[0] for m in metas[1:]):
        return None, f"{c}'s seeds used different neighbours; the CLIP record must be the same for all seeds"
    dist = metas[0]
    if all(d is None for d in dist.values()):
        return None, f"{c} used no neighbours"
    rows = []
    for i, (v, t) in enumerate(_frame_keys(data["identity"]["rows"])):
        pb = _mean([_f(r["rows"][i]["psnr"]) for r in data["runs"][b].values()])
        pc = _mean([_f(r["rows"][i]["psnr"]) for r in data["runs"][c].values()])
        rows.append({"video": v, "frame": t, "pick_distance": dist.get((v, t)), "psnr_b": pb, "psnr_c": pc,
                     "c_minus_b_db": None if pb is None or pc is None or math.isinf(pb) or math.isinf(pc) else pc - pb})
    return rows, None
