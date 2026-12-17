"""Scoring a trained run on the test set (or val), the blurry-input row, and speed."""

from __future__ import annotations

import copy
import csv
import json
import math
import statistics
import subprocess
import time
from pathlib import Path

import numpy as np

from utils import checkpoint as C
from utils.config import REPO_ROOT, require_no_todos, run_dirs

# Files that decide what the network computes and is fed. FLOW_CODE counts only
# for runs that warp.
FLOW_CODE = [":(glob)utils/flow*", ":(glob)utils/warp*", ":(glob)utils/raft*"]
NETWORK_CODE = ["models", "dataloaders", "utils/padding.py", "utils/neighbours.py", *FLOW_CODE]
CODE_MATCH = "network_code"   # network_code | exact_commit | config_only
CODE_MATCH_MODES = ("network_code", "exact_commit", "config_only")
BENCH_FRAME = (720, 1280)     # H, W of the timing benchmark (most DVD videos)
FRAME_META_FIELDS = ["video", "frame", "file", "height", "width", "neighbours", "net_ms"]
SPLITS = ("test", "val")


class EvalError(RuntimeError):
    """The run cannot be scored under the protocol (wrong checkpoint, config, code, ...)."""


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1, default=str), "utf-8")
    tmp.replace(path)


def _utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


# Which frames (smoke limits)

def frame_limit_tag(max_frames: int | None, frames_per_video: int | None) -> str:
    """'' for the whole split, otherwise a tag that names the subset (kept in folder names)."""
    if max_frames and frames_per_video:
        raise EvalError("use --max-frames or --frames-per-video, not both")
    if max_frames:
        return f"first{int(max_frames)}"
    if frames_per_video:
        return f"first{int(frames_per_video)}pervideo"
    return ""


def frame_indices(ds, max_frames: int | None, frames_per_video: int | None) -> list[int]:
    """Dataset indices to score: all, the first N overall (same as train.py --max-val-frames), or
    the first N of every video (covers every frame size, e.g. portrait IMG_0049).
    """
    frame_limit_tag(max_frames, frames_per_video)
    idx = list(range(len(ds)))
    if max_frames:
        return idx[: int(max_frames)]
    if frames_per_video:
        return [i for i in idx if ds.items[i][1] < int(frames_per_video)]
    return idx


def split_folder(split: str, tag: str) -> str:
    return f"{split}_{tag}" if tag else split


# Checkpoint and code checks

def _git(args: list[str], repo: Path) -> str:
    r = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True)
    if r.returncode != 0:
        raise EvalError(f"git {' '.join(args)} failed: {r.stderr.strip()}")
    return r.stdout.strip()


def config_differences(a: dict, b: dict, where: str = "") -> list[str]:
    """Keys whose values differ between two resolved configs (loader metadata and
    training.num_workers and evaluation.scoring_processes left out, as in the fingerprint).
    """
    out = []
    for k in sorted(set(a) | set(b)):
        if not where and k in C.IGNORED_FOR_FINGERPRINT:
            continue
        if (where.rstrip("."), k) in [(s, kk) for s, kk in C.IGNORED_NESTED]:
            continue
        va, vb = a.get(k, "<missing>"), b.get(k, "<missing>")
        if isinstance(va, dict) and isinstance(vb, dict):
            out += config_differences(va, vb, f"{where}{k}.")
        elif va != vb:
            out.append(f"{where}{k}: trained with {va!r}, now {vb!r}")
    return out


def check_code(train_git: dict, repo: Path, mode: str = CODE_MATCH, allow_dirty: bool = False,
               uses_flow: bool = True) -> dict:
    """Is the code that would run now the code the run was trained with? (see CODE_MATCH).
    ``uses_flow`` false (a run without warping) leaves FLOW_CODE out of the comparison.
    """
    if mode not in CODE_MATCH_MODES:
        raise EvalError(f"code match mode {mode!r}, expected one of {CODE_MATCH_MODES}")
    from utils.runlog import git_state
    now = git_state(repo)
    network_code = NETWORK_CODE if uses_flow else [p for p in NETWORK_CODE if p not in FLOW_CODE]
    rec = {"mode": mode, "trained_commit": train_git.get("commit"), "trained_dirty": train_git.get("dirty"),
           "eval_commit": now["commit"], "eval_dirty": now["dirty"], "network_code": network_code,
           "changed_network_files": []}
    if train_git.get("dirty") and not allow_dirty:
        raise EvalError("the run was trained from uncommitted code (dirty working tree), so no commit "
                        "describes it; only a debug run can be scored (--allow-dirty)")
    if now["dirty"] and not allow_dirty:
        raise EvalError("the repo has uncommitted changes, so the commit would not describe the code "
                        "that scores; commit first (or --allow-dirty for a debug run)")
    if mode == "config_only":
        return rec
    old = train_git.get("commit")
    if not old:
        raise EvalError("the checkpoint does not say which commit trained it")
    if mode == "exact_commit":
        if old != now["commit"]:
            raise EvalError(f"trained by commit {old}, the code is now at {now['commit']}; "
                            f"check out {old} to score this run")
        return rec
    if old != now["commit"]:
        if subprocess.run(["git", "cat-file", "-e", f"{old}^{{commit}}"], cwd=repo,
                          capture_output=True).returncode != 0:
            raise EvalError(f"the training commit {old} is not in this repo (git fetch first)")
        changed = [f for f in _git(["diff", "--name-only", old, "HEAD", "--", *network_code], repo).splitlines() if f]
        rec["changed_network_files"] = changed
        if changed:
            raise EvalError(
                f"the code that defines the network or its inputs changed since the run was trained "
                f"(commit {old[:10]} -> {now['commit'][:10]}): {', '.join(changed)}. "
                f"Retrain, or check out {old[:10]} to score the old run.")
    if now["dirty"]:
        dirty = [f for f in _git(["status", "--porcelain", "--", *network_code], repo).splitlines() if f]
        rec["uncommitted_network_files"] = dirty
        if dirty:
            raise EvalError(f"uncommitted changes in network code: {dirty}")
    return rec


def best_epoch_from_history(history: list[dict]) -> int | None:
    """Highest val PSNR; a tie keeps the earlier epoch (same rule as train.py)."""
    best, ep = -math.inf, None
    for r in history:
        v = r.get("val_psnr")
        if v is not None and v > best:
            best, ep = v, int(r["epoch"])
    return ep


def check_checkpoint(cfg: dict, seed: int, split: str, checkpoint: str = "best",
                     code_mode: str = CODE_MATCH, allow_dirty: bool = False, repo: Path = REPO_ROOT,
                     map_location="cpu") -> tuple[dict, dict]:
    """Load the checkpoint to score and run every check. Returns (checkpoint, record)."""
    if split not in SPLITS:
        raise EvalError(f"split {split!r}; eval scores {SPLITS}")
    if split == "test" and checkpoint != "best":
        raise EvalError("the test split is scored with best.pt only (highest validation PSNR); "
                        "other checkpoints may be scored on val")
    ck_dir = run_dirs(cfg, seed)["checkpoints"]
    path = ck_dir / ("best.pt" if checkpoint == "best" else
                     "last.pt" if checkpoint == "last" else f"epoch_{int(checkpoint):03d}.pt")
    last_path = ck_dir / "last.pt"
    ck = C.load_checkpoint(path, map_location=map_location)
    last = C.load_checkpoint(last_path, map_location="cpu") if last_path != path else ck

    fp = C.config_fingerprint(cfg, seed)
    if ck.get("fingerprint") != fp or int(ck.get("seed", -1)) != int(seed):
        diffs = config_differences(ck.get("config") or {}, cfg)
        raise EvalError(f"{path} was trained with another config or seed: "
                        + ("; ".join(diffs[:10]) if diffs else f"seed {ck.get('seed')} vs {seed}"))
    epochs = int(cfg["training"]["epochs"])
    if int(last["epoch"]) != epochs:
        raise EvalError(f"the run has not finished: last.pt is at epoch {last['epoch']} of {epochs}; "
                        "best.pt may still change")
    hist_best = best_epoch_from_history(last["history"])
    if checkpoint == "best":
        if hist_best is None:
            raise EvalError("no validation score in the run's history, so there is no best epoch")
        if int(ck["epoch"]) != hist_best or int(last["best"]["epoch"]) != hist_best:
            raise EvalError(f"best.pt is epoch {ck['epoch']}, but the highest validation PSNR in the "
                            f"history is epoch {hist_best}")
    code = check_code(ck.get("git") or {}, repo, code_mode, allow_dirty,
                      uses_flow=bool(cfg["model"].get("use_warping")))
    best_row = next((r for r in last["history"] if int(r["epoch"]) == int(ck["epoch"])), {})
    record = {"path": str(path), "checkpoint": checkpoint, "epoch": int(ck["epoch"]), "epochs": epochs,
              "best_epoch_from_history": hist_best, "val_psnr_at_epoch": best_row.get("val_psnr"),
              "val_ssim_at_epoch": best_row.get("val_ssim"), "fingerprint": fp, "code": code}
    return ck, record


# Timing

def _sync(device: str):
    if device.startswith("cuda"):
        import torch
        torch.cuda.synchronize()


def network_call(model, x):
    """Pad to a multiple of 2**down_levels, forward, crop back (as in validation)."""
    from utils.padding import crop_back, pad_to_multiple
    xp, size = pad_to_multiple(x, model.multiple)
    return crop_back(model(xp), size)


def benchmark(model, device: str, frame=BENCH_FRAME, warmup: int = 10, repeats: int = 50) -> dict:
    """ms per frame of network_call on one fixed frame (batch 1), median of ``repeats`` calls."""
    import torch
    h, w = frame
    x = torch.rand(1, model.in_channels, h, w, generator=torch.Generator().manual_seed(0)).to(device)
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    times = []
    with torch.no_grad():
        for i in range(warmup + repeats):
            _sync(device)
            t = time.perf_counter()
            network_call(model, x)
            _sync(device)
            if i >= warmup:
                times.append(time.perf_counter() - t)
    ms = 1000 * statistics.median(times)
    out = {"frame": f"{w}x{h}", "batch": 1, "warmup_calls": warmup, "timed_calls": repeats,
           "ms_per_frame_median": round(ms, 3),
           "ms_per_frame_mean": round(1000 * statistics.fmean(times), 3),
           "ms_per_frame_min": round(1000 * min(times), 3),
           "ms_per_frame_max": round(1000 * max(times), 3),
           "fps": round(1000 / ms, 2),
           "what": "U-Net only: reflection pad to 2**down_levels, forward, crop back; device "
                   "synchronised; no reading, no scoring, no CLIP or RAFT"}
    if device.startswith("cuda"):
        out["peak_gpu_allocated_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
        out["peak_gpu_reserved_mib"] = round(torch.cuda.max_memory_reserved() / 2**20, 1)
    return out


# Scoring

def _write_frame_meta(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FRAME_META_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else (repr(r[k]) if isinstance(r[k], float) else r[k]))
                        for k in FRAME_META_FIELDS})


def make_lpips(device: str, enabled: bool):
    if not enabled:
        return None
    from utils import metrics as M
    return M.LPIPS(device=device)


def score_split(cfg: dict, split: str, model, device: str, out_dir: Path, lpips_scorer=None,
                indices: list[int] | None = None, counts_root: Path | None = None, selection_dir=None,
                warp=None, num_workers: int = 0, visuals=None, log=print, external=None) -> dict:
    """Score ``model`` (or the blurry input when model is None) on every chosen frame."""
    import torch
    from torch.utils.data import DataLoader, Subset

    from dataloaders.dvd import DVDEvalDataset
    from utils import metrics as M

    ds = DVDEvalDataset(cfg, split, selection_dir=selection_dir, warp=warp, counts_root=counts_root)
    if model is not None and model.in_channels != ds.in_channels:
        raise EvalError(f"model takes {model.in_channels} channels, the config's input has {ds.in_channels}")
    idx = list(range(len(ds))) if indices is None else list(indices)
    loader = DataLoader(Subset(ds, idx), batch_size=1, shuffle=False, num_workers=num_workers)
    rec, meta, net_times = M.MetricsRecorder(), [], []
    visual_set = set(visuals or [])
    scorer = M.ParallelScorer(int(cfg["evaluation"].get("scoring_processes", 0)))

    def add(done):
        # results arrive in submission order, so rows keep the frame order
        for j, scores in done:
            m = meta[j]
            if j in lpips_values:                      # LPIPS ran on the GPU, here
                scores = {**scores, "lpips": lpips_values.pop(j)}
            rec.add(split, m["video"], m["frame"], m["file"], scores)
            m["height"], m["width"] = scores["height"], scores["width"]
    lpips_values: dict[int, float] = {}
    shifts: dict[str, list[tuple[int, float, float]]] = {}
    prev = None
    t0 = time.perf_counter()
    with torch.no_grad(), scorer:
        for i, b in enumerate(loader):
            x = b["input"].to(device)
            video, frame, file = b["video"][0], int(b["frame"][0]), b["file"][0]
            ms = None
            if external is not None:
                if model is not None:
                    raise EvalError("score either a model or external outputs, not both")
                pred = None
            elif model is None:
                pred = x[:, :3]
            else:
                _sync(device)
                tn = time.perf_counter()
                pred = network_call(model, x).float()
                _sync(device)
                ms = 1000 * (time.perf_counter() - tn)
                if i > 0:
                    net_times.append(ms)
            g = M.to_uint8(b["target"][0].permute(1, 2, 0).numpy())
            if external is not None:
                p = np.asarray(external(video, frame, file))
                if p.dtype != np.uint8 or p.shape != g.shape:
                    raise EvalError(f"{video} frame {frame} ({file}): external output is {p.dtype} {p.shape}, "
                                    f"the sharp frame is uint8 {g.shape}")
                if prev is not None and prev[0] == video and prev[1] == frame - 1:
                    # (t, output t vs sharp t-1, output t-1 vs sharp t)
                    shifts.setdefault(video, []).append((frame, M.psnr(p, prev[3]), M.psnr(prev[2], g)))
                prev = (video, frame, p, g)
            else:
                p = M.to_uint8(pred[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy())
            meta.append({"video": video, "frame": frame, "file": file, "height": None, "width": None,
                         "neighbours": " ".join(str(int(j)) for j in b["neighbours"][0]), "net_ms": ms})
            if lpips_scorer is not None:
                lpips_values[i] = lpips_scorer(p, g)
            add(scorer.submit(i, p, g))
            if (video, frame) in visual_set:
                blurry = M.to_uint8(x[0, :3].permute(1, 2, 0).cpu().numpy())
                write_visual(out_dir / "PRIVATE_visuals", video, frame, blurry, p, g)
            if (i + 1) % 100 == 0:
                log(f"  {i + 1}/{len(idx)} frames")
        add(scorer.finish())
    secs = time.perf_counter() - t0
    summary = rec.write(out_dir, {"split": split, "frames_scored": len(idx), "frames_in_split": len(ds),
                                  "all_frames": len(idx) == len(ds), "model": model is not None,
                                  "lpips": lpips_scorer.record() if lpips_scorer is not None else None})
    _write_frame_meta(out_dir / "frame_meta.csv", meta)
    if external is not None:
        summary["shift_check"] = shift_check(rec, shifts)
    summary["loop"] = {"wall_s": round(secs, 2), "frames_per_s_incl_reading_and_scoring": round(len(idx) / secs, 3)}
    if net_times:
        summary["loop"] |= {"net_ms_per_frame_median": round(statistics.median(net_times), 3),
                            "net_ms_per_frame_mean": round(statistics.fmean(net_times), 3),
                            "what": "network_call per frame at native size, first frame left out (warm-up)"}
    return summary


def shift_check(rec, shifts: dict) -> dict:
    """Frame-order check for external outputs, per video, over consecutive frame pairs (t-1, t)."""
    own: dict[str, dict[int, float]] = {}
    for r in rec.rows:
        own.setdefault(r["video"], {})[int(r["frame"])] = float(r["psnr"])
    out = {"videos": {}, "all_ok": True,
           "what": "mean PSNR (dB) over consecutive frame pairs: each output against its own sharp frame "
                   "and against the sharp frame one step before (A) or after (B)"}
    for video, rows in shifts.items():
        if not rows:
            continue
        a_shift = statistics.fmean(r[1] for r in rows)
        a_own = statistics.fmean(own[video][r[0]] for r in rows)
        b_shift = statistics.fmean(r[2] for r in rows)
        b_own = statistics.fmean(own[video][r[0] - 1] for r in rows)
        ok = a_own > a_shift and b_own > b_shift
        out["videos"][video] = {"pairs": len(rows), "A_output_t_vs_own": a_own, "A_output_t_vs_sharp_t_minus_1": a_shift,
                                "B_output_t_minus_1_vs_own": b_own, "B_output_t_minus_1_vs_sharp_t": b_shift,
                                "ok": ok}
        out["all_ok"] = out["all_ok"] and ok
    return out


# Private visuals (never published: DVD frames show people)

PRIVATE_NOTE = ("PRIVATE. These images come from DVD and may show people. Never publish them, never "
                "commit them, never upload them. Only people-free frames may ever appear in a paper, "
                "after checking each one by eye.\n")


def error_map(img: np.ndarray, gt: np.ndarray, gain: float = 4.0) -> np.ndarray:
    """|img - gt| averaged over RGB, x gain, as a grey uint8 image (same scale for every panel)."""
    d = np.abs(img.astype(np.float32) - gt.astype(np.float32)).mean(axis=2) * gain
    g = np.clip(np.rint(d), 0, 255).astype(np.uint8)
    return np.repeat(g[..., None], 3, axis=2)


def write_visual(folder: Path, video: str, frame: int, blurry: np.ndarray, out: np.ndarray,
                 gt: np.ndarray, crop: int = 256) -> Path:
    """One PNG: row 1 blurry | output | sharp; row 2 their errors; row 3 a centre crop at full
    size.
    """
    from PIL import Image, ImageDraw
    folder.mkdir(parents=True, exist_ok=True)
    note = folder / "README_PRIVATE.txt"
    if not note.exists():
        note.write_text(PRIVATE_NOTE, "utf-8")
    h, w = gt.shape[:2]
    half = lambda a: np.asarray(Image.fromarray(a).resize((max(w // 2, 1), max(h // 2, 1)), Image.BILINEAR))  # noqa: E731
    blank = np.zeros_like(gt)
    rows = [[half(blurry), half(out), half(gt)],
            [half(error_map(blurry, gt)), half(error_map(out, gt)), half(blank)]]
    c = min(crop, h, w)
    top, left = (h - c) // 2, (w - c) // 2
    cut = lambda a: a[top:top + c, left:left + c]  # noqa: E731
    crow = [cut(blurry), cut(out), cut(gt)]
    cw = rows[0][0].shape[1]
    crow = [np.pad(a, ((0, 0), (0, max(cw - a.shape[1], 0)), (0, 0))) for a in crow]
    grid = np.concatenate([np.concatenate(r, axis=1) for r in rows] + [np.concatenate(crow, axis=1)[:, :3 * cw]], axis=0)
    im = Image.fromarray(grid)
    d = ImageDraw.Draw(im)
    for k, name in enumerate(["blurry", "output", "sharp", "|blurry-sharp| x4", "|output-sharp| x4", "",
                              "centre crop", "", ""]):
        if name:
            d.text((4 + (k % 3) * cw, 4 + (k // 3) * rows[0][0].shape[0]), name, fill=(255, 0, 0))
    p = folder / f"{video}_{frame:05d}.png"
    im.save(p)
    return p


def default_visual_frames(ds_videos) -> list[tuple[str, int]]:
    """The middle frame of every video."""
    return [(v.name, v.n // 2) for v in ds_videos]


def parse_visual_frames(spec: str) -> list[tuple[str, int]]:
    """'IMG_0030:50,IMG_0049:10' -> [(video, frame), ...]."""
    out = []
    for part in [p for p in spec.split(",") if p.strip()]:
        if ":" not in part:
            raise EvalError(f"visual frame {part!r} must be VIDEO:FRAME")
        v, f = part.rsplit(":", 1)
        out.append((v.strip(), int(f)))
    return out


def check_private_location(folder: Path, repo: Path = REPO_ROOT) -> None:
    """Visuals must never land inside the repo (they could be committed and published)."""
    try:
        Path(folder).resolve().relative_to(Path(repo).resolve())
    except ValueError:
        return
    raise EvalError(f"{folder} is inside the repo; private DVD images must stay in outputs_root outside it")


# One run

def warp_for_eval(cfg: dict, seed: int, split: str, selection_dir=None, counts_root: Path | None = None,
                  log=print, path=None):
    """Warping runs: the RAFT store, checked for every pair of ``split``, and the very store the
    run was trained with (<outputs>/flow_store.json written by train.py).
    """
    from utils.flow_store import StoreError, make_warp
    rec_path = run_dirs(cfg, seed)["outputs"] / "flow_store.json"
    if not rec_path.exists():
        raise EvalError(f"{rec_path} is missing: the run does not say which RAFT store it was trained with")
    trained = json.loads(rec_path.read_text("utf-8"))
    try:
        warp, info = make_warp(cfg, (split,), selection_dir, counts_root, path, log)
    except StoreError as e:
        raise EvalError(str(e)) from e
    if info["manifest_fingerprint"] != trained.get("manifest_fingerprint"):
        raise EvalError(f"the run was trained with the RAFT store {trained.get('path')} "
                        f"({str(trained.get('manifest_fingerprint'))[:12]}), the store now is {info['path']} "
                        f"({info['manifest_fingerprint'][:12]})")
    return warp, info


# Config sections that may differ between a run's training config and the config of
# the dataset it is scored on zero-shot: where the data are and which videos they are.
ZEROSHOT_FREE = ("paths", "data", "_meta")


def zeroshot_differences(train_cfg: dict, data_cfg: dict) -> list[str]:
    """Differences that forbid zero-shot scoring."""
    a = {k: v for k, v in train_cfg.items() if k not in ZEROSHOT_FREE}
    b = {k: v for k, v in data_cfg.items() if k not in ZEROSHOT_FREE}
    return config_differences(a, b)


def zeroshot_setup(cfg: dict, data_cfg: dict, split: str, selection_dir=None):
    """(eval config, CLIP record folder, record) for scoring a run trained on one dataset on
    another.
    """
    from utils.datasets import zeroshot_outputs_root
    if split != "test":
        raise EvalError("zero-shot scoring is for the test split only")
    diffs = zeroshot_differences(cfg, data_cfg)
    if diffs:
        raise EvalError("the data config is not the same experiment on another dataset; it differs in: "
                        + "; ".join(diffs[:10]))
    root = zeroshot_outputs_root(cfg, data_cfg)
    eval_cfg = copy.deepcopy(cfg)
    eval_cfg["data"] = copy.deepcopy(data_cfg["data"])
    eval_cfg["paths"] = {**copy.deepcopy(data_cfg["paths"]), "outputs_root": str(root)}
    if selection_dir is None and int(cfg["model"]["neighbours"]["top_k"]) > 0:
        from utils.neighbours import default_record_dir
        selection_dir = default_record_dir(data_cfg)     # the data dataset's own CLIP record
    rec = {"trained_on": cfg["data"]["dataset"], "scored_on": data_cfg["data"]["dataset"],
           "train_config": cfg["_meta"]["config_file"], "data_config": data_cfg["_meta"]["config_file"],
           "outputs_root": str(root), "selection_dir": str(selection_dir) if selection_dir else None}
    return eval_cfg, selection_dir, rec


def evaluate_run(cfg: dict, seed: int, split: str = "test", device: str = "auto", checkpoint: str = "best",
                 lpips: bool = True, max_frames: int | None = None, frames_per_video: int | None = None,
                 deterministic: bool = True, allow_dirty: bool = False, code_mode: str = CODE_MATCH,
                 visuals: str | None = None, bench: tuple[int, int] | None = None, bench_frame=BENCH_FRAME,
                 counts_root: Path | None = None, selection_dir=None, warp=None, num_workers: int = 0,
                 repo: Path = REPO_ROOT, log=print, data_cfg: dict | None = None) -> dict:
    """Check, score and time one trained run."""
    import torch

    from models.unet import build_model
    from utils import metrics as M
    from utils.compute import device_info, model_cost, pick_device
    from utils.seed import seed_everything

    from utils.datasets import resolve_counts_root

    require_no_todos(cfg)
    M.check_config(cfg)
    zeroshot = None
    eval_cfg = cfg
    if data_cfg is not None:
        eval_cfg, selection_dir, zeroshot = zeroshot_setup(cfg, data_cfg, split, selection_dir)
    counts_root = resolve_counts_root(eval_cfg, counts_root)
    tag = frame_limit_tag(max_frames, frames_per_video)
    if (tag or not lpips) and not str(cfg["experiment"]["name"]).startswith("smoke"):
        raise EvalError("frame limits and --no-lpips are for smoke tests only: they need an experiment "
                        "name starting with 'smoke', so a partial score never lands in a real run's folder")
    seed_rec = seed_everything(int(seed), bool(deterministic))
    device = pick_device(device)
    ck, ck_rec = check_checkpoint(cfg, seed, split, checkpoint, code_mode, allow_dirty, repo, map_location=device)
    model = build_model(cfg).to(device)
    model.load_state_dict(ck["model"])
    model.eval()

    out_dir = run_dirs(eval_cfg, seed)["outputs"] / "eval" / split_folder(split, tag)
    if checkpoint != "best":
        out_dir = out_dir.with_name(out_dir.name + f"_ckpt_{checkpoint}")
    check_private_location(out_dir, repo)
    if (out_dir / "summary.json").exists():
        old = json.loads((out_dir / "summary.json").read_text("utf-8"))
        if old.get("status") == "finished":
            log(f"replacing the earlier scores in {out_dir} (from {old.get('time_utc')})")

    store_rec = None
    if cfg["model"].get("use_warping") and warp is None:
        if zeroshot is None:
            warp, store_rec = warp_for_eval(cfg, seed, split, selection_dir, counts_root, log)
        else:
            # The other dataset's own store, checked for every test pair; by design not
            # the store the run was trained with (that one holds only its own dataset).
            from utils.flow_store import StoreError, make_warp
            try:
                warp, store_rec = make_warp(eval_cfg, (split,), selection_dir, counts_root, None, log)
            except StoreError as e:
                raise EvalError(str(e)) from e

    from dataloaders.dvd import DVDEvalDataset
    ds = DVDEvalDataset(eval_cfg, split, selection_dir=selection_dir, warp=warp, counts_root=counts_root)
    idx = frame_indices(ds, max_frames, frames_per_video)
    vis = None
    if visuals:
        vis = default_visual_frames(ds.videos) if visuals == "default" else parse_visual_frames(visuals)
        names = {v.name: v.n for v in ds.videos}
        for v, f in vis:
            if v not in names or not 0 <= f < names[v]:
                raise EvalError(f"visual frame {v}:{f} is not in the {split} split")
        scored = {(ds.videos[ds.items[i][0]].name, ds.items[i][1]) for i in idx}
        if visuals == "default":
            vis = [(v, f if (v, f) in scored else 0) for v, f in vis]   # smoke limits: first frame
        missing = [f"{v}:{f}" for v, f in vis if (v, f) not in scored]
        if missing:
            raise EvalError(f"visual frames {missing} are outside the frames being scored")
    del ds

    lp = make_lpips(device, lpips)
    where = f"{split} of {zeroshot['scored_on']} (zero-shot, trained on {zeroshot['trained_on']})" if zeroshot else split
    log(f"scoring {cfg['experiment']['name']} seed {seed} epoch {ck_rec['epoch']} on {where} "
        f"({len(idx)} frames) on {device}")
    summary = score_split(eval_cfg, split, model, device, out_dir, lp, idx, counts_root, selection_dir, warp,
                          num_workers, vis, log)
    s = summary["splits"][split]
    if bench is None:
        bench = (10, 50) if device.startswith("cuda") else (2, 5)
    speed = benchmark(model, device, bench_frame, *bench)
    h, w = BENCH_FRAME
    cost = model_cost("SimpleUNet", model, model, torch.zeros(1, model.in_channels, h, w, device=device),
                      role="restoration network")
    cost["frame"] = f"{w}x{h}"
    result = {**summary, "status": "finished", "time_utc": _utc(), "experiment": cfg["experiment"]["name"],
              "seed": int(seed), "frame_limit": tag or None, "checkpoint": ck_rec, "seed_record": seed_rec,
              "device": device_info(device), "benchmark": speed, "cost": cost,
              "protocol_version": cfg.get("protocol_version"), "raft_store": store_rec,
              "dataset": eval_cfg["data"]["dataset"], "zeroshot": zeroshot}
    if split == "val" and ck_rec.get("val_psnr_at_epoch") is not None:
        # validation inside training used the same code: the numbers should agree
        result["val_check"] = {
            "training_val_psnr": ck_rec["val_psnr_at_epoch"], "eval_val_psnr": s["psnr_mean_over_frames"],
            "difference_db": s["psnr_mean_over_frames"] - ck_rec["val_psnr_at_epoch"],
            "note": "equal when the same frames are scored (training's --max-val-frames N = eval --max-frames N)"}
    _write_json(out_dir / "summary.json", result)
    lp_txt = f", LPIPS {s['lpips_mean_over_frames']:.4f}" if s.get("lpips_mean_over_frames") is not None else ""
    log(f"{split}: PSNR {s['psnr_mean_over_frames']:.4f} dB, SSIM {s['ssim_mean_over_frames']:.4f}{lp_txt} "
        f"over {s['frames']} frames; U-Net {speed['ms_per_frame_median']} ms per {speed['frame']} frame "
        f"({speed['fps']} FPS) -> {out_dir}")
    return result


def score_identity(cfg: dict, split: str = "test", device: str = "auto", lpips: bool = True,
                   max_frames: int | None = None, frames_per_video: int | None = None,
                   counts_root: Path | None = None, num_workers: int = 0, log=print) -> dict:
    """The blurry input against the sharp frame (no model): <outputs_root>/identity/<split>/."""
    from utils import metrics as M
    from utils.compute import pick_device
    from utils.datasets import resolve_counts_root
    M.check_config(cfg)
    counts_root = resolve_counts_root(cfg, counts_root)
    tag = frame_limit_tag(max_frames, frames_per_video)
    if not lpips and not tag:
        raise EvalError("the full identity row includes LPIPS; --no-lpips is for smoke tests (with a frame limit)")
    device = pick_device(device)
    # The identity row uses only the reference frame, so neighbours are not needed.
    base = {**cfg, "model": {**cfg["model"], "neighbours": {**cfg["model"]["neighbours"], "mode": "none", "top_k": 0},
                             "use_warping": False, "use_gating": False}}
    from dataloaders.dvd import DVDEvalDataset
    ds = DVDEvalDataset(base, split, counts_root=counts_root)
    idx = frame_indices(ds, max_frames, frames_per_video)
    out_dir = Path(cfg["paths"]["outputs_root"]) / "identity" / split_folder(split, tag)
    log(f"scoring the blurry input on {split} ({len(idx)} frames) -> {out_dir}")
    summary = score_split(base, split, None, device, out_dir, make_lpips(device, lpips), idx, counts_root,
                          num_workers=num_workers, log=log)
    result = {**summary, "status": "finished", "time_utc": _utc(), "experiment": "identity (blurry input)",
              "frame_limit": tag or None, "protocol_version": cfg.get("protocol_version"),
              "dataset": cfg["data"]["dataset"]}
    _write_json(out_dir / "summary.json", result)
    s = summary["splits"][split]
    log(f"identity {split}: PSNR {s['psnr_mean_over_frames']:.4f} dB, SSIM {s['ssim_mean_over_frames']:.4f}")
    return result
