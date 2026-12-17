"""Train one config with one seed (GPU)."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils import checkpoint as C  # noqa: E402
from utils.config import load_config, require_no_todos, run_dirs, save_config  # noqa: E402

HISTORY_FIELDS = ["epoch", "lr", "train_l1", "train_batches", "train_samples", "train_s",
                  "train_samples_per_s", "val_psnr", "val_ssim", "val_frames", "val_s", "val_net_ms_per_frame",
                  "val_net_fps", "epoch_s", "ended_utc", "best"]
FLOP_FRAME = (720, 1280)  # FLOPs are reported per 1280x720 frame (most DVD videos)


class TrainError(RuntimeError):
    pass


def _epoch_generator(seed: int, epoch: int):
    """Shuffle order of one epoch: depends only on (seed, epoch), so resume repeats it."""
    import torch
    g = torch.Generator()
    g.manual_seed(int(np.random.SeedSequence([seed, epoch, 7]).generate_state(1, np.uint64)[0]))
    return g


def _write_json(path: Path, data) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1, default=str), "utf-8")
    tmp.replace(path)


class Trainer:
    def __init__(self, cfg: dict, seed: int, device: str = "auto", allow_dirty: bool = False,
                 counts_root: Path | None = None, selection_dir=None, warp=None,
                 max_train_batches: int | None = None, max_val_frames: int | None = None,
                 log=print):
        import torch
        from models.unet import build_model
        from utils import metrics as M
        from utils.compute import device_info, pick_device
        from utils.runlog import environment
        from utils.seed import seed_everything

        require_no_todos(cfg)
        M.check_config(cfg)
        if cfg["loss"]["name"] != "l1":
            raise TrainError(f"loss.name = {cfg['loss']['name']!r}; only l1 is implemented")
        tr = cfg["training"]
        if tr["optimizer"]["name"] != "adam" or tr["scheduler"]["name"] != "step":
            raise TrainError("only optimizer adam and scheduler step are implemented")
        if tr["clamp_output_in_loss"]:
            raise TrainError("training.clamp_output_in_loss must be false")
        if int(tr["checkpoint_every_epochs"]) != 1:
            raise TrainError("training.checkpoint_every_epochs must be 1 (last.pt is the resume point)")
        if cfg["data"]["final_train_split"] != "train":
            raise TrainError("training uses the 57-video train split with best-val checkpoint")

        self.cfg, self.seed, self.log = cfg, int(seed), log
        self.max_train_batches, self.max_val_frames = max_train_batches, max_val_frames
        self.dirs = run_dirs(cfg, self.seed)
        self.env = environment(REPO_ROOT)
        self.git = {"commit": self.env["git"]["commit"], "dirty": self.env["git"]["dirty"]}
        if self.git["dirty"] and not allow_dirty:
            raise TrainError("the repo has uncommitted changes, so the commit would not describe the "
                             "code that trains; commit first (or pass --allow-dirty for a debug run)")
        self.allow_dirty = allow_dirty
        self.fingerprint = C.config_fingerprint(cfg, self.seed)
        self.seed_record = seed_everything(self.seed, bool(cfg["deterministic"]))
        self.device = pick_device(device)
        self.device_info = device_info(self.device)
        self.amp = bool(tr["amp"])
        if self.amp and not self.device.startswith("cuda"):
            raise TrainError("training.amp needs a CUDA device")

        from dataloaders.dvd import DVDEvalDataset, DVDTrainDataset
        kw = dict(selection_dir=selection_dir, warp=warp, counts_root=counts_root)
        self.train_ds = DVDTrainDataset(cfg, "train", seed=self.seed, **kw)
        self.val_ds = DVDEvalDataset(cfg, "val", **kw)

        self.model = build_model(cfg).to(self.device)
        if self.model.in_channels != self.train_ds.in_channels:
            raise TrainError("model and dataset disagree on input channels")
        o = tr["optimizer"]
        self.opt = torch.optim.Adam(self.model.parameters(), lr=float(o["lr"]),
                                    betas=tuple(float(b) for b in o["betas"]),
                                    weight_decay=float(o["weight_decay"]))
        s = tr["scheduler"]
        self.sched = torch.optim.lr_scheduler.StepLR(self.opt, step_size=int(s["step_size"]),
                                                     gamma=float(s["gamma"]))
        self.epochs = int(tr["epochs"])
        self.start_epoch = 1
        self.best = {"epoch": None, "val_psnr": -math.inf, "val_ssim": None}
        self.history: list[dict] = []
        self.resumed_from = None
        self._prepare_folders(tr)

    # Folders, resume

    def _prepare_folders(self, tr: dict) -> None:
        ck_dir, out_dir = self.dirs["checkpoints"], self.dirs["outputs"]
        last = ck_dir / "last.pt"
        if last.exists():
            if not tr["resume"]:
                raise TrainError(f"{last} exists and training.resume is false; "
                                 "use a new experiment name or move the old run away")
            ck = C.load_checkpoint(last, map_location=self.device)
            C.check_resume(ck, self.fingerprint, self.git, last, allow_dirty=self.allow_dirty)
            self.model.load_state_dict(ck["model"])
            self.opt.load_state_dict(ck["optimizer"])
            self.sched.load_state_dict(ck["scheduler"])
            C.set_rng_state(ck["rng"])
            self.start_epoch = int(ck["epoch"]) + 1
            self.best = dict(ck["best"])
            self.history = list(ck["history"])
            self.resumed_from = {"path": str(last), "epoch": int(ck["epoch"])}
            self._repair_best(ck_dir, int(ck["epoch"]))
        else:
            self._interrupted_first_epoch(ck_dir, out_dir)   # moves a half-saved epoch 1 away
            stale = list(ck_dir.glob("*.pt")) if ck_dir.exists() else []
            done = out_dir / "history.csv"
            if stale or done.exists():
                raise TrainError(f"{ck_dir} or {out_dir} holds an earlier run without last.pt; "
                                 "move it away before starting a new run there")
        out_dir.mkdir(parents=True, exist_ok=True)
        ck_dir.mkdir(parents=True, exist_ok=True)

    def _interrupted_first_epoch(self, ck_dir: Path, out_dir: Path) -> bool:
        """True if the folder holds only what a stop DURING epoch 1's saves leaves behind."""
        if (out_dir / "history.csv").exists() or not ck_dir.exists():
            return False
        pts = sorted(p for p in ck_dir.glob("*.pt"))
        if not pts or {p.name for p in pts} - {"epoch_001.pt", "best.pt"}:
            return False
        for p in pts:
            try:
                ck = C.load_checkpoint(p)
                C.check_resume(ck, self.fingerprint, self.git, p, allow_dirty=self.allow_dirty)
            except C.CheckpointError:
                return False
            if int(ck["epoch"]) != 1:
                return False
        dest = ck_dir / f"interrupted_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
        dest.mkdir()
        for p in [*pts, *ck_dir.glob("*.pt.tmp")]:
            p.replace(dest / p.name)
        self.log(f"epoch 1 was stopped while saving; its files were moved to {dest} and "
                 "training starts again from epoch 1")
        return True

    def _repair_best(self, ck_dir: Path, last_epoch: int) -> None:
        """Make best.pt match the best epoch recorded in last.pt."""
        b = self.best.get("epoch")
        best = ck_dir / "best.pt"
        if b is None:
            return
        try:
            if C.load_checkpoint(best).get("epoch") == b:
                return
        except C.CheckpointError:
            pass
        src = ck_dir / ("last.pt" if b == last_epoch else f"epoch_{b:03d}.pt")
        ck = C.load_checkpoint(src)
        if int(ck["epoch"]) != b:
            raise TrainError(f"best.pt should hold epoch {b} but {src} holds epoch {ck['epoch']}; "
                             "the folder is inconsistent, look at it before training on")
        C.save_checkpoint(best, {k: v for k, v in ck.items() if k != "format"})
        self.log(f"best.pt did not hold the recorded best epoch {b} (a stop during saving); "
                 f"restored it from {src.name}")

    def _payload(self, epoch: int) -> dict:
        return {"epoch": epoch, "model": self.model.state_dict(), "optimizer": self.opt.state_dict(),
                "scheduler": self.sched.state_dict(), "scaler": None, "best": self.best,
                "history": self.history, "rng": C.rng_state(), "fingerprint": self.fingerprint,
                "git": self.git, "seed": self.seed, "config": self.cfg}

    # One epoch

    def _autocast(self):
        import contextlib

        import torch
        if self.amp:
            return torch.autocast("cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    def train_epoch(self, epoch: int) -> dict:
        import torch
        from torch.utils.data import DataLoader

        from utils.seed import seed_worker
        tr = self.cfg["training"]
        self.train_ds.set_epoch(epoch)
        loader = DataLoader(self.train_ds, batch_size=int(tr["batch_size"]), shuffle=True,
                            generator=_epoch_generator(self.seed, epoch), drop_last=False,
                            num_workers=int(tr["num_workers"]), worker_init_fn=seed_worker,
                            pin_memory=self.device.startswith("cuda"),
                            persistent_workers=False)
        self.model.train()
        lr = self.opt.param_groups[0]["lr"]
        total, n_samples, n_batches = 0.0, 0, 0
        t0 = time.perf_counter()
        for batch in loader:
            x = batch["input"].to(self.device, non_blocking=True)
            y = batch["target"].to(self.device, non_blocking=True)
            with self._autocast():
                out = self.model(x)
            loss = torch.nn.functional.l1_loss(out.float(), y)
            if not torch.isfinite(loss):
                raise TrainError(f"epoch {epoch} batch {n_batches}: loss is {loss.item()}; stopping "
                                 "(the last good checkpoint is untouched)")
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            self.opt.step()
            total += loss.item() * x.shape[0]
            n_samples += x.shape[0]
            n_batches += 1
            if self.max_train_batches and n_batches >= self.max_train_batches:
                break
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        secs = time.perf_counter() - t0
        self.sched.step()
        return {"lr": lr, "train_l1": total / max(n_samples, 1), "train_batches": n_batches,
                "train_samples": n_samples, "train_s": round(secs, 3),
                "train_samples_per_s": round(n_samples / secs, 3) if secs > 0 else None}

    def validate(self, out_dir: Path | None, identity: bool = False) -> dict:
        """Score val frames like the test. identity=True scores the blurry input itself."""
        import torch

        from dataloaders.dvd import eval_loader
        from utils import metrics as M
        from utils.padding import crop_back, pad_to_multiple
        self.model.eval()
        rec = M.MetricsRecorder()
        net_times: list[float] = []   # network forward only (incl. padding/crop), per frame
        sync = (lambda: torch.cuda.synchronize()) if self.device.startswith("cuda") else (lambda: None)
        t0 = time.perf_counter()
        workers = int(self.cfg["training"]["num_workers"])
        scorer = self._scorer()

        def add(done):
            for (video, frame, file), scores in done:
                rec.add("val", video, frame, file, scores)
        with torch.no_grad():
            for i, b in enumerate(eval_loader(self.val_ds, num_workers=workers)):
                if self.max_val_frames and i >= self.max_val_frames:
                    break
                x = b["input"].to(self.device)
                if identity:
                    pred = x[:, :3]
                else:
                    sync()
                    tn = time.perf_counter()
                    xp, size = pad_to_multiple(x, self.model.multiple)
                    with self._autocast():
                        pred = crop_back(self.model(xp), size).float()
                    sync()
                    net_times.append(time.perf_counter() - tn)
                p = pred[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy()
                g = b["target"][0].permute(1, 2, 0).numpy()
                add(scorer.submit((b["video"][0], int(b["frame"][0]), b["file"][0]), p, g))
        add(scorer.finish())
        secs = time.perf_counter() - t0
        s = M.summarise(rec.rows)["val"]["summary"]
        if out_dir is not None:
            rec.write(out_dir, {"identity": identity})
        out = {"val_psnr": s["psnr_mean_over_frames"], "val_ssim": s["ssim_mean_over_frames"],
               "val_frames": s["frames"], "val_s": round(secs, 3)}
        steady = net_times[1:]   # first frame = warm-up, left out
        if steady:
            ms = 1000 * float(np.mean(steady))
            out |= {"val_net_ms_per_frame": round(ms, 3), "val_net_fps": round(1000 / ms, 2)}
        return out

    def _scorer(self):
        """One pool of scoring processes for the whole run (started on first use)."""
        from utils import metrics as M
        if getattr(self, "_score_pool", None) is None:
            self._score_pool = M.ParallelScorer(int(self.cfg["evaluation"].get("scoring_processes", 0)))
        return self._score_pool

    def close(self) -> None:
        pool = getattr(self, "_score_pool", None)
        if pool is not None:
            pool.close()
            self._score_pool = None

    # Whole run

    def _write_history(self) -> None:
        out = self.dirs["outputs"]
        with open(out / "history.csv.tmp", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=HISTORY_FIELDS)
            w.writeheader()
            for r in self.history:
                w.writerow({k: r.get(k) for k in HISTORY_FIELDS})
        (out / "history.csv.tmp").replace(out / "history.csv")
        _write_json(out / "history.json", self.history)

    def _plot(self) -> None:
        """curves.png/.pdf in the outputs folder; a plotting problem never stops training."""
        try:
            from utils.plots import plot_run
            plot_run(self.dirs["outputs"], f"{self.cfg['experiment']['name']} seed {self.seed}")
        except Exception as e:  # noqa: BLE001
            self.log(f"WARNING: could not draw curves: {type(e).__name__}: {e}")

    def _status(self, status: str, **extra) -> None:
        _write_json(self.dirs["outputs"] / "status.json",
                    {"status": status, "epoch_done": self.history[-1]["epoch"] if self.history else 0,
                     "epochs": self.epochs, "best": self.best, "resumed_from": self.resumed_from,
                     "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **extra})

    def compute_cost(self) -> dict:
        from utils.compute import model_cost
        import torch
        h, w = FLOP_FRAME
        example = torch.zeros(1, self.model.in_channels, h, w, device=self.device)
        cost = model_cost("SimpleUNet", self.model, self.model, example, role="restoration network")
        cost["frame"] = f"{w}x{h}"
        return cost

    def run(self) -> dict:
        import torch
        from utils.compute import peak_memory
        out, ck_dir = self.dirs["outputs"], self.dirs["checkpoints"]
        save_config(self.cfg, out / "config.yaml")
        _write_json(out / "environment.json", {**self.env, "argv": sys.argv, "device": self.device_info,
                                               "fingerprint": self.fingerprint,
                                               "resumed_from": self.resumed_from})
        _write_json(out / "seed.json", self.seed_record)
        if self.device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        wall0 = time.perf_counter()
        cost = self.compute_cost()
        self.log(f"{self.cfg['experiment']['name']} seed {self.seed} on {self.device}: "
                 f"{cost['parameters']:,} parameters, {cost['gflops_per_frame']} GFLOPs per {cost['frame']} frame")
        if self.start_epoch == 1 and not (out / "val" / "identity" / "summary.json").exists():
            ident = self.validate(out / "val" / "identity", identity=True)
            self.log(f"identity (blurry input) val PSNR {ident['val_psnr']:.4f} dB, SSIM {ident['val_ssim']:.4f}")
        if self.resumed_from:
            self.log(f"resumed after epoch {self.resumed_from['epoch']} from {self.resumed_from['path']}")
        keep_all = bool(self.cfg["training"]["keep_every_epoch"])
        try:
            for epoch in range(self.start_epoch, self.epochs + 1):
                self._status("running", current_epoch=epoch)
                t_epoch = time.perf_counter()
                row = {"epoch": epoch, **self.train_epoch(epoch)}
                every = int(self.cfg["training"]["validate_every_epochs"])
                if epoch % every == 0 or epoch == self.epochs:
                    row.update(self.validate(out / "val" / f"epoch_{epoch:03d}"))
                    row["best"] = row["val_psnr"] > self.best["val_psnr"]  # tie keeps the earlier epoch
                    if row["best"]:
                        self.best = {"epoch": epoch, "val_psnr": row["val_psnr"], "val_ssim": row["val_ssim"]}
                else:
                    row["best"] = False
                # epoch_s also counts the checkpoint saves below (measured before
                # them, so the saved history holds it; saves take well under 1 s).
                row["epoch_s"] = round(time.perf_counter() - t_epoch, 3)
                row["ended_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                self.history.append(row)
                payload = self._payload(epoch)
                if keep_all:
                    C.save_checkpoint(ck_dir / f"epoch_{epoch:03d}.pt", payload)
                if row["best"]:
                    C.save_checkpoint(ck_dir / "best.pt", payload)
                C.save_checkpoint(ck_dir / "last.pt", payload)  # last: resume point, written last
                self._write_history()
                self._plot()
                self.log(f"epoch {epoch:3d}/{self.epochs} lr {row['lr']:.2e} train L1 {row['train_l1']:.5f} "
                         f"({row['train_samples_per_s']} samples/s) val PSNR {row.get('val_psnr', float('nan')):.4f} "
                         f"SSIM {row.get('val_ssim', float('nan')):.4f}, epoch {row['epoch_s']:.0f} s"
                         f"{'  best' if row['best'] else ''}")
        except BaseException as e:
            self._status("failed", error=f"{type(e).__name__}: {e}")
            raise
        finally:
            self.close()   # scoring processes are not needed after the last validation
        wall = time.perf_counter() - wall0
        tr_rows = [r for r in self.history if r.get("train_samples_per_s")]
        compute = {"device": self.device_info, "models": [cost],
                   "training": {"wall_s_this_session": round(wall, 1),
                                "train_s_total": round(sum(r["train_s"] for r in self.history), 1),
                                "val_s_total": round(sum(r.get("val_s") or 0 for r in self.history), 1),
                                "epoch_s_total": round(sum(r.get("epoch_s") or 0 for r in self.history), 1),
                                "epoch_s_median": float(np.median(ep)) if (ep := [r["epoch_s"] for r in self.history if r.get("epoch_s")]) else None,
                                "train_samples_per_s_median": float(np.median([r["train_samples_per_s"] for r in tr_rows])) if tr_rows else None,
                                "batch_size": int(self.cfg["training"]["batch_size"]),
                                "crop_size": int(self.cfg["training"]["crop_size"]),
                                "amp": self.amp},
                   **peak_memory(self.device)}
        val_rows = [r for r in self.history if r.get("val_s")]
        if val_rows:
            fr, secs = sum(r["val_frames"] for r in val_rows), sum(r["val_s"] for r in val_rows)
            compute["validation"] = {"frames": fr, "s": round(secs, 1),
                                     "frames_per_s_incl_reading_and_scoring": round(fr / secs, 3) if secs else None}
            nets = [r["val_net_ms_per_frame"] for r in val_rows if r.get("val_net_ms_per_frame")]
            if nets:
                ms = float(np.median(nets))
                compute["inference_full_frame"] = {
                    "what": "U-Net forward on one full val frame (native size, padded to a multiple of "
                            "2**down_levels), batch 1, device synchronised; first frame of each "
                            "validation left out (warm-up); median over epochs",
                    "ms_per_frame": round(ms, 3), "fps": round(1000 / ms, 2), "epochs": len(nets)}
        _write_json(out / "compute.json", compute)
        summary = {"experiment": self.cfg["experiment"]["name"], "seed": self.seed, "status": "finished",
                   "epochs": self.epochs, "best": self.best, "best_checkpoint": str(ck_dir / "best.pt"),
                   "fingerprint": self.fingerprint, "git": self.git, "parameters": cost["parameters"],
                   "device": self.device_info.get("gpu_name") or self.device,
                   "inference_fps_full_frame": (compute.get("inference_full_frame") or {}).get("fps"),
                   "peak_gpu_allocated_mib": compute.get("peak_gpu_allocated_mib"),
                   "wall_s_this_session": compute["training"]["wall_s_this_session"],
                   "gflops_per_1280x720_frame": cost["gflops_per_frame"], "resumed_from": self.resumed_from}
        _write_json(out / "summary.json", summary)
        self._status("finished")
        self.log(f"finished: best val PSNR {self.best['val_psnr']:.4f} dB at epoch {self.best['epoch']}")
        return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Train one LCMDeblurU config with one seed.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, required=True, help="one of final_seeds (42, 123, 2024) for reported runs")
    ap.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--allow-dirty", action="store_true", help="debug only: allow uncommitted code")
    ap.add_argument("--max-train-batches", type=int, default=None, help="smoke test only")
    ap.add_argument("--max-val-frames", type=int, default=None, help="smoke test only")
    a = ap.parse_args(argv)
    cfg = load_config(a.config, [*a.overrides, f"seed={a.seed}"])
    dirs = run_dirs(cfg, a.seed)
    dirs["outputs"].mkdir(parents=True, exist_ok=True)
    log_file = open(dirs["outputs"] / "train.log", "a", encoding="utf-8")

    def log(msg: str) -> None:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        print(line, flush=True)
        log_file.write(line + "\n")
        log_file.flush()

    if (a.max_train_batches or a.max_val_frames) and not str(cfg["experiment"]["name"]).startswith("smoke"):
        log("ERROR: smoke-test limits need an experiment name starting with 'smoke' "
            "(e.g. --set experiment.name=smoke_baseline), so they never land in a real run's folder")
        return 2
    from utils.runlock import RunLock, RunLocked
    try:
        lock = RunLock(dirs["outputs"]).acquire()
    except RunLocked as e:
        log(f"ERROR: {e}")
        return 3
    try:
        from utils.datasets import counts_root_for
        counts_root = counts_root_for(cfg)   # None for DVD; datasets/<name>/ otherwise
        warp = None
        if cfg["model"].get("use_warping"):
            from utils.flow_store import StoreError
            try:
                warp, _ = warp_from_store(cfg, dirs["outputs"], log, counts_root=counts_root)
            except StoreError as e:
                log(f"ERROR: {e}")
                return 4
        Trainer(cfg, a.seed, device=a.device, allow_dirty=a.allow_dirty, warp=warp, counts_root=counts_root,
                max_train_batches=a.max_train_batches, max_val_frames=a.max_val_frames, log=log).run()
    finally:
        lock.release()
    return 0


def warp_from_store(cfg: dict, out_dir: Path, log=print, selection_dir=None, counts_root: Path | None = None,
                    path=None):
    """Warping configs (B, C, C without gating) read the precomputed RAFT store
    (utils/flow_store.py).
    """
    from utils.flow_store import StoreError, make_warp
    warp, info = make_warp(cfg, ("train", "val"), selection_dir, counts_root, path, log)
    rec = out_dir / "flow_store.json"
    if rec.exists():
        old = json.loads(rec.read_text("utf-8"))
        if old.get("manifest_fingerprint") != info["manifest_fingerprint"]:
            raise StoreError(f"this run started with the RAFT store {old.get('path')} "
                             f"(fingerprint {str(old.get('manifest_fingerprint'))[:12]}), now "
                             f"{info['path']} ({info['manifest_fingerprint'][:12]}); a resumed run must use "
                             "the same store")
    else:
        out_dir.mkdir(parents=True, exist_ok=True)
        _write_json(rec, info)
    return warp, info


if __name__ == "__main__":
    raise SystemExit(main())
