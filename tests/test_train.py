"""train.py on a fake DVD folder (CPU, tiny frames): runs, checkpoints, resumes exactly."""

import json
import math

import pytest
import torch

import train as T
from tests.test_dvd_dataset import adjacent_control, fake_cfg, make_fake_dvd
from utils import checkpoint as C


@pytest.fixture
def fake(tmp_path):
    make_fake_dvd(tmp_path)
    return tmp_path


def cfg_for(root, config="baseline.yaml", extra=()):
    sets = [f"paths.checkpoints_root={root / 'ck'}", f"paths.outputs_root={root / 'out'}",
            "training.num_workers=0", "training.batch_size=2", "data.frame_source=files", *extra]
    return fake_cfg(root, config, sets)


def trainer(root, cfg, **kw):
    return T.Trainer(cfg, 42, device="cpu", allow_dirty=True, counts_root=root, log=lambda m: None, **kw)


def run(root, epochs, config="baseline.yaml", extra=()):
    cfg = cfg_for(root, config, [f"training.epochs={epochs}", *extra])
    return trainer(root, cfg).run(), cfg


def test_full_run_writes_everything(fake):
    summary, cfg = run(fake, 3)
    out, ck = fake / "out" / "baseline" / "seed42", fake / "ck" / "baseline" / "seed42"
    for f in ("curves.png", "curves.pdf", "config.yaml", "environment.json", "seed.json", "history.csv", "history.json",
              "compute.json", "summary.json", "status.json", "val/identity/per_frame.csv",
              "val/epoch_003/per_frame.csv"):
        assert (out / f).exists(), f
    for f in ("epoch_001.pt", "epoch_002.pt", "epoch_003.pt", "best.pt", "last.pt"):
        assert (ck / f).exists(), f
    hist = json.loads((out / "history.json").read_text())
    assert [h["epoch"] for h in hist] == [1, 2, 3]
    assert all(h["val_frames"] == 4 and h["train_samples"] == 15 for h in hist)
    best = max(hist, key=lambda h: (h["val_psnr"], -h["epoch"]))
    assert summary["best"]["epoch"] == best["epoch"]
    assert C.load_checkpoint(ck / "best.pt")["epoch"] == best["epoch"]
    assert json.loads((out / "status.json").read_text())["status"] == "finished"
    comp = json.loads((out / "compute.json").read_text())
    assert comp["models"][0]["parameters"] == 368_515 and comp["models"][0]["frame"] == "1280x720"
    assert comp["models"][0]["flops_per_frame"] > 0
    # every compute metric the paper needs is recorded
    assert comp["device"]["device"] == "cpu" and comp["training"]["wall_s_this_session"] > 0
    assert comp["training"]["train_samples_per_s_median"] > 0
    assert comp["inference_full_frame"]["fps"] > 0 and comp["inference_full_frame"]["epochs"] == 3
    assert comp["peak_process_rss_mib"] > 0
    assert all(h["val_net_fps"] > 0 for h in hist)
    assert summary["inference_fps_full_frame"] == comp["inference_full_frame"]["fps"]


def test_lr_schedule_halves_every_8_epochs(fake):
    cfg = cfg_for(fake, extra=["training.epochs=1"])
    t = trainer(fake, cfg)
    lrs = []
    for _ in range(20):
        lrs.append(t.opt.param_groups[0]["lr"])
        t.opt.step()
        t.sched.step()
    assert lrs[0] == pytest.approx(3e-4) and lrs[7] == pytest.approx(3e-4)
    assert lrs[8] == pytest.approx(1.5e-4) and lrs[16] == pytest.approx(7.5e-5)


def _weights(root, name="baseline"):
    return C.load_checkpoint(root / "ck" / name / "seed42" / "last.pt")["model"]


def test_resume_gives_identical_weights_to_an_uninterrupted_run(tmp_path, monkeypatch):
    a, b = tmp_path / "a", tmp_path / "b"
    for r in (a, b):
        r.mkdir()
        make_fake_dvd(r)
    run(a, 3)                                   # uninterrupted
    cfg = cfg_for(b, extra=["training.epochs=3"])
    t = trainer(b, cfg)
    real = t.train_epoch

    def stop_at_3(epoch):
        if epoch == 3:
            raise KeyboardInterrupt("simulated stop")
        return real(epoch)
    monkeypatch.setattr(t, "train_epoch", stop_at_3)
    with pytest.raises(KeyboardInterrupt):
        t.run()
    assert json.loads((b / "out" / "baseline" / "seed42" / "status.json").read_text())["status"] == "failed"
    # a resume with another config is refused ...
    with pytest.raises(C.CheckpointError, match="different config"):
        trainer(b, cfg_for(b, extra=["training.epochs=3", "training.optimizer.lr=1e-3"]))
    # ... the same config continues at epoch 3 and ends exactly where the uninterrupted run did
    t2 = trainer(b, cfg_for(b, extra=["training.epochs=3"]))
    assert t2.start_epoch == 3 and t2.resumed_from["epoch"] == 2
    t2.run()
    wa, wb = _weights(a), _weights(b)
    assert wa.keys() == wb.keys() and all(torch.equal(wa[k], wb[k]) for k in wa)
    ha = json.loads((a / "out" / "baseline" / "seed42" / "history.json").read_text())
    hb = json.loads((b / "out" / "baseline" / "seed42" / "history.json").read_text())
    for k in ("train_l1", "val_psnr", "val_ssim", "lr", "best"):
        assert [h[k] for h in ha] == [h[k] for h in hb], k


def test_existing_run_without_resume_is_refused(fake):
    run(fake, 1)
    with pytest.raises(T.TrainError, match="resume is false"):
        trainer(fake, cfg_for(fake, extra=["training.epochs=1", "training.resume=false"]))


def test_leftover_files_without_last_are_refused(fake):
    run(fake, 1)
    (fake / "ck" / "baseline" / "seed42" / "last.pt").unlink()
    with pytest.raises(T.TrainError, match="earlier run"):
        trainer(fake, cfg_for(fake, extra=["training.epochs=1"]))


def test_changed_commit_is_refused(fake):
    run(fake, 1)
    cfg = cfg_for(fake, extra=["training.epochs=1"])
    ck = C.load_checkpoint(fake / "ck" / "baseline" / "seed42" / "last.pt")
    with pytest.raises(C.CheckpointError, match="commit"):
        C.check_resume(ck, C.config_fingerprint(cfg, 42), {"commit": "other", "dirty": False}, fake, allow_dirty=True)


def test_dirty_repo_refused_without_flag(fake, monkeypatch):
    import utils.runlog as R
    real = R.environment
    monkeypatch.setattr(R, "environment", lambda root: {**real(root), "git": {"commit": "x", "dirty": True}})
    with pytest.raises(T.TrainError, match="uncommitted"):
        T.Trainer(cfg_for(fake), 42, device="cpu", allow_dirty=False, counts_root=fake, log=lambda m: None)


def test_keep_every_epoch_false_keeps_best_and_last_only(fake):
    run(fake, 2, extra=["training.keep_every_epoch=false"])
    names = sorted(p.name for p in (fake / "ck" / "baseline" / "seed42").glob("*.pt"))
    assert names == ["best.pt", "last.pt"]


def test_identity_row_scores_the_blurry_input(fake):
    run(fake, 1)
    s = json.loads((fake / "out" / "baseline" / "seed42" / "val" / "identity" / "summary.json").read_text())
    # fake sharp frames differ from blurry by +5 in R only: MSE = 25/3 -> PSNR = 10 log10(255^2 * 3 / 25)
    assert s["splits"]["val"]["psnr_mean_over_frames"] == pytest.approx(10 * math.log10(255 ** 2 * 3 / 25))


def test_adjacent_control_trains_with_nine_channels(fake):
    config, extra = adjacent_control()
    summary, _ = run(fake, 1, config, extra)
    assert summary["parameters"] == 371_971


def test_warping_configs_refuse_without_flow_stage(fake):
    with pytest.raises(Exception, match="warp"):
        trainer(fake, cfg_for(fake, "configB.yaml"))


def test_non_finite_loss_stops_and_marks_failed(fake, monkeypatch):
    cfg = cfg_for(fake, extra=["training.epochs=1"])
    t = trainer(fake, cfg)
    monkeypatch.setattr(t.model, "forward", lambda x: x[:, :3] * float("nan"))
    with pytest.raises(T.TrainError, match="loss is nan"):
        t.run()
    st = json.loads((fake / "out" / "baseline" / "seed42" / "status.json").read_text())
    assert st["status"] == "failed"
    assert not (fake / "ck" / "baseline" / "seed42" / "last.pt").exists()


def test_smoke_limits_need_smoke_name(fake, capsys):
    rc = T.main(["--config", "configs/baseline.yaml", "--seed", "42", "--max-train-batches", "1",
                 "--set", f"paths.outputs_root={fake / 'out'}", "--set", f"paths.checkpoints_root={fake / 'ck'}"])
    assert rc == 2


def test_overlay_plot_of_configs_and_seeds(tmp_path):
    from utils.plots import mean_std_by_epoch, plot_overlay, read_run
    import scripts.plot_runs as P
    root = tmp_path
    make_fake_dvd(root)
    for seed in (42, 123):
        cfg = cfg_for(root, extra=["training.epochs=2"])
        T.Trainer(cfg, seed, device="cpu", allow_dirty=True, counts_root=root, log=lambda m: None).run()
    runs = {"baseline": [read_run(root / "out" / "baseline" / f"seed{s}") for s in (42, 123)]}
    ep, m, s, n = mean_std_by_epoch([r["history"] for r in runs["baseline"]], "val_psnr")
    assert ep == [1, 2] and n == [2, 2]
    v = [r["history"][0]["val_psnr"] for r in runs["baseline"]]
    assert m[0] == pytest.approx(sum(v) / 2) and s[0] == pytest.approx(abs(v[0] - v[1]) / 2 ** 0.5)
    rc = P.main(["--experiments", "baseline", "missing_exp", "--seeds", "42", "123",
                 "--set", f"paths.outputs_root={root / 'out'}", "--out", str(root / "plots")])
    assert rc == 0
    for f in ("overlay_val_psnr.png", "overlay_val_ssim.pdf", "overlay_train_l1.png", "overlay_table.csv", "runs.json"):
        assert (root / "plots" / f).exists(), f
    assert len((root / "plots" / "overlay_table.csv").read_text().splitlines()) == 1 + 3 * 2


def test_history_records_epoch_times(fake):
    run(fake, 2)
    out = fake / "out" / "baseline" / "seed42"
    hist = json.loads((out / "history.json").read_text())
    for h in hist:
        assert h["epoch_s"] >= h["train_s"] + h["val_s"] - 1e-6
        assert h["ended_utc"].endswith("Z")
    assert "epoch_s" in (out / "history.csv").read_text().splitlines()[0]
    comp = json.loads((out / "compute.json").read_text())["training"]
    assert comp["epoch_s_total"] == pytest.approx(sum(h["epoch_s"] for h in hist), abs=0.2)


def test_stop_while_saving_epoch_1_restarts_cleanly(fake):
    """A credit stop after epoch_001.pt/best.pt but before last.pt and history.csv."""
    run(fake, 1)
    ck, out = fake / "ck" / "baseline" / "seed42", fake / "out" / "baseline" / "seed42"
    (ck / "last.pt").unlink()
    (out / "history.csv").unlink()
    (out / "history.json").unlink()
    logs = []
    t = T.Trainer(cfg_for(fake, extra=["training.epochs=1"]), 42, device="cpu", allow_dirty=True,
                  counts_root=fake, log=logs.append)
    assert t.start_epoch == 1 and t.resumed_from is None
    moved = list(ck.glob("interrupted_*/*.pt"))
    assert sorted(p.name for p in moved) == ["best.pt", "epoch_001.pt"]
    assert any("stopped while saving" in m for m in logs)
    t.run()
    assert C.load_checkpoint(ck / "last.pt")["epoch"] == 1


def test_leftover_epoch_1_of_another_config_is_still_refused(fake):
    run(fake, 1)
    ck, out = fake / "ck" / "baseline" / "seed42", fake / "out" / "baseline" / "seed42"
    (ck / "last.pt").unlink()
    (out / "history.csv").unlink()
    with pytest.raises(T.TrainError, match="earlier run"):
        trainer(fake, cfg_for(fake, extra=["training.epochs=1", "training.optimizer.lr=1e-3"]))
    assert (ck / "epoch_001.pt").exists()     # nothing moved


def test_resume_repairs_a_half_saved_best(fake):
    """A stop after best.pt of epoch k was written but before last.pt of epoch k."""
    run(fake, 2)
    ck = fake / "ck" / "baseline" / "seed42"
    last = C.load_checkpoint(ck / "last.pt")
    b = last["best"]["epoch"]
    other = C.load_checkpoint(ck / f"epoch_{3 - b:03d}.pt")      # the epoch that is NOT the best
    C.save_checkpoint(ck / "best.pt", {k: v for k, v in other.items() if k != "format"})
    logs = []
    T.Trainer(cfg_for(fake, extra=["training.epochs=2"]), 42, device="cpu", allow_dirty=True,
              counts_root=fake, log=logs.append)
    assert C.load_checkpoint(ck / "best.pt")["epoch"] == b
    assert any("restored it from" in m for m in logs)


def test_same_run_started_twice_stops_the_second(fake):
    from utils.runlock import RunLock
    args = ["--config", "configs/baseline.yaml", "--seed", "42", "--allow-dirty", "--device", "cpu",
            "--set", f"paths.outputs_root={fake / 'out'}", "--set", f"paths.checkpoints_root={fake / 'ck'}"]
    with RunLock(fake / "out" / "baseline" / "seed42"):
        assert T.main(args) == 3
    assert "already being trained" in (fake / "out" / "baseline" / "seed42" / "train.log").read_text()
