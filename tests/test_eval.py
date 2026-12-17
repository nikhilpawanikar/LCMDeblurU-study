"""eval.py / utils/evaluate.py / utils/results.py / figures on a fake DVD folder (CPU, tiny
frames).
"""

import json
import os
import math
import shutil
import stat
import subprocess
from pathlib import Path

import numpy as np
import pytest

import scripts.run_eval as RE
import utils.evaluate as E
from scripts.summarise_test import summarise
from tests.test_dvd_dataset import VIDEOS, frame_pixels
from tests.test_train import cfg_for, make_fake_dvd, trainer
from utils import checkpoint as C
from utils import metrics as M
from utils import results as R

BENCH = dict(bench=(1, 2), bench_frame=(32, 48))


@pytest.fixture(autouse=True)
def random_lpips(monkeypatch):
    monkeypatch.setattr(E, "make_lpips", lambda device, on: M.LPIPS(device, pretrained_backbone=False) if on else None)


@pytest.fixture
def fake(tmp_path):
    make_fake_dvd(tmp_path)
    return tmp_path


def trained(root, config="baseline.yaml", seed=42, epochs=2, extra=()):
    cfg = cfg_for(root, config, [f"training.epochs={epochs}", *extra])
    tr = trainer(root, cfg) if seed == 42 else _trainer_seed(root, cfg, seed)
    tr.run()
    return cfg


def _trainer_seed(root, cfg, seed):
    import train as T
    return T.Trainer(cfg, seed, device="cpu", allow_dirty=True, counts_root=root, log=lambda m: None)


def ev(root, cfg, seed=42, **kw):
    kw.setdefault("allow_dirty", True)
    return E.evaluate_run(cfg, seed, device="cpu", counts_root=root, log=lambda m: None, **BENCH, **kw)


def ident(root, cfg, **kw):
    return E.score_identity(cfg, "test", "cpu", counts_root=root, log=lambda m: None, **kw)


# One run

def test_scores_every_test_frame_and_writes_everything(fake):
    cfg = trained(fake)
    res = ev(fake, cfg)
    out = fake / "out" / "baseline" / "seed42" / "eval" / "test"
    for f in ("per_frame.csv", "per_video.csv", "frame_meta.csv", "summary.json"):
        assert (out / f).exists(), f
    rows = M.read_per_frame_csv(out / "per_frame.csv")
    assert [(r["video"], int(r["frame"])) for r in rows] == [("tstA", t) for t in range(VIDEOS["tstA"])]
    assert all(r["lpips"] != "" and r["psnr"] != "" and r["ssim"] != "" for r in rows)
    s = json.loads((out / "summary.json").read_text())
    assert s["status"] == "finished" and s["all_frames"] and s["frames_scored"] == 6
    assert s["checkpoint"]["checkpoint"] == "best" and s["checkpoint"]["epoch"] == s["checkpoint"]["best_epoch_from_history"]
    assert s["checkpoint"]["code"]["mode"] == "network_code"
    assert s["cost"]["parameters"] == 368_515 and s["cost"]["frame"] == "1280x720"
    assert s["benchmark"]["fps"] > 0 and s["benchmark"]["timed_calls"] == 2
    assert s["seed_record"]["deterministic"] is True
    assert s["splits"]["test"]["psnr_mean_over_frames"] == res["splits"]["test"]["psnr_mean_over_frames"]
    # the test result never touches the training folders
    assert not (fake / "out" / "baseline" / "seed42" / "val" / "summary.json").exists()


def test_scores_equal_an_independent_recomputation(fake):
    """Load best.pt by hand, run the net on each test frame, score with skimage-free numpy PSNR."""
    import torch

    from models.unet import build_model
    cfg = trained(fake)
    ev(fake, cfg)
    ck = torch.load(fake / "ck" / "baseline" / "seed42" / "best.pt", weights_only=False)
    net = build_model(cfg)
    net.load_state_dict(ck["model"])
    net.eval()
    rows = M.read_per_frame_csv(fake / "out" / "baseline" / "seed42" / "eval" / "test" / "per_frame.csv")
    vno = list(VIDEOS).index("tstA")
    for r in rows:
        t = int(r["frame"])
        b = frame_pixels(vno, t, False)
        g = frame_pixels(vno, t, True)
        x = torch.from_numpy(b.astype(np.float32) / 255).permute(2, 0, 1)[None]
        with torch.no_grad():
            y = net(x)[0].clamp(0, 1).permute(1, 2, 0).numpy()
        p = np.rint(y.astype(np.float64) * 255).astype(np.uint8)
        mse = np.mean((p.astype(np.float64) - g) ** 2)
        assert float(r["psnr"]) == pytest.approx(10 * math.log10(255 ** 2 / mse), abs=1e-9)


def test_val_scores_match_training_validation_exactly(fake):
    cfg = trained(fake)
    res = ev(fake, cfg, split="val")
    assert res["val_check"]["difference_db"] == 0.0
    assert (fake / "out" / "baseline" / "seed42" / "eval" / "val" / "per_frame.csv").exists()


def test_val_with_max_frames_matches_training_with_max_val_frames(fake):
    cfg = cfg_for(fake, "baseline.yaml", ["training.epochs=2", "experiment.name=smoke_b"])
    import train as T
    T.Trainer(cfg, 42, device="cpu", allow_dirty=True, counts_root=fake, max_val_frames=2, log=lambda m: None).run()
    res = ev(fake, cfg, split="val", max_frames=2)
    assert res["frames_scored"] == 2 and res["val_check"]["difference_db"] == 0.0
    assert (fake / "out" / "smoke_b" / "seed42" / "eval" / "val_first2").is_dir()


def test_test_split_only_with_best_checkpoint(fake):
    cfg = trained(fake)
    with pytest.raises(E.EvalError, match="best.pt only"):
        ev(fake, cfg, checkpoint="last")
    res = ev(fake, cfg, split="val", checkpoint="1")   # other epochs are fine on val
    assert res["checkpoint"]["epoch"] == 1
    assert (fake / "out" / "baseline" / "seed42" / "eval" / "val_ckpt_1").is_dir()


def test_unfinished_run_is_refused(fake, monkeypatch):
    cfg = cfg_for(fake, "baseline.yaml", ["training.epochs=3"])
    t = trainer(fake, cfg)
    real = t.train_epoch

    def stop(epoch):
        if epoch == 3:
            raise KeyboardInterrupt
        return real(epoch)
    monkeypatch.setattr(t, "train_epoch", stop)
    with pytest.raises(KeyboardInterrupt):
        t.run()
    with pytest.raises(E.EvalError, match="not finished"):
        ev(fake, cfg)


def test_other_config_is_refused_and_named(fake):
    trained(fake)
    other = cfg_for(fake, "baseline.yaml", ["training.epochs=2", "training.optimizer.lr=1e-3"])
    with pytest.raises(E.EvalError, match=r"training\.optimizer\.lr"):
        ev(fake, other)
    with pytest.raises(Exception):
        ev(fake, cfg_for(fake, "baseline.yaml", ["training.epochs=2"]), seed=123)  # no such run


def test_worker_count_may_differ(fake):
    trained(fake)
    ev(fake, cfg_for(fake, "baseline.yaml", ["training.epochs=2", "training.num_workers=3"]))


def test_best_pt_must_be_the_top_validation_epoch(fake):
    cfg = trained(fake, epochs=3)
    ck_dir = fake / "ck" / "baseline" / "seed42"
    best = C.load_checkpoint(ck_dir / "best.pt")["epoch"]
    other = next(e for e in (1, 2, 3) if e != best)
    shutil.copy(ck_dir / f"epoch_{other:03d}.pt", ck_dir / "best.pt")
    with pytest.raises(E.EvalError, match="highest validation PSNR"):
        ev(fake, cfg)


def test_best_epoch_rule_ties_keep_earlier():
    h = [{"epoch": 1, "val_psnr": 30.0}, {"epoch": 2, "val_psnr": 31.0}, {"epoch": 3, "val_psnr": 31.0},
         {"epoch": 4, "val_psnr": None}]
    assert E.best_epoch_from_history(h) == 2
    assert E.best_epoch_from_history([{"epoch": 1}]) is None


def test_smoke_limits_need_smoke_name(fake):
    cfg = trained(fake)
    for kw in ({"max_frames": 2}, {"frames_per_video": 1}, {"lpips": False}):
        with pytest.raises(E.EvalError, match="smoke"):
            ev(fake, cfg, **kw)
    with pytest.raises(E.EvalError, match="not both"):
        E.frame_limit_tag(2, 2)


def test_frames_per_video_takes_the_first_frames_of_every_video(fake):
    cfg = cfg_for(fake, "baseline.yaml", ["experiment.name=smoke_b"])
    from dataloaders.dvd import DVDEvalDataset
    ds = DVDEvalDataset(cfg, "val", counts_root=fake)
    assert E.frame_indices(ds, None, 2) == [0, 1]
    assert E.frame_indices(ds, 3, None) == [0, 1, 2]
    assert E.frame_indices(ds, None, None) == list(range(4))


def test_adjacent_control_records_its_neighbours(fake):
    cfg = trained(fake, "baseline.yaml", extra=["experiment.name=adjacent_control", "model.neighbours.mode=adjacent",
                                                "model.neighbours.top_k=2"])
    ev(fake, cfg)
    meta = M.read_per_frame_csv(fake / "out" / "adjacent_control" / "seed42" / "eval" / "test" / "frame_meta.csv")
    assert meta[0]["neighbours"] == "1 1" and meta[2]["neighbours"] == "1 3" and meta[-1]["neighbours"] == "4 4"
    assert all(float(m["net_ms"]) > 0 for m in meta)


def test_warping_configs_refuse_until_the_flow_stage_exists(fake):
    cfg = cfg_for(fake, "configB.yaml")
    with pytest.raises(Exception, match="warp"):
        E.score_split(cfg, "test", None, "cpu", fake / "x", counts_root=fake)


# Identity row

def test_identity_scores_the_blurry_input(fake):
    cfg = cfg_for(fake, "configA.yaml")   # neighbours are ignored for the identity row
    ident(fake, cfg)
    out = fake / "out" / "identity" / "test"
    rows = M.read_per_frame_csv(out / "per_frame.csv")
    vno = list(VIDEOS).index("tstA")
    for r in rows:
        t = int(r["frame"])
        assert float(r["psnr"]) == pytest.approx(M.psnr(frame_pixels(vno, t, False), frame_pixels(vno, t, True)))
    assert json.loads((out / "summary.json").read_text())["model"] is False
    with pytest.raises(E.EvalError, match="LPIPS"):
        ident(fake, cfg, lpips=False)


# Private visuals

def test_visuals_are_private_and_outside_the_repo(fake):
    cfg = trained(fake)
    ev(fake, cfg, visuals="default")
    vis = fake / "out" / "baseline" / "seed42" / "eval" / "test" / "PRIVATE_visuals"
    assert (vis / "README_PRIVATE.txt").exists() and (vis / "tstA_00003.png").exists()
    with pytest.raises(E.EvalError, match="not in the test split"):
        ev(fake, cfg, visuals="tstA:99")
    with pytest.raises(E.EvalError, match="inside the repo"):
        E.check_private_location(E.REPO_ROOT / "outputs" / "x")
    assert E.parse_visual_frames("a:1, b_c:20") == [("a", 1), ("b_c", 20)]
    smoke = cfg_for(fake, "baseline.yaml", ["training.epochs=2", "experiment.name=smoke_v"])
    trainer(fake, smoke).run()
    ev(fake, smoke, frames_per_video=2, visuals="default")   # middle frame not scored -> first frame
    assert (fake / "out" / "smoke_v" / "seed42" / "eval" / "test_first2pervideo" / "PRIVATE_visuals" /
            "tstA_00000.png").exists()
    with pytest.raises(E.EvalError, match="outside the frames"):
        ev(fake, smoke, frames_per_video=2, visuals="tstA:4")


def test_error_map_scale():
    a = np.zeros((2, 2, 3), np.uint8)
    b = np.full((2, 2, 3), 10, np.uint8)
    assert (E.error_map(a, b) == 40).all()


# Code check (tiny git repo)

def _git(repo, *args):
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "repo"
    (r / "models").mkdir(parents=True)
    (r / "scripts").mkdir()
    (r / "models" / "unet.py").write_text("a = 1\n")
    (r / "eval.py").write_text("x = 1\n")
    _git(r, "init", "-q")
    _git(r, "-c", "user.email=t@t", "-c", "user.name=t", "add", ".")
    _git(r, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "one")
    return r


def _commit(r, msg):
    _git(r, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qam", msg)


def _head(r):
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=r, capture_output=True, text=True).stdout.strip()


def test_code_check_allows_newer_eval_code_only(repo):
    trained_at = {"commit": _head(repo), "dirty": False}
    assert E.check_code(trained_at, repo)["changed_network_files"] == []
    (repo / "eval.py").write_text("x = 2\n")
    _commit(repo, "eval fix")
    assert E.check_code(trained_at, repo)["eval_commit"] != trained_at["commit"]
    with pytest.raises(E.EvalError, match="exact training commit|check out"):
        E.check_code(trained_at, repo, mode="exact_commit")
    (repo / "models" / "unet.py").write_text("a = 2\n")
    _commit(repo, "net change")
    with pytest.raises(E.EvalError, match="models/unet.py"):
        E.check_code(trained_at, repo)
    E.check_code(trained_at, repo, mode="config_only")


def test_code_check_refuses_dirty_and_unknown(repo):
    (repo / "models" / "unet.py").write_text("a = 3\n")
    with pytest.raises(E.EvalError, match="uncommitted"):
        E.check_code({"commit": _head(repo), "dirty": False}, repo)
    with pytest.raises(E.EvalError, match="uncommitted changes in network code"):
        E.check_code({"commit": _head(repo), "dirty": False}, repo, allow_dirty=True)
    with pytest.raises(E.EvalError, match="trained from uncommitted"):
        E.check_code({"commit": _head(repo), "dirty": True}, repo)
    with pytest.raises(E.EvalError, match="not in this repo"):
        E.check_code({"commit": "0" * 40, "dirty": False}, repo, allow_dirty=True)


# Tables across seeds and the figures

def _two_configs_two_seeds(fake):
    cfgs = {}
    for name, extra in (("baseline", []), ("adjacent_control", ["model.neighbours.mode=adjacent",
                                                                 "model.neighbours.top_k=2"])):
        for seed in (42, 123):
            cfg = trained(fake, seed=seed, extra=[f"experiment.name={name}", *extra])
            ev(fake, cfg, seed=seed)
            cfgs[name] = cfg
    ident(fake, cfgs["baseline"])
    return cfgs


def test_tables_mean_and_sample_std_over_seeds(fake):
    _two_configs_two_seeds(fake)
    out = fake / "res"
    res = summarise(fake / "out", ["baseline", "adjacent_control"], [42, 123], out)
    per_seed = [json.loads((fake / "out" / "baseline" / f"seed{s}" / "eval" / "test" / "summary.json").read_text())
                ["splits"]["test"]["psnr_mean_over_frames"] for s in (42, 123)]
    table = json.loads((out / "results.json").read_text())
    row = next(r for r in table["overall"] if r["experiment"] == "baseline")
    assert row["psnr"]["mean"] == pytest.approx(np.mean(per_seed))
    assert row["psnr"]["std"] == pytest.approx(np.std(per_seed, ddof=1))
    assert row["psnr"]["n"] == 2 and row["parameters"] == 368_515
    assert table["overall"][0]["experiment"] == "blurry input"
    md = (out / "results_table.md").read_text()
    assert "blurry input" in md and "±" in md and "tstA" in md
    for k in ("1_gain_per_video", "2_psnr_per_frame", "3_gain_vs_blur", "4_accuracy_vs_cost"):
        assert (out / f"{k}.png").exists() and (out / f"{k}.pdf").exists() and (out / f"{k}.csv").exists(), k
    assert "configB" in res["skipped"]["5_c_minus_b_by_distance"]
    comp = R.read_per_frame_csv(out / "paired_comparisons.csv")
    assert {(c["first"], c["second"]) for c in comp} == {("adjacent_control", "baseline")}
    assert "Paired comparisons" in md
    # per-video gain = video PSNR minus blurry-input PSNR
    pv = [r for r in R.read_per_frame_csv(out / "per_video.csv") if r["experiment"] == "baseline"][0]
    assert float(pv["psnr_gain_mean"]) == pytest.approx(float(pv["psnr_mean"]) - float(pv["blurry_psnr"]))


def test_missing_seed_is_refused_unless_partial(fake):
    cfg = trained(fake)
    ev(fake, cfg)
    ident(fake, cfg)
    with pytest.raises(R.ResultsError, match="baseline seed 123"):
        R.collect(fake / "out", ["baseline"], [42, 123])
    data = R.collect(fake / "out", ["baseline"], [42, 123], allow_partial=True)
    t = R.tables(data)
    assert t["overall"][1]["psnr"]["std"] is None
    assert "PARTIAL" in R.markdown(data, t)


def test_runs_on_other_frames_are_refused(fake):
    cfg = trained(fake)
    ev(fake, cfg)
    ident(fake, cfg)
    p = fake / "out" / "baseline" / "seed42" / "eval" / "test" / "per_frame.csv"
    lines = p.read_text().splitlines()
    p.write_text("\n".join(lines[:-1]) + "\n")
    with pytest.raises(R.ResultsError, match="other frames"):
        R.collect(fake / "out", ["baseline"], [42])
    with pytest.raises(R.ResultsError, match="blurry-input"):
        R.collect(fake / "nowhere", ["baseline"], [42])


def _synthetic(c_meta_by_seed):
    keys = [("v", t) for t in range(6)]
    ident_rows = [{"video": v, "frame": str(t), "psnr": "25.0"} for v, t in keys]

    def run(psnrs, meta=None):
        return {"rows": [{"video": v, "frame": str(t), "psnr": repr(p)} for (v, t), p in zip(keys, psnrs)],
                "meta": meta or [], "summary": {}, "folder": ""}
    b = {42: run([30.0] * 6), 123: run([30.0] * 6)}
    c = {s: run([30.0, 31.0, 30.5, 29.0, 30.0, 32.0], m) for s, m in c_meta_by_seed.items()}
    return {"identity": {"rows": ident_rows}, "runs": {"configB": b, "configC": c}}


def _meta(picks):
    return [{"video": "v", "frame": str(t), "neighbours": p} for t, p in enumerate(picks)]


def test_c_minus_b_by_pick_distance(tmp_path):
    picks = ["1 2", "0 2", "0 4", "1 7", "3 5", "4 3"]   # largest |offset|: 2, 1, 2, 4, 1, 2
    data = _synthetic({42: _meta(picks), 123: _meta(picks)})
    rows, reason = R.c_minus_b(data, "configB", "configC")
    assert reason is None
    assert [r["pick_distance"] for r in rows] == [2, 1, 2, 4, 1, 2]
    assert [r["c_minus_b_db"] for r in rows] == [0.0, 1.0, 0.5, -1.0, 0.0, 2.0]
    from utils import eval_plots as P
    paths = P.c_minus_b_by_distance(rows, "configB", "configC", tmp_path)
    table = R.read_per_frame_csv(tmp_path / "5_c_minus_b_by_distance.csv")
    assert [(t["pick_distance"], int(t["frames"])) for t in table] == [("1 (= t±1)", 2), ("2", 3), ("4-5", 1)]
    assert float(table[1]["mean_c_minus_b_db"]) == pytest.approx(2.5 / 3)
    assert all(p.exists() for p in paths)


def test_c_minus_b_skips_cleanly(tmp_path):
    picks = ["1 2"] * 6
    data = _synthetic({42: _meta(picks), 123: _meta(["1 3"] * 6)})
    rows, reason = R.c_minus_b(data, "configB", "configC")
    assert rows is None and "different neighbours" in reason
    data["runs"].pop("configB")
    assert "configB" in R.c_minus_b(data, "configB", "configC")[1]


def test_colours_follow_the_experiment_not_its_position():
    from utils import eval_plots as P
    a = P.colours(["baseline", "configC"])
    b = P.colours(["configC", "configA", "baseline", "mystery"])
    assert a["configC"] == b["configC"] and a["baseline"] == b["baseline"]
    assert len(set(b.values())) == 4


# Logged runner

def _stub_python(tmp_path):
    p = tmp_path / "fakepython"
    p.write_text("#!/bin/sh\necho \"$@\" >> " + str(tmp_path / "calls.txt") + "\nexit 0\n")
    p.chmod(p.stat().st_mode | stat.S_IEXEC)
    return str(p)


def test_runner_scores_runs_one_after_another_then_summarises(tmp_path):
    py = _stub_python(tmp_path)
    rc = RE.main(["--configs", "configs/baseline.yaml", "configs/configA.yaml", "--seeds", "42", "123",
                  "--set", f"paths.outputs_root={tmp_path / 'out'}", "--allow-dirty", "--skip-tests"], python=py)
    calls = (tmp_path / "calls.txt").read_text().splitlines()
    assert calls[0].startswith("eval.py --config configs/baseline.yaml --identity")
    assert [c.split("--seed ")[1].split()[0] for c in calls[1:5]] == ["42", "123", "42", "123"]
    assert "configs/configA.yaml" in calls[3] and all("--allow-dirty" in c for c in calls[1:5])
    assert calls[5].startswith("scripts/summarise_test.py") and "--experiments baseline configA" in calls[5]
    assert rc == 0


def test_runner_skips_identity_when_already_scored(tmp_path):
    d = tmp_path / "out" / "identity" / "test_first3"
    d.mkdir(parents=True)
    (d / "summary.json").write_text(json.dumps({"status": "finished"}))
    py = _stub_python(tmp_path)
    RE.main(["--configs", "configs/baseline.yaml", "--seeds", "42", "--max-frames", "3", "--no-lpips",
             "--set", f"paths.outputs_root={tmp_path / 'out'}", "--set", "experiment.name=smoke_baseline",
             "--allow-dirty", "--skip-tests"], python=py)
    calls = (tmp_path / "calls.txt").read_text().splitlines()
    assert not any("--identity" in c for c in calls)
    assert "--max-frames 3" in calls[0] and "--no-lpips" in calls[0]
    assert "--max-frames 3" in calls[1] and "--no-lpips" not in calls[1] and "--split test" in calls[1]


def _scored(root, name, seed, folder="test", mtime=None):
    d = root / name / f"seed{seed}" / "eval" / folder
    d.mkdir(parents=True)
    (d / "summary.json").write_text(json.dumps({"status": "finished"}))
    if mtime is not None:
        os.utime(d / "summary.json", (mtime, mtime))


def test_runner_skip_scored_skips_finished_runs_only(tmp_path):
    out, ck = tmp_path / "out", tmp_path / "ck"
    _scored(out, "baseline", 42)                      # finished, no best.pt to compare: skipped
    _scored(out, "baseline", 123, mtime=1000)         # older than its best.pt: scored again
    best = ck / "baseline" / "seed123" / "best.pt"
    best.parent.mkdir(parents=True)
    best.write_text("x")
    d = out / "configA" / "seed42" / "eval" / "test"   # unfinished: scored
    d.mkdir(parents=True)
    (d / "summary.json").write_text(json.dumps({"status": "running"}))
    py = _stub_python(tmp_path)
    RE.main(["--configs", "configs/baseline.yaml", "configs/configA.yaml", "--seeds", "42", "123",
             "--set", f"paths.outputs_root={out}", "--set", f"paths.checkpoints_root={ck}",
             "--allow-dirty", "--skip-tests", "--skip-scored"], python=py)
    calls = (tmp_path / "calls.txt").read_text().splitlines()
    runs = [(c.split("--config ")[1].split()[0], c.split("--seed ")[1].split()[0])
            for c in calls if c.startswith("eval.py") and "--identity" not in c]
    assert runs == [("configs/baseline.yaml", "123"), ("configs/configA.yaml", "42"),
                    ("configs/configA.yaml", "123")]
    assert calls[-1].startswith("scripts/summarise_test.py") and "--seeds 42 123" in calls[-1]


def test_runner_without_skip_scored_scores_everything(tmp_path):
    out = tmp_path / "out"
    _scored(out, "baseline", 42)
    py = _stub_python(tmp_path)
    RE.main(["--configs", "configs/baseline.yaml", "--seeds", "42", "--set", f"paths.outputs_root={out}",
             "--allow-dirty", "--skip-tests"], python=py)
    calls = (tmp_path / "calls.txt").read_text().splitlines()
    assert any(c.startswith("eval.py") and "--seed 42" in c for c in calls)


def test_runner_val_split(tmp_path):
    py = _stub_python(tmp_path)
    RE.main(["--configs", "configs/baseline.yaml", "--seeds", "42", "--split", "val",
             "--set", f"paths.outputs_root={tmp_path / 'out'}", "--allow-dirty", "--skip-tests"], python=py)
    calls = (tmp_path / "calls.txt").read_text().splitlines()
    assert "--identity" in calls[0] and "--split val" in calls[0]
    assert "--split val" in calls[1] and "--split val" in calls[2]


# Paired comparisons (utils/stats.py)

def test_paired_stats_by_hand():
    from scipy import stats as st

    from utils import stats as S
    x = [30.0, 31.0, 29.5, 28.0, 32.0]
    y = [29.0, 30.5, 29.7, 27.0, 31.0]
    r = S.paired(x, y)
    d = np.subtract(x, y)
    assert r["mean_diff"] == pytest.approx(d.mean())
    assert r["cohens_dz"] == pytest.approx(d.mean() / d.std(ddof=1))
    assert r["p_ttest"] == pytest.approx(st.ttest_1samp(d, 0).pvalue)
    half = st.t.ppf(0.975, 4) * d.std(ddof=1) / np.sqrt(5)
    assert (r["ci95_low"], r["ci95_high"]) == pytest.approx((d.mean() - half, d.mean() + half))
    assert r["favour_first"] == 4 and r["n"] == 5
    assert S.paired([1.0, 2.0], [2.0, 3.0], lower_is_better=True)["favour_first"] == 2


def test_holm_adjustment():
    from utils import stats as S
    adj = S.holm([0.01, 0.04, None, 0.03])
    assert adj[0] == pytest.approx(0.03) and adj[3] == pytest.approx(0.06) and adj[1] == pytest.approx(0.06)
    assert adj[2] is None


def test_compare_uses_videos_and_fixed_pairs_only():
    from utils import stats as S
    pv = []
    for e, off in (("baseline", 0.0), ("configA", 0.5), ("other", 9.0)):
        for i in range(10):
            pv.append({"experiment": e, "video": f"v{i}", "psnr_mean": 25 + i + off + 0.01 * (i % 3),
                       "ssim_mean": 0.8, "lpips_mean": 0.2})
    rows = S.compare(pv)
    assert {(r["first"], r["second"]) for r in rows} == {("configA", "baseline")}
    r = next(r for r in rows if r["metric"] == "psnr")
    assert r["n"] == 10 and r["favour_first"] == 10 and r["unit"].startswith("test video")
    assert next(r for r in rows if r["metric"] == "ssim")["p_ttest"] is None   # no variation: no test
    assert "Cohen's d_z" in S.markdown(rows)


def test_fixed_pairs_include_the_adjacent_control_comparisons():
    from utils.stats import DEFAULT_PAIRS
    assert ("configA", "adjacent_control") in DEFAULT_PAIRS
    assert ("configB", "adjacent_control") in DEFAULT_PAIRS
    assert len(DEFAULT_PAIRS) == len(set(DEFAULT_PAIRS)) == 10
    assert all(a != b for a, b in DEFAULT_PAIRS)


def test_pick_offset_histogram(tmp_path):
    from utils import eval_plots as P
    picks = ["1 2", "0 2", "0 4", "1 7", "3 5", "4 3"]   # frames 0..5
    data = _synthetic({42: _meta(picks), 123: _meta(picks)})
    rows, src = R.pick_offsets(data)
    assert src == "configC"
    assert sorted(r["offset"] for r in rows) == sorted([1, 2, -1, 1, -2, 2, -2, 4, -1, 1, -1, -2])
    P.pick_offset_histogram(rows, src, tmp_path)
    table = R.read_per_frame_csv(tmp_path / "6_pick_offsets.csv")
    assert {int(t["offset"]): int(t["picks"]) for t in table}[1] == 3
    assert (tmp_path / "6_pick_offsets.png").exists()
    data["runs"].pop("configC")
    assert R.pick_offsets(data)[0] is None


def test_preprocess_cost_file():
    import json
    from pathlib import Path
    cost = json.loads((Path(__file__).resolve().parents[1] / "configs" / "preprocess_cost.json").read_text())
    assert cost["configC"]["gflops"] == pytest.approx(cost["configA"]["gflops"] + cost["configB"]["gflops"])
    assert cost["configC_no_gating"]["gflops"] == pytest.approx(cost["configA"]["gflops"] + cost["configB"]["gflops"] / 2)
    assert cost["baseline"]["gflops"] == cost["adjacent_control"]["gflops"] == 0
