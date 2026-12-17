"""GoPro as the second dataset: configs, split files, frame counts, the folder layout
(scripts/prepare_gopro.py) and zero-shot scoring of DVD-trained runs (eval.py --data-config).
"""

import random
from pathlib import Path

import pytest

import scripts.prepare_gopro as P
from utils.config import REPO_ROOT, ConfigError, load_config, read_split
from utils.datasets import DATASETS, counts_root_for, resolve_counts_root, zeroshot_outputs_root

NAMES = ["baseline", "adjacent_control", "configA", "configB", "configC", "configC_no_gating"]
DVD_FILE = {n: f"configs/{n}.yaml" for n in NAMES}
DVD_FILE["configC_no_gating"] = "configs/configC_no_gating.yaml"
GOPRO_FILE = {n: f"configs/gopro/{n}.yaml" for n in NAMES}

# Official GoPro split: 22 / 2,103 train, 11 / 1,111 test.
TRAIN_SEQS, TRAIN_FRAMES, TEST_SEQS, TEST_FRAMES = 22, 2103, 11, 1111
VAL = ["GOPR0372_07_01", "GOPR0384_11_04"]


def counts(split):
    p = REPO_ROOT / "splits" / f"gopro_counts_{split}.txt"
    out = {}
    for line in p.read_text("utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            name, n_in, n_gt = line.split()
            out[name] = (int(n_in), int(n_gt))
    return out


# configs

@pytest.mark.parametrize("name", NAMES)
def test_gopro_config_is_its_dvd_twin_on_other_data(name):
    import utils.evaluate as E
    dvd, gp = load_config(REPO_ROOT / DVD_FILE[name]), load_config(REPO_ROOT / GOPRO_FILE[name])
    assert gp["experiment"]["name"] == dvd["experiment"]["name"] == name
    assert gp["data"]["dataset"] == "gopro" and dvd["data"]["dataset"] == "dvd"
    # model, preprocessing, training, loss, evaluation, protocol: all equal
    assert E.zeroshot_differences(dvd, gp) == []


@pytest.mark.parametrize("name", NAMES)
def test_gopro_config_changes_only_where_the_data_are(name):
    from utils.evaluate import config_differences
    dvd, gp = load_config(REPO_ROOT / DVD_FILE[name]), load_config(REPO_ROOT / GOPRO_FILE[name])
    allowed_data = {"dataset", "blurry_subdir", "sharp_subdir", "splits", "expected_videos", "expected_frames"}
    changed = {d.split(":")[0].strip() for d in config_differences(dvd["data"], gp["data"])}
    assert all(c.split(".")[0] in allowed_data for c in changed), changed
    allowed_paths = {"dvd_root", "dvd_frames_lmdb", "checkpoints_root", "outputs_root"}
    changed = {d.split(":")[0].strip() for d in config_differences(dvd["paths"], gp["paths"])}
    assert all(c.split(".")[0] in allowed_paths for c in changed), changed
    # nothing of GoPro lands in a DVD folder
    for key in ("outputs_root", "checkpoints_root", "dvd_frames_lmdb"):
        assert gp["paths"][key] != dvd["paths"][key]
    assert gp["data"]["blurry_subdir"] == "blur" and gp["data"]["sharp_subdir"] == "sharp"


def test_every_dvd_config_has_a_gopro_twin():
    for name in NAMES:
        assert (REPO_ROOT / GOPRO_FILE[name]).exists(), name


# split files and frame counts

def test_counts_match_the_official_dataset():
    tr, te = counts("train"), counts("test")
    assert len(tr) == TRAIN_SEQS and sum(n for n, _ in tr.values()) == TRAIN_FRAMES
    assert len(te) == TEST_SEQS and sum(n for n, _ in te.values()) == TEST_FRAMES
    assert all(a == b for a, b in [*tr.values(), *te.values()])     # blur and sharp counts agree
    assert not set(tr) & set(te)


def test_split_files_agree_with_counts_and_config():
    cfg = load_config(REPO_ROOT / GOPRO_FILE["baseline"])
    tr, te = counts("train"), counts("test")
    sp = {s: read_split(REPO_ROOT / cfg["data"]["splits"][s]) for s in ("train", "val", "test", "train_full")}
    assert sorted(sp["train_full"]) == sorted(tr)
    assert sorted(sp["test"]) == sorted(te)
    assert sorted(sp["train"] + sp["val"]) == sorted(sp["train_full"]) and not set(sp["train"]) & set(sp["val"])
    for s, names in sp.items():
        table = te if s == "test" else tr
        assert len(names) == cfg["data"]["expected_videos"][s], s
        assert sum(table[n][0] for n in names) == cfg["data"]["expected_frames"][s], s


def test_validation_sequences_follow_the_dvd_rule():
    """Same rule as DVD Random(2024).shuffle of the sorted official
    training list, the first ones held out for validation.
    """
    full = sorted(counts("train"))
    r = list(full)
    random.Random(2024).shuffle(r)
    assert sorted(r[:2]) == VAL
    cfg = load_config(REPO_ROOT / GOPRO_FILE["baseline"])
    assert sorted(read_split(REPO_ROOT / cfg["data"]["splits"]["val"])) == VAL


def test_counts_root_per_dataset(tmp_path):
    dvd, gp = load_config(REPO_ROOT / DVD_FILE["baseline"]), load_config(REPO_ROOT / GOPRO_FILE["baseline"])
    assert counts_root_for(dvd) is None
    assert counts_root_for(gp) is None
    assert resolve_counts_root(gp, tmp_path) == tmp_path          # an explicit root wins
    assert set(DATASETS) == {"dvd", "gopro"}
    bad = {"data": {"dataset": "bsd"}}
    with pytest.raises(ConfigError):
        counts_root_for(bad)


def test_zeroshot_outputs_root():
    dvd, gp = load_config(REPO_ROOT / DVD_FILE["configB"]), load_config(REPO_ROOT / GOPRO_FILE["configB"])
    assert zeroshot_outputs_root(dvd, gp) == Path(gp["paths"]["outputs_root"]) / "zeroshot_dvd"
    with pytest.raises(ConfigError):
        zeroshot_outputs_root(gp, gp)


# scripts/prepare_gopro.py on a fake GOPRO_Large tree

def fake_gopro(root: Path, seqs_train, seqs_test, n=3):
    for folder, seqs in (("train", seqs_train), ("test", seqs_test)):
        for s in seqs:
            for sub in ("blur", "blur_gamma", "sharp"):
                d = root / folder / s / sub
                d.mkdir(parents=True)
                for t in range(n):
                    (d / f"{47 + t:06d}.png").write_bytes(b"")


def small_cfg(root: Path, tr, va, te):
    sp = root / "splits"
    sp.mkdir(exist_ok=True)
    for name, seqs in (("train", tr), ("val", va), ("test", te), ("train_full", tr + va)):
        (sp / f"{name}.txt").write_text("\n".join(seqs) + "\n")
    return {"data": {"dataset": "gopro", "splits": {s: str(sp / f"{s}.txt") for s in
                                                    ("train", "val", "test", "train_full")}},
            "paths": {"dvd_root": str(root / "videos")}}


def test_prepare_makes_relative_links_and_is_repeatable(tmp_path):
    fake_gopro(tmp_path, ["a", "b", "c"], ["x"])
    cfg = small_cfg(tmp_path, ["a", "b"], ["c"], ["x"])
    want = P.plan_links(cfg, tmp_path)
    assert want["x"] == tmp_path / "test" / "x" and want["c"] == tmp_path / "train" / "c"
    r1 = P.make_links(tmp_path / "videos", want, False, log=lambda m: None)
    assert sorted(r1["made"]) == ["a", "b", "c", "x"]
    link = tmp_path / "videos" / "x"
    assert link.is_symlink() and str(link.readlink()) == "../test/x"
    assert sorted(p.name for p in (link / "blur").iterdir()) == ["000047.png", "000048.png", "000049.png"]
    r2 = P.make_links(tmp_path / "videos", want, True, log=lambda m: None)    # check-only: all correct
    assert r2["made"] == [] and len(r2["already_correct"]) == 4


def test_prepare_refuses_unlisted_missing_and_wrong(tmp_path):
    fake_gopro(tmp_path, ["a", "b", "extra"], ["x"])
    with pytest.raises(P.PrepareError, match="no split file lists"):
        P.plan_links(small_cfg(tmp_path, ["a"], ["b"], ["x"]), tmp_path)
    with pytest.raises(P.PrepareError, match="not found"):
        P.plan_links(small_cfg(tmp_path, ["a", "b", "extra", "gone"], [], ["x"]), tmp_path)
    with pytest.raises(P.PrepareError, match="both"):
        P.plan_links(small_cfg(tmp_path, ["a", "b", "extra", "x"], [], ["x"]), tmp_path)
    cfg = small_cfg(tmp_path, ["a", "b", "extra"], [], ["x"])
    want = P.plan_links(cfg, tmp_path)
    (tmp_path / "videos").mkdir()
    (tmp_path / "videos" / "a").symlink_to("../test/x")          # a wrong link is never replaced
    with pytest.raises(P.PrepareError, match="expected a link"):
        P.make_links(tmp_path / "videos", want, False, log=lambda m: None)
    assert str((tmp_path / "videos" / "a").readlink()) == "../test/x"


def test_prepare_check_only_changes_nothing(tmp_path):
    fake_gopro(tmp_path, ["a"], ["x"])
    want = P.plan_links(small_cfg(tmp_path, ["a"], [], ["x"]), tmp_path)
    with pytest.raises(P.PrepareError):
        P.make_links(tmp_path / "videos", want, True, log=lambda m: None)
    assert not (tmp_path / "videos").exists()


def test_prepare_refuses_a_dvd_config(capsys):
    assert P.main(["--config", "configs/baseline.yaml", "--check-only"]) == 2


# zero-shot scoring (torch; fake DVD frames stand in for the other dataset)

def _zs_setup(tmp_path, config="baseline.yaml"):
    pytest.importorskip("torch")
    from tests.test_eval import trained
    from tests.test_train import cfg_for, make_fake_dvd
    make_fake_dvd(tmp_path)
    for s in ("train", "test"):   # the same fake videos stand in for GoPro
        (tmp_path / "splits" / f"gopro_counts_{s}.txt").write_text(
            (tmp_path / "splits" / f"dvd_counts_{s}.txt").read_text())
    cfg = trained(tmp_path, config)
    # trained() sets training.epochs=2; the data config must be the same experiment
    data_cfg = cfg_for(tmp_path, config, ["training.epochs=2", "data.dataset=gopro",
                                          f"paths.outputs_root={tmp_path / 'gout'}",
                                          f"paths.checkpoints_root={tmp_path / 'gck'}"])
    return cfg, data_cfg


def test_zeroshot_scores_land_in_their_own_folder_and_match(tmp_path):
    pytest.importorskip("torch")
    from tests.test_eval import ev
    cfg, data_cfg = _zs_setup(tmp_path)
    normal = ev(tmp_path, cfg)
    zs = ev(tmp_path, cfg, data_cfg=data_cfg)
    out = tmp_path / "gout" / "zeroshot_dvd" / "baseline" / "seed42" / "eval" / "test"
    assert (out / "summary.json").exists() and (out / "per_frame.csv").exists()
    # same frames here, so the same scores: the zero-shot path changes where, not how
    assert zs["splits"]["test"]["psnr_mean_over_frames"] == normal["splits"]["test"]["psnr_mean_over_frames"]
    assert zs["dataset"] == "gopro" and normal["dataset"] == "dvd"
    assert zs["zeroshot"]["trained_on"] == "dvd" and zs["zeroshot"]["scored_on"] == "gopro"
    # the run's own DVD scores are untouched; nothing written under the GoPro checkpoints
    assert (tmp_path / "out" / "baseline" / "seed42" / "eval" / "test" / "summary.json").exists()
    assert not (tmp_path / "gck").exists()


def test_zeroshot_refuses_another_experiment_and_non_test(tmp_path):
    pytest.importorskip("torch")
    import utils.evaluate as E
    from tests.test_eval import ev
    from tests.test_train import cfg_for
    cfg, data_cfg = _zs_setup(tmp_path)
    other = cfg_for(tmp_path, "baseline.yaml", ["training.epochs=2", "data.dataset=gopro",
                                                f"paths.outputs_root={tmp_path / 'gout'}", "training.batch_size=3"])
    with pytest.raises(E.EvalError, match="not the same experiment"):
        ev(tmp_path, cfg, data_cfg=other)
    with pytest.raises(E.EvalError, match="test split only"):
        ev(tmp_path, cfg, split="val", data_cfg=data_cfg)
    same = cfg_for(tmp_path, "baseline.yaml", ["training.epochs=2", f"paths.outputs_root={tmp_path / 'gout'}"])
    with pytest.raises(ConfigError):
        ev(tmp_path, cfg, data_cfg=same)


def test_zeroshot_adjacent_control(tmp_path):
    pytest.importorskip("torch")
    from tests.test_eval import ev
    cfg, data_cfg = _zs_setup(tmp_path, "adjacent_control.yaml")
    normal, zs = ev(tmp_path, cfg), ev(tmp_path, cfg, data_cfg=data_cfg)
    assert zs["splits"]["test"]["psnr_mean_over_frames"] == normal["splits"]["test"]["psnr_mean_over_frames"]


# scripts/run_gopro_all.py (the one-command plan)

def test_all_in_one_plan_order_and_configs():
    import scripts.run_gopro_all as A
    steps = A.plan_steps("py")
    assert [n for n, _ in steps] == ["tests", "prep", "train", "eval", "zeroshot"]
    cmd = dict(steps)
    assert cmd["train"][cmd["train"].index("--seeds") + 1:cmd["train"].index("--device")] == ["42"]
    zs = cmd["zeroshot"]
    dvd = zs[zs.index("--configs") + 1:zs.index("--seeds")]
    gp = zs[zs.index("--data-configs") + 1:zs.index("--device")]
    assert zs[zs.index("--seeds") + 1:zs.index("--data-configs")] == ["42", "123", "2024"]
    # same experiment, same position: DVD run i is scored with GoPro config i
    for d, g in zip(dvd, gp, strict=True):
        assert load_config(REPO_ROOT / d)["experiment"]["name"] == load_config(REPO_ROOT / g)["experiment"]["name"]
    for _, c in steps[1:]:
        assert "--skip-tests" in c                 # tests run once, first
        assert (REPO_ROOT / c[1]).exists()
    assert [n for n, _ in A.plan_steps("py", "eval")] == ["tests", "eval", "zeroshot"]
    assert [n for n, _ in A.plan_steps("py", "train", skip_tests=True)] == ["train", "eval", "zeroshot"]


def test_all_in_one_stage_scripts_accept_their_arguments():
    """Every stage command parses (argparse would exit 2 on an unknown flag)."""
    import scripts.run_eval as RE
    import scripts.run_gopro_all as A
    import scripts.run_gopro_prep as GP
    steps = dict(A.plan_steps("py", skip_scored=True))
    for name, mod in (("prep", GP), ("eval", RE), ("zeroshot", RE)):
        src = Path(mod.__file__).read_text("utf-8")
        for flag in [x for x in steps[name] if x.startswith("--")]:
            assert f'"{flag}"' in src, (name, flag)
    src = (REPO_ROOT / "scripts" / "run_training.py").read_text("utf-8")
    for flag in [x for x in steps["train"] if x.startswith("--")]:
        assert f'"{flag}"' in src, ("train", flag)


def test_all_in_one_skip_scored_reaches_both_scoring_stages():
    import scripts.run_gopro_all as A
    steps = dict(A.plan_steps("py", "eval", skip_tests=True, skip_scored=True))
    assert list(steps) == ["eval", "zeroshot"]
    assert all("--skip-scored" in c for c in steps.values())
    assert not any("--skip-scored" in c for _, c in A.plan_steps("py", "eval"))


def test_all_in_one_refuses_without_gpu(monkeypatch, capsys):
    import scripts.run_gopro_all as A
    monkeypatch.setattr(A, "cuda_available", lambda: False)
    assert A.main(["--skip-tests"]) == 1
    assert A.main(["--dry-run"]) == 0
    assert "zeroshot" in capsys.readouterr().out
