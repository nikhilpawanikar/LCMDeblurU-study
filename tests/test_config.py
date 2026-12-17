"""Tests for utils/config.py and the configs in configs/."""

from pathlib import Path

import pytest
import yaml

from utils import config as C
from utils.config import ConfigError, load_config

REPO = Path(__file__).resolve().parents[1]
CONFIGS = REPO / "configs"
EXPERIMENTS = ["baseline", "configA", "configB", "configC", "adjacent_control"]
# Sections that must be identical for Baseline and Config A/B/C.
SHARED = ["protocol_version", "paths", "data", "preprocess", "training", "seed",
          "final_seeds", "deterministic", "loss", "evaluation", "wandb"]


def write(tmp_path, name, data):
    p = tmp_path / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(data) if not isinstance(data, str) else data)
    return p


# merge semantics

def test_merge_is_deep_and_does_not_mutate_inputs():
    base = {"a": {"x": 1, "y": 2}, "b": [1, 2, 3]}
    child = {"a": {"y": 20}, "b": [9]}
    out = C.merge(base, child)
    assert out == {"a": {"x": 1, "y": 20}, "b": [9]}  # lists replaced, not appended
    assert base == {"a": {"x": 1, "y": 2}, "b": [1, 2, 3]}
    assert child == {"a": {"y": 20}, "b": [9]}
    out["a"]["x"] = 99
    assert base["a"]["x"] == 1


def test_merge_rejects_unknown_key_with_dotted_name():
    with pytest.raises(ConfigError, match=r"model\.use_gatting"):
        C.merge({"model": {"use_gating": False}}, {"model": {"use_gatting": True}})


def test_merge_rejects_section_scalar_mismatch():
    with pytest.raises(ConfigError, match="Type mismatch"):
        C.merge({"a": {"x": 1}}, {"a": 5})
    with pytest.raises(ConfigError, match="Type mismatch"):
        C.merge({"a": 5}, {"a": {"x": 1}})


def test_merge_allows_filling_todo_or_null_with_anything():
    out = C.merge({"a": "TODO: decide", "b": None}, {"a": {"k": 1}, "b": [1, 2]})
    assert out == {"a": {"k": 1}, "b": [1, 2]}


def test_explicit_null_overrides_value():
    assert C.merge({"a": [360, 640]}, {"a": None}) == {"a": None}


# base: chains on temporary files

def test_three_level_chain_and_relative_base(tmp_path):
    write(tmp_path, "root.yaml", {"x": 1, "m": {"a": 1, "b": 1, "c": 1}})
    write(tmp_path, "mid.yaml", {"base": "root.yaml", "m": {"b": 2}})
    # base path is relative to the file, not to the current directory
    leaf = write(tmp_path, "sub/leaf.yaml", {"base": "../mid.yaml", "m": {"c": 3}})
    cfg = load_config(leaf)
    assert cfg["x"] == 1
    assert cfg["m"] == {"a": 1, "b": 2, "c": 3}
    assert "base" not in cfg
    names = [Path(p).name for p in cfg["_meta"]["base_chain"]]
    assert names == ["root.yaml", "mid.yaml", "leaf.yaml"]


def test_load_does_not_depend_on_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    a = load_config(CONFIGS / "configC.yaml")
    monkeypatch.chdir(REPO)
    b = load_config("configs/configC.yaml")
    a.pop("_meta"), b.pop("_meta")
    assert a == b


def test_circular_base_is_detected(tmp_path):
    write(tmp_path, "a.yaml", {"base": "b.yaml", "x": 1})
    write(tmp_path, "b.yaml", {"base": "a.yaml", "x": 2})
    with pytest.raises(ConfigError, match="Circular"):
        load_config(tmp_path / "a.yaml")


def test_self_base_is_detected(tmp_path):
    write(tmp_path, "a.yaml", {"base": "a.yaml", "x": 1})
    with pytest.raises(ConfigError, match="Circular"):
        load_config(tmp_path / "a.yaml")


def test_missing_base_file(tmp_path):
    write(tmp_path, "a.yaml", {"base": "nope.yaml"})
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "a.yaml")


def test_non_mapping_and_empty_files(tmp_path):
    write(tmp_path, "list.yaml", "- 1\n- 2\n")
    with pytest.raises(ConfigError, match="mapping"):
        load_config(tmp_path / "list.yaml")
    write(tmp_path, "empty.yaml", "")
    assert load_config(tmp_path / "empty.yaml")["_meta"]["config_file"].endswith("empty.yaml")


def test_relative_path_outside_repo_is_rejected(tmp_path):
    p = write(tmp_path, "a.yaml", {"paths": {"checkpoints_root": "checkpoints"}})
    with pytest.raises(ConfigError, match="absolute"):
        load_config(p)


def test_paths_expand_home_and_env(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LCM_TEST_ROOT", "/srv/x")
    p = write(tmp_path, "a.yaml", {"paths": {"a": "~/data", "b": "$LCM_TEST_ROOT/lmdb"}})
    cfg = load_config(p)
    assert cfg["paths"]["a"] == str(tmp_path / "data")
    assert cfg["paths"]["b"] == "/srv/x/lmdb"


# overrides

def test_overrides_parse_yaml_values():
    cfg = load_config(CONFIGS / "configC.yaml", [
        "training.batch_size=2",
        "training.amp=true",
        "training.optimizer.lr=1e-4",
        "preprocess.resize=[360, 640]",
        "seed=123",
    ])
    assert cfg["training"]["batch_size"] == 2
    assert cfg["training"]["amp"] is True
    assert cfg["training"]["optimizer"]["lr"] == pytest.approx(1e-4)
    assert cfg["preprocess"]["resize"] == [360, 640]
    assert cfg["seed"] == 123
    assert cfg["_meta"]["overrides"][0] == "training.batch_size=2"


@pytest.mark.parametrize("bad", ["training.batchsize=2", "nope=1", "training", "=3",
                                 "training=5", "seed.x=1"])
def test_bad_overrides_are_rejected(bad):
    with pytest.raises(ConfigError):
        load_config(CONFIGS / "configC.yaml", [bad])


def test_override_is_not_shared_between_loads():
    load_config(CONFIGS / "configC.yaml", ["training.batch_size=2"])
    assert load_config(CONFIGS / "configC.yaml")["training"]["batch_size"] == 4


# the real configs

@pytest.fixture(scope="module")
def experiments():
    return {name: load_config(CONFIGS / f"{name}.yaml") for name in EXPERIMENTS}


def test_experiment_configs_inherit_from_defaults(experiments):
    for name, cfg in experiments.items():
        chain = [Path(p).name for p in cfg["_meta"]["base_chain"]]
        assert chain == ["defaults.yaml", f"{name}.yaml"]
        assert cfg["experiment"]["name"] == name


def test_shared_sections_identical_across_configs(experiments):
    ref = experiments["baseline"]
    for name, cfg in experiments.items():
        for key in SHARED:
            assert cfg[key] == ref[key], f"{name} changes shared section '{key}'"


def test_experiment_files_only_set_experiment_and_model():
    for name in EXPERIMENTS:
        raw = yaml.safe_load((CONFIGS / f"{name}.yaml").read_text())
        assert raw["base"] == "defaults.yaml"
        assert set(raw) <= {"base", "experiment", "model"}, f"{name}.yaml sets {set(raw)}"


def test_manuscript_configurations(experiments):
    m = {k: v["model"] for k, v in experiments.items()}
    assert m["baseline"]["neighbours"]["mode"] == "none"
    assert (m["baseline"]["use_warping"], m["baseline"]["use_gating"]) == (False, False)
    assert m["configA"]["neighbours"]["mode"] == "semantic"
    assert (m["configA"]["use_warping"], m["configA"]["use_gating"]) == (False, False)
    assert m["configC"]["neighbours"]["mode"] == "semantic"
    assert (m["configC"]["use_warping"], m["configC"]["use_gating"]) == (True, True)
    # Config B: adjacent t-1, t+1 + warp + gating.
    assert m["configB"]["neighbours"]["mode"] == "adjacent"
    assert m["configB"]["neighbours"]["top_k"] == 2
    assert (m["configB"]["use_warping"], m["configB"]["use_gating"]) == (True, True)
    # B and C differ only in how neighbours are chosen.
    b, c = dict(m["configB"]), dict(m["configC"])
    b["neighbours"], c["neighbours"] = dict(b["neighbours"]), dict(c["neighbours"])
    b["neighbours"].pop("mode"), c["neighbours"].pop("mode")
    assert b == c
    # Adjacent-frames concat control: B's neighbours (t-1, t+1), A's concatenation
    # (no warping, no gating). It differs from B only in the two switches, and from
    # A only in how the neighbours are chosen.
    adj = m["adjacent_control"]
    assert adj["neighbours"] == m["configB"]["neighbours"]
    assert (adj["use_warping"], adj["use_gating"]) == (False, False)
    assert {**adj, "use_warping": True, "use_gating": True} == m["configB"]
    a = dict(m["configA"])
    a["neighbours"] = {**a["neighbours"], "mode": "adjacent"}
    assert a == adj
    for k in EXPERIMENTS:
        assert m[k]["name"] == "simple_unet" and m[k]["base_channels"] == 64


def test_input_channels(experiments):
    assert C.input_channels(experiments["baseline"]) == 3
    for k in ("configA", "configB", "configC", "adjacent_control"):
        assert C.input_channels(experiments[k]) == 9


def test_protocol_values_in_defaults(experiments):
    cfg = experiments["configC"]
    assert cfg["protocol_version"] == "1.0"
    assert cfg["final_seeds"] == [42, 123, 2024]
    ev = cfg["evaluation"]
    assert ev["metrics"] == ["psnr", "ssim"]
    assert (ev["color_space"], ev["bit_depth"], ev["border_crop"]) == ("rgb", 8, 0)
    assert ev["checkpoint_selection"] == "best_val_psnr"
    assert cfg["loss"]["name"] == "l1"


def test_paths_are_absolute_and_outside_repo(experiments):
    for key, value in experiments["configC"]["paths"].items():
        p = Path(value)
        assert p.is_absolute(), key
        assert REPO not in p.parents and p != REPO, f"paths.{key} is inside the repo"


def test_split_files_match_protocol(experiments):
    s = experiments["configC"]["data"]["splits"]
    v = {k: C.read_split(p) for k, p in s.items()}
    assert (len(v["train"]), len(v["val"]), len(v["test"]), len(v["train_full"])) == (57, 4, 10, 61)
    assert sorted(v["val"]) == sorted(["720p_240fps_5", "GOPR9636", "IMG_0008", "IMG_0173"])
    official_test = ["IMG_0030", "IMG_0049", "IMG_0021", "720p_240fps_2", "IMG_0032",
                     "IMG_0033", "IMG_0031", "IMG_0003", "IMG_0039", "IMG_0037"]
    assert sorted(v["test"]) == sorted(official_test)
    assert not set(v["train_full"]) & set(v["test"])
    assert sorted(v["train"] + v["val"]) == sorted(v["train_full"])


def test_split_frame_counts_match_protocol(experiments):
    """Uses the committed per-video counts (name, blurry, sharp)."""
    counts = {}
    for f in ("dvd_counts_train.txt", "dvd_counts_test.txt"):
        for line in (REPO / "splits" / f).read_text().splitlines():
            if line.strip():
                name, blurry, sharp = line.split()
                assert blurry == sharp, name
                counts[name] = int(blurry)
    cfg = experiments["configC"]
    for split, n in cfg["data"]["expected_frames"].items():
        names = C.read_split(cfg["data"]["splits"][split])
        assert sum(counts[x] for x in names) == n, split


def test_validation_draw_is_reproducible(experiments):
    import random
    v = experiments["configC"]["data"]["splits"]
    full = sorted(C.read_split(v["train_full"]))
    random.Random(2024).shuffle(full)
    assert sorted(full[:4]) == sorted(C.read_split(v["val"]))


def test_protocol_slots_set(experiments):
    """No protocol setting may be a TODO."""
    for name, cfg in experiments.items():
        assert C.find_todos(cfg) == [], name
        C.require_no_todos(cfg)
        assert cfg["data"]["final_train_split"] == "train", name
        assert cfg["preprocess"]["resize"] is None, name
        assert cfg["training"]["crop_size"] == 256, name
        assert "boundary_padding" not in cfg["evaluation"], name
        assert cfg["evaluation"]["psnr_impl"] == {"name": "own_numpy", "to_uint8": "round"}, name
        assert cfg["evaluation"]["ssim_impl"] == {
            "name": "skimage.metrics.structural_similarity", "gaussian_weights": True,
            "sigma": 1.5, "use_sample_covariance": False, "data_range": 255,
            "channel_axis": 2}, name


def test_todo_values_still_block_running():
    cfg = load_config(CONFIGS / "configC.yaml", ["training.crop_size=TODO decide"])
    assert C.find_todos(cfg) == ["training.crop_size"]
    with pytest.raises(ConfigError, match="undecided"):
        C.require_no_todos(cfg)


def test_no_gating_takes_gating_away():
    c = load_config(CONFIGS / "configC.yaml")
    ng = load_config(CONFIGS / "configC_no_gating.yaml")
    assert ng["experiment"]["name"] == "configC_no_gating"
    assert ng["model"]["use_gating"] is False and ng["model"]["use_warping"] is True
    ng["model"]["use_gating"] = True
    ng["experiment"] = c["experiment"]
    assert {k: v for k, v in ng.items() if k != "_meta"} == {k: v for k, v in c.items() if k != "_meta"}


def test_run_dirs(experiments):
    d = C.run_dirs(experiments["configA"], 123)
    root = Path(experiments["configA"]["paths"]["checkpoints_root"])
    assert d["checkpoints"] == root / "configA" / "seed123"
    with pytest.raises(ConfigError):
        C.run_dirs(load_config(CONFIGS / "defaults.yaml"), 42)


def test_save_and_reload_roundtrip(tmp_path, experiments):
    out = tmp_path / "resolved.yaml"
    C.save_config(experiments["configC"], out)
    assert yaml.safe_load(out.read_text()) == experiments["configC"]


# model consistency checks

@pytest.mark.parametrize("ov, msg", [
    (["model.neighbours.mode=none"], "inconsistent"),          # configC has top_k 2
    (["model.neighbours.top_k=0"], "inconsistent"),
    (["model.neighbours.mode=semantc"], "must be one of"),
    (["model.neighbours.top_k=-1"], ">= 0"),
    (["model.neighbours.top_k=2.0"], "integer"),
])
def test_bad_model_settings(ov, msg):
    with pytest.raises(ConfigError, match=msg):
        load_config(CONFIGS / "configC.yaml", ov)


def test_warping_without_neighbours_rejected():
    with pytest.raises(ConfigError, match="no neighbours"):
        load_config(CONFIGS / "baseline.yaml", ["model.use_warping=true"])


def test_split_overlap_detected(tmp_path):
    a = write(tmp_path, "a.txt", "IMG_0001\nIMG_0002\n")
    b = write(tmp_path, "b.txt", "IMG_0002\n")
    p = write(tmp_path, "c.yaml", {"data": {"splits": {"train": str(a), "test": str(b)}}})
    with pytest.raises(ConfigError, match="share videos"):
        load_config(p)


def test_split_count_mismatch_detected(tmp_path):
    a = write(tmp_path, "a.txt", "IMG_0001\n")
    p = write(tmp_path, "c.yaml", {"data": {"splits": {"train": str(a)},
                                            "expected_videos": {"train": 57}}})
    with pytest.raises(ConfigError, match="expected 57"):
        load_config(p)


def test_duplicate_in_split_detected(tmp_path):
    a = write(tmp_path, "a.txt", "IMG_0001\nIMG_0001\n")
    with pytest.raises(ConfigError, match="Duplicate"):
        C.read_split(a)


def test_cli_prints_todos(capsys):
    assert C.main([str(CONFIGS / "configC.yaml")]) == 0
    out = capsys.readouterr().out
    assert "# input channels: 9" in out and "# open TODOs: 0" in out


def test_exponent_floats_without_dot_are_numbers(tmp_path):
    """Plain PyYAML reads 1e-4 as a string; the loader must not."""
    p = write(tmp_path, "a.yaml", "lr: 1e-4\nwd: 5E-5\nname: 720p_240fps_2\nv: '1.0'\n")
    cfg = load_config(p)
    assert cfg["lr"] == pytest.approx(1e-4) and isinstance(cfg["lr"], float)
    assert cfg["wd"] == pytest.approx(5e-5)
    assert cfg["name"] == "720p_240fps_2" and cfg["v"] == "1.0"


# fixed rules every config must follow

def test_fixed_settings(experiments):
    for name, cfg in experiments.items():
        flow = cfg["preprocess"]["flow"]
        assert flow["direction"] == "ref_to_neighbour", name
        assert flow["confidence_grid"] == "reference", name
        assert flow["input_range"] == [-1, 1], name
        assert cfg["training"]["clamp_output_in_loss"] is False, name
        assert cfg["training"]["val_mode"] == "full_frame", name
        assert cfg["model"]["neighbours"]["missing_fill"] == "reflection", name
        assert cfg["model"]["warp_before_crop"] is True, name


def test_audit_model_settings_not_overridden_by_experiments():
    """missing_fill and warp_before_crop live under model: but must be the same for all."""
    for name in EXPERIMENTS:
        raw = yaml.safe_load((CONFIGS / f"{name}.yaml").read_text())
        model = raw.get("model", {})
        assert "warp_before_crop" not in model, name
        assert "missing_fill" not in model.get("neighbours", {}), name


@pytest.mark.parametrize("ov, msg", [
    (["preprocess.flow.direction=neighbour_to_ref"], "ref_to_neighbour"),
    (["preprocess.flow.confidence_grid=neighbour"], "confidence_grid"),
    (["preprocess.flow.input_range=[0, 1]"], "input_range"),
    (["model.warp_before_crop=false"], "warp_before_crop"),
    (["model.neighbours.missing_fill=black"], "missing_fill"),
    (["model.neighbours.missing_fill=reference_copy"], "missing_fill"),
    (["model.neighbours.missing_fill=replication"], "missing_fill"),
    (["training.val_mode=center_crop"], "val_mode"),
    (["training.clamp_output_in_loss=yes please"], "clamp_output_in_loss"),
])
def test_audit_settings_reject_bad_values(ov, msg):
    with pytest.raises(ConfigError, match=msg):
        load_config(CONFIGS / "configC.yaml", ov)


def test_audit_settings_accept_alternatives():
    cfg = load_config(CONFIGS / "configC.yaml", [
        "model.neighbours.missing_fill=zeros",
        "training.val_mode=centre_crop",
        "training.clamp_output_in_loss=true",
    ])
    assert cfg["model"]["neighbours"]["missing_fill"] == "zeros"
    assert cfg["training"]["val_mode"] == "centre_crop"
    assert cfg["training"]["clamp_output_in_loss"] is True
