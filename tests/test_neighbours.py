"""Tests for semantic neighbour selection, its record, and the measurement script."""

import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from dataloaders.dvd_files import FrameListError, list_frames
from utils import neighbour_stats as S
from utils import neighbours as N
from utils.config import load_config

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture
def cfg():
    return load_config(REPO / "configs" / "configA.yaml")


def smooth_embeddings(n, dim=512, seed=0):
    """Embeddings that drift slowly, so the closest frames in time are the most similar."""
    rng = np.random.default_rng(seed)
    steps = rng.normal(size=(n, dim)) * 0.05
    return (rng.normal(size=dim) + np.cumsum(steps, axis=0)).astype(np.float32)


# ranking rule

def test_candidates_clip_at_edges_and_exclude_reference():
    assert N.candidates_for(0, 100, 10, True) == list(range(1, 11))
    assert N.candidates_for(99, 100, 10, True) == list(range(89, 99))
    assert N.candidates_for(50, 100, 10, True) == [j for j in range(40, 61) if j != 50]
    assert 50 in N.candidates_for(50, 100, 10, False)
    assert N.candidates_for(2, 4, 10, True) == [0, 1, 3]


def test_ranking_is_by_similarity_descending_in_float32():
    emb = smooth_embeddings(30)
    ranked = N.rank_candidates(emb, radius=10)
    e = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    for t, row in enumerate(ranked):
        sims = [s for _, s in row]
        assert sims == sorted(sims, reverse=True)
        for j, s in row:
            assert abs(s - float(e[t] @ e[j])) < 1e-5
            assert s == float(np.float32(s))  # values are exact float32 numbers
    assert N.similarity_matrix(N.normalise(emb)).dtype == np.float32


def test_exact_ties_go_to_nearest_then_earlier_frame():
    emb = np.ones((20, 4), dtype=np.float32)  # every pair has similarity exactly 1
    ranked = N.rank_candidates(emb, radius=10)
    assert [j for j, _ in ranked[5][:4]] == [4, 6, 3, 7]
    assert N.select(ranked, 2)[0] == [1, 2]
    assert N.select(ranked, 2)[19] == [18, 17]


def test_select_refuses_too_few_candidates():
    ranked = N.rank_candidates(np.eye(2, 4, dtype=np.float32), radius=10)
    with pytest.raises(N.SelectionError, match="only 1 candidates"):
        N.select(ranked, 2)


def test_bad_embeddings_are_rejected():
    with pytest.raises(N.SelectionError, match="zero length"):
        N.normalise(np.zeros((3, 4)))
    with pytest.raises(N.SelectionError, match="NaN"):
        N.normalise(np.array([[1.0, np.nan]]))


# settings hash

def test_settings_come_from_config(cfg):
    st = N.selection_settings(cfg)
    assert st["clip_model"] == "ViT-B-32" and st["clip_pretrained"] == "laion2b_s34b_b79k"
    assert st["radius"] == 10 and st["top_k"] == 2 and st["exclude_reference"] is True
    assert st["frames"] == "input" and st["resize"] is None  # resize still a TODO -> native
    assert st["clip_image_mode"] == "full_frame_pad"  # CLIP sees the whole frame


def test_unknown_image_mode_is_rejected(cfg):
    other = load_config(REPO / "configs" / "configA.yaml", ["preprocess.clip.image_mode=squash"])
    with pytest.raises(N.SelectionError, match="image_mode"):
        N.selection_settings(other)


def test_full_frame_pad_keeps_every_pixel(cfg):
    rng = np.random.default_rng(0)
    arr = rng.integers(0, 255, size=(72, 128, 3)).astype(np.uint8)  # 16:9, like DVD
    img = Image.fromarray(arr)
    st = N.selection_settings(cfg)
    out = np.asarray(N.prepare_for_clip(img, st))
    assert out.shape == (128, 128, 3)
    top = (128 - 72) // 2
    assert np.array_equal(out[top:top + 72], arr)               # the frame, untouched
    assert np.all(out[:top] == N.CLIP_PAD_FILL) and np.all(out[top + 72:] == N.CLIP_PAD_FILL)
    crop = N.selection_settings(load_config(REPO / "configs" / "configA.yaml",
                                            ["preprocess.clip.image_mode=centre_crop"]))
    assert N.prepare_for_clip(img, crop) is img                 # open_clip crops it later


def test_configs_A_and_C_share_one_record(cfg):
    c = load_config(REPO / "configs" / "configC.yaml")
    assert N.settings_hash(N.selection_settings(cfg)) == N.settings_hash(N.selection_settings(c))


@pytest.mark.parametrize("override", ["model.neighbours.radius=5", "model.neighbours.top_k=3",
                                      "preprocess.clip.image_mode=centre_crop",
                                      "preprocess.clip.pretrained=openai", "preprocess.resize=[360, 640]"])
def test_hash_changes_with_any_selection_setting(cfg, override):
    other = load_config(REPO / "configs" / "configA.yaml", [override])
    assert N.settings_hash(N.selection_settings(other)) != N.settings_hash(N.selection_settings(cfg))


def test_hash_ignores_unrelated_settings(cfg):
    other = load_config(REPO / "configs" / "configA.yaml", ["training.batch_size=2"])
    assert N.settings_hash(N.selection_settings(other)) == N.settings_hash(N.selection_settings(cfg))


# record write / read

def make_record(tmp_path, cfg, video="vidA", n=25):
    emb = smooth_embeddings(n)
    names = [f"{i:05d}.jpg" for i in range(n)]
    rec = N.build_video_record(video, names, None, emb, N.selection_settings(cfg))
    N.write_video_record(tmp_path, rec, emb)
    return rec, emb, names


def test_record_round_trip(tmp_path, cfg):
    rec, emb, names = make_record(tmp_path, cfg)
    back = N.load_video_selection(tmp_path, "vidA", cfg, names)
    assert back["frames"] == rec["frames"]
    ch = N.chosen_array(back)
    assert ch.shape == (25, 2)
    for t, fr in enumerate(back["frames"]):
        assert fr["offsets"] == [j - t for j in fr["chosen"]]
        assert fr["chosen"] == [j for j, _ in fr["ranked"][:2]]
        assert t not in fr["chosen"] and all(abs(o) <= 10 for o in fr["offsets"])
        assert fr["margin"] == fr["similarities"][-1] - fr["ranked"][2][1]
    assert np.array_equal(N.load_embeddings(tmp_path, "vidA"), emb)
    csv_lines = (tmp_path / "videos" / "vidA.csv").read_text().splitlines()
    assert len(csv_lines) == 26 and csv_lines[0].startswith("ref_index,")
    m = N.read_manifest(tmp_path)
    assert m["schema_version"] == N.SCHEMA_VERSION and list(m["videos"]) == ["vidA"]


def test_record_rejects_other_settings(tmp_path, cfg):
    make_record(tmp_path, cfg)
    other = load_config(REPO / "configs" / "configA.yaml", ["model.neighbours.radius=5"])
    with pytest.raises(N.SelectionError, match="radius: record=10 config=5"):
        N.load_video_selection(tmp_path, "vidA", other)
    rec = N.build_video_record("vidB", [f"{i}.jpg" for i in range(25)], None,
                               smooth_embeddings(25), N.selection_settings(other))
    with pytest.raises(N.SelectionError, match="other settings"):
        N.write_video_record(tmp_path, rec, smooth_embeddings(25))


def test_record_rejects_edits_and_frame_changes(tmp_path, cfg):
    _, _, names = make_record(tmp_path, cfg)
    with pytest.raises(N.SelectionError, match="frame files on disk differ"):
        N.load_video_selection(tmp_path, "vidA", cfg, names[:-1])
    p = tmp_path / "videos" / "vidA.json"
    d = json.loads(p.read_text())
    d["frames"][3]["chosen"] = [0, 1]
    p.write_text(json.dumps(d, indent=1))
    with pytest.raises(N.SelectionError, match="changed after it was written"):
        N.load_video_selection(tmp_path, "vidA", cfg)
    with pytest.raises(N.SelectionError, match="not in the selection record"):
        N.load_video_selection(tmp_path, "nope", cfg)


# statistics

def test_stats_on_smooth_video_pick_adjacent(cfg):
    emb = smooth_embeddings(40)
    rec = N.build_video_record("v", [f"{i}.jpg" for i in range(40)], None, emb,
                               N.selection_settings(cfg))
    rows = S.frame_rows(rec, emb, lapvar=np.arange(40, dtype=float) + 1)
    s = S.summarise(rows, 10, 2)
    assert s["exact_adjacent"]["rate"] > 0.8
    assert s["n_interior_frames"] == 38
    assert sum(s["offset_histogram"].values()) == 80
    assert s["picks_change_if_computed_in"]["float64"]["rate"] < 0.05
    # sharpness grows with t: picks equal to t+-1 have the same mean as t+-1
    assert s["sharpness"]["picks_sharper_than_reference"]["n"] == 40


def test_stats_find_a_far_duplicate_and_its_sharpness(cfg):
    rng = np.random.default_rng(1)
    emb = rng.normal(size=(30, 512)).astype(np.float32)   # unrelated frames
    emb[18] = emb[10] + 1e-3 * rng.normal(size=512)       # frame 18 looks like frame 10
    emb[17] = emb[10] + 2e-3 * rng.normal(size=512)
    rec = N.build_video_record("v", [f"{i}.jpg" for i in range(30)], None, emb,
                               N.selection_settings(cfg))
    assert sorted(rec["frames"][10]["chosen"]) == [17, 18]
    lv = np.ones(30)
    lv[[17, 18]] = 5.0
    rows = S.frame_rows(rec, emb, lv)
    r10 = rows[10]
    assert r10["exact_adjacent"] is False and r10["offsets"] in ([8, 7], [7, 8])
    assert r10["picks_sharper_than_ref"] and r10["log_ratio_picks_vs_adjacent"] == pytest.approx(np.log(5))
    assert r10["sharp_rank_pct"] == pytest.approx((18 + 0.5) / 19)  # 18 blurrier, 1 equal, of 19
    s = S.summarise(rows, 10, 2)
    assert s["offset_histogram"][8] >= 1 and s["offset_histogram"][7] >= 1


def test_exact_ties_are_counted(cfg):
    emb = np.ones((15, 512), dtype=np.float32)
    rec = N.build_video_record("v", [f"{i}.jpg" for i in range(15)], None, emb,
                               N.selection_settings(cfg))
    s = S.summarise(S.frame_rows(rec, emb), 10, 2)
    assert s["ties"]["exact_float32"] == 15 == s["ties"]["n"]


def test_laplacian_variance_orders_sharp_above_blurred():
    flat = np.full((32, 32, 3), 128, np.uint8)
    checker = (np.indices((32, 32)).sum(0) % 2 * 255).astype(np.uint8)[..., None].repeat(3, 2)
    soft = (np.indices((32, 32))[1] * 8).astype(np.uint8)[..., None].repeat(3, 2)
    assert S.laplacian_variance(flat) == 0.0
    assert S.laplacian_variance(checker) > S.laplacian_variance(soft) >= 0.0


# frame listing

def test_frames_sorted_numerically_and_names_checked(tmp_path):
    for n in (10, 9, 100):
        Image.new("RGB", (4, 4)).save(tmp_path / f"{n:d}.png")
    assert [p.name for p in list_frames(tmp_path)] == ["9.png", "10.png", "100.png"]
    Image.new("RGB", (4, 4)).save(tmp_path / "frame_x.png")
    with pytest.raises(FrameListError, match="not a number"):
        list_frames(tmp_path)


# end to end on a fake DVD folder (no CLIP)

class FakeEncoder:
    """Embedding = pixel values; frames are built so that nearby frames look alike."""
    def __call__(self, images):
        return np.stack([np.asarray(im, dtype=np.float32).ravel()[:512] for im in images])


@pytest.fixture
def fake_dvd(tmp_path):
    root = tmp_path / "dvd"
    rng = np.random.default_rng(0)
    for v in (REPO / "splits" / "dvd_val.txt").read_text().split():
        n = {"720p_240fps_5": 100, "GOPR9636": 48, "IMG_0008": 100, "IMG_0173": 70}[v]
        base = rng.integers(0, 255, size=(16, 16, 3)).astype(np.float32)
        drift = np.cumsum(rng.normal(size=(n, 16, 16, 3)) * 2, axis=0)
        for sub in ("input", "GT"):
            (root / v / sub).mkdir(parents=True)
        for i in range(n):
            img = np.clip(base + drift[i], 0, 255).astype(np.uint8)
            Image.fromarray(img).save(root / v / "input" / f"{i:05d}.png")
            Image.fromarray(img).save(root / v / "GT" / f"{i:05d}.png")
    conf = tmp_path / "cfg.yaml"
    conf.write_text(yaml.safe_dump({
        "base": str(REPO / "configs" / "configA.yaml"),
        "paths": {"dvd_root": str(root), "outputs_root": str(tmp_path / "outputs")},
    }))
    return conf


def test_select_then_analyse_end_to_end(fake_dvd, tmp_path, capsys):
    from scripts import analyse_neighbours, select_neighbours
    assert select_neighbours.main(["--config", str(fake_dvd), "--splits", "val"],
                                  encoder=FakeEncoder()) == 0
    cfg = load_config(fake_dvd)
    rec_dir = N.default_record_dir(cfg)
    assert rec_dir.parent == tmp_path / "outputs" / "neighbour_selection"
    m = N.read_manifest(rec_dir)
    assert sum(v["n_frames"] for v in m["videos"].values()) == 318
    assert all(v["frames_sha256"] for v in m["videos"].values())
    # second run skips what is done
    assert select_neighbours.main(["--config", str(fake_dvd), "--splits", "val"],
                                  encoder=FakeEncoder()) == 0
    assert "already in the record" in capsys.readouterr().out

    assert analyse_neighbours.main(["--config", str(fake_dvd), "--splits", "val"]) == 0
    summary = json.loads((rec_dir / "analysis" / "summary.json").read_text())
    assert summary["n_reference_frames"] == 318 and summary["n_videos"] == 4
    assert (rec_dir / "analysis" / "report.md").read_text().startswith("# CLIP neighbour selection")
    assert len((rec_dir / "analysis" / "per_frame.csv").read_text().splitlines()) == 319
    assert not list(rec_dir.rglob("*.png")) and not list(rec_dir.rglob("*.jpg"))  # no images written


def test_full_frame_and_centre_crop_records_are_compared(fake_dvd):
    from scripts import analyse_neighbours, select_neighbours
    crop = "preprocess.clip.image_mode=centre_crop"
    for extra in ([], ["--set", crop]):
        assert select_neighbours.main(["--config", str(fake_dvd), "--splits", "val", *extra],
                                      encoder=FakeEncoder()) == 0
    cfg = load_config(fake_dvd)
    a, b = N.default_record_dir(cfg), N.default_record_dir(load_config(fake_dvd, [crop]))
    assert a != b
    assert analyse_neighbours.main(["--config", str(fake_dvd), "--splits", "val",
                                    "--compare-set", crop, "--no-sharpness"]) == 0
    c = json.loads((a / "analysis" / "summary.json").read_text())["comparison"]
    # the fake frames are square, so padding changes nothing and the picks agree
    assert c["same_set"]["rate"] == 1.0 and c["same_set"]["n"] == 318
    assert "## Compared with" in (a / "analysis" / "report.md").read_text()


def test_analysis_refuses_test_split(fake_dvd):
    from scripts import analyse_neighbours
    with pytest.raises(SystemExit, match="never test"):
        analyse_neighbours.main(["--config", str(fake_dvd), "--splits", "val,test"])


def test_select_refuses_non_semantic_config(fake_dvd, tmp_path):
    from scripts import select_neighbours
    conf = tmp_path / "b.yaml"
    conf.write_text(yaml.safe_dump({"base": str(REPO / "configs" / "configB.yaml"),
                                    "paths": {"dvd_root": str(tmp_path / "dvd")}}))
    with pytest.raises(SystemExit, match="semantic config"):
        select_neighbours.main(["--config", str(conf)], encoder=FakeEncoder())
