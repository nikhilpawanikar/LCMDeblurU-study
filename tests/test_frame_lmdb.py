"""Tests for the DVD frame LMDB (dataloaders/frame_lmdb.py, scripts/frame_lmdb_tool.py)."""

import json
import pickle
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

lmdb = pytest.importorskip("lmdb")

from dataloaders import dvd as D  # noqa: E402
from dataloaders import frame_lmdb as F  # noqa: E402
from tests.test_dvd_dataset import (  # noqa: E402
    CROP, MIXED_SIZES, SPLITS, VIDEOS, adjacent_control, fake_cfg, make_fake_dvd,
)

JPEG_VIDEOS = ("vidB", "tstA")  # stored as .jpg (the others .png)


def to_jpeg(root: Path, video: str) -> None:
    for sub in ("input", "GT"):
        for p in sorted((root / "dvd" / video / sub).glob("*.png")):
            with Image.open(p) as im:
                im.convert("RGB").save(p.with_suffix(".jpg"), quality=90)
            p.unlink()


@pytest.fixture
def data(tmp_path):
    make_fake_dvd(tmp_path, sizes=MIXED_SIZES)
    for v in JPEG_VIDEOS:
        to_jpeg(tmp_path, v)
    return tmp_path


def cfg_for(root, config="baseline.yaml", extra=()):
    return fake_cfg(root, config, [f"paths.dvd_frames_lmdb={root / 'lmdb' / 'frames.lmdb'}", *extra])


def build(root, **kw):
    cfg = cfg_for(root)
    F.build_frame_lmdb(cfg, cfg["paths"]["dvd_frames_lmdb"], counts_root=root, workers=2,
                       log=lambda s: None, check_space=False, **kw)
    return cfg, Path(cfg["paths"]["dvd_frames_lmdb"])


def verify(root, cfg, path):
    return F.verify_frame_lmdb(cfg, path, counts_root=root, workers=2, log=lambda s: None)


def put_raw(path: Path, key: bytes, value: bytes | None):
    env = lmdb.open(str(path), subdir=True)
    with env.begin(write=True) as txn:
        if value is None:
            assert txn.delete(key)
        else:
            txn.put(key, value)
    env.close()


# Build and read

def test_every_frame_reads_back_identical_to_the_file(data):
    cfg, path = build(data)
    db = F.FrameLMDB(path)
    _, videos = F.split_videos(cfg, counts_root=data)
    assert {v.name for v in videos} == set(VIDEOS)
    n = 0
    for v in videos:
        for t in range(v.n):
            for kind, p in (("blurry", v.blurry[t]), ("sharp", v.sharp[t])):
                got = db.read(kind, v.name, p.name)
                assert got.dtype == np.uint8 and got.flags.writeable
                np.testing.assert_array_equal(got, D.read_rgb(p))
                n += 1
    assert n == 2 * sum(VIDEOS.values())


def test_manifest_sizes_hashes_and_splits(data):
    cfg, path = build(data)
    m = F.FrameLMDB(path).manifest
    assert m["format"] == F.FORMAT and m["format_version"] == F.FORMAT_VERSION
    for v, (h, w) in MIXED_SIZES.items():  # landscape-large and portrait sizes recorded per video
        assert (m["videos"][v]["height"], m["videos"][v]["width"]) == (h, w)
    for s, names in SPLITS.items():
        assert m["splits"][s] == {"videos": names, "frames": sum(VIDEOS[v] for v in names)}
    f0 = m["videos"]["tstA"]["frames"][0]
    src = data / "dvd" / "tstA" / "GT" / "00000.jpg"
    assert f0["name"] == "00000.jpg"
    assert f0["sharp_sha256"] == F.sha256_file(src) and f0["sharp_bytes"] == src.stat().st_size


def test_keys_are_by_file_name_and_exact(data):
    _, path = build(data)
    keys = set(F.FrameLMDB(path).keys())
    assert F.frame_key("blurry", "vidA", "00003.png") == b"blurry/vidA/00003"
    assert b"sharp/tstA/00005" in keys and b"sharp/tstA/00006" not in keys
    assert len(keys) == 2 * sum(VIDEOS.values()) + 1  # + manifest


def test_jpeg_pixels_are_the_decoded_jpeg_not_the_original_png(data):
    # The store must hold what the loader decodes from the file actually on disk.
    _, path = build(data)
    got = F.FrameLMDB(path).read("blurry", "vidB", "00001.jpg")
    np.testing.assert_array_equal(got, D.read_rgb(data / "dvd" / "vidB" / "input" / "00001.jpg"))


def test_refuses_to_overwrite_and_leaves_no_partial(data):
    cfg, path = build(data)
    with pytest.raises(F.FrameLMDBError, match="already exists"):
        build(data)
    assert not path.with_name(path.name + ".partial").exists()


def test_refuses_leftover_partial(data):
    cfg = cfg_for(data)
    p = Path(cfg["paths"]["dvd_frames_lmdb"])
    p.with_name(p.name + ".partial").mkdir(parents=True)
    with pytest.raises(F.FrameLMDBError, match="partial"):
        build(data)


def test_failed_build_never_gets_the_final_name(data):
    (data / "dvd" / "vidC" / "GT" / "00002.png").write_bytes(b"broken")
    cfg = cfg_for(data)
    with pytest.raises(D.DatasetError, match="00002.png"):
        build(data)
    assert not Path(cfg["paths"]["dvd_frames_lmdb"]).exists()


def test_build_refuses_wrong_frame_counts(data):
    (data / "dvd" / "vidA" / "input" / "00004.png").unlink()
    (data / "dvd" / "vidA" / "GT" / "00004.png").unlink()
    with pytest.raises(D.DatasetError, match="vidA"):
        build(data)


def test_build_checks_free_space(data, monkeypatch):
    import shutil
    from collections import namedtuple
    monkeypatch.setattr(shutil, "disk_usage", lambda p: namedtuple("U", "total used free")(1, 1, 10))
    cfg = cfg_for(data)
    with pytest.raises(F.FrameLMDBError, match="not enough disk"):
        F.build_frame_lmdb(cfg, cfg["paths"]["dvd_frames_lmdb"], counts_root=data, log=lambda s: None)


def test_estimate_matches_stored_bytes(data):
    cfg = cfg_for(data)
    _, videos = F.split_videos(cfg, counts_root=data)
    est = F.estimate_bytes(videos)
    _, path = build(data)
    db = F.FrameLMDB(path)
    stored = sum(len(db.read(k, v.name, p.name).tobytes())
                 for v in videos for k in F.KINDS for p in (v.blurry if k == "blurry" else v.sharp))
    assert est == stored


# Verify: passes on a good build, catches every kind of damage

def test_verify_passes(data):
    cfg, path = build(data)
    s = verify(data, cfg, path)
    assert s["pass"], s["errors"]
    assert s["images_checked"] == s["images_identical"] == 2 * sum(VIDEOS.values())
    assert s["keys_missing"] == s["keys_extra"] == 0
    assert all(r["ok"] for r in s["splits"].values())
    assert s["frame_sizes_videos"] == {"48x40": 2, "96x54": 1, "36x48": 2}


def test_verify_catches_one_changed_pixel_value(data):
    cfg, path = build(data)
    db = F.FrameLMDB(path)
    arr = db.read("sharp", "vidC", "00003.png")
    arr[5, 7, 1] ^= 1
    db.close()
    put_raw(path, b"sharp/vidC/00003", arr.tobytes())
    s = verify(data, cfg, path)
    assert not s["pass"] and s["images_identical"] == s["images_checked"] - 1
    assert any("sharp/vidC/00003.png: stored pixels differ" in e and "1 values differ" in e for e in s["errors"])


def test_verify_catches_a_missing_key(data):
    cfg, path = build(data)
    put_raw(path, b"blurry/tstA/00002", None)
    s = verify(data, cfg, path)
    assert not s["pass"] and s["keys_missing"] == 1
    assert "missing key blurry/tstA/00002" in s["errors"]


def test_verify_catches_an_extra_key(data):
    cfg, path = build(data)
    put_raw(path, b"blurry/tstA/00099", b"x")
    s = verify(data, cfg, path)
    assert not s["pass"] and s["keys_extra"] == 1


def test_verify_catches_a_changed_source_file(data):
    cfg, path = build(data)
    p = data / "dvd" / "valA" / "input" / "00001.png"
    img = D.read_rgb(p)
    img[0, 0, 0] ^= 3
    Image.fromarray(img).save(p)
    s = verify(data, cfg, path)
    assert not s["pass"]
    assert any("valA/00001.png: source file differs" in e for e in s["errors"])
    assert any("valA/00001.png: stored pixels differ" in e for e in s["errors"])


def test_verify_catches_wrong_value_length(data):
    cfg, path = build(data)
    put_raw(path, b"blurry/vidA/00000", b"\x00" * 10)
    s = verify(data, cfg, path)
    assert not s["pass"] and any("10 bytes" in e for e in s["errors"])


def test_verify_catches_wrong_split_count(data):
    cfg, path = build(data)
    cfg["data"]["expected_frames"]["test"] = 999
    with pytest.raises(D.DatasetError):  # the split loader itself refuses first
        verify(data, cfg, path)


# Dataloader with data.frame_source: lmdb

def _datasets(root, config="baseline.yaml", extra=()):
    files = cfg_for(root, config, ["data.frame_source=files", *extra])
    lm = cfg_for(root, config, ["data.frame_source=lmdb", *extra])
    return files, lm


@pytest.mark.parametrize("config,extra", [("baseline.yaml", ()), adjacent_control()])
def test_lmdb_and_files_give_identical_training_samples(data, config, extra):
    build(data)
    cf, cl = _datasets(data, config, extra)
    a = D.DVDTrainDataset(cf, counts_root=data)
    b = D.DVDTrainDataset(cl, counts_root=data)
    assert b.frames is not None and a.frames is None
    for epoch in (0, 3):
        a.set_epoch(epoch)
        b.set_epoch(epoch)
        for i in range(len(a)):
            x, y = a[i], b[i]
            np.testing.assert_array_equal(x["input"], y["input"])
            np.testing.assert_array_equal(x["target"], y["target"])
            assert x["input"].shape[1:] == (CROP, CROP)


@pytest.mark.parametrize("split", ["val", "test"])
def test_lmdb_and_files_give_identical_eval_frames(data, split):
    build(data)
    cf, cl = _datasets(data, *adjacent_control())
    a, b = D.DVDEvalDataset(cf, split, counts_root=data), D.DVDEvalDataset(cl, split, counts_root=data)
    for i in range(len(a)):
        np.testing.assert_array_equal(a[i]["input"], b[i]["input"])
        np.testing.assert_array_equal(a[i]["target"], b[i]["target"])


def test_dataset_refuses_missing_lmdb(data):
    _, cl = _datasets(data)
    with pytest.raises(D.DatasetError, match="no frame LMDB"):
        D.DVDTrainDataset(cl, counts_root=data)


def test_dataset_refuses_bad_frame_source(data):
    cfg = cfg_for(data, extra=["data.frame_source=png"])
    with pytest.raises(D.DatasetError, match="frame_source"):
        D.DVDTrainDataset(cfg, counts_root=data)


def test_dataset_refuses_when_a_file_changed_after_build(data):
    build(data)
    (data / "dvd" / "vidA" / "GT" / "00001.png").write_bytes(b"different length")
    _, cl = _datasets(data)
    with pytest.raises(D.DatasetError, match="file size on disk differs"):
        D.DVDTrainDataset(cl, counts_root=data)


def test_dataset_refuses_when_frame_names_differ(data):
    build(data)
    for sub in ("input", "GT"):
        d = data / "dvd" / "vidA" / sub
        (d / "00004.png").rename(d / "00009.png")
    _, cl = _datasets(data)
    with pytest.raises(D.DatasetError, match="differ from the frame LMDB"):
        D.DVDTrainDataset(cl, counts_root=data)


def test_dataset_refuses_lmdb_built_from_other_subfolders(data):
    build(data)
    _, cl = _datasets(data)
    cl["data"]["sharp_subdir"] = "GT"
    db = F.FrameLMDB(cl["paths"]["dvd_frames_lmdb"])
    db.manifest["sharp_subdir"] = "sharp"
    with pytest.raises(F.FrameLMDBError, match="sharp_subdir"):
        db.check_covers([], cl)


def test_dataset_pickles_for_worker_processes(data):
    build(data)
    _, cl = _datasets(data)
    ds = D.DVDTrainDataset(cl, counts_root=data)
    ds[0]  # opens the LMDB in this process
    clone = pickle.loads(pickle.dumps(ds))
    np.testing.assert_array_equal(clone[1]["input"], ds[1]["input"])


def test_two_datasets_share_one_lmdb_in_one_process(data):
    build(data)
    _, cl = _datasets(data)
    tr = D.DVDTrainDataset(cl, counts_root=data)
    va = D.DVDEvalDataset(cl, "val", counts_root=data)
    tr[0], va[0], tr[1]  # py-lmdb refuses a second open of the same LMDB in one process


def _child_read(path, q):
    try:
        q.put(F.FrameLMDB(path).read("blurry", "vidA", "00002.png").tobytes())
    except Exception as e:  # noqa: BLE001
        q.put(repr(e))


def test_forked_child_reads_after_parent_opened(data):
    # DataLoader workers are forked; the parent may already hold the LMDB open.
    import multiprocessing as mp
    _, path = build(data)
    parent = F.FrameLMDB(path)
    want = parent.read("blurry", "vidA", "00002.png").tobytes()
    ctx = mp.get_context("fork")
    q = ctx.Queue()
    p = ctx.Process(target=_child_read, args=(path, q))
    p.start()
    got = q.get(timeout=60)
    p.join(timeout=60)
    assert got == want
    assert parent.read("blurry", "vidA", "00002.png").tobytes() == want  # parent still reads


def test_dataloader_with_two_workers(data):
    torch = pytest.importorskip("torch")
    build(data)
    _, cl = _datasets(data)
    ds = D.DVDTrainDataset(cl, counts_root=data)
    loader = torch.utils.data.DataLoader(ds, batch_size=1, num_workers=2, shuffle=False)
    got = [b["input"][0].numpy() for b in loader]
    for i, g in enumerate(got):
        np.testing.assert_array_equal(g, ds[i]["input"])


# Scripts

def _tool_args(root, out, action):
    args = [action, "--out", str(out), "--counts-root", str(root), "--workers", "2",
            "--speed-frames", "5", "--no-space-check",
            "--set", f"paths.dvd_root={root / 'dvd'}",
            "--set", f"paths.dvd_frames_lmdb={root / 'lmdb' / 'frames.lmdb'}"]
    for split, names in SPLITS.items():
        args += ["--set", f"data.splits.{split}={root / 'splits' / f'dvd_{split}.txt'}",
                 "--set", f"data.expected_videos.{split}={len(names)}",
                 "--set", f"data.expected_frames.{split}={sum(VIDEOS[v] for v in names)}"]
    return args


def test_tool_build_then_verify(data, tmp_path):
    import scripts.frame_lmdb_tool as tool
    out = tmp_path / "run"
    assert tool.main(_tool_args(data, out, "build")) == 0
    assert (out / "build_manifest.json").is_file()
    assert tool.main(_tool_args(data, out, "verify")) == 0
    s = json.loads((out / "summary.json").read_text())
    assert s["pass"] and s["speed"]["frames"] == 5 and "per_video" not in s
    assert "**Overall: PASS**" in (out / "report.md").read_text()
    assert len((out / "per_video.csv").read_text().strip().splitlines()) == 1 + len(VIDEOS)
    # a second build refuses (no overwrite)
    assert tool.main(_tool_args(data, out, "build")) == 1


def test_tool_verify_fails_on_damage(data, tmp_path):
    import scripts.frame_lmdb_tool as tool
    out = tmp_path / "run"
    assert tool.main(_tool_args(data, out, "build")) == 0
    put_raw(data / "lmdb" / "frames.lmdb", b"sharp/vidA/00000", None)
    assert tool.main(_tool_args(data, out, "verify")) == 1
    assert "**Overall: FAIL**" in (out / "report.md").read_text()


def test_tool_verify_without_lmdb_fails_cleanly(data, tmp_path):
    import scripts.frame_lmdb_tool as tool
    out = tmp_path / "run"
    assert tool.main(_tool_args(data, out, "verify")) == 1
    assert json.loads((out / "summary.json").read_text())["pass"] is False


def test_run_wrapper_plan(tmp_path):
    import scripts.run_frame_lmdb as run
    steps = run.plan(tmp_path, py="python")
    assert [n for n, _ in steps] == ["tests", "build", "verify"]
    assert steps[1][1][:4] == ["python", "scripts/frame_lmdb_tool.py", "build", "--out"]
    assert [n for n, _ in run.plan(tmp_path, py="python", verify_only=True)] == ["tests", "verify"]
    assert run.plan(tmp_path, py="python", skip_tests=True, workers=4)[0][1][-2:] == ["--workers", "4"]


# readahead option and the read benchmark

def test_readahead_on_reads_the_same_pixels(data):
    _, path = build(data)
    off = F.FrameLMDB(path).read("sharp", "vidC", "00004.png")
    on_db = F.FrameLMDB(path, readahead=True)
    np.testing.assert_array_equal(on_db.read("sharp", "vidC", "00004.png"), off)
    # switching back in the same process reopens instead of failing
    np.testing.assert_array_equal(F.FrameLMDB(path).read("sharp", "vidC", "00004.png"), off)


def test_readahead_is_on_by_default_in_the_dataloader(data):
    build(data)
    _, cl = _datasets(data)
    ds = D.DVDTrainDataset(cl, counts_root=data)
    assert ds.frames.readahead is True
    ds[0]
    pid, readahead, _env = F._ENVS[str(Path(cl["paths"]["dvd_frames_lmdb"]).resolve())]
    assert readahead is True
    assert F.FrameLMDB(cl["paths"]["dvd_frames_lmdb"], readahead=False).readahead is False


def test_default_frame_source_is_lmdb():
    from utils.config import load_config
    repo = Path(__file__).resolve().parents[1]
    for name in ("baseline", "configA", "configB", "configC"):
        assert load_config(repo / "configs" / f"{name}.yaml")["data"]["frame_source"] == "lmdb"
