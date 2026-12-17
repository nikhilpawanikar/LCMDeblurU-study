"""Tests for dataloaders/dvd.py on a fake DVD folder (no real data, no people)."""

from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from dataloaders import dvd as D
from utils import neighbours as N
from utils.config import input_channels, load_config

REPO = Path(__file__).resolve().parents[1]
H, W, CROP = 40, 48, 16
# name -> number of frames; split -> videos
VIDEOS = {"vidA": 5, "vidB": 3, "vidC": 7, "valA": 4, "tstA": 6}
SPLITS = {"train": ["vidA", "vidB", "vidC"], "val": ["valA"], "test": ["tstA"],
          "train_full": ["vidA", "vidB", "vidC", "valA"]}


BIG_PATTERN = np.random.default_rng(0).integers(0, 256, (60, 100), dtype=np.uint8)
PATTERN = BIG_PATTERN[:H, :W]
# Mixed sizes like the real DVD (scaled down 20x): 1080x1920 landscape and 1280x720 portrait.
MIXED_SIZES = {"vidC": (54, 96), "vidB": (48, 36), "tstA": (48, 36)}


def frame_pixels(video_no: int, t: int, sharp: bool, size=(H, W)) -> np.ndarray:
    h, w = size
    img = np.zeros((h, w, 3), np.uint8)
    img[..., 0] = 10 * t + (5 if sharp else 0)
    img[..., 1] = 20 * video_no
    img[..., 2] = BIG_PATTERN[:h, :w]
    return img


def make_fake_dvd(root: Path, videos=VIDEOS, sizes=None) -> None:
    for vno, (name, n) in enumerate(videos.items()):
        for sub, sharp in (("input", False), ("GT", True)):
            d = root / "dvd" / name / sub
            d.mkdir(parents=True)
            for t in range(n):
                Image.fromarray(frame_pixels(vno, t, sharp, (sizes or {}).get(name, (H, W)))).save(d / f"{t:05d}.png")
    s = root / "splits"
    s.mkdir()
    for split, names in SPLITS.items():
        (s / f"dvd_{split}.txt").write_text("\n".join(names) + "\n")
    lines = lambda names: "".join(f"{v} {videos[v]} {videos[v]}\n" for v in names)  # noqa: E731
    (s / "dvd_counts_train.txt").write_text(lines(SPLITS["train_full"]))
    (s / "dvd_counts_test.txt").write_text(lines(SPLITS["test"]))


def fake_cfg(root: Path, config="baseline.yaml", extra=()):
    # These tests check the file-reading logic, so they read the frame files
    # (the default is the LMDB; tests/test_frame_lmdb.py covers that path).
    sets = [f"paths.dvd_root={root / 'dvd'}", f"training.crop_size={CROP}", "data.frame_source=files"]
    for split, names in SPLITS.items():
        sets += [f"data.splits.{split}={root / 'splits' / f'dvd_{split}.txt'}",
                 f"data.expected_videos.{split}={len(names)}",
                 f"data.expected_frames.{split}={sum(VIDEOS[v] for v in names)}"]
    return load_config(REPO / "configs" / config, sets + list(extra))


@pytest.fixture
def fake(tmp_path):
    make_fake_dvd(tmp_path)
    return tmp_path


def train_ds(root, config="baseline.yaml", extra=(), **kw):
    return D.DVDTrainDataset(fake_cfg(root, config, extra), counts_root=root, **kw)


def eval_ds(root, split, config="baseline.yaml", extra=(), **kw):
    return D.DVDEvalDataset(fake_cfg(root, config, extra), split, counts_root=root, **kw)


def adjacent_control(extra=()):
    """The adjacent-frames concat control (configs/adjacent_control.yaml: t-1, t+1, no warp, no
    gating).
    """
    return ("adjacent_control.yaml", list(extra))


def frame_of(chw: np.ndarray, slot: int) -> int:
    """Frame index encoded in input slot ``slot`` (R channel / 10)."""
    r = chw[3 * slot]
    vals = np.unique(np.round(r * 255).astype(int))
    assert len(vals) == 1
    return int(vals[0]) // 10


def write_record(root: Path, cfg: dict, videos=("vidA", "vidB", "vidC"), seed=0) -> Path:
    rec_dir = root / "record"
    settings = N.selection_settings(cfg)
    rng = np.random.default_rng(seed)
    for v in videos:
        emb = rng.normal(size=(VIDEOS[v], 512)).astype(np.float32)
        names = [f"{t:05d}.png" for t in range(VIDEOS[v])]
        N.write_video_record(rec_dir, N.build_video_record(v, names, None, emb, settings), emb)
    return rec_dir


# Index and checks

def test_by_frame_every_training_frame_is_one_sample(fake):
    ds = train_ds(fake)
    assert len(ds) == 5 + 3 + 7
    assert ds.items == [(0, t) for t in range(5)] + [(1, t) for t in range(3)] + [(2, t) for t in range(7)]
    shares = ds.sampling_summary()
    assert [s["frames"] for s in shares] == [5, 3, 7]
    assert abs(sum(s["share"] for s in shares) - 1) < 1e-12


def test_test_split_is_refused_for_training_and_train_for_eval(fake):
    cfg = fake_cfg(fake)
    with pytest.raises(D.DatasetError, match="never trained"):
        D.DVDTrainDataset(cfg, "test", counts_root=fake)
    with pytest.raises(D.DatasetError, match="evaluation uses"):
        D.DVDEvalDataset(cfg, "train", counts_root=fake)


def test_train_full_split_loads(fake):
    assert len(D.DVDTrainDataset(fake_cfg(fake), "train_full", counts_root=fake)) == 19


def test_frame_count_mismatch_with_counts_file_is_an_error(fake):
    (fake / "splits" / "dvd_counts_train.txt").write_text("vidA 6 6\nvidB 3 3\nvidC 7 7\nvalA 4 4\n")
    with pytest.raises(D.DatasetError, match="vidA: 5 blurry / 5 sharp frames on disk"):
        train_ds(fake)


def test_total_frames_must_match_protocol(fake):
    with pytest.raises(D.DatasetError, match="protocol expects 99"):
        train_ds(fake, extra=["data.expected_frames.train=99"])


def test_missing_sharp_frame_is_an_error(fake):
    (fake / "dvd" / "vidB" / "GT" / "00002.png").unlink()
    with pytest.raises(D.DatasetError, match="different file names"):
        train_ds(fake)


def test_unknown_video_in_counts_is_an_error(fake):
    (fake / "splits" / "dvd_counts_train.txt").write_text("vidA 5 5\nvidC 7 7\nvalA 4 4\n")
    with pytest.raises(D.DatasetError, match="vidB: not listed"):
        train_ds(fake)


# Neighbours

def test_adjacent_reflection_at_both_ends():
    assert D.adjacent_neighbours(0, 5, "reflection") == [1, 1]
    assert D.adjacent_neighbours(2, 5, "reflection") == [1, 3]
    assert D.adjacent_neighbours(4, 5, "reflection") == [3, 3]
    assert D.adjacent_neighbours(0, 2, "reflection") == [1, 1]
    assert D.adjacent_neighbours(1, 2, "reflection") == [0, 0]
    for n in (2, 3, 7):
        for t in range(n):
            assert t not in D.adjacent_neighbours(t, n, "reflection")


def test_adjacent_zeros_fill_and_short_video():
    assert D.adjacent_neighbours(0, 5, "zeros") == [D.ZERO_FILL, 1]
    assert D.adjacent_neighbours(4, 5, "zeros") == [3, D.ZERO_FILL]
    with pytest.raises(D.DatasetError):
        D.adjacent_neighbours(0, 1, "reflection")


def test_baseline_input_is_the_reference_only(fake):
    ds = eval_ds(fake, "val")
    item = ds[2]
    assert item["input"].shape == (3, H, W) and ds.in_channels == 3
    assert frame_of(item["input"], 0) == 2 and item["frame"] == 2 and item["video"] == "valA"
    assert item["neighbours"].tolist() == []


def test_adjacent_control_loads_t_minus_1_and_t_plus_1_with_reflection(fake):
    config, extra = adjacent_control()
    ds = eval_ds(fake, "test", config, extra)
    assert ds.in_channels == 9 == input_channels(ds.cfg)
    n = VIDEOS["tstA"]
    for t in range(n):
        item = ds[t]
        assert item["input"].shape == (9, H, W)
        got = [frame_of(item["input"], s) for s in range(3)]
        assert got == [t] + D.adjacent_neighbours(t, n, "reflection")
        assert got[1] != t and got[2] != t
    assert [frame_of(ds[0]["input"], s) for s in range(3)] == [0, 1, 1]
    assert [frame_of(ds[n - 1]["input"], s) for s in range(3)] == [n - 1, n - 2, n - 2]


def test_zeros_fill_gives_an_all_zero_slot(fake):
    config, extra = adjacent_control(["model.neighbours.missing_fill=zeros"])
    item = eval_ds(fake, "val", config, extra)[0]
    assert item["neighbours"].tolist() == [D.ZERO_FILL, 1]
    assert np.all(item["input"][3:6] == 0)
    assert frame_of(item["input"], 2) == 1


def test_semantic_neighbours_come_from_the_record(fake):
    cfg = fake_cfg(fake, "configA.yaml")
    rec_dir = write_record(fake, cfg)
    ds = D.DVDTrainDataset(cfg, counts_root=fake, selection_dir=rec_dir)
    assert ds.in_channels == 9
    for i, (vi, t) in enumerate(ds.items):
        v = ds.videos[vi]
        rec = N.load_video_selection(rec_dir, v.name, cfg)
        chosen = rec["frames"][t]["chosen"]
        assert v.neighbours[t] == chosen and t not in chosen
    # and the pixels really are those frames (crop does not change R)
    for i in (0, 4, 9):
        vi, t = ds.items[i]
        item = ds[i]
        assert [frame_of(item["input"], s) for s in range(3)] == [t] + ds.videos[vi].neighbours[t]


def test_semantic_without_record_is_an_error(fake):
    cfg = fake_cfg(fake, "configA.yaml")
    with pytest.raises(D.DatasetError, match="No selection record"):
        D.DVDTrainDataset(cfg, counts_root=fake, selection_dir=fake / "nothing")


def test_semantic_record_missing_a_video_is_an_error(fake):
    cfg = fake_cfg(fake, "configA.yaml")
    rec_dir = write_record(fake, cfg, videos=("vidA", "vidB"))
    with pytest.raises(D.DatasetError, match="vidC"):
        D.DVDTrainDataset(cfg, counts_root=fake, selection_dir=rec_dir)


def test_semantic_record_made_with_other_settings_is_refused(fake):
    cfg = fake_cfg(fake, "configA.yaml")
    rec_dir = write_record(fake, fake_cfg(fake, "configA.yaml", ["model.neighbours.radius=2"]))
    with pytest.raises(D.DatasetError, match="other settings"):
        D.DVDTrainDataset(cfg, counts_root=fake, selection_dir=rec_dir)


def test_semantic_record_with_other_frame_files_is_refused(fake):
    cfg = fake_cfg(fake, "configA.yaml")
    rec_dir = write_record(fake, cfg)
    for sub in ("input", "GT"):
        (fake / "dvd" / "vidB" / sub / "00002.png").rename(fake / "dvd" / "vidB" / sub / "00009.png")
    with pytest.raises(D.DatasetError, match="differ from the record"):
        D.DVDTrainDataset(cfg, counts_root=fake, selection_dir=rec_dir)


def test_reference_as_own_neighbour_is_rejected():
    with pytest.raises(D.DatasetError, match="own neighbour"):
        D.check_neighbours("v", 3, 10, [2, 3], 2)
    with pytest.raises(D.DatasetError, match="outside"):
        D.check_neighbours("v", 3, 10, [2, 10], 2)
    with pytest.raises(D.DatasetError, match="top_k"):
        D.check_neighbours("v", 3, 10, [2], 2)


def test_unreadable_neighbour_is_an_error_not_a_fill(fake):
    config, extra = adjacent_control()
    ds = eval_ds(fake, "val", config, extra)
    (fake / "dvd" / "valA" / "input" / "00003.png").write_bytes(b"not an image")
    with pytest.raises(D.DatasetError, match="cannot read frame .*00003.png"):
        ds[2]  # frame 3 is the t+1 neighbour of frame 2


def test_neighbour_of_another_size_is_an_error(fake):
    config, extra = adjacent_control()
    ds = eval_ds(fake, "val", config, extra)
    Image.fromarray(np.zeros((H + 2, W, 3), np.uint8)).save(fake / "dvd" / "valA" / "input" / "00001.png")
    with pytest.raises(D.DatasetError, match="frame 1 is"):
        ds[0]


def test_non_rgb_frame_is_an_error(fake):
    ds = eval_ds(fake, "val")
    Image.fromarray(np.zeros((H, W), np.uint8)).save(fake / "dvd" / "valA" / "input" / "00000.png")
    with pytest.raises(D.DatasetError, match="mode L"):
        ds[0]


# Cropping

def undo_augment(chw, item):
    """Undo the sample's flips/rotation (inverse order) on a (C, h, w) array."""
    img = chw.transpose(1, 2, 0)
    if item["aug_rot90"]:
        img = img.transpose(1, 0, 2)
    if item["aug_vflip"]:
        img = img[::-1, :]
    if item["aug_hflip"]:
        img = img[:, ::-1]
    return img.transpose(2, 0, 1)


def _crop_pos_from_pixels(chw, size=(H, W)):
    b = np.round(chw[2] * 255).astype(int)
    h, w = size
    found = [(top, left) for top in range(h - CROP + 1) for left in range(w - CROP + 1)
             if np.array_equal(b, BIG_PATTERN[top:top + CROP, left:left + CROP])]
    assert len(found) == 1, found
    return found[0]


def test_crop_is_at_the_same_place_in_every_input_and_the_target(fake):
    config, extra = adjacent_control()
    ds = train_ds(fake, config, extra)
    for i in range(len(ds)):
        item = ds[i]
        assert item["input"].shape == (9, CROP, CROP) and item["target"].shape == (3, CROP, CROP)
        pos = (item["crop_top"], item["crop_left"])
        assert _crop_pos_from_pixels(undo_augment(item["target"], item)) == pos
        for s in range(3):
            # undoing the SAME transform restores every input: all got the same one
            assert _crop_pos_from_pixels(undo_augment(item["input"][3 * s:3 * s + 3], item)) == pos
        vi, t = ds.items[i]
        r_target = np.unique(np.round(item["target"][0] * 255))
        assert r_target.tolist() == [10 * t + 5]  # target is the SHARP frame t


def test_crop_depends_only_on_seed_epoch_and_index(fake):
    a, b = train_ds(fake), train_ds(fake)
    pos = lambda ds, i: (ds[i]["crop_top"], ds[i]["crop_left"])  # noqa: E731
    assert [pos(a, i) for i in range(len(a))] == [pos(b, i) for i in reversed(range(len(b)))][::-1]
    e0 = [pos(a, i) for i in range(len(a))]
    a.set_epoch(1)
    e1 = [pos(a, i) for i in range(len(a))]
    assert e0 != e1
    c = train_ds(fake, seed=123)
    assert [pos(c, i) for i in range(len(c))] != e0


def test_crop_positions_cover_the_whole_frame():
    tops, lefts = set(), set()
    for i in range(3000):
        t, l = D.crop_position(H, W, CROP, 42, 0, i)
        assert 0 <= t <= H - CROP and 0 <= l <= W - CROP
        tops.add(t)
        lefts.add(l)
    assert tops == set(range(H - CROP + 1)) and lefts == set(range(W - CROP + 1))


def test_crop_larger_than_frame_is_an_error(fake):
    ds = train_ds(fake, extra=[f"training.crop_size={H + 1}"])
    with pytest.raises(D.DatasetError, match="smaller than the crop size"):
        ds[0]


NO_AUG = ["training.augment.hflip=false", "training.augment.vflip=false", "training.augment.rot90=false"]


# Augmentation (flips and 90 degree rotation, training only)

def test_augment_all_eight_transforms_are_distinct_and_used():
    patch = np.arange(4 * 4 * 3, dtype=np.float32).reshape(4, 4, 3)
    outs = {}
    for h in (False, True):
        for v in (False, True):
            for r in (False, True):
                d = {"hflip": h, "vflip": v, "rot90": r}
                outs[(h, v, r)] = D.apply_augment(patch, d).tobytes()
    assert len(set(outs.values())) == 8  # the 8 flips/rotations of a square
    on = {"hflip": True, "vflip": True, "rot90": True}
    seen = Counter(tuple(D.augment_draw(on, 42, 0, i).values()) for i in range(4000))
    assert len(seen) == 8
    assert all(350 < n < 650 for n in seen.values())  # about 1/8 each
    rate = np.mean([D.augment_draw(on, 42, 0, i)["hflip"] for i in range(4000)])
    assert 0.45 < rate < 0.55


def test_augment_matches_numpy_flips_and_rotation():
    patch = np.random.default_rng(1).random((5, 5, 3)).astype(np.float32)
    d = dict.fromkeys(D.AUGMENT_KEYS, False)
    assert np.array_equal(D.apply_augment(patch, {**d, "hflip": True}), np.flip(patch, 1))
    assert np.array_equal(D.apply_augment(patch, {**d, "vflip": True}), np.flip(patch, 0))
    # transpose = rotate 90 degrees then mirror; hflip then transpose is an exact 90 degree turn (anticlockwise)
    assert np.array_equal(D.apply_augment(patch, {**d, "hflip": True, "rot90": True}),
                          np.rot90(patch, k=1, axes=(0, 1)))


def test_augment_switches_off_and_never_changes_the_crop(fake):
    on, off = train_ds(fake), train_ds(fake, extra=NO_AUG)
    for i in range(len(on)):
        a, b = on[i], off[i]
        assert (a["crop_top"], a["crop_left"]) == (b["crop_top"], b["crop_left"])
        assert not (b["aug_hflip"] or b["aug_vflip"] or b["aug_rot90"])
        assert np.array_equal(undo_augment(a["input"], a), b["input"])
        assert np.array_equal(undo_augment(a["target"], a), b["target"])
    assert any(on[i]["aug_rot90"] for i in range(len(on)))


def test_augment_repeats_for_same_seed_epoch_index_and_changes_with_epoch(fake):
    a, b = train_ds(fake), train_ds(fake)
    draws = lambda ds: [tuple(ds[i][f"aug_{k}"] for k in D.AUGMENT_KEYS) for i in range(len(ds))]  # noqa: E731
    first = draws(a)
    assert first == draws(b)
    a.set_epoch(3)
    assert draws(a) != first


def test_every_input_and_target_get_the_same_transform(fake):
    config, extra = adjacent_control()
    ds = train_ds(fake, config, extra)
    for i in range(len(ds)):
        item = ds[i]
        # the position pattern (B channel) must be identical in all 3 inputs and the target
        b = [item["input"][3 * s + 2] for s in range(3)] + [item["target"][2]]
        assert all(np.array_equal(b[0], x) for x in b[1:])


def test_eval_is_never_augmented(fake):
    config, extra = adjacent_control()
    ds = eval_ds(fake, "val", config, extra)
    for t in range(len(ds)):
        item = ds[t]
        assert not any(k.startswith("aug_") for k in item)
        assert np.array_equal(np.round(item["input"][2] * 255).astype(np.uint8), PATTERN)
        assert np.array_equal(np.round(item["target"][2] * 255).astype(np.uint8), PATTERN)


def test_warp_gets_unaugmented_full_frames(fake):
    seen = []

    def warp(video, t, picks, ref, nbs):
        seen.append(np.array_equal(np.round(ref[..., 2] * 255).astype(np.uint8), PATTERN))
        return nbs

    ds = train_ds(fake, "configB.yaml", warp=warp)
    for i in range(len(ds)):
        ds[i]
    assert all(seen) and len(seen) == len(ds)


def test_bad_augment_setting_is_an_error(fake):
    with pytest.raises(D.DatasetError, match="training.augment"):
        train_ds(fake, extra=["training.augment.hflip=1"])


# Evaluation frames and values

def test_eval_is_full_frame_in_order_and_exact(fake):
    ds = eval_ds(fake, "test")
    assert len(ds) == VIDEOS["tstA"]
    for t in range(len(ds)):
        item = ds[t]
        assert item["input"].shape == (3, H, W) and item["target"].shape == (3, H, W)
        assert item["input"].dtype == np.float32
        want = frame_pixels(4, t, sharp=True).transpose(2, 0, 1)
        back = np.round(item["target"] * 255).astype(np.uint8)
        assert np.array_equal(back, want)  # x255 + round recovers the file exactly
        assert item["file"] == f"{t:05d}.png"


def test_eval_requires_full_frame_val_mode(fake):
    with pytest.raises(D.DatasetError, match="full_frame"):
        eval_ds(fake, "val", extra=["training.val_mode=centre_crop"])


# Warping hook

def test_warping_configs_refuse_to_run_without_a_warp(fake):
    cfg = fake_cfg(fake, "configB.yaml")
    with pytest.raises(D.DatasetError, match="no warp function"):
        D.DVDTrainDataset(cfg, counts_root=fake)


def test_warp_sees_full_frames_before_the_crop(fake):
    seen = []

    def warp(video, t, picks, ref, nbs):
        seen.append((video, t, picks, ref.shape, [n.shape for n in nbs]))
        return [n + 0.0 for n in nbs]

    ds = train_ds(fake, "configB.yaml", warp=warp)
    ds[0]
    assert seen == [("vidA", 0, [1, 1], (H, W, 3), [(H, W, 3), (H, W, 3)])]


def test_warp_is_not_given_zero_filled_slots(fake):
    seen = []

    def warp(video, t, picks, ref, nbs):
        seen.append(picks)
        return nbs

    ds = eval_ds(fake, "val", "configB.yaml", ["model.neighbours.missing_fill=zeros"], warp=warp)
    ds[0]
    assert seen == [[1]]


# With torch's DataLoader

def test_dataloader_batches(fake):
    torch = pytest.importorskip("torch")
    from torch.utils.data import DataLoader

    config, extra = adjacent_control()
    ds = train_ds(fake, config, extra)
    dl = DataLoader(ds, batch_size=4, shuffle=True, generator=torch.Generator().manual_seed(0))
    batches = list(dl)
    assert sum(b["input"].shape[0] for b in batches) == len(ds)
    assert batches[0]["input"].shape == (4, 9, CROP, CROP)
    assert batches[0]["input"].dtype == torch.float32
    seen = sorted(int(i) for b in batches for i in b["index"])
    assert seen == list(range(len(ds)))  # each frame exactly once per epoch


def test_dataloader_workers_give_the_same_crops(fake):
    torch = pytest.importorskip("torch")
    from torch.utils.data import DataLoader

    ds = train_ds(fake)
    one = [(int(i), int(t), int(l)) for b in DataLoader(ds, batch_size=3, num_workers=0)
           for i, t, l in zip(b["index"], b["crop_top"], b["crop_left"])]
    two = [(int(i), int(t), int(l)) for b in DataLoader(ds, batch_size=3, num_workers=2)
           for i, t, l in zip(b["index"], b["crop_top"], b["crop_left"])]
    assert one == two


# --------------------------------------------------------------------------
# --------------------------------------------------------------------------

def _check_args(root, out, sets_extra=()):
    sets = [f"paths.dvd_root={root / 'dvd'}", f"training.crop_size={CROP}", "training.num_workers=0",
            "data.frame_source=files"]
    for split, names in SPLITS.items():
        sets += [f"data.splits.{split}={root / 'splits' / f'dvd_{split}.txt'}",
                 f"data.expected_videos.{split}={len(names)}",
                 f"data.expected_frames.{split}={sum(VIDEOS[v] for v in names)}"]
    args = ["--out", str(out), "--counts-root", str(root), "--samples", "5", "--batches", "2"]
    for s in [*sets, *sets_extra]:
        args += ["--set", s]
    return args


# Mixed frame sizes, as in the real DVD (1280x720, 1920x1080, portrait 720x1280)

@pytest.fixture
def mixed(tmp_path):
    make_fake_dvd(tmp_path, sizes=MIXED_SIZES)
    return tmp_path


def test_mixed_sizes_crops_use_each_videos_own_size(mixed):
    config, extra = adjacent_control()
    ds = train_ds(mixed, config, extra)
    for i in range(len(ds)):
        item = ds[i]
        size = MIXED_SIZES.get(item["video"], (H, W))
        assert item["input"].shape == (9, CROP, CROP)
        assert 0 <= item["crop_top"] <= size[0] - CROP and 0 <= item["crop_left"] <= size[1] - CROP
        pos = (item["crop_top"], item["crop_left"])
        for s in range(3):
            assert _crop_pos_from_pixels(undo_augment(item["input"][3 * s:3 * s + 3], item), size) == pos
    # the big landscape video uses its full width: some crops start beyond the small videos' width
    lefts = [ds[i]["crop_left"] for i, (vi, _) in enumerate(ds.items) if ds.videos[vi].name == "vidC"]
    for e in range(1, 20):
        ds.set_epoch(e)
        lefts += [ds[i]["crop_left"] for i, (vi, _) in enumerate(ds.items) if ds.videos[vi].name == "vidC"]
    assert max(lefts) > W - CROP


def test_mixed_sizes_batch_in_training(mixed):
    torch = pytest.importorskip("torch")
    from torch.utils.data import DataLoader

    ds = train_ds(mixed)
    batches = list(DataLoader(ds, batch_size=4, shuffle=True, generator=torch.Generator().manual_seed(0)))
    assert sum(b["input"].shape[0] for b in batches) == len(ds)
    assert all(b["input"].shape[1:] == (3, CROP, CROP) for b in batches)


def test_mixed_sizes_eval_keeps_native_size_with_batch_1(mixed):
    torch = pytest.importorskip("torch")

    ds = eval_ds(mixed, "test")  # tstA is portrait
    h, w = MIXED_SIZES["tstA"]
    assert h > w
    dl = D.eval_loader(ds)
    assert dl.batch_size == 1
    frames = [int(b["frame"]) for b in dl]
    assert frames == list(range(VIDEOS["tstA"]))  # in order
    for b in dl:
        assert b["input"].shape == (1, 3, h, w) and b["target"].shape == (1, 3, h, w)
    with pytest.raises(D.DatasetError, match="batch_size=1"):
        D.eval_loader(ds, batch_size=2)


def test_warp_gets_each_videos_native_size(mixed):
    seen = {}

    def warp(video, t, picks, ref, nbs):
        seen[video] = (ref.shape, [n.shape for n in nbs])
        return nbs

    ds = train_ds(mixed, "configB.yaml", warp=warp)
    for i in range(len(ds)):
        ds[i]
    for v in ("vidA", "vidB", "vidC"):
        h, w = MIXED_SIZES.get(v, (H, W))
        assert seen[v] == ((h, w, 3), [(h, w, 3), (h, w, 3)])
