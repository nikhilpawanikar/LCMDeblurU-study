"""RAFT store (utils/flow_store.py, utils/flow_checks.py, scripts/raft_store.py,
scripts/run_raft_store.py) and its use in training and evaluation, on a fake DVD whose content
moves a known number of pixels per frame (no real data, no download).
"""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

import train as T
from dataloaders import dvd as D
from scripts import raft_store as RS
from scripts import run_raft_store as RR
from tests.test_dvd_dataset import CROP, H, SPLITS, VIDEOS, W
from utils import evaluate as E
from utils import flow_checks as FC
from utils import flow_store as S
from utils import neighbours as N
from utils import raft_flow as RF
from utils.config import load_config

REPO = Path(__file__).resolve().parents[1]
SPEED = {"vidA": 2, "vidB": 3, "vidC": 1, "valA": 2, "tstA": 2}   # px per frame, to the right
PAD = 24


def moving_frame(vno: int, video: str, t: int) -> np.ndarray:
    """Frame t: a fixed texture moved SPEED px right per frame: frame_t(x) = tex(x - s*t)."""
    rng = np.random.default_rng(100 + vno)
    small = rng.integers(0, 256, (H // 4 + 2, (W + 2 * PAD) // 4 + 2, 3)).astype(np.uint8)
    tex = np.kron(small, np.ones((4, 4, 1), np.uint8))[:H, :W + 2 * PAD]
    s = SPEED[video] * t
    return np.ascontiguousarray(tex[:, PAD - s:PAD - s + W])


def make_moving_dvd(root: Path) -> None:
    for vno, (name, n) in enumerate(VIDEOS.items()):
        for sub in ("input", "GT"):
            d = root / "dvd" / name / sub
            d.mkdir(parents=True)
            for t in range(n):
                Image.fromarray(moving_frame(vno, name, t)).save(d / f"{t:05d}.png")
    s = root / "splits"
    s.mkdir()
    for split, names in SPLITS.items():
        (s / f"dvd_{split}.txt").write_text("\n".join(names) + "\n")
    lines = lambda names: "".join(f"{v} {VIDEOS[v]} {VIDEOS[v]}\n" for v in names)  # noqa: E731
    (s / "dvd_counts_train.txt").write_text(lines(SPLITS["train_full"]))
    (s / "dvd_counts_test.txt").write_text(lines(SPLITS["test"]))


def sets(root: Path) -> list[str]:
    out = [f"paths.dvd_root={root / 'dvd'}", f"training.crop_size={CROP}", "data.frame_source=files",
           f"paths.lmdb_root={root / 'lmdb'}", f"paths.outputs_root={root / 'out'}",
           f"paths.checkpoints_root={root / 'ck'}", "training.num_workers=0", "training.batch_size=2"]
    for split, names in SPLITS.items():
        out += [f"data.splits.{split}={root / 'splits' / f'dvd_{split}.txt'}",
                f"data.expected_videos.{split}={len(names)}",
                f"data.expected_frames.{split}={sum(VIDEOS[v] for v in names)}"]
    return out


CONFIGS = ("configB.yaml", "configC.yaml", "configC_no_gating.yaml")


def cfg(root, name="configC.yaml", extra=()):
    return load_config(REPO / "configs" / name, sets(root) + list(extra))


def write_clip_record(root: Path, videos=tuple(VIDEOS), seed=0) -> Path:
    c = cfg(root)
    rec = N.default_record_dir(c)
    settings = N.selection_settings(c)
    rng = np.random.default_rng(seed)
    for v in videos:
        emb = rng.normal(size=(VIDEOS[v], 512)).astype(np.float32)
        names = [f"{t:05d}.png" for t in range(VIDEOS[v])]
        N.write_video_record(rec, N.build_video_record(v, names, None, emb, settings), emb)
    return rec


class OracleRaft(RF.Raft):
    """'RAFT' that returns the true global horizontal shift (found by search). sign=-1 returns the
    opposite flow.
    """

    def __init__(self, sign: int = 1, fail_after: int | None = None):
        self.device, self.sign, self.fail_after, self.calls = "cpu", sign, fail_after, 0
        self._cpu_model, self.weights_url = None, None

    def flow(self, a, b, device=None):
        self.calls += 1
        if self.fail_after is not None and self.calls > self.fail_after:
            raise RuntimeError("simulated crash")
        h, w = a.shape[:2]
        best, bd = None, 0
        for d in range(-20, 21):                       # a(x) ~ b(x + d)
            lo, hi = max(0, -d), min(w, w - d)
            if hi - lo < 8:
                continue
            e = float(np.mean((a[:, lo:hi].astype(float) - b[:, lo + d:hi + d].astype(float)) ** 2))
            if best is None or e < best:
                best, bd = e, d
        f = torch.zeros(1, 2, h, w)
        f[:, 0] = self.sign * bd
        return f


def plan(root, only=None):
    return S.Plan([cfg(root, c) for c in CONFIGS], only_videos=only, counts_root=root)


@pytest.fixture
def moving(tmp_path):
    make_moving_dvd(tmp_path)
    write_clip_record(tmp_path)
    return tmp_path


@pytest.fixture
def built(moving):
    p = plan(moving)
    out = S.default_store_path(p.base, p.identity_hash)
    S.build_store(p, out, OracleRaft(), log=lambda m: None, check_space=False)
    return moving, p, out


# Plan: which pairs

def test_pairs_are_the_union_of_what_b_c_and_no_gating_need(moving):
    p = plan(moving)
    c = p.counts()
    n_frames = sum(VIDEOS.values())
    assert c["pairs_per_config"]["configB"] == sum(len(s) for s in p.per_config["configB"].values())
    # B: (t, t-1) and (t, t+1), reflection at the ends gives the same frame twice there (one pair)
    assert c["pairs_per_config"]["configB"] == 2 * n_frames - 2 * len(VIDEOS)
    assert p.per_config["configC"] == p.per_config["configC_no_gating"]
    assert c["pairs_unique"] == sum(len(set(p.per_config["configB"][v]) | set(p.per_config["configC"][v]))
                                    for v in VIDEOS)
    assert c["pairs_shared_saved"] == sum(c["pairs_per_config"].values()) - c["pairs_unique"] > 0
    assert set(c["pairs_by_split"]) == {"train", "val", "test"} and c["pairs_by_split"]["test"] > 0
    assert (0, 1) in p.per_config["configB"]["vidA"] and (4, 3) in p.per_config["configB"]["vidA"]


def test_pairs_come_from_the_clip_record(moving):
    p = plan(moving)
    rec = N.load_video_selection(N.default_record_dir(cfg(moving)), "vidC")
    assert p.per_config["configC"]["vidC"] == {(fr["ref"], j) for fr in rec["frames"] for j in fr["chosen"]}


def test_clip_picks_for_test_are_required(tmp_path):
    make_moving_dvd(tmp_path)
    write_clip_record(tmp_path, videos=("vidA", "vidB", "vidC", "valA"))
    with pytest.raises(S.StoreError, match=r"no picks for 1 video.*tstA.*--splits train,val,test"):
        plan(tmp_path)


def test_size_estimate_and_disk_check(moving, monkeypatch):
    p = plan(moving)
    est = p.bytes_estimate()
    assert est["pairs_bytes"] == p.counts()["pairs_unique"] * H * W * 4
    flow_pairs = sum(1 for v in p.videos for t, _ in p.pairs[v.name] if t in p.flow_refs[v.name])
    assert est["flow_sample_bytes"] == flow_pairs * H * W * 16
    import shutil
    monkeypatch.setattr(shutil, "disk_usage", lambda path: type("U", (), {"free": 10})())
    out = S.default_store_path(p.base, p.identity_hash)
    assert not S.resources(p, out.parent)["disk_ok"]
    with pytest.raises(S.StoreError, match="not enough disk"):
        S.build_store(p, out, OracleRaft(), log=lambda m: None)


def test_sample_refs_spread_over_the_video():
    assert S.sample_refs(9) == [3, 6] and S.sample_refs(2) == [1] and S.sample_refs(5, 0) == []


# Build and read

def test_store_holds_every_pair_keyed_by_file_names(built):
    root, p, out = built
    assert out.exists() and not out.with_name(out.name + ".partial").exists()
    st = S.FlowStore(out)
    assert st.manifest["status"] == "complete" and st.manifest["identity_hash"] == p.identity_hash
    assert st.manifest["clip_record"]["fingerprint"] == p.clip_fp["fingerprint"]
    for v in p.videos:
        rec = st.video(v.name)
        assert rec["frame_files"] == [f.name for f in v.blurry]
        assert [(q["ref"], q["nbr"]) for q in rec["pairs"]] == p.pairs[v.name]
        for t, j in p.pairs[v.name]:
            assert st.has(v.name, f"{t:05d}.png", f"{j:05d}.png")
    assert b"warp/vidA/00002/00003" in set(st.keys())


def test_stored_warp_moves_the_neighbour_onto_the_reference(built):
    root, p, out = built
    st = S.FlowStore(out)
    vno = list(VIDEOS).index("vidA")
    ref = moving_frame(vno, "vidA", 2)
    for j in (1, 3):
        warped, conf = st.read_pair("vidA", "00002.png", f"{j:05d}.png")
        s = SPEED["vidA"] * abs(j - 2)
        inner = slice(s, W - s)
        assert np.array_equal(warped[:, inner], ref[:, inner])
        assert (conf[:, inner] == 255).all()


def test_build_refuses_an_existing_store(built):
    root, p, out = built
    with pytest.raises(S.StoreError, match="already exists"):
        S.build_store(p, out, OracleRaft(), log=lambda m: None, check_space=False)


def test_stopped_build_resumes_and_equals_a_clean_build(moving, tmp_path):
    p = plan(moving)
    out = tmp_path / "resumed"
    with pytest.raises(RuntimeError, match="simulated"):
        S.build_store(p, out, OracleRaft(fail_after=30), log=lambda m: None, check_space=False)
    part = out.with_name(out.name + ".partial")
    assert part.exists() and not out.exists()
    logs = []
    S.build_store(p, out, OracleRaft(), log=logs.append, check_space=False)
    assert any("resuming" in m for m in logs)
    clean = tmp_path / "clean"
    S.build_store(p, clean, OracleRaft(), log=lambda m: None, check_space=False)
    a, b = S.FlowStore(out), S.FlowStore(clean)
    assert sorted(a.keys()) == sorted(b.keys())
    for v in p.videos:
        assert [q["warp_sha256"] for q in a.video(v.name)["pairs"]] == \
               [q["warp_sha256"] for q in b.video(v.name)["pairs"]]


# Reading in training/evaluation: identity, coverage, gating

def test_dataset_gets_warped_times_confidence_or_warped_alone(built):
    root, p, out = built
    st = S.FlowStore(out)
    for name, gated in (("configC.yaml", True), ("configC_no_gating.yaml", False), ("configB.yaml", True)):
        c = cfg(root, name)
        warp, info = S.make_warp(c, ("test",), counts_root=root, log=lambda m: None)
        assert info["gating"] is gated
        ds = D.DVDEvalDataset(c, "test", warp=warp, counts_root=root)
        item = ds[2]
        for slot, j in enumerate(item["neighbours"], start=1):
            w, cf = st.read_pair("tstA", "00002.png", f"{int(j):05d}.png")
            want = w.astype(np.float32) / 255
            if gated:
                want = want * (cf.astype(np.float32) / 255)[..., None]
            got = item["input"][3 * slot:3 * slot + 3].transpose(1, 2, 0)
            assert np.array_equal(got, want)


def test_training_crop_and_augmentation_come_after_the_warp(built):
    root, p, out = built
    c = cfg(root)
    warp, _ = S.make_warp(c, ("train", "val"), counts_root=root, log=lambda m: None)
    tr = D.DVDTrainDataset(c, warp=warp, counts_root=root)
    ev_full = D.DVDEvalDataset(c, "val", warp=warp, counts_root=root)   # same warp, full frames
    tr.set_epoch(3)
    item = tr[0]
    from tests.test_dvd_dataset import undo_augment
    patch = undo_augment(item["input"], item)
    vi, t = tr.items[0]
    v = tr.videos[vi]
    nbs = [S.FlowStore(out).read_pair(v.name, v.blurry[t].name, v.blurry[j].name) for j in v.neighbours[t]]
    top, left = item["crop_top"], item["crop_left"]
    for slot, (w, cf) in enumerate(nbs, start=1):
        want = (w.astype(np.float32) / 255 * (cf.astype(np.float32) / 255)[..., None])[top:top + CROP, left:left + CROP]
        assert np.array_equal(patch[3 * slot:3 * slot + 3].transpose(1, 2, 0), want)
    assert len(ev_full) == VIDEOS["valA"]


def test_changed_clip_picks_are_refused(built):
    root, p, out = built
    write_clip_record(root, videos=("vidB",), seed=7)          # vidB's record rewritten
    with pytest.raises(S.StoreError, match="CLIP picks changed"):
        S.make_warp(cfg(root), ("train",), counts_root=root, log=lambda m: None)


def test_missing_pair_is_an_error(built):
    root, p, out = built
    import lmdb
    env = lmdb.open(str(out), subdir=True)
    with env.begin(write=True) as txn:
        assert txn.delete(b"conf/tstA/00003/00004")
    env.close()
    from dataloaders.frame_lmdb import _close_env
    _close_env(out)
    with pytest.raises(S.StoreError, match=r"lacks 1 pair.*tstA 00003.png->00004.png"):
        S.make_warp(cfg(root, "configB.yaml"), ("test",), counts_root=root, log=lambda m: None)
    S.make_warp(cfg(root, "configB.yaml"), ("train", "val"), counts_root=root, log=lambda m: None)


def test_measurement_store_and_incomplete_store_are_refused(moving):
    p = plan(moving, only=["vidA", "tstA"])
    out = S.default_store_path(p.base, p.identity_hash)          # as if it had the full name
    S.build_store(p, out, OracleRaft(), log=lambda m: None, check_space=False)
    with pytest.raises(S.StoreError, match="only some videos"):
        S.make_warp(cfg(moving), ("test",), counts_root=moving, log=lambda m: None)


def test_warp_is_refused_for_configs_without_warping(moving):
    with pytest.raises(S.StoreError, match="use_warping is false"):
        S.needs_of(cfg(moving, "configA.yaml"))


# Checks

def test_all_checks_pass_on_a_correct_store(built):
    root, p, out = built
    res = FC.run_checks(S.FlowStore(out), p, OracleRaft(), spot_n=5, log=lambda m: None)
    assert res["pass"], json.dumps(res, default=str)[:2000]
    d = res["direction"]
    assert d["videos_pass"] == len(VIDEOS) and d["videos_fail"] == 0
    assert all(r["gain_db_reversed_vs_unwarped"] < 0 for r in d["videos"])
    assert res["coverage"]["pairs_stored"] == p.counts()["pairs_unique"]
    assert res["spot_check"]["identical"] == res["spot_check"]["pairs"] >= 3   # one per frame size at least
    md = FC.report_md(res)
    assert "PASS" in md and "| tstA | test |" in md


def test_reversed_flow_store_fails_the_direction_test(moving, tmp_path):
    p = plan(moving)
    out = tmp_path / "reversed"
    S.build_store(p, out, OracleRaft(sign=-1), log=lambda m: None, check_space=False)
    d = FC.direction(S.FlowStore(out), p, log=lambda m: None)
    assert not d["pass"] and d["videos_fail"] == len(VIDEOS)


def test_tampered_value_fails_integrity_and_spot_check(built):
    root, p, out = built
    import lmdb
    from dataloaders.frame_lmdb import _close_env
    env = lmdb.open(str(out), subdir=True)
    with env.begin(write=True) as txn:
        k = b"warp/vidA/00002/00003"
        a = np.frombuffer(txn.get(k), np.uint8).copy()
        a[: a.size // 2] = 0
        txn.put(k, a.tobytes())
    env.close()
    _close_env(out)
    st = S.FlowStore(out)
    assert not FC.integrity(st, p, log=lambda m: None)["pass"]
    pairs = [(v, q) for v in p.videos for q in st.video(v.name)["pairs"]]
    sp = FC.spot_check(st, p, OracleRaft(), n=len(pairs), log=lambda m: None)
    assert not sp["pass"] and sp["failures"][0]["video"] == "vidA"


def test_no_motion_video_is_not_a_failure(tmp_path, monkeypatch):
    monkeypatch.setitem(SPEED, "vidB", 0)
    make_moving_dvd(tmp_path)
    write_clip_record(tmp_path)
    p = plan(tmp_path)
    out = tmp_path / "s"
    S.build_store(p, out, OracleRaft(), log=lambda m: None, check_space=False)
    d = FC.direction(S.FlowStore(out), p, log=lambda m: None)
    row = next(r for r in d["videos"] if r["video"] == "vidB")
    assert row["verdict"] == "no motion" and d["pass"]


# Training and evaluation use the store

def test_train_records_the_store_and_a_resume_needs_the_same_one(built, tmp_path):
    root, p, out = built
    c = cfg(root, extra=["training.epochs=1"])
    od = tmp_path / "o"
    warp, info = T.warp_from_store(c, od, log=lambda m: None, counts_root=root)
    assert json.loads((od / "flow_store.json").read_text())["manifest_fingerprint"] == info["manifest_fingerprint"]
    rec = json.loads((od / "flow_store.json").read_text())
    rec["manifest_fingerprint"] = "0" * 64
    (od / "flow_store.json").write_text(json.dumps(rec))
    with pytest.raises(S.StoreError, match="same store"):
        T.warp_from_store(c, od, log=lambda m: None, counts_root=root)


def test_config_c_trains_and_scores_from_the_store(built):
    root, p, out = built
    c = cfg(root, extra=["training.epochs=1", "experiment.name=smoke_c"])
    from utils.config import run_dirs
    warp, _ = T.warp_from_store(c, run_dirs(c, 42)["outputs"], log=lambda m: None, counts_root=root)
    T.Trainer(c, 42, device="cpu", allow_dirty=True, counts_root=root, warp=warp, log=lambda m: None).run()
    res = E.evaluate_run(c, 42, "test", "cpu", lpips=False, frames_per_video=2, allow_dirty=True,
                         code_mode="config_only", bench=(1, 1), bench_frame=(32, 48), counts_root=root,
                         log=lambda m: None)
    assert res["raft_store"]["path"] == str(out) and res["splits"]["test"]["frames"] == 2
    f = run_dirs(c, 42)["outputs"] / "flow_store.json"
    rec = json.loads(f.read_text())
    rec["manifest_fingerprint"] = "1" * 64
    f.write_text(json.dumps(rec))
    with pytest.raises(E.EvalError, match="trained with the RAFT store"):
        E.evaluate_run(c, 42, "test", "cpu", lpips=False, frames_per_video=2, allow_dirty=True,
                       code_mode="config_only", bench=(1, 1), bench_frame=(32, 48), counts_root=root,
                       log=lambda m: None)


def test_code_check_ignores_flow_code_only_for_runs_without_warping(tmp_path):
    import subprocess
    r = tmp_path / "repo"
    (r / "utils").mkdir(parents=True)
    (r / "models").mkdir()
    (r / "models" / "unet.py").write_text("a = 1\n")
    g = lambda *a: subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", *a], cwd=r,  # noqa: E731
                                  check=True, capture_output=True, text=True).stdout.strip()
    g("init", "-q")
    g("add", ".")
    g("commit", "-qm", "one")
    trained = {"commit": g("rev-parse", "HEAD"), "dirty": False}
    (r / "utils" / "flow_store.py").write_text("x = 1\n")
    (r / "utils" / "raft_flow.py").write_text("x = 1\n")
    g("add", ".")
    g("commit", "-qm", "raft store")
    assert E.check_code(trained, r, uses_flow=False)["changed_network_files"] == []
    with pytest.raises(E.EvalError, match="utils/flow_store.py"):
        E.check_code(trained, r, uses_flow=True)


# Command line and logged runner

def test_cli_plan_build_check(moving, monkeypatch, capsys):
    monkeypatch.setattr(RS, "make_raft", lambda device: OracleRaft())
    common = sum((["--set", s] for s in sets(moving)), []) + ["--counts-root", str(moving)]
    assert RS.main(["plan", "--json", str(moving / "plan.json"), *common]) == 0
    plan_json = json.loads((moving / "plan.json").read_text())
    assert plan_json["counts"]["pairs_unique"] == plan(moving).counts()["pairs_unique"]
    assert RS.main(["build", "--no-flops", "--no-space-check", "--compute-json", str(moving / "c.json"), *common]) == 0
    comp = json.loads((moving / "c.json").read_text())
    assert comp["stages"]["raft_store_build"]["pairs"] == plan_json["counts"]["pairs_unique"]
    assert RS.main(["check", "--spot", "3", "--report-dir", str(moving / "rep"), *common]) == 0
    assert json.loads((moving / "rep" / "store_check.json").read_text())["pass"]
    assert RS.main(["build", "--videos", "vidA,tstA", "--no-flops", "--no-space-check", *common]) == 0
    assert (Path(plan_json["store"]).parent / (Path(plan_json["store"]).name + "_measure")).exists()


def test_runner_steps():
    m = RR.plan_steps("measure", Path("/r"), py="py", device="cuda")
    names = [n for n, _ in m]
    assert names == ["tests", "clip_test", "plan", "build", "check"]
    clip = dict(m)["clip_test"]
    assert "train,val,test" in clip and RR.CLIP_CONFIG in clip
    assert all("--videos" in dict(m)[n] for n in ("plan", "build", "check"))
    f = RR.plan_steps("full", Path("/r"), py="py")
    assert [n for n, _ in f] == ["tests", "plan", "build", "check"]
    assert all("--videos" not in c for _, c in f) and "24" in dict(f)["check"]


def test_runner_report_from_measure_outputs(moving, monkeypatch):
    monkeypatch.setattr(RS, "make_raft", lambda device: OracleRaft())
    d = moving / "run"
    common = sum((["--set", s] for s in sets(moving)), []) + ["--counts-root", str(moving), "--videos", "vidC,tstA"]
    assert RS.main(["plan", "--json", str(d / "plan.json"), *common]) == 0
    assert RS.main(["build", "--no-flops", "--no-space-check", "--compute-json", str(d / "compute.json"), *common]) == 0
    assert RS.main(["check", "--spot", "2", "--report-dir", str(d), *common]) == 0
    text = RR.report(d, "measure", 0.79)
    assert "Checks: **PASS**" in text and "FULL store (all videos)" in text and "credits" in text
    assert "_measure" in json.loads((d / "plan.json").read_text())["store"]
