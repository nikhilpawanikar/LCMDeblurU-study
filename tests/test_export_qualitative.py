"""scripts/export_qualitative.py: crops come out exactly as the sources, the frame table is
complete.
"""

import csv
import importlib.util
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from utils.evaluate import write_visual
from utils.metrics import psnr

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("exq", REPO / "scripts" / "export_qualitative.py")
exq = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exq)

EXPS = ("baseline", "configB")


# Frames are wide so that write_visual's red "centre crop" label stays inside the blurry crop column.
def _fake(tmp_path, h=48, w=320, crop=32, n=3, video="VID", idx=1):
    rng = np.random.default_rng(0)
    dvd, outs = tmp_path / "dvd", tmp_path / "out"
    frames = {}
    for sub in ("input", "GT"):
        (dvd / video / sub).mkdir(parents=True)
        for i in range(n):
            a = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
            Image.fromarray(a).save(dvd / video / sub / f"{i:05d}.png")
            frames[(sub, i)] = a
    outputs = {}
    for k, e in enumerate(EXPS):
        out = np.clip(frames[("GT", idx)].astype(int) + 5 * (k + 1), 0, 255).astype(np.uint8)
        outputs[e] = out
        ev = outs / e / "seed42" / "eval" / "test"
        write_visual(ev / "PRIVATE_visuals", video, idx, frames[("input", idx)], out, frames[("GT", idx)], crop=crop)
    ext = outs / "external" / "shiftnet_s" / "frames" / video
    ext.mkdir(parents=True)
    outputs["shiftnet_s"] = np.clip(frames[("GT", idx)].astype(int) - 3, 0, 255).astype(np.uint8)
    Image.fromarray(outputs["shiftnet_s"]).save(ext / f"{idx:05d}.png")
    (outs / "external" / "shiftnet_s" / "inference.json").write_text('{"status": "finished"}')
    rv = outs / "external" / "rvrt" / "frames" / video   # frames present but the run is unfinished
    rv.mkdir(parents=True)
    Image.fromarray(outputs["shiftnet_s"]).save(rv / f"{idx:05d}.png")
    (outs / "external" / "rvrt" / "inference.json").write_text('{"status": "running"}')
    return dvd, outs, frames, outputs


def _crops(tmp_path, dvd, outs, external=("shiftnet_s", "rvrt"), frames=(("VID", 1),)):
    return exq.export_crops(outs, dvd, "input", "GT", list(EXPS), list(external), list(frames), 42, 32,
                            tmp_path / "exp", log=lambda *a: None)


def test_crops_match_sources(tmp_path):
    dvd, outs, frames, outputs = _fake(tmp_path)
    rows = _crops(tmp_path, dvd, outs)
    assert [r["column"] for r in rows] == ["blurry", "sharp", "baseline", "configB", "shiftnet_s"]  # rvrt unfinished: skipped
    sharp_c = exq.centre_crop(frames[("GT", 1)], 32)
    d = tmp_path / "exp" / "crops"
    for col, src in [("blurry", frames[("input", 1)]), ("sharp", frames[("GT", 1)]),
                     ("baseline", outputs["baseline"]), ("configB", outputs["configB"]),
                     ("shiftnet_s", outputs["shiftnet_s"])]:
        assert np.array_equal(np.asarray(Image.open(d / f"VID_00001_{col}.png")), exq.centre_crop(src, 32)), col
    got = {r["column"]: r["crop_psnr"] for r in rows}
    assert got["configB"] == pytest.approx(psnr(exq.centre_crop(outputs["configB"], 32), sharp_c), abs=1e-4)
    assert got["sharp"] == ""


def test_wrong_frame_index_is_caught(tmp_path):
    dvd, outs, _, _ = _fake(tmp_path)
    for e in EXPS:
        p = outs / e / "seed42" / "eval" / "test" / "PRIVATE_visuals"
        (p / "VID_00001.png").rename(p / "VID_00002.png")
    with pytest.raises(exq.ExportError, match="differs"):
        _crops(tmp_path, dvd, outs, external=(), frames=(("VID", 2),))


def test_missing_panel_and_bad_spec(tmp_path):
    dvd, outs, _, _ = _fake(tmp_path)
    with pytest.raises(exq.ExportError, match="missing"):
        exq.export_crops(outs, dvd, "input", "GT", ["configC"], [], [("VID", 1)], 42, 32, tmp_path / "x",
                         log=lambda *a: None)
    with pytest.raises(exq.ExportError):
        exq.parse_frames("VID-1")
    assert exq.parse_frames(exq.DEFAULT_FRAMES)[2] == ("720p_240fps_2", 70)


def _write(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def test_frame_table_means_over_seeds(tmp_path):
    outs = tmp_path / "out"
    for s, v in [(42, 30.0), (123, 31.0), (2024, 32.0)]:
        ev = outs / "configA" / f"seed{s}" / "eval" / "test"
        _write(ev / "per_frame.csv", ["split", "video", "frame", "file", "height", "width", "psnr", "ssim", "lpips"],
               [{"split": "test", "video": "V", "frame": f, "file": f"{f:05d}.jpg", "height": 4, "width": 4,
                 "psnr": v + f, "ssim": 0.9, "lpips": ""} for f in range(2)])
        _write(ev / "frame_meta.csv", ["video", "frame", "file", "height", "width", "neighbours", "net_ms"],
               [{"video": "V", "frame": f, "file": "", "height": "", "width": "", "neighbours": f"{f + 1} {f + 3}",
                 "net_ms": 1} for f in range(2)])
    rows = exq.frame_table(outs, ["configA"], 42, log=lambda *a: None)
    assert [r["configA_psnr"] for r in rows] == [31.0, 32.0]
    assert rows[1]["configA_neighbours"] == "2 4" and rows[0]["configA_seeds"] == 3
    assert rows[0]["configA_lpips"] == ""
    with pytest.raises(exq.ExportError, match="seed 7"):
        exq.frame_table(outs, ["configA"], 7, log=lambda *a: None)
