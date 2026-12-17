"""Tests for utils/compute.py and the CLIP cost measurement (needs torch; open_clip optional)."""

import json
import time
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from utils import compute as C  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def test_flops_of_linear_layer_are_two_per_multiply_add():
    lin = torch.nn.Linear(10, 7, bias=False)
    x = torch.zeros(1, 10)
    assert C.count_flops(lin, x) == 2 * 10 * 7
    cost = C.model_cost("lin", lin, lin, x, role="test")
    assert cost["parameters"] == 70 and cost["macs_per_frame"] == 70
    assert cost["input_shape"] == [1, 10] and "2 FLOPs" in cost["flop_counter"]


def test_flops_of_conv_layer():
    conv = torch.nn.Conv2d(3, 8, 3, padding=1, bias=False)
    x = torch.zeros(1, 3, 16, 16)
    assert C.count_flops(conv, x) == 2 * (3 * 3 * 3) * 8 * 16 * 16


def test_meter_separates_data_and_network_time_and_warmup():
    m = C.Meter("cpu")
    for _ in range(3):
        with m.data():
            time.sleep(0.02)
        with m.network(4):
            time.sleep(0.01)
    s = m.summary()
    assert s["frames"] == 12 and s["batches"] == 3
    assert s["data_s"] >= 0.06 and s["network_s"] >= 0.03 and s["data_s"] > s["network_s"]
    assert s["steady_state"]["frames"] == 8                       # first batch left out
    assert 2.0 <= s["steady_state"]["ms_per_frame_network_mean"] < 10
    assert s["peak_process_rss_mib"] > 0 and "peak_gpu_allocated_mib" not in s


def test_pick_device_and_info():
    dev = C.pick_device("auto")
    assert dev == ("cuda" if torch.cuda.is_available() else "cpu")
    assert C.pick_device("cpu") == "cpu"
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="no CUDA GPU"):
            C.pick_device("cuda")
    info = C.device_info("cpu")
    assert info["device"] == "cpu" and info["torch"] == torch.__version__


def test_markdown_section_lists_models_and_stages():
    compute = {"device": {"device": "cuda", "gpu_name": "NVIDIA L4", "torch": "x", "cuda_runtime": "13.0"},
               "models": [{"name": "CLIP", "role": "preprocessing", "parameters": 1000, "input_shape": [1, 3, 224, 224],
                           "gflops_per_frame": 8.7, "gmacs_per_frame": 4.35}],
               "stages": {"select_full_frame": {"frames": 5000, "wall_s": 100.0,
                                                "steady_state": {"ms_per_frame_network_mean": 2.0,
                                                                 "ms_per_frame_data_mean": 15.0,
                                                                 "frames_per_s_network": 500.0},
                                                "peak_gpu_allocated_mib": 900.0, "peak_process_rss_mib": 3000.0}},
               "step_wall_s": {"tests": 5.0}, "total_wall_s": 300.0}
    md = C.markdown_section(compute)
    assert "NVIDIA L4" in md and "4.35 GMACs" in md and "| select_full_frame | 5000 |" in md
    assert "total 300.0 s" in md


def test_real_clip_cost_and_selection_on_fake_video(tmp_path):
    """ViT-B-32 with random weights (no download): known size, and a full select run with
    compute.json.
    """
    pytest.importorskip("open_clip")
    import numpy as np
    import yaml
    from PIL import Image

    from scripts import select_neighbours as S
    from utils import neighbours as N
    from utils.config import load_config

    settings = N.selection_settings(load_config(REPO / "configs" / "configA.yaml")) | {"clip_pretrained": None}
    enc = S.ClipEncoder(settings, "cpu", None)
    assert enc.cost["parameters"] == 87_849_216               # ViT-B/32 image tower
    assert 8.5 < enc.cost["gflops_per_frame"] < 9.0           # about 4.4 GMACs, as usually quoted
    assert enc.cost["input_shape"] == [1, 3, 224, 224]
    assert enc.float32 == {"tf32_matmul": False, "tf32_cudnn": False}

    root = tmp_path / "dvd" / "720p_240fps_5"
    rng = np.random.default_rng(0)
    for sub in ("input", "GT"):
        (root / sub).mkdir(parents=True)
    for i in range(100):
        img = Image.fromarray(rng.integers(0, 255, size=(36, 64, 3), dtype=np.uint8))
        for sub in ("input", "GT"):
            img.save(root / sub / f"{i:05d}.png")
    conf = tmp_path / "cfg.yaml"
    conf.write_text(yaml.safe_dump({"base": str(REPO / "configs" / "configA.yaml"),
                                    "paths": {"dvd_root": str(tmp_path / "dvd"),
                                              "outputs_root": str(tmp_path / "out")}}))
    cj = tmp_path / "compute_smoke.json"
    assert S.main(["--config", str(conf), "--splits", "val", "--limit-videos", "1",
                   "--compute-json", str(cj), "--stage-name", "smoke_test", "--batch-size", "32"],
                  encoder=enc) == 0
    c = json.loads(cj.read_text())
    st = c["stages"]["smoke_test"]
    assert st["frames"] == 100 and st["batches"] == 4 and st["steady_state"]["frames"] == 68
    assert c["models"][0]["parameters"] == 87_849_216 and c["device"]["device"] == "cpu"
