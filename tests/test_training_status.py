"""scripts/training_status.py: states, epoch times and time left, from the run files."""

import json

import scripts.training_status as S
from utils.runlock import RunLock


def _run(root, name, seed, status, epochs_s, best=None):
    out = root / "out" / name / f"seed{seed}"
    out.mkdir(parents=True)
    (out / "status.json").write_text(json.dumps({"status": status, "epochs": 30, "best": best or {}}))
    hist = [{"epoch": i + 1, "epoch_s": s, "val_psnr": 30.0 + i} for i, s in enumerate(epochs_s)]
    (out / "history.json").write_text(json.dumps(hist))
    return out


def test_states_and_time_left(tmp_path, capsys):
    _run(tmp_path, "baseline", 42, "finished", [100.0] * 30, {"epoch": 28, "val_psnr": 31.5})
    stopped = _run(tmp_path, "baseline", 123, "running", [100.0, 120.0, 110.0])   # killed: no lock
    running = _run(tmp_path, "adjacent_control", 42, "running", [200.0] * 10)
    _run(tmp_path, "adjacent_control", 123, "failed", [150.0])
    assert S.run_state(stopped)["state"] == "stopped after epoch 3"
    with RunLock(running):
        st = S.run_state(running)
        assert st["state"].startswith("running (pid") and st["median_epoch_s"] == 200.0
        rc = S.main(["--configs", "configs/baseline.yaml", "configs/adjacent_control.yaml",
                     "--seeds", "42", "123", "--set", f"paths.outputs_root={tmp_path / 'out'}"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "finished" in out and "31.5000 (28)" in out and "failed" in out
    # slowest unfinished run: the failed adjacent_control 123 (it must be run again),
    # 29 epochs x 150 s = 4,350 s = 1.2 h
    assert "about 1.2 h = 6.5 credits at 5.39/h" in out
    assert "3 run(s) not finished, 1 running now" in out


def test_not_started(tmp_path, capsys):
    assert S.run_state(tmp_path / "nothing")["state"] == "not started"
    S.main(["--configs", "configs/baseline.yaml", "--seeds", "42", "--set", f"paths.outputs_root={tmp_path}"])
    assert "no epoch has ended yet" in capsys.readouterr().out
