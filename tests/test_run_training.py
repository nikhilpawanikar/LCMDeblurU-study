"""scripts/run_training.py: planning, worker split, parallel launch and failure reporting."""

import json
import os
import signal
import stat

import pytest

import scripts.run_training as R
from utils import checkpoint as C
from utils.config import load_config


@pytest.fixture(autouse=True)
def restore_sighup():
    """main() ignores SIGHUP for itself and its children; undo that for the test process."""
    old = signal.getsignal(signal.SIGHUP)
    yield
    signal.signal(signal.SIGHUP, old)


def test_workers_split_between_runs():
    assert R.workers_per_run(3, cpus=48) == 15
    assert R.workers_per_run(6, cpus=48) == 7
    assert R.workers_per_run(1, cpus=48) == 16      # capped
    assert R.workers_per_run(8, cpus=4) == 1        # never zero


def test_plan_lists_every_config_and_seed(tmp_path):
    runs = R.plan_runs(["configs/baseline.yaml", "configs/configA.yaml"], [42, 123],
                       [f"paths.outputs_root={tmp_path}"])
    assert [(r["experiment"], r["seed"]) for r in runs] == [
        ("baseline", 42), ("baseline", 123), ("configA", 42), ("configA", 123)]
    assert runs[0]["outputs"] == str(tmp_path / "baseline" / "seed42")
    with pytest.raises(SystemExit):
        R.plan_runs(["configs/baseline.yaml"], [42, 42], [])


def test_worker_count_is_not_part_of_the_resume_fingerprint():
    a = load_config("configs/baseline.yaml", ["training.num_workers=4"])
    b = load_config("configs/baseline.yaml", ["training.num_workers=15"])
    c = load_config("configs/baseline.yaml", ["training.batch_size=8"])
    assert C.config_fingerprint(a, 42) == C.config_fingerprint(b, 42)
    assert C.config_fingerprint(a, 42) != C.config_fingerprint(c, 42)
    assert C.config_fingerprint(a, 42) != C.config_fingerprint(a, 123)


def _stub_python(tmp_path):
    """Stands in for python: records its arguments, sleeps a little, fails for seed 123."""
    p = tmp_path / "fakepython"
    p.write_text("#!/bin/sh\necho \"$@\" >> " + str(tmp_path / "calls.txt") + "\nsleep 1\n"
                 "case \"$*\" in *'--seed 123'*) exit 3;; esac\nexit 0\n")
    p.chmod(p.stat().st_mode | stat.S_IEXEC)
    return str(p)


def test_launch_runs_in_parallel_and_reports_failures(tmp_path, capsys):
    py = _stub_python(tmp_path)
    rc = R.main(["--configs", "configs/baseline.yaml", "--seeds", "42", "123", "2024",
                 "--set", f"paths.outputs_root={tmp_path / 'out'}", "--allow-dirty", "--skip-tests",
                 "--workers-per-run", "5", "--device", "cpu"], python=py)
    assert rc == 1                                    # seed 123 failed
    calls = (tmp_path / "calls.txt").read_text().splitlines()
    assert len(calls) == 3 and all("train.py --config configs/baseline.yaml" in c for c in calls)
    assert all("training.num_workers=5" in c and "--allow-dirty" in c for c in calls)
    run_dir = next((tmp_path / "out" / "runs").iterdir())
    res = json.loads((run_dir / "parallel_runs.json").read_text())
    assert {r["seed"]: r["exit_code"] for r in res} == {42: 0, 123: 3, 2024: 0}
    assert all(r["seconds"] < 2.9 for r in res)       # three 1 s jobs ran at the same time
    assert json.loads((run_dir / "status.json").read_text())["status"] == "failed"
    assert "123" in json.loads((run_dir / "notes.json").read_text())["failure"]


def test_finished_runs_are_not_started_again(tmp_path):
    out = tmp_path / "out" / "baseline" / "seed42"
    out.mkdir(parents=True)
    (out / "status.json").write_text(json.dumps({"status": "finished"}))
    py = _stub_python(tmp_path)
    rc = R.main(["--configs", "configs/baseline.yaml", "--seeds", "42",
                 "--set", f"paths.outputs_root={tmp_path / 'out'}", "--allow-dirty", "--skip-tests",
                 "--device", "cpu"], python=py)
    assert rc == 0 and not (tmp_path / "calls.txt").exists()


def _args(tmp_path, *extra):
    return ["--configs", "configs/baseline.yaml", "configs/adjacent_control.yaml", "--seeds", "42", "123",
            "--set", f"paths.outputs_root={tmp_path / 'out'}", "--set", f"paths.checkpoints_root={tmp_path / 'ck'}",
            "--allow-dirty", "--skip-tests", *extra]


def test_real_launch_without_gpu_is_refused(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(R, "cuda_available", lambda: False)
    py = _stub_python(tmp_path)
    assert R.main(_args(tmp_path), python=py) == 1
    assert "no CUDA GPU" in capsys.readouterr().err
    assert not (tmp_path / "calls.txt").exists() and not (tmp_path / "out" / "runs").exists()
    # an explicit --device cpu is allowed (on purpose)
    R.main(_args(tmp_path, "--device", "cpu"), python=py)
    assert len((tmp_path / "calls.txt").read_text().splitlines()) == 4


def test_run_that_is_already_training_is_refused(tmp_path, capsys):
    from utils.runlock import RunLock
    py = _stub_python(tmp_path)
    with RunLock(tmp_path / "out" / "adjacent_control" / "seed42"):
        assert R.main(_args(tmp_path, "--device", "cpu"), python=py) == 1
    err = capsys.readouterr().err
    assert "adjacent_control seed 42 is already training" in err
    assert not (tmp_path / "calls.txt").exists()


def test_dry_run_prints_the_plan_and_changes_nothing(tmp_path, capsys):
    ck = tmp_path / "ck" / "baseline" / "seed123"
    ck.mkdir(parents=True)
    (ck / "last.pt").write_bytes(b"x")
    assert R.main(_args(tmp_path, "--dry-run"), python=_stub_python(tmp_path)) == 0
    out = capsys.readouterr().out
    assert "4 run(s) at once" in out
    assert "baseline         seed 123   resumes from last.pt" in out
    assert "adjacent_control seed 42    starts at epoch 1" in out
    assert not (tmp_path / "calls.txt").exists() and not (tmp_path / "out" / "runs").exists()


def test_closing_the_terminal_does_not_stop_the_runs(tmp_path):
    """Each train.py inherits 'ignore SIGHUP': a run that receives it carries on."""
    p = tmp_path / "hup_python"
    p.write_text("#!/bin/sh\nkill -HUP $$\necho survived >> " + str(tmp_path / "calls.txt") + "\nexit 0\n")
    p.chmod(p.stat().st_mode | stat.S_IEXEC)
    rc = R.main(_args(tmp_path, "--device", "cpu", "--monitor-every", "0.2"), python=str(p))
    assert rc == 0
    assert (tmp_path / "calls.txt").read_text().split() == ["survived"] * 4
    run_dir = next((tmp_path / "out" / "runs").iterdir())
    res = json.loads((run_dir / "parallel_runs.json").read_text())
    assert {(r["experiment"], r["seed"]) for r in res} == {
        ("baseline", 42), ("baseline", 123), ("adjacent_control", 42), ("adjacent_control", 123)}
    assert all(r["exit_code"] == 0 and r["epochs_done"] == 0 for r in res)
    assert (run_dir / "monitor.csv").read_text().startswith("t_s,cpu_busy_pct")
