"""Tests for utils/runlog.py (logged runs) and the CLIP measurement step plan."""

import json
import subprocess
import sys

import pytest
from pathlib import Path

from utils.runlog import Run, RunError

PY = sys.executable


def git_repo(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    for cmd in (["git", "init", "-q"], ["git", "config", "user.email", "t@example.com"],
                ["git", "config", "user.name", "t"]):
        subprocess.run(cmd, cwd=repo, check=True)
    (repo / "a.txt").write_text("x\n")
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)
    return repo


def test_clean_run_records_everything(tmp_path):
    repo = git_repo(tmp_path)
    run = Run("demo", tmp_path / "out", repo, argv=["demo.py"])
    run.step("hello", [PY, "-c", "import sys; print('hello'); print('warn', file=sys.stderr)"])
    run.note(record="/x/y")
    run.finish()
    d = run.dir
    assert d.parent == tmp_path / "out" / "runs" and d.name.endswith("_demo")
    log = (d / "01_hello.log").read_text()
    assert "hello" in log and "warn" in log and "[exit code 0]" in log
    st = json.loads((d / "status.json").read_text())
    assert st["status"] == "ok" and st["steps"][0]["exit_code"] == 0
    env = json.loads((d / "environment.json").read_text())
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True,
                          text=True).stdout.strip()
    assert env["git"]["commit"] == head and env["git"]["dirty"] is False
    assert env["python"] and "packages" in env and env["argv"] == ["demo.py"]
    assert "hello" in (d / "commands.sh").read_text()
    assert (d / "pip_freeze.txt").exists()
    assert json.loads((d / "notes.json").read_text())["record"] == "/x/y"


def test_dirty_repo_is_refused_unless_allowed(tmp_path):
    repo = git_repo(tmp_path)
    (repo / "a.txt").write_text("changed\n")
    with pytest.raises(RunError, match="uncommitted changes"):
        Run("demo", tmp_path / "out", repo)
    assert not (tmp_path / "out").exists()
    run = Run("demo", tmp_path / "out", repo, allow_dirty=True)
    env = json.loads((run.dir / "environment.json").read_text())
    assert env["git"]["dirty"] is True and env["allow_dirty"] is True
    assert any("a.txt" in f for f in env["git"]["changed_files"])


def test_run_stops_at_first_failing_step(tmp_path):
    repo = git_repo(tmp_path)
    run = Run("demo", tmp_path / "out", repo)
    run.step("ok", [PY, "-c", "print(1)"])
    with pytest.raises(RunError, match="step 2 \\(bad\\) failed with exit code 3"):
        run.step("bad", [PY, "-c", "import sys; print('boom'); sys.exit(3)"])
    with pytest.raises(RunError, match="already failed"):
        run.step("never", [PY, "-c", "print(2)"])
    st = json.loads((run.dir / "status.json").read_text())
    assert st["status"] == "failed" and [s["exit_code"] for s in st["steps"]] == [0, 3]
    assert "boom" in (run.dir / "02_bad.log").read_text()
    assert not (run.dir / "03_never.log").exists()


def test_missing_program_is_a_failed_step(tmp_path):
    run = Run("demo", tmp_path / "out", git_repo(tmp_path))
    with pytest.raises(RunError, match="exit code 127"):
        run.step("nothing", ["definitely-not-a-program-xyz"])


def test_clip_measurement_plan_covers_all_steps():
    from scripts.run_clip_measurement import CROP, plan
    steps = plan("configs/configA.yaml", py="python", run_dir=Path("/r"), device="auto")
    assert [n for n, _ in steps] == ["tests", "smoke_test", "select_full_frame",
                                     "select_centre_crop", "analyse"]
    cmds = dict(steps)
    sm = cmds["smoke_test"]
    assert sm[sm.index("--splits"):sm.index("--splits") + 4] == ["--splits", "val", "--limit-videos", "1"]
    assert "--set" not in cmds["select_full_frame"] and CROP in cmds["select_centre_crop"]
    assert cmds["analyse"][-2:] == ["--compare-set", CROP]
    assert all("test" not in c[c.index("--splits") + 1].split(",")
               for n, c in steps if "--splits" in c)        # never the test split


def test_collect_compute_merges_steps(tmp_path):
    from scripts.run_clip_measurement import collect_compute
    repo = git_repo(tmp_path)
    run = Run("demo", tmp_path / "out", repo)
    run.step("smoke_test", [PY, "-c", "print(1)"])
    model = {"name": "CLIP", "parameters": 5}
    for name, frames in (("smoke_test", 100), ("select_full_frame", 5608)):
        (run.dir / f"compute_{name}.json").write_text(json.dumps(
            {"stages": {name: {"frames": frames}}, "models": [model], "device": {"device": "cuda"}}))
    c = collect_compute(run, 12.34)
    assert c["stages"] == {"smoke_test": {"frames": 100}, "select_full_frame": {"frames": 5608}}
    assert c["models"] == [model] and c["device"] == {"device": "cuda"}
    assert list(c["step_wall_s"]) == ["smoke_test"] and c["total_wall_s"] == 12.3


def test_select_steps_write_compute_files():
    from scripts.run_clip_measurement import SELECT_STEPS, plan
    cmds = dict(plan("configs/configA.yaml", py="python", run_dir=Path("/r"), device="cuda"))
    for name in SELECT_STEPS:
        assert cmds[name][cmds[name].index("--compute-json") + 1] == f"/r/compute_{name}.json"
        assert cmds[name][cmds[name].index("--device") + 1] == "cuda"
