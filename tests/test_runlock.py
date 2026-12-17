"""utils/runlock.py: one process per run folder, released however the process ends."""

import os
import subprocess
import sys

import pytest

from utils.runlock import RunLock, RunLocked, locked_by


def test_second_lock_on_the_same_run_is_refused(tmp_path):
    with RunLock(tmp_path / "run"):
        assert locked_by(tmp_path / "run") == str(os.getpid())
        with pytest.raises(RunLocked, match=f"pid {os.getpid()}"):
            RunLock(tmp_path / "run").acquire()
    assert locked_by(tmp_path / "run") is None
    with RunLock(tmp_path / "run"):          # free again after release
        pass


def test_lock_of_a_killed_process_does_not_block(tmp_path):
    code = ("import sys, time; sys.path.insert(0, %r); from utils.runlock import RunLock; "
            "RunLock(%r).acquire(); print('locked', flush=True); time.sleep(60)") % (
        os.getcwd(), str(tmp_path / "run"))
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    assert p.stdout.readline().strip() == "locked"
    assert locked_by(tmp_path / "run") == str(p.pid)
    p.kill()                                  # like a credit stop: no clean-up runs
    p.wait()
    assert locked_by(tmp_path / "run") is None
    RunLock(tmp_path / "run").acquire().release()


def test_no_lock_file_means_not_running(tmp_path):
    assert locked_by(tmp_path / "never") is None
