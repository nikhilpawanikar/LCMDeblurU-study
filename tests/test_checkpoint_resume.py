"""Resume details that the CPU-only training tests cannot reach on their own."""
import subprocess

import pytest

from utils import checkpoint as C


def _git(root, *args):
    return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True,
                          check=True).stdout.strip()


@pytest.fixture
def repo(tmp_path):
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "t@example.com")
    _git(tmp_path, "config", "user.name", "t")
    for f in ("train.py", "utils/checkpoint.py", "docs/a.md", "models/unet.py"):
        p = tmp_path / f
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("v1\n")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-qm", "one")
    return tmp_path


def _commit(root, files):
    for f in files:
        p = root / f
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(p.read_text() + "x\n" if p.exists() else "new\n")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "change")
    return _git(root, "rev-parse", "HEAD")


def _resume(root, old, new, monkeypatch):
    real = C.changed_files
    monkeypatch.setattr(C, "changed_files", lambda a, b, repo_root=None: real(a, b, root))
    ck = {"fingerprint": "f", "git": {"commit": old, "dirty": False}}
    C.check_resume(ck, "f", {"commit": new, "dirty": False}, root / "last.pt")


def test_resume_allowed_when_only_safe_files_changed(repo, monkeypatch, capsys):
    old = _git(repo, "rev-parse", "HEAD")
    new = _commit(repo, ["utils/checkpoint.py", "docs/a.md", "tests/test_x.py", "README.md"])
    _resume(repo, old, new, monkeypatch)
    assert "resume across commits" in capsys.readouterr().out


@pytest.mark.parametrize("f", ["train.py", "models/unet.py", "configs/x.yaml",
                               "scripts/run_training.py", "docs_extra.py"])
def test_resume_refused_when_training_code_changed(repo, monkeypatch, f):
    old = _git(repo, "rev-parse", "HEAD")
    new = _commit(repo, ["utils/checkpoint.py", f])
    with pytest.raises(C.CheckpointError, match="may affect training"):
        _resume(repo, old, new, monkeypatch)


def test_resume_refused_for_unknown_commit(repo, monkeypatch):
    with pytest.raises(C.CheckpointError, match="could not be listed"):
        _resume(repo, "0" * 40, _git(repo, "rev-parse", "HEAD"), monkeypatch)


def test_set_rng_state_moves_tensors_to_cpu(monkeypatch):
    torch = pytest.importorskip("torch")
    state = C.rng_state()

    class OnGpu:  # stands in for a tensor that map_location="cuda" put on the GPU
        def __init__(self, t):
            self.t = t

        def cpu(self):
            return self.t

    moved = {**state, "torch": OnGpu(state["torch"])}
    if state["cuda"] is not None:
        moved["cuda"] = [OnGpu(s) for s in state["cuda"]]
    torch.manual_seed(1)
    C.set_rng_state(moved)
    a = torch.rand(3)
    C.set_rng_state(state)
    assert torch.equal(a, torch.rand(3))
