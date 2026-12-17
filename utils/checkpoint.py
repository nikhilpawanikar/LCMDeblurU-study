"""Checkpoints that a stopped run can resume from exactly, and that say what made them."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np

CHECKPOINT_FORMAT = "lcmdeblur-ckpt-v1"
# Config keys that may change on resume without changing what is trained.
IGNORED_FOR_FINGERPRINT = ("_meta",)
IGNORED_NESTED = (("training", "num_workers"), ("evaluation", "scoring_processes"))


class CheckpointError(RuntimeError):
    """A checkpoint is missing, unreadable, or belongs to a different setup."""


def config_fingerprint(cfg: dict, seed: int) -> str:
    """sha256 of the resolved config (without loader metadata) plus the run's seed."""
    c = {k: v for k, v in cfg.items() if k not in IGNORED_FOR_FINGERPRINT}
    c = copy.deepcopy(c)
    for section, key in IGNORED_NESTED:
        if isinstance(c.get(section), dict):
            c[section].pop(key, None)
    c["seed"] = int(seed)
    blob = json.dumps(c, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()


def rng_state() -> dict:
    import torch
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def set_rng_state(state: dict) -> None:
    import torch
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    # torch wants CPU ByteTensors here. A checkpoint loaded with map_location="cuda"
    # (a resume on a GPU) has moved these tensors to the GPU, so bring them back.
    torch.set_rng_state(state["torch"].cpu())
    if state.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


def save_checkpoint(path: str | Path, payload: dict) -> Path:
    import torch
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save({"format": CHECKPOINT_FORMAT, **payload}, tmp)
    os.replace(tmp, path)
    return path


def load_checkpoint(path: str | Path, map_location="cpu") -> dict:
    import torch
    path = Path(path)
    if not path.is_file():
        raise CheckpointError(f"no checkpoint at {path}")
    try:
        # weights_only=False: the file also holds RNG states and history written by this code.
        ck = torch.load(path, map_location=map_location, weights_only=False)
    except Exception as e:
        raise CheckpointError(f"cannot read checkpoint {path}: {e}") from e
    if not isinstance(ck, dict) or ck.get("format") != CHECKPOINT_FORMAT:
        raise CheckpointError(f"{path} is not a {CHECKPOINT_FORMAT} checkpoint")
    return ck


# Files that may change between a run and its resume (they only touch how
# checkpoints are read or written, tests and docs).
RESUME_SAFE_FILES = ("utils/checkpoint.py",)
RESUME_SAFE_DIRS = ("tests/", "docs/")


def resume_safe(path: str) -> bool:
    return (path in RESUME_SAFE_FILES or path.startswith(RESUME_SAFE_DIRS)
            or ("/" not in path and path.endswith(".md")))


def changed_files(old: str | None, new: str | None, repo_root=None) -> list[str] | None:
    """Files that differ between two commits, or None if git cannot tell."""
    import subprocess
    if not old or not new:
        return None
    if repo_root is None:
        from utils.config import REPO_ROOT as repo_root
    try:
        out = subprocess.run(["git", "diff", "--name-only", old, new], cwd=repo_root,
                             capture_output=True, text=True, check=True, timeout=60).stdout
    except Exception:  # noqa: BLE001  (unknown commit, not a repo, no git)
        return None
    return [line.strip() for line in out.splitlines() if line.strip()]


def check_resume(ck: dict, fingerprint: str, git: dict, path: Path, allow_dirty: bool = False) -> None:
    """Refuse to resume a checkpoint written under another config, seed or code commit."""
    if ck.get("fingerprint") != fingerprint:
        raise CheckpointError(
            f"{path} was written with a different config or seed (fingerprint "
            f"{str(ck.get('fingerprint'))[:12]} vs now {fingerprint[:12]}). Start a new run "
            "(another experiment name or an empty checkpoint folder) instead of resuming.")
    old = (ck.get("git") or {}).get("commit")
    if old != git.get("commit"):
        changed = changed_files(old, git.get("commit"))
        outside = None if changed is None else [f for f in changed if not resume_safe(f)]
        if changed is None or outside:
            why = ("the files changed between them could not be listed" if changed is None
                   else "these changed files may affect training: " + ", ".join(outside[:10]))
            raise CheckpointError(
                f"{path} was written by commit {old} but the code is now at {git.get('commit')}; "
                f"{why}. Check out that commit to resume, or start a new run.")
        print(f"resume across commits {str(old)[:12]} -> {str(git.get('commit'))[:12]}: only "
              f"resume-safe files changed ({', '.join(changed) or 'none'})", flush=True)
    if not allow_dirty and ((ck.get("git") or {}).get("dirty") or git.get("dirty")):
        raise CheckpointError("resuming needs a clean working tree on both sides "
                              "(the commit alone does not describe uncommitted code)")
