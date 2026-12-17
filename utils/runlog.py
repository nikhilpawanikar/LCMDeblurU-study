"""Logged runs: every stage runs through this, so each result can be traced."""

from __future__ import annotations

import datetime as _dt
import json
import os
import platform
import shlex
import shutil
import socket
import subprocess
import sys
from importlib import metadata
from pathlib import Path
from typing import Sequence

KEY_PACKAGES = ("torch", "torchvision", "open_clip_torch", "numpy", "Pillow", "PyYAML",
                "pytest", "scikit-image", "scipy", "lpips", "opencv-python", "lmdb", "wandb")


class RunError(RuntimeError):
    """A run could not start, or a step failed (the run folder says which)."""


def _utc(fmt: str | None = None) -> str:
    now = _dt.datetime.now(_dt.timezone.utc)
    return now.strftime(fmt) if fmt else now.replace(microsecond=0).isoformat()


def _capture(cmd: Sequence[str], cwd=None) -> str | None:
    try:
        return subprocess.run(list(cmd), cwd=cwd, capture_output=True, text=True,
                              check=True, timeout=120).stdout.strip()
    except Exception:  # noqa: BLE001  (missing tool, not a repo, ...)
        return None


def git_state(repo_root: str | Path) -> dict:
    status = _capture(["git", "status", "--porcelain"], cwd=repo_root)
    return {
        "commit": _capture(["git", "rev-parse", "HEAD"], cwd=repo_root),
        "branch": _capture(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=repo_root),
        "dirty": None if status is None else bool(status),
        "changed_files": [] if not status else status.splitlines(),
    }


def _cpu_model() -> str | None:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or None


def _mem_total() -> str | None:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return None


def environment(repo_root: str | Path) -> dict:
    pkgs = {}
    for name in KEY_PACKAGES:
        try:
            pkgs[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pkgs[name] = None
    gpu = _capture(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                    "--format=csv,noheader"]) if shutil.which("nvidia-smi") else None
    return {
        "git": git_state(repo_root),
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "host": socket.gethostname(),
        "cpu_model": _cpu_model(),
        "cpu_count": os.cpu_count(),
        "memory_total": _mem_total(),
        "gpu": gpu or "none found (no nvidia-smi or no GPU)",
        "packages": pkgs,
    }


class Run:
    def __init__(self, name: str, outputs_root: str | Path, repo_root: str | Path,
                 allow_dirty: bool = False, argv: Sequence[str] | None = None):
        if not name or any(c in name for c in "/\\ "):
            raise RunError(f"run name must be one word without slashes, got {name!r}")
        self.repo_root = Path(repo_root)
        env = environment(self.repo_root)
        if env["git"]["dirty"] and not allow_dirty:
            files = "\n  ".join(env["git"]["changed_files"][:20])
            raise RunError("The repo has uncommitted changes, so the commit hash would not "
                           f"describe the code that runs:\n  {files}\n"
                           "Commit them first (or pass --allow-dirty, which is recorded).")
        env["allow_dirty"] = allow_dirty
        env["argv"] = list(argv) if argv is not None else None
        env["started_utc"] = _utc()
        self.dir = Path(outputs_root) / "runs" / f"{_utc('%Y%m%dT%H%M%SZ')}_{name}"
        if self.dir.exists():
            raise RunError(f"run folder already exists: {self.dir}")
        self.dir.mkdir(parents=True)
        self.name = name
        self.steps: list[dict] = []
        self.notes: dict = {}
        self.status = "running"
        (self.dir / "environment.json").write_text(json.dumps(env, indent=1), "utf-8")
        freeze = _capture([sys.executable, "-m", "pip", "freeze"])
        (self.dir / "pip_freeze.txt").write_text((freeze or "pip freeze failed") + "\n", "utf-8")
        (self.dir / "commands.sh").write_text(
            f"# Run {self.dir.name}\n# commit {env['git']['commit']} dirty={env['git']['dirty']}\n", "utf-8")
        self._write_status()
        print(f"== run folder: {self.dir}", flush=True)

    # ------------------------------------------------------------------
    def _write_status(self) -> None:
        data = {"name": self.name, "status": self.status, "run_dir": str(self.dir),
                "steps": self.steps, "updated_utc": _utc()}
        tmp = self.dir / "status.json.tmp"
        tmp.write_text(json.dumps(data, indent=1), "utf-8")
        os.replace(tmp, self.dir / "status.json")

    def note(self, **items) -> None:
        """Record facts about the run (e.g. which record folder a step wrote)."""
        self.notes.update(items)
        (self.dir / "notes.json").write_text(json.dumps(self.notes, indent=1, default=str), "utf-8")

    def step(self, name: str, cmd: Sequence[str], cwd: str | Path | None = None) -> None:
        """Run one command, show and save its output; raise RunError if it fails."""
        if self.status != "running":
            raise RunError(f"run is already {self.status}")
        cmd = [str(c) for c in cmd]
        cwd = Path(cwd) if cwd else self.repo_root
        n = len(self.steps) + 1
        log = self.dir / f"{n:02d}_{name}.log"
        with open(self.dir / "commands.sh", "a", encoding="utf-8") as f:
            f.write(f"\n# step {n}: {name}\ncd {shlex.quote(str(cwd))} && {shlex.join(cmd)}\n")
        entry = {"n": n, "name": name, "command": shlex.join(cmd), "cwd": str(cwd),
                 "log": log.name, "started_utc": _utc(), "exit_code": None}
        self.steps.append(entry)
        self._write_status()
        print(f"\n== step {n}: {name}\n$ {shlex.join(cmd)}", flush=True)
        t0 = _dt.datetime.now()
        env = dict(os.environ, PYTHONUNBUFFERED="1")
        with open(log, "w", encoding="utf-8") as lf:
            lf.write(f"$ {shlex.join(cmd)}\n")
            try:
                proc = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
            except OSError as e:
                lf.write(f"could not start: {e}\n")
                code = 127
            else:
                for line in proc.stdout:
                    sys.stdout.write(line)
                    lf.write(line)
                code = proc.wait()
            lf.write(f"\n[exit code {code}]\n")
        entry.update(exit_code=code, ended_utc=_utc(),
                     seconds=round((_dt.datetime.now() - t0).total_seconds(), 1))
        if code != 0:
            self.status = "failed"
            self._write_status()
            raise RunError(f"step {n} ({name}) failed with exit code {code}; see {log}")
        self._write_status()

    def save_file(self, src: str | Path, name: str | None = None) -> Path:
        """Copy a result file (e.g. report.md) into the run folder."""
        dst = self.dir / (name or Path(src).name)
        shutil.copy2(src, dst)
        return dst

    def finish(self) -> None:
        self.status = "ok"
        self._write_status()
        print(f"\n== run finished OK: {self.dir}", flush=True)

    def fail(self, message: str) -> None:
        self.status = "failed"
        self.note(failure=message)
        self._write_status()
