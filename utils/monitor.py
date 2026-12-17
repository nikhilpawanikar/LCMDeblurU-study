"""GPU and CPU use sampled in the background into a CSV."""

from __future__ import annotations

import shutil
import subprocess
import threading
import time
from pathlib import Path


def _cpu_times():
    with open("/proc/stat") as f:
        v = [int(x) for x in f.readline().split()[1:]]
    idle = v[3] + (v[4] if len(v) > 4 else 0)
    return sum(v), idle


def _gpu_sample():
    if not shutil.which("nvidia-smi"):
        return {}
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,power.draw",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True,
                             timeout=10).stdout.strip().splitlines()[0]
        u, m, p = [x.strip() for x in out.split(",")]
        return {"gpu_util_pct": float(u), "gpu_mem_used_mib": float(m),
                "gpu_power_w": float(p) if p not in ("[N/A]", "N/A") else None}
    except Exception:  # noqa: BLE001
        return {}


class Monitor:
    """Samples GPU and CPU use every ``every`` seconds into a CSV until stopped."""

    FIELDS = ["t_s", "cpu_busy_pct", "gpu_util_pct", "gpu_mem_used_mib", "gpu_power_w"]

    def __init__(self, path: Path, every: float = 2.0):
        self.path, self.every = path, every
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(timeout=30)

    def _loop(self):
        t0 = time.time()
        last = _cpu_times()
        with open(self.path, "w", encoding="utf-8") as f:
            f.write(",".join(self.FIELDS) + "\n")
            while not self._stop.wait(self.every):
                now = _cpu_times()
                tot, idle = now[0] - last[0], now[1] - last[1]
                last = now
                row = {"t_s": round(time.time() - t0, 1),
                       "cpu_busy_pct": round(100 * (1 - idle / tot), 1) if tot else None, **_gpu_sample()}
                f.write(",".join("" if row.get(k) is None else str(row[k]) for k in self.FIELDS) + "\n")
                f.flush()
