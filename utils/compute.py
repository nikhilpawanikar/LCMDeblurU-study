"""Computational cost: parameters, FLOPs/MACs, time per frame, peak memory, device."""

from __future__ import annotations

import json
import platform
import resource
import statistics
import time
from contextlib import contextmanager
from pathlib import Path

FLOP_COUNTER = ("torch.utils.flop_counter.FlopCounterMode; batch 1; matmul/conv/attention only; "
                "1 multiply-add = 2 FLOPs; MACs = FLOPs / 2")


def pick_device(requested: str = "auto") -> str:
    """'auto' -> 'cuda' when a GPU is available, else 'cpu'. Anything else is checked."""
    import torch
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"--device {requested} requested but no CUDA GPU is available")
    return requested


def set_float32_exact(device: str) -> dict:
    """Turn off TF32 so GPU results stay true float32 (TF32 rounds to 10 mantissa bits)."""
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return {"tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
            "tf32_cudnn": torch.backends.cudnn.allow_tf32}


def device_info(device: str) -> dict:
    import torch
    info = {"device": device, "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
            "cpu": platform.processor() or platform.machine(), "torch_threads": torch.get_num_threads()}
    if device.startswith("cuda"):
        idx = torch.device(device).index or 0
        p = torch.cuda.get_device_properties(idx)
        info |= {"gpu_name": p.name, "gpu_memory_total_mib": round(p.total_memory / 2**20),
                 "cudnn": torch.backends.cudnn.version()}
    return info


def count_parameters(module) -> int:
    return int(sum(p.numel() for p in module.parameters()))


def count_flops(fn, *inputs) -> int:
    """FLOPs of one call ``fn(*inputs)`` under no_grad (see FLOP_COUNTER)."""
    import torch
    from torch.utils.flop_counter import FlopCounterMode
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        fn(*inputs)
    return int(fc.get_total_flops())


def model_cost(name: str, module, fn, example_input, role: str) -> dict:
    """Parameters and per-frame FLOPs/MACs of ``fn`` (e.g. model.encode_image) on one frame."""
    flops = count_flops(fn, example_input)
    return {
        "name": name,
        "role": role,   # e.g. "preprocessing (neighbour selection)" or "restoration network"
        "parameters": count_parameters(module),
        "input_shape": list(example_input.shape),
        "flops_per_frame": flops,
        "gflops_per_frame": round(flops / 1e9, 4),
        "macs_per_frame": flops // 2,
        "gmacs_per_frame": round(flops / 2e9, 4),
        "flop_counter": FLOP_COUNTER,
    }


def _sync(device: str) -> None:
    if device.startswith("cuda"):
        import torch
        torch.cuda.synchronize()


class Meter:
    """Accumulates data time and network time per batch for one stage."""

    def __init__(self, device: str):
        self.device = device
        self.batches: list[dict] = []
        self._t0 = time.perf_counter()
        if device.startswith("cuda"):
            import torch
            torch.cuda.reset_peak_memory_stats()

    @contextmanager
    def data(self):
        t = time.perf_counter()
        yield
        self._pending_data = time.perf_counter() - t

    @contextmanager
    def network(self, n_frames: int):
        _sync(self.device)
        t = time.perf_counter()
        yield
        _sync(self.device)
        self.batches.append({"frames": int(n_frames), "network_s": time.perf_counter() - t,
                             "data_s": getattr(self, "_pending_data", 0.0)})
        self._pending_data = 0.0

    def summary(self) -> dict:
        wall = time.perf_counter() - self._t0
        frames = sum(b["frames"] for b in self.batches)
        out = {"frames": frames, "batches": len(self.batches), "wall_s": round(wall, 3),
               "network_s": round(sum(b["network_s"] for b in self.batches), 3),
               "data_s": round(sum(b["data_s"] for b in self.batches), 3)}
        if frames:
            out["frames_per_s_overall"] = round(frames / wall, 3) if wall > 0 else None
            out["ms_per_frame_network_overall"] = round(1000 * out["network_s"] / frames, 3)
            out["ms_per_frame_data_overall"] = round(1000 * out["data_s"] / frames, 3)
        steady = self.batches[1:]
        if self.batches:
            b0 = self.batches[0]
            out["warmup_first_batch"] = {"frames": b0["frames"], "network_s": round(b0["network_s"], 4)}
        if steady:
            per = [b["network_s"] / b["frames"] for b in steady]
            sf = sum(b["frames"] for b in steady)
            out["steady_state"] = {
                "frames": sf,
                "ms_per_frame_network_median_batch": round(1000 * statistics.median(per), 3),
                "ms_per_frame_network_mean": round(1000 * sum(b["network_s"] for b in steady) / sf, 3),
                "ms_per_frame_data_mean": round(1000 * sum(b["data_s"] for b in steady) / sf, 3),
                "frames_per_s_network": round(sf / sum(b["network_s"] for b in steady), 2),
            }
        out |= peak_memory(self.device)
        return out


def peak_memory(device: str) -> dict:
    out = {"peak_process_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)}
    if device.startswith("cuda"):
        import torch
        out["peak_gpu_allocated_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
        out["peak_gpu_reserved_mib"] = round(torch.cuda.max_memory_reserved() / 2**20, 1)
    return out


def write_json(path: str | Path, data: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1, default=str), "utf-8")


def markdown_section(compute: dict) -> str:
    """'Computational cost' section for report.md from a run's compute.json."""
    L = ["## Computational cost", ""]
    dev = compute.get("device", {})
    if dev:
        name = dev.get("gpu_name") or f"CPU ({dev.get('cpu')})"
        L += [f"Device: {dev.get('device')} ({name}); torch {dev.get('torch')}, "
              f"CUDA {dev.get('cuda_runtime')}.", ""]
    for m in compute.get("models", []):
        L += [f"**{m['name']}** ({m.get('role', '?')}): {m['parameters']:,} parameters; input {m['input_shape']}; "
              f"{m['gflops_per_frame']} GFLOPs = {m['gmacs_per_frame']} GMACs per frame.", ""]
    if compute.get("models"):
        L += [f"FLOP counting: {FLOP_COUNTER}.", ""]
    stages = compute.get("stages", {})
    if stages:
        L += ["| stage | frames | wall s | network ms/frame (steady) | data ms/frame (steady) | "
              "frames/s (network) | peak GPU MiB | peak RSS MiB |", "|---|---|---|---|---|---|---|---|"]
        for name, s in stages.items():
            st = s.get("steady_state", {})
            L.append(f"| {name} | {s.get('frames', 0)} | {s.get('wall_s', '')} | "
                     f"{st.get('ms_per_frame_network_mean', 'n/a')} | {st.get('ms_per_frame_data_mean', 'n/a')} | "
                     f"{st.get('frames_per_s_network', 'n/a')} | {s.get('peak_gpu_allocated_mib', 'n/a')} | "
                     f"{s.get('peak_process_rss_mib', 'n/a')} |")
        L += ["", "Network = CLIP forward pass only. Data = reading, decoding, padding and CLIP's "
              "transform on the CPU. Steady state leaves out the first batch (warm-up). "
              "A stage that found its videos already in the record processes 0 frames.", ""]
    steps = compute.get("step_wall_s", {})
    if steps:
        L += ["Wall time per step (s): " + ", ".join(f"{k} {v}" for k, v in steps.items())
              + f"; total {compute.get('total_wall_s')} s.", ""]
    return "\n".join(L)
