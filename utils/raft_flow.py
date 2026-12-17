"""RAFT-Small optical flow, warping and the confidence map (Configs B, C, C without gating)."""

from __future__ import annotations

import numpy as np

RAFT_MODEL = "raft_small"
RAFT_WEIGHTS = "Raft_Small_Weights.C_T_V2"
NUM_FLOW_UPDATES = 12
MULTIPLE = 8
CONF_EPS = 1e-6
WARP = {"function": "torch.nn.functional.grid_sample", "mode": "bilinear",
        "padding_mode": "zeros", "align_corners": True}
STORAGE = {"warped": "uint8, round(clamp(value, 0, 255))",
           "confidence": "uint8, round(255 * confidence); read as value / 255"}

# What utils/raft_flow.py implements; a config asking for anything else is refused.
FLOW_CONFIG = {"model": "raft_small", "direction": "ref_to_neighbour", "confidence_grid": "reference",
               "confidence_formula": "fb_magnitude_normalised", "input_range": [-1, 1]}


class FlowError(RuntimeError):
    """The flow settings, the inputs or a result are not what this code implements."""


def check_flow_config(cfg: dict) -> dict:
    """preprocess.flow of the config must equal FLOW_CONFIG."""
    flow = cfg["preprocess"]["flow"]
    diffs = [f"preprocess.flow.{k} = {flow.get(k)!r}, this code implements {v!r}"
             for k, v in FLOW_CONFIG.items() if flow.get(k) != v]
    if diffs:
        raise FlowError("; ".join(diffs))
    return dict(flow)


def flow_settings() -> dict:
    """The fixed conventions of this module (part of the store's settings hash)."""
    return {"raft_model": RAFT_MODEL, "raft_weights": RAFT_WEIGHTS, "num_flow_updates": NUM_FLOW_UPDATES,
            "raft_batch": 1, "raft_input": "weights.transforms(): uint8 -> [0, 1] -> [-1, 1]",
            "pad_to_multiple": MULTIPLE, "pad_mode": "replicate, bottom/right, cropped back",
            "warp": WARP, "confidence": "exp(-E / (|F_fwd| + |F_bwd warped| + 1e-6)), E = |F_fwd + F_bwd warped|",
            "confidence_eps": CONF_EPS, "storage": STORAGE}


# RAFT

class Raft:
    """RAFT-Small with its weights and transforms, on one device."""

    def __init__(self, device: str = "cuda", model=None, transforms=None):
        import torch
        if model is None:
            from torchvision.models.optical_flow import Raft_Small_Weights, raft_small
            w = Raft_Small_Weights.C_T_V2
            model = raft_small(weights=w, progress=False)
            transforms = w.transforms()
            self.weights_url = w.url
        else:  # tests: a randomly initialised network, no download
            self.weights_url = None
        if transforms is None:
            from torchvision.models.optical_flow import Raft_Small_Weights
            transforms = Raft_Small_Weights.C_T_V2.transforms()
        self.device = device
        self.model = model.eval().to(device)
        self.transforms = transforms
        self._cpu_model = None
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False

    def _inputs(self, a, b):
        """uint8 (1,3,H,W) tensors -> the weights' transforms -> checked [-1, 1] floats."""
        x1, x2 = self.transforms(a, b)
        for x in (x1, x2):
            if not x.dtype.is_floating_point or float(x.min()) < -1.0 - 1e-6 or float(x.max()) > 1.0 + 1e-6:
                raise FlowError(f"RAFT input outside [-1, 1] ({float(x.min())}, {float(x.max())}); "
                                "preprocess.flow.input_range must be [-1, 1]")
        return x1, x2

    def flow(self, a_u8: np.ndarray, b_u8: np.ndarray, device: str | None = None):
        """Flow from image a to image b, float32 tensor (1, 2, H, W) on ``device``: a(x) ~ b(x +
        flow(x)). Inputs uint8 HxWx3, same size.
        """
        import torch
        import torch.nn.functional as F
        device = device or self.device
        model = self.model if device == self.device else self._model_on(device)
        if a_u8.shape != b_u8.shape or a_u8.dtype != np.uint8 or a_u8.ndim != 3:
            raise FlowError(f"RAFT needs two uint8 HxWx3 images of one size, got {a_u8.shape} {b_u8.shape}")
        h, w = a_u8.shape[:2]
        t = lambda x: torch.from_numpy(np.ascontiguousarray(x)).permute(2, 0, 1)[None].to(device)  # noqa: E731
        a, b = t(a_u8), t(b_u8)
        ph, pw = (-h) % MULTIPLE, (-w) % MULTIPLE
        if ph or pw:
            a = F.pad(a.float(), (0, pw, 0, ph), mode="replicate").to(torch.uint8)
            b = F.pad(b.float(), (0, pw, 0, ph), mode="replicate").to(torch.uint8)
        x1, x2 = self._inputs(a, b)
        with torch.no_grad():
            out = model(x1, x2, num_flow_updates=NUM_FLOW_UPDATES)[-1]
        return out[:, :, :h, :w].float()

    def _model_on(self, device: str):
        if device != "cpu":
            raise FlowError(f"no RAFT copy for device {device}")
        if self._cpu_model is None:
            import copy
            self._cpu_model = copy.deepcopy(self.model).to("cpu").eval()
        return self._cpu_model

    def pair(self, ref_u8: np.ndarray, nbr_u8: np.ndarray, fallback_cpu: bool = True) -> dict:
        """Warped neighbour + confidence for one pair (see the module docstring)."""
        import torch
        dev = self.device
        try:
            out = self._pair_on(ref_u8, nbr_u8, dev)
        except torch.OutOfMemoryError:
            if not fallback_cpu or dev == "cpu":
                raise
            torch.cuda.empty_cache()
            dev = "cpu"
            out = self._pair_on(ref_u8, nbr_u8, dev)
        out["device"] = dev
        return out

    def _pair_on(self, ref_u8, nbr_u8, device) -> dict:
        import torch
        fwd = self.flow(ref_u8, nbr_u8, device)
        bwd = self.flow(nbr_u8, ref_u8, device)
        nbr = torch.from_numpy(np.ascontiguousarray(nbr_u8)).permute(2, 0, 1)[None].to(device).float()
        warped, conf, inside = warp_and_confidence(nbr, fwd, bwd)
        return {"warped": to_uint8_image(warped), "confidence": to_uint8_conf(conf),
                "flow_fwd": fwd[0].permute(1, 2, 0).cpu().numpy().astype(np.float32),
                "flow_bwd": bwd[0].permute(1, 2, 0).cpu().numpy().astype(np.float32),
                "inside": inside[0].cpu().numpy()}


# Warping and confidence (pure torch; tested with known shifts)

def sample_grid(flow):
    """grid_sample grid for x + flow(x). flow (N, 2, H, W) in pixels (x then y). Returns (grid (N,
    H, W, 2) in [-1, 1] with align_corners=True, inside mask (N, H, W)).
    """
    import torch
    n, _, h, w = flow.shape
    ys, xs = torch.meshgrid(torch.arange(h, dtype=flow.dtype, device=flow.device),
                            torch.arange(w, dtype=flow.dtype, device=flow.device), indexing="ij")
    x = xs[None] + flow[:, 0]
    y = ys[None] + flow[:, 1]
    inside = (x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1)
    gx = 2.0 * x / max(w - 1, 1) - 1.0
    gy = 2.0 * y / max(h - 1, 1) - 1.0
    return torch.stack((gx, gy), dim=-1), inside


def warp(img, flow):
    """img (N, C, H, W) sampled at x + flow(x) -> (N, C, H, W) on flow's grid, plus inside mask."""
    import torch.nn.functional as F
    if img.shape[-2:] != flow.shape[-2:]:
        raise FlowError(f"image {tuple(img.shape[-2:])} and flow {tuple(flow.shape[-2:])} differ in size")
    grid, inside = sample_grid(flow)
    out = F.grid_sample(img, grid, mode=WARP["mode"], padding_mode=WARP["padding_mode"],
                        align_corners=WARP["align_corners"])
    return out, inside


def warp_and_confidence(nbr, flow_fwd, flow_bwd):
    """nbr (N, 3, H, W) float on the 0..255 scale; flows (N, 2, H, W). Returns warped (N, 3, H, W),
    confidence (N, H, W) in (0, 1], inside (N, H, W).
    """
    import torch
    warped, inside = warp(nbr, flow_fwd)
    bwd_w, _ = warp(flow_bwd, flow_fwd)
    err = torch.linalg.vector_norm(flow_fwd + bwd_w, dim=1)
    mag = torch.linalg.vector_norm(flow_fwd, dim=1) + torch.linalg.vector_norm(bwd_w, dim=1)
    conf = torch.exp(-err / (mag + CONF_EPS))
    return warped, conf, inside


def to_uint8_image(x) -> np.ndarray:
    """(1, 3, H, W) float on the 0..255 scale -> uint8 HxWx3 (rounded, clamped)."""
    import torch
    return x[0].clamp(0, 255).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()


def to_uint8_conf(c) -> np.ndarray:
    """(1, H, W) confidence in [0, 1] -> uint8 HxW = round(255 * c)."""
    import torch
    return (c[0].clamp(0, 1) * 255.0).round().to(torch.uint8).cpu().numpy()


def from_flows(nbr_u8: np.ndarray, flow_fwd: np.ndarray, flow_bwd: np.ndarray, device: str = "cpu") -> dict:
    """Warped neighbour and confidence from stored flows (HxWx2), for the checks."""
    import torch
    t = lambda f: torch.from_numpy(np.ascontiguousarray(f)).permute(2, 0, 1)[None].to(device).float()  # noqa: E731
    nbr = torch.from_numpy(np.ascontiguousarray(nbr_u8)).permute(2, 0, 1)[None].to(device).float()
    warped, conf, inside = warp_and_confidence(nbr, t(flow_fwd), t(flow_bwd))
    return {"warped": to_uint8_image(warped), "confidence": to_uint8_conf(conf), "inside": inside[0].cpu().numpy()}


def psnr_masked(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    """PSNR (8-bit) of two HxWx3 uint8 images over the pixels where mask is true."""
    if not mask.any():
        return float("nan")
    d = a.astype(np.float64)[mask] - b.astype(np.float64)[mask]
    mse = max(float(np.mean(d * d)), 1e-10)
    return float(10.0 * np.log10(255.0 ** 2 / mse))
