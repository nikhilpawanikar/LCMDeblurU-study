"""Pad full frames so the U-Net can downsample them, then crop back before scoring."""

from __future__ import annotations


def required_multiple(down_levels: int) -> int:
    if not isinstance(down_levels, int) or down_levels < 0:
        raise ValueError(f"down_levels must be an integer >= 0, got {down_levels!r}")
    return 2 ** down_levels


def pad_to_multiple(x, multiple: int):
    """(N, C, H, W) tensor -> (padded tensor, (H, W)). Reflection on bottom and right only."""
    import torch.nn.functional as F
    h, w = int(x.shape[-2]), int(x.shape[-1])
    ph, pw = (-h) % multiple, (-w) % multiple
    if ph == 0 and pw == 0:
        return x, (h, w)
    if ph >= h or pw >= w:
        raise ValueError(f"reflection padding of {ph}x{pw} needs a frame larger than {h}x{w}")
    return F.pad(x, (0, pw, 0, ph), mode="reflect"), (h, w)


def crop_back(y, size: tuple[int, int]):
    """Undo pad_to_multiple on the network output: keep the top-left H x W."""
    h, w = size
    if y.shape[-2] < h or y.shape[-1] < w:
        raise ValueError(f"output {tuple(y.shape[-2:])} is smaller than the frame {size}")
    return y[..., :h, :w]
