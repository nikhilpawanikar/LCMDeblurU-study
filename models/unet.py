"""The restoration network: the paper's small U-Net ("SimpleUNet")."""

from __future__ import annotations

import torch
from torch import nn

OUTPUT_MODES = ("residual", "direct")


def _conv(cin: int, cout: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(cin, cout, 3, stride=stride, padding=1)


class SimpleUNet(nn.Module):
    def __init__(self, in_channels: int, out_channels: int = 3, base_channels: int = 64,
                 down_levels: int = 1, output: str = "residual"):
        super().__init__()
        for name, v, lo in (("in_channels", in_channels, 1), ("out_channels", out_channels, 1),
                            ("base_channels", base_channels, 1), ("down_levels", down_levels, 1)):
            if isinstance(v, bool) or not isinstance(v, int) or v < lo:
                raise ValueError(f"{name} must be an integer >= {lo}, got {v!r}")
        if output not in OUTPUT_MODES:
            raise ValueError(f"output must be one of {OUTPUT_MODES}, got {output!r}")
        if output == "residual" and (out_channels != 3 or in_channels < 3):
            raise ValueError("residual output adds the reference frame (input channels 0..2), "
                             "so it needs out_channels 3 and at least 3 input channels")
        self.in_channels, self.out_channels = in_channels, out_channels
        self.base_channels, self.down_levels, self.output = base_channels, down_levels, output
        ch = [base_channels * 2 ** i for i in range(down_levels + 1)]

        self.enc0 = nn.Sequential(_conv(in_channels, ch[0]), nn.ReLU(), _conv(ch[0], ch[0]), nn.ReLU())
        self.downs = nn.ModuleList(
            nn.Sequential(_conv(ch[i - 1], ch[i], stride=2), nn.ReLU(), _conv(ch[i], ch[i]), nn.ReLU())
            for i in range(1, down_levels + 1))
        # ups[j] / decs[j] bring level (down_levels - j) back to level (down_levels - j - 1)
        self.ups = nn.ModuleList(nn.ConvTranspose2d(ch[i], ch[i - 1], 2, stride=2)
                                 for i in range(down_levels, 0, -1))
        decs = []
        for i in range(down_levels, 0, -1):
            c = ch[i - 1]
            last = _conv(c, out_channels) if i == 1 else nn.Sequential(_conv(c, c), nn.ReLU())
            decs.append(nn.Sequential(_conv(2 * c, c), nn.ReLU(), last))
        self.decs = nn.ModuleList(decs)

    @property
    def multiple(self) -> int:
        """H and W must be divisible by this."""
        return 2 ** self.down_levels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != self.in_channels:
            raise ValueError(f"expected (N, {self.in_channels}, H, W), got {tuple(x.shape)}")
        h, w = x.shape[-2:]
        if h % self.multiple or w % self.multiple:
            raise ValueError(f"H and W must be divisible by {self.multiple} (down_levels "
                             f"{self.down_levels}), got {h}x{w}; pad with utils/padding.py")
        skips = [self.enc0(x)]
        for down in self.downs:
            skips.append(down(skips[-1]))
        y = skips.pop()
        for up, dec in zip(self.ups, self.decs):
            y = dec(torch.cat([skips.pop(), up(y)], dim=1))
        if self.output == "residual":
            y = y + x[:, :3]
        return y


def build_model(cfg: dict) -> SimpleUNet:
    """The network for a loaded config (utils.config.load_config)."""
    from utils.config import input_channels
    m = cfg["model"]
    if m["name"] != "simple_unet":
        raise ValueError(f"model.name = {m['name']!r}; only simple_unet exists")
    return SimpleUNet(in_channels=input_channels(cfg), out_channels=3,
                      base_channels=int(m["base_channels"]), down_levels=int(m["down_levels"]),
                      output=m["output"])


# Maps the layer names of earlier SimpleUNet checkpoints (conv1/conv2/up/conv3)
# onto down_levels=1.
OLD_KEY_MAP = {"conv1.": "enc0.", "conv2.": "downs.0.", "up.": "ups.0.", "conv3.": "decs.0."}


def convert_old_state_dict(old: dict) -> dict:
    out = {}
    for k, v in old.items():
        for a, b in OLD_KEY_MAP.items():
            if k.startswith(a):
                out[b + k[len(a):]] = v
                break
        else:
            raise KeyError(f"unexpected key in old SimpleUNet state dict: {k}")
    return out
