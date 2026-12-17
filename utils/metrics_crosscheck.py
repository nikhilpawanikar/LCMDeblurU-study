"""An independent SSIM, used only to cross-check the skimage call in utils/metrics.py."""

from __future__ import annotations

import numpy as np


def ssim_reference(a: np.ndarray, b: np.ndarray) -> float:
    from scipy.ndimage import gaussian_filter
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    vals = []
    for c in range(3):
        x, y = a[..., c].astype(np.float64), b[..., c].astype(np.float64)

        def f(z):
            return gaussian_filter(z, sigma=1.5, truncate=3.5, mode="reflect")

        mx, my = f(x), f(y)
        sxx, syy, sxy = f(x * x) - mx * mx, f(y * y) - my * my, f(x * y) - mx * my
        s = ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx * mx + my * my + c1) * (sxx + syy + c2))
        vals.append(s[5:-5, 5:-5].mean())
    return float(np.mean(vals))
