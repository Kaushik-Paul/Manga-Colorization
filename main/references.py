"""Find pages that are already in color (e.g. a colored cover) to use as references."""

from __future__ import annotations

import numpy as np
from PIL import Image

THUMB = 256


def color_fraction(img: Image.Image) -> float:
    """Share of pixels that are clearly colored (saturated and not near-black/white).
    Computed on a small thumbnail, so it is cheap."""
    thumb = img.convert("RGB")
    thumb.thumbnail((THUMB, THUMB))
    hsv = np.asarray(thumb.convert("HSV"), dtype=np.float32) / 255.0
    s, v = hsv[..., 1], hsv[..., 2]
    return float(((s > 0.25) & (v > 0.15) & (v < 0.97)).mean())


def is_color_page(img: Image.Image, threshold: float = 0.02) -> bool:
    return color_fraction(img) >= threshold
