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


def is_monochrome_tint(img: Image.Image) -> bool:
    """True for single-ink tinted line-art pages (e.g. indigo or orange tankobon inner covers on
    white paper). Kept untouched in the output archive, but excluded from series references so
    their single ink color doesn't turn hair blue or bodies white (d7cc1c p2, p180-p182).

    A real color page with one hue of skin plus black line art (d7cc1c p178) has neutral black
    ink, so requiring tinted dark ink and virtually no neutral black keeps it as a reference."""
    thumb = img.convert("RGB")
    thumb.thumbnail((THUMB, THUMB))
    hsv = np.asarray(thumb.convert("HSV"), dtype=np.float32) / 255.0
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    colored = (s > 0.25) & (v > 0.15) & (v < 0.97)
    if colored.sum() < 20:
        return False
    white_paper = float(((v > 0.90) & (s < 0.15)).mean())
    if white_paper < 0.30:
        return False
    neutral_black = float(((v < 0.25) & (s < 0.25)).mean())
    if neutral_black >= 0.001:
        return False
    dark = v <= max(float(np.percentile(v, 5)), 0.35)
    if not dark.any() or float(np.median(s[dark])) < 0.30:
        return False
    hist, _ = np.histogram(h[colored], bins=36, range=(0.0, 1.0))
    dom_h = (int(hist.argmax()) + 0.5) / 36.0
    dh = np.abs(h[colored] - dom_h)
    dh = np.minimum(dh, 1.0 - dh)
    return float((dh <= 20.0 / 360.0).mean()) >= 0.85


BOOTSTRAP_REFERENCES = 4  # clean chunk-0 pages reused as series refs on 0-cover archives


def bootstrap_score(img: Image.Image) -> float:
    """Score a colored page as a synthetic series reference for 0-cover archives.

    Prefers pages with clear color and warm skin while penalizing blue/cyan streaks.
    Returns <= 0 for washed-out, near-blank or blue-streaked pages (e.g. cf80c5 p15, p2, p3)."""
    thumb = img.convert("RGB")
    thumb.thumbnail((384, 384))
    cf = color_fraction(thumb)
    if cf < 0.05:
        return -1.0
    ycc = np.asarray(thumb.convert("YCbCr"), dtype=np.float32)
    y, cb, cr = ycc[..., 0], ycc[..., 1] - 128.0, ycc[..., 2] - 128.0
    ch = np.hypot(cb, cr)
    warm = float(((cr > 6.0) & (cb < 2.0) & (y > 90.0) & (y < 245.0)).mean())
    if warm < 0.08:
        return -1.0
    blue = float(((cb > 10.0) & (cr < -4.0) & (ch > 14.0)).mean())
    if blue > 0.06:
        return -1.0
    return warm + 0.5 * min(cf, 0.5) - 4.0 * blue


def pick_bootstrap_references(images: list[Image.Image], max_refs: int = BOOTSTRAP_REFERENCES) -> list[Image.Image]:
    """Return up to `max_refs` cleanest colored pages from chunk 0 (highest `bootstrap_score` > 0.1)."""
    scored = [(bootstrap_score(img), i, img) for i, img in enumerate(images)]
    kept = [item for item in scored if item[0] > 0.1]
    kept.sort(key=lambda item: (-item[0], item[1]))
    return [img for _, _, img in kept[:max_refs]]
