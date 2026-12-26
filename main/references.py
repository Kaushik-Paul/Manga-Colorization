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
    return color_fraction(img) >= threshold and not is_spot_color_manga(img)


PARTIAL_COLOR_MID_SHARE = 0.20  # page must have at least this share of midtone art (excludes white-paper banners)
PARTIAL_COLOR_THRESHOLD = 0.60  # real full-color covers measure 0.00-0.42; partial-color B&W pages 0.76-0.80


def grayscale_midtone_fraction(img: Image.Image) -> float:
    """Share of midtone pixels (45 <= Y <= 238) that are pure grayscale (chroma < 5.0).
    Returns 0.0 when midtones cover less than `PARTIAL_COLOR_MID_SHARE` of the page."""
    thumb = img.convert("RGB")
    thumb.thumbnail((THUMB, THUMB))
    ycc = np.asarray(thumb.convert("YCbCr"), dtype=np.float32)
    y, cb, cr = ycc[..., 0], ycc[..., 1] - 128.0, ycc[..., 2] - 128.0
    mid = (y >= 45.0) & (y <= 238.0)
    if float(mid.mean()) < PARTIAL_COLOR_MID_SHARE:
        return 0.0
    return float((np.hypot(cb[mid], cr[mid]) < 5.0).mean())


def is_partial_color(img: Image.Image) -> bool:
    """True for mostly-grayscale manga pages with only spot color (a single colored character
    cutout like 23725f p2, or colored speech bubbles like 39a28e p59/p60). Excluding them from
    series references prevents their grayscale 3x3 tiles from making Cobra output grayscale."""
    return grayscale_midtone_fraction(img) >= PARTIAL_COLOR_THRESHOLD


def is_spot_color_manga(img: Image.Image) -> bool:
    """True for B&W manga story pages whose only color is flat neon speech bubbles or SFX
    (39a28e p59/p60: gray_mid 0.76-0.79, natural skin <= 0.017). Unlike artist-colored character
    cutouts (23725f p2: natural skin 0.107), these pages should be colorized instead of skipped."""
    return is_partial_color(img) and natural_skin_fraction(img) < 0.03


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


NATURAL_SKIN_THRESHOLD = 0.05  # real color covers measure 0.15-0.78; duotones/banners/empty backs <= 0.018


def natural_skin_fraction(img: Image.Image) -> float:
    """Share of pixels with natural warm skin/flesh tones (excludes high-saturation neon crimson or
    yellow banners and colored speech bubbles)."""
    thumb = img.convert("RGB")
    thumb.thumbnail((THUMB, THUMB))
    hsv_s = np.asarray(thumb.convert("HSV"), dtype=np.float32)[..., 1] / 255.0
    ycc = np.asarray(thumb.convert("YCbCr"), dtype=np.float32)
    y, cb, cr = ycc[..., 0], ycc[..., 1] - 128.0, ycc[..., 2] - 128.0
    return float(((cr > 4.0) & (cb < -2.0) & (y > 80.0) & (y < 248.0) & (hsv_s < 0.65)).mean())


def is_graphic_banner(img: Image.Image) -> bool:
    """True for pure-white-paper neon scanlator credits banners (588ae0 p186) or B&W manga pages
    with only neon-colored speech bubbles (0b721a p60) — no natural skin tones, lots of white
    paper, and mostly high-saturation flat graphics. Real night-lit covers (Gitei) have low white
    paper and low high-sat share, so they stay False."""
    thumb = img.convert("RGB")
    thumb.thumbnail((THUMB, THUMB))
    hsv = np.asarray(thumb.convert("HSV"), dtype=np.float32) / 255.0
    s, v = hsv[..., 1], hsv[..., 2]
    colored = (s > 0.25) & (v > 0.15)
    if not colored.any():
        return False
    white_paper = float(((v > 0.90) & (s < 0.15)).mean())
    hi_sat = float((s[colored] > 0.65).mean())
    return white_paper >= 0.30 and hi_sat >= 0.40 and natural_skin_fraction(thumb) < 0.02


def filter_reference_pages(pages: list[tuple[int, Image.Image]]) -> list[int]:
    """Return indices of colored pages suitable as series references.

    Always drops single-ink monochrome tints (`is_monochrome_tint`), neon white-paper credits or
    colored-bubble banners (`is_graphic_banner`), and partial-color mostly-grayscale manga pages
    (`is_partial_color`, whose grayscale 3x3 tiles poison Cobra into outputting grayscale). When at
    least one remaining page has natural warm skin tones (`natural_skin_fraction >=
    NATURAL_SKIN_THRESHOLD`), drops skinless pages too (purple/pink duotone inner flaps and TOCs
    like 82684a p3/p5/p208, lavender storyboard previews like 437b02 p69, colored-bubble B&W pages
    like 0b721a p61, empty back covers like 3f419e p50) while keeping lone night-lit covers (Gitei)
    when no other color page passes."""
    kept = [
        (i, img)
        for i, img in pages
        if not is_monochrome_tint(img) and not is_graphic_banner(img) and not is_partial_color(img)
    ]
    if not kept:
        return []
    with_skin = [i for i, img in kept if natural_skin_fraction(img) >= NATURAL_SKIN_THRESHOLD]
    return with_skin if with_skin else [i for i, _ in kept]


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
    cool = float((((cr < -6.0) | ((cb > 8.0) & (cr < 4.0))) & (ch > 10.0)).mean())
    if cool > 0.06:
        return -1.0
    return warm + 0.5 * min(cf, 0.5) - 4.0 * cool


def pick_bootstrap_references(images: list[Image.Image], max_refs: int = BOOTSTRAP_REFERENCES) -> list[Image.Image]:
    """Return up to `max_refs` cleanest colored pages from chunk 0 (highest `bootstrap_score` > 0.1)."""
    scored = [(bootstrap_score(img), i, img) for i, img in enumerate(images)]
    kept = [item for item in scored if item[0] > 0.1]
    kept.sort(key=lambda item: (-item[0], item[1]))
    return [img for _, _, img in kept[:max_refs]]
