"""CPU-only post-processing for colorized pages (no model, no GPU quota).

- `restore_original_detail`: keep the source page's line art / text / screentone at
  full resolution and take color from the model output.
- `enhance_color`: make faded model colors richer without touching neutral areas
  (white paper, gray tones, black lines).

Both run on the Space's CPU side after the ZeroGPU call, or locally on saved outputs
(see `main/scripts/postprocess_preview.py`) to tune settings for free.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from PIL import Image, ImageFilter


@dataclass(frozen=True)
class ColorEnhance:
    """Strength knobs, all 0 = no change.

    vibrance: extra chroma, applied mostly to weakly colored pixels so pale colors gain
        strength while already-saturated ones barely move (avoids neon/clipping).
    depth: darkens colored mid-tones (gamma), so colors read deeper instead of pastel.
        White paper and black lines are unaffected.
    shading: how much of the model's own light/dark shading to blend into the source
        luminance (only used with `restore_original_detail`). The source page is
        grayscale screentone, so pure source luminance makes light areas look washed out.
    """

    vibrance: float = 0.0
    depth: float = 0.0
    shading: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


PRESETS: dict[str, ColorEnhance] = {
    "off": ColorEnhance(),
    "subtle": ColorEnhance(vibrance=0.35, depth=0.15, shading=0.25),
    "medium": ColorEnhance(vibrance=0.6, depth=0.25, shading=0.4),
}
DEFAULT_PRESET = "subtle"

_NEUTRAL_CHROMA = 4.0  # below this (YCbCr units) a pixel counts as gray/white/black
_COLORED_CHROMA = 12.0  # above this the full effect applies
_FULL_CHROMA = 90.0  # roughly a strongly saturated color


def _smoothstep(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    t = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _ycbcr(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("RGB").convert("YCbCr"), dtype=np.float32)


def _to_rgb(ycc: np.ndarray) -> Image.Image:
    arr = np.ascontiguousarray(np.clip(ycc + 0.5, 0, 255).astype(np.uint8))
    return Image.frombytes("YCbCr", (arr.shape[1], arr.shape[0]), arr.tobytes()).convert("RGB")


def _enhance(ycc: np.ndarray, opts: ColorEnhance) -> np.ndarray:
    y, cb, cr = ycc[..., 0], ycc[..., 1] - 128.0, ycc[..., 2] - 128.0
    chroma = np.hypot(cb, cr)
    colored = _smoothstep(chroma, _NEUTRAL_CHROMA, _COLORED_CHROMA)
    if opts.vibrance:
        sat = np.clip(chroma / _FULL_CHROMA, 0.0, 1.0)
        gain = 1.0 + opts.vibrance * colored * (1.0 - sat)
        cb, cr = cb * gain, cr * gain
    if opts.depth:
        y = 255.0 * np.power(np.clip(y / 255.0, 0.0, 1.0), 1.0 + opts.depth * colored)
    return np.stack([y, cb + 128.0, cr + 128.0], axis=-1)


def enhance_color(image: Image.Image, opts: ColorEnhance) -> Image.Image:
    """Apply vibrance/depth to an RGB page. `shading` is ignored here."""
    if not (opts.vibrance or opts.depth):
        return image.convert("RGB")
    return _to_rgb(_enhance(_ycbcr(image), opts))


def restore_original_detail(source: Image.Image, colored: Image.Image, opts: ColorEnhance | None = None) -> Image.Image:
    """Source luminance (line art, text, screentone) at full input resolution, chroma
    (and optionally some low-frequency shading) from the model output."""
    opts = opts or ColorEnhance()
    src_l = source.convert("L")
    col = colored.convert("RGB").resize(src_l.size, Image.LANCZOS)
    ycc = _ycbcr(col)
    y = np.asarray(src_l, dtype=np.float32)
    if opts.shading:
        # Low-frequency difference only: keeps source line/text detail, borrows model shading.
        blur = ImageFilter.GaussianBlur(radius=3)
        model_low = np.asarray(col.convert("L").filter(blur), dtype=np.float32)
        src_low = np.asarray(src_l.filter(blur), dtype=np.float32)
        chroma = np.hypot(ycc[..., 1] - 128.0, ycc[..., 2] - 128.0)
        colored_mask = _smoothstep(chroma, _NEUTRAL_CHROMA, _COLORED_CHROMA)
        y = y + opts.shading * colored_mask * (model_low - src_low)
    ycc[..., 0] = y
    return _to_rgb(_enhance(ycc, opts))


def composite_passes(
    character: Image.Image, background: Image.Image, mask: np.ndarray, grow: int = 7, feather: float = 4.0
) -> Image.Image:
    """Characters from the series-guided pass, everything else from the library pass.
    The mask is grown slightly so character edges stay in the character pass, then feathered."""
    m = Image.fromarray((np.clip(mask, 0, 1) * 255).astype(np.uint8)).resize(character.size, Image.BILINEAR)
    m = m.filter(ImageFilter.MaxFilter(grow)).filter(ImageFilter.GaussianBlur(feather))
    return Image.composite(character.convert("RGB"), background.convert("RGB").resize(character.size), m)
