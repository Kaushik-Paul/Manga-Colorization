"""CPU-only post-processing for colorized pages (no model, no GPU quota).

- `restore_original_detail`: keep the source page's line art / text / screentone at
  full resolution and take color from the model output.
- `enhance_color`: make faded model colors richer without touching neutral areas
  (white paper, gray tones, black lines).
- `guard_cool_colors`: tone down green, cyan and blue on characters when the archive's
  colored pages have nothing close to them (green pubic hair, cyan skin).

Both run on the Space's CPU side after the ZeroGPU call, or locally on saved outputs
(see `main/scripts/postprocess_preview.py`) to tune settings for free.
"""

from __future__ import annotations

from collections.abc import Callable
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
_GAMUT_LUMA_PULL = 0.35  # share of bright RGB overflow absorbed by pulling Y toward model_low before scaling chroma
_PAPER_WHITE = 245  # source grayscale >= this counts as pure white paper (margins, gutters)
_PAPER_EDGE_SINGLE = 0.50  # a border component spanning >= 50 % of one edge is a page margin
_PAPER_EDGE_HIT = 0.05  # share of an edge needed to count as touching that edge
_PAPER_EDGE_OPPOSITE = 0.15  # share on two opposite edges (e.g. top + bottom margins)


def paper_margin_mask(src_l: np.ndarray, white_thr: int = _PAPER_WHITE) -> np.ndarray:
    """Soft [0, 1] mask of pure-white page margins and panel gutters connected to the page border.

    Cobra often tints white page margins salmon-pink, peach or cyan from the cover, and
    `_enhance` amplifies it. Non-white pixels are dilated by 1 px before connected-component
    labeling so 1-2 px gaps in panel outlines cannot leak into white-drawn skin. A border
    component is kept only if it spans >= 50 % of one edge, touches >= 3 edges, or spans
    >= 15 % of two opposite edges, so a full-bleed white limb at one corner is left alone."""
    import cv2

    h, w = src_l.shape
    non_white = (src_l < white_thr).astype(np.uint8)
    kernel = np.ones((3, 3), np.uint8)
    white = (cv2.dilate(non_white, kernel, iterations=1) == 0).astype(np.uint8)
    n, comp = cv2.connectedComponents(white, connectivity=4)
    if n <= 1:
        return np.zeros((h, w), dtype=np.float32)
    top, bot, left, right = comp[0, :], comp[-1, :], comp[:, 0], comp[:, -1]
    border_ids = np.unique(np.concatenate([top, bot, left, right]))
    keep = []
    for cid in border_ids:
        if cid == 0:
            continue
        top_f = float((top == cid).mean())
        bot_f = float((bot == cid).mean())
        left_f = float((left == cid).mean())
        right_f = float((right == cid).mean())
        edges_hit = sum(f >= _PAPER_EDGE_HIT for f in (top_f, bot_f, left_f, right_f))
        opposite = (top_f >= _PAPER_EDGE_OPPOSITE and bot_f >= _PAPER_EDGE_OPPOSITE) or (
            left_f >= _PAPER_EDGE_OPPOSITE and right_f >= _PAPER_EDGE_OPPOSITE
        )
        if max(top_f, bot_f, left_f, right_f) >= _PAPER_EDGE_SINGLE or edges_hit >= 3 or opposite:
            keep.append(cid)
    if not keep:
        return np.zeros((h, w), dtype=np.float32)
    mask = np.isin(comp, keep).astype(np.uint8)
    expanded = cv2.dilate(mask, kernel, iterations=1) & (src_l >= white_thr - 10)
    return cv2.GaussianBlur(expanded.astype(np.float32), (3, 3), 0)


def _smoothstep(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    t = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _ycbcr(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("RGB").convert("YCbCr"), dtype=np.float32)


def _to_rgb(ycc: np.ndarray, y_floor: np.ndarray | None = None) -> Image.Image:
    """Convert float YCbCr to RGB while preserving hue on out-of-gamut pixels.

    Independent per-channel clamping clips R at 255 on white-drawn skin and fluids (Y >= 240)
    with warm peach chroma while leaving G and B unclamped, rotating peach ~15-20 deg into
    neon lemon-yellow. When `y_floor` (the model's low-frequency luma) is given, up to
    `_GAMUT_LUMA_PULL` of any bright overflow lowers Y (never below `y_floor`) so white-drawn
    skin stays warm; any remaining overflow scales (Cb, Cr) uniformly so all three channels
    fit inside [0, 255] with the original hue intact."""
    y = ycc[..., 0]
    cb = ycc[..., 1] - 128.0
    cr = ycc[..., 2] - 128.0
    dr = 1.402 * cr
    dg = -0.344136 * cb - 0.714136 * cr
    db = 1.772 * cb
    hi = np.maximum(np.maximum(dr, dg), np.maximum(db, 0.0))
    lo = np.minimum(np.minimum(dr, dg), np.minimum(db, 0.0))
    if y_floor is not None:
        overflow = np.maximum(0.0, y + hi - 255.0)
        y = np.maximum(y - _GAMUT_LUMA_PULL * overflow, np.minimum(y, y_floor))
    s_hi = np.where(hi > 1e-4, np.clip((255.0 - y) / np.maximum(hi, 1e-4), 0.0, 1.0), 1.0)
    s_lo = np.where(lo < -1e-4, np.clip(y / np.maximum(-lo, 1e-4), 0.0, 1.0), 1.0)
    s = np.minimum(s_hi, s_lo)
    rgb = np.stack([y + s * dr, y + s * dg, y + s * db], axis=-1)
    return Image.fromarray(np.ascontiguousarray(np.clip(rgb + 0.5, 0, 255).astype(np.uint8)))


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


def restore_original_detail(
    source: Image.Image,
    colored: Image.Image,
    opts: ColorEnhance | None = None,
    clean_margins: bool = True,
    protect_hint: Image.Image | None = None,
) -> Image.Image:
    """Source luminance (line art, text, screentone) at full input resolution, chroma
    (and optionally some low-frequency shading) from the model output. Pure-white page margins
    and panel gutters connected to the border stay neutral white when `clean_margins` is True;
    pixels inside `protect_hint` (RGBA skin hint) are kept so open-panel white-drawn bare skin
    is never erased back to white."""
    opts = opts or ColorEnhance()
    src_l = source.convert("L")
    col = colored.convert("RGB").resize(src_l.size, Image.LANCZOS)
    ycc = _ycbcr(col)
    src_arr = np.asarray(src_l, dtype=np.float32)
    y = src_arr
    model_low = None
    if opts.shading:
        # Low-frequency difference only: keeps source line/text detail, borrows model shading.
        blur = ImageFilter.GaussianBlur(radius=3)
        model_low = np.asarray(col.convert("L").filter(blur), dtype=np.float32)
        src_low = np.asarray(src_l.filter(blur), dtype=np.float32)
        chroma = np.hypot(ycc[..., 1] - 128.0, ycc[..., 2] - 128.0)
        colored_mask = _smoothstep(chroma, _NEUTRAL_CHROMA, _COLORED_CHROMA)
        y = y + opts.shading * colored_mask * (model_low - src_low)
    ycc[..., 0] = y
    if clean_margins:
        paper = paper_margin_mask(np.asarray(src_l))
        if paper.any():
            if protect_hint is not None:
                import cv2

                alpha = protect_hint.convert("RGBA").getchannel("A")
                if alpha.size != src_l.size:
                    alpha = alpha.resize(src_l.size, Image.NEAREST)
                prot = (np.asarray(alpha) > 127).astype(np.uint8)
                if prot.any():
                    k = max(3, int(src_l.width * 0.01)) | 1
                    prot = cv2.dilate(prot, np.ones((k, k), np.uint8))
                    prot_f = cv2.GaussianBlur(prot.astype(np.float32), (k, k), 0)
                    paper = paper * (1.0 - prot_f)
            keep = 1.0 - paper
            ycc[..., 0] = ycc[..., 0] * keep + src_arr * paper
            ycc[..., 1] = 128.0 + (ycc[..., 1] - 128.0) * keep
            ycc[..., 2] = 128.0 + (ycc[..., 2] - 128.0) * keep
    return _to_rgb(_enhance(ycc, opts), y_floor=model_low)


def composite_passes(
    character: Image.Image, background: Image.Image, mask: np.ndarray, grow: int = 7, feather: float = 4.0
) -> Image.Image:
    """Characters from the series-guided pass, everything else from the library pass.
    The mask is grown slightly so character edges stay in the character pass, then feathered."""
    m = Image.fromarray((np.clip(mask, 0, 1) * 255).astype(np.uint8)).resize(character.size, Image.BILINEAR)
    m = m.filter(ImageFilter.MaxFilter(grow)).filter(ImageFilter.GaussianBlur(feather))
    return Image.composite(character.convert("RGB"), background.convert("RGB").resize(character.size), m)


# ---- palette guard: stray cool colors on characters ----

PALETTE_SIZE = 16  # k-means colors taken from the archive's colored pages
_PALETTE_MIN_CHROMA = 6.0  # reference pixels below this are gray and say nothing about color
_PALETTE_MIN_SHARE = 0.02  # drop tiny clusters (title text, rating badges) that disable the cool guard
BOOTSTRAP_COOL_MIN_SHARE = 0.05  # stricter share for cool clusters from unguarded 0-cover chunk-0 refs
_GUARD_NEAR = 8.0  # chroma distance to the nearest reference color that is left alone
_GUARD_FAR = 20.0  # from this distance on, the pixel is pulled all the way to the nearest reference color
_GUARD_MIN_AREA = 0.002  # pages with fewer outlier pixels skip the character mask (saves ~1 s CPU)


def reference_palette(
    images: list[Image.Image],
    k: int = PALETTE_SIZE,
    seed: int = 0,
    cool_min_share: float = _PALETTE_MIN_SHARE,
) -> np.ndarray | None:
    """The main colors (Cb, Cr offsets from neutral, shape (n, 2)) of the colored reference pages,
    by k-means on their colored pixels, dropping clusters below `_PALETTE_MIN_SHARE` (and cool
    clusters below `cool_min_share`, used by 0-cover bootstrap refs so 2 % unguarded chunk-0 cyan
    streaks don't disable the cool guard). None if too little color."""
    pts = []
    for img in images:
        small = img.convert("RGB")
        small.thumbnail((512, 512))
        c = _ycbcr(small)[..., 1:].reshape(-1, 2) - 128.0
        pts.append(c[np.hypot(c[:, 0], c[:, 1]) > _PALETTE_MIN_CHROMA])
    pts = np.concatenate(pts) if pts else np.empty((0, 2), np.float32)
    if len(pts) < 50 * k:
        return None
    rng = np.random.default_rng(seed)
    if len(pts) > 20000:
        pts = pts[rng.choice(len(pts), 20000, replace=False)]
    centers = pts[rng.integers(len(pts))][None]
    for _ in range(1, k):  # k-means++ seeding
        d = ((pts[:, None] - centers[None]) ** 2).sum(-1).min(1)
        if d.sum() <= 0:
            break
        centers = np.vstack([centers, pts[rng.choice(len(pts), p=d / d.sum())]])
    label = np.zeros(len(pts), dtype=np.intp)
    for _ in range(30):
        label = ((pts[:, None] - centers[None]) ** 2).sum(-1).argmin(1)
        new = np.array([pts[label == i].mean(0) if (label == i).any() else centers[i] for i in range(len(centers))])
        done = np.allclose(new, centers, atol=0.1)
        centers = new
        if done:
            break
    shares = np.bincount(label, minlength=len(centers)) / len(pts)
    is_cool = (
        (centers[:, 1] < -2.0)
        | ((centers[:, 0] > 6.0) & (centers[:, 1] < 6.0))
        | ((centers[:, 0] < -12.0) & (centers[:, 1] < 6.0) & (centers[:, 1] < 0.30 * (-centers[:, 0])))
    )
    need = np.where(is_cool, cool_min_share, _PALETTE_MIN_SHARE)
    kept = centers[shares >= need]
    return (kept if len(kept) else centers).astype(np.float32)


def _cool_outliers(cb: np.ndarray, cr: np.ndarray, palette: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per pixel: pull strength in [0, 1] and the chroma it is pulled to. Cool hues — green/cyan
    (`Cr < -2`), blue/cobalt/indigo (`Cb > 6` with `Cr < 6`), and chartreuse/neon yellow-green
    (`Cb < -10`, `Cr < 6`, `Cr < 0.32 * (-Cb)`) — far from every reference color get pulled to
    the nearest reference color (pixels within `_GUARD_NEAR` have `t = 0` and never move;
    stopping short at `_GUARD_NEAR` left cyan that `_enhance` re-amplified). Warm colors
    (skin, brown/red/golden-blond hair with `Cr >= 6`, pink/magenta) never move."""
    c = np.stack([cb, cr], -1)
    d = np.linalg.norm(c[..., None, :] - palette, axis=-1)
    nearest = palette[d.argmin(-1)]
    dist = d.min(-1)
    t = _smoothstep(dist, _GUARD_NEAR, _GUARD_FAR)
    t *= np.clip((np.hypot(cb, cr) - _NEUTRAL_CHROMA) / 8.0, 0.0, 1.0)  # gray stays gray
    green_cyan = np.clip((-cr - 2.0) / 6.0, 0.0, 1.0)
    blue_indigo = np.clip((cb - 6.0) / 6.0, 0.0, 1.0) * np.clip((6.0 - cr) / 6.0, 0.0, 1.0)
    neg_cb = -cb
    yellow_green = (
        np.clip((neg_cb - 10.0) / 8.0, 0.0, 1.0)
        * np.clip((6.0 - cr) / 6.0, 0.0, 1.0)
        * np.clip((0.32 * neg_cb - cr) / np.maximum(0.16 * neg_cb, 3.0), 0.0, 1.0)
    )
    t *= np.maximum(np.maximum(green_cyan, blue_indigo), yellow_green)
    return t, nearest


def guard_cool_colors(
    colored: Image.Image, palette: np.ndarray | None, character_mask: Callable[[Image.Image], np.ndarray]
) -> tuple[Image.Image, float]:
    """Move stray green/cyan/blue on characters toward the nearest color of the reference pages.

    Cobra sometimes paints skin cyan or hair green when no reference patch fits; the colored
    pages of the archive say which colors the characters really have. Backgrounds are left
    alone (`character_mask`, called only when the page has outlier pixels at all, gives the
    character probability at `colored`'s size). Returns the image and the changed fraction."""
    if palette is None:
        return colored, 0.0
    ycc = _ycbcr(colored)
    cb, cr = ycc[..., 1] - 128.0, ycc[..., 2] - 128.0
    t, target = _cool_outliers(cb, cr, palette)
    if (t > 0.05).mean() < _GUARD_MIN_AREA:
        return colored, 0.0
    t = t * _smoothstep(np.clip(character_mask(colored), 0.0, 1.0), 0.15, 0.50)
    if not (t > 1e-3).any():
        return colored, 0.0
    ycc[..., 1] = cb + t * (target[..., 0] - cb) + 128.0
    ycc[..., 2] = cr + t * (target[..., 1] - cr) + 128.0
    # Untouched pixels keep their exact RGB (the YCbCr round trip is off by a level or two).
    src = np.asarray(colored.convert("RGB"))
    out = np.where((t > 1e-3)[..., None], np.asarray(_to_rgb(ycc)), src)
    return Image.fromarray(np.ascontiguousarray(out)), float((t > 0.05).mean())


def guard_hinted_skin(colored: Image.Image, hint: Image.Image | None) -> tuple[Image.Image, float]:
    """Pull cool/blue/cyan/green patches inside warm bare-skin hints back toward the hint's own
    warm chroma. Covers with blue or purple clothes disable `guard_cool_colors` for those hues,
    so Cobra can still paint sky-blue or cyan patches inside hinted bare skin (e.g. c1cd1d p56);
    neutral pubic-hair hints (`Cb > -4` or `Cr < 6`) and unhinted clothes are never touched."""
    if hint is None:
        return colored, 0.0
    import cv2

    rgba = hint.convert("RGBA")
    alpha = rgba.getchannel("A")
    rgb_hint = rgba.convert("RGB")
    if rgba.size != colored.size:
        alpha = alpha.resize(colored.size, Image.NEAREST)
        rgb_hint = rgb_hint.resize(colored.size, Image.BILINEAR)
    h_ycc = _ycbcr(rgb_hint)
    h_cb, h_cr = h_ycc[..., 1] - 128.0, h_ycc[..., 2] - 128.0
    warm = (np.asarray(alpha) > 127) & (h_cb <= -4.0) & (h_cr >= 6.0)
    if not warm.any():
        return colored, 0.0
    ycc = _ycbcr(colored)
    cb, cr = ycc[..., 1] - 128.0, ycc[..., 2] - 128.0
    cool_cb = _smoothstep(cb, -2.0, 6.0)
    cool_cr = _smoothstep(-cr, -4.0, 4.0)
    neg_cb = -cb
    yellow_green = (
        _smoothstep(neg_cb, 12.0, 20.0)
        * _smoothstep(8.0 - cr, 0.0, 6.0)
        * _smoothstep(0.32 * neg_cb - cr, 0.0, np.maximum(0.16 * neg_cb, 3.0))
    )
    t = np.maximum(np.maximum(cool_cb, cool_cr), yellow_green) * _smoothstep(
        np.hypot(cb, cr), _NEUTRAL_CHROMA, _COLORED_CHROMA
    )
    warm_f = cv2.GaussianBlur(warm.astype(np.float32), (5, 5), 0)
    t = t * warm_f
    if not (t > 1e-3).any():
        return colored, 0.0
    ycc[..., 1] = cb + t * (h_cb - cb) + 128.0
    ycc[..., 2] = cr + t * (h_cr - cr) + 128.0
    src = np.asarray(colored.convert("RGB"))
    out = np.where((t > 1e-3)[..., None], np.asarray(_to_rgb(ycc)), src)
    return Image.fromarray(np.ascontiguousarray(out)), float((t > 0.05).mean())
