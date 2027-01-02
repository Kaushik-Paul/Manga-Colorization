"""Hair drift fix: after a job, recolor hair that drifted away from its character's usual color.

Cobra sometimes gives a character another character's hair color on a page: the woman's dark
bob in Gitei got blond streaks from the blond brother-in-law on the cover, and the mom in Tomo
Mama DeliHeal got red hair on a few pages. One page can't tell who is who, but the whole job
can: most pages color each character right, so their colors become the reference.

1. Identity. Each head (deepghs `anime_head_detection`) on a grayscale page gets a CCIP feature
   (deepghs `ccip_onnx`, a character-identity model), as does each head on the colored pages
   (the covers). Similarity to the cover heads is smoothed over each head's 10 most similar
   heads on other pages, so a character's many appearances vote together. A head is assigned
   to a cover character only when it is clearly closest to it and near the top of that
   character's similarities (`assign`).
2. Profile. For every character with enough heads, the most common output chroma (Cb, Cr) of
   its hair in each gray band of the page (AnimeSeg hair touching the head box).
   A character whose cover hair is black (mostly dark on the colored cover, in a region no other
   cover head shares) takes the cover's color instead: Cobra often drifts black hair to brown or
   wine red on most pages, so the majority can't be trusted there.
3. Fix. A head whose hair is far from its character's profile while most of its similar heads
   agree with the profile gets the profile's chroma, by the page's gray, on its hair (for a
   black-haired cover character, every assigned head far from the cover's color). Luma (and
   so line art and shading) is kept. Only hair at the head's own drawn tone (plus enclosed
   highlights) changes, so touching hair of another character and props AnimeSeg calls hair stay.

Tested on 5 archives (2026-11-29, CPU only, on the stored outputs): Gitei's woman back to black
on most pages and the brother-in-law back to blond where he went gray or blue; Tomo Mama's mom
back to black (p44); Shinkansen's navy streaks black. Guards came from regressions in that test:
a minimum head count per character (blond boys paled toward a 5-head cover character), the
character's hair tone range (a brown-haired boy and a bald old man went gray), and hair drawn in
the skin's tone (a blushing face went gray). Any failure leaves the pages as they are.

Black cover hair (2026-11-29): the current pipeline (reference tiles, skin references and hints,
no scene library) colored the Tomo Mama mom's black hair brown or wine red on most pages, so her
profile was brown and the fix turned her few black heads brown. With the cover's black: 60 heads
on 40 pages back to black, no other character touched; no other tested archive has such a cover
head (dark share at most 0.55 there, 0.85 for her). On a 17-page live job the identity gate let
other dark-haired characters through (a red-haired girl turned mauve, a brown bob blue-black):
their own similarity to the cover head was 0.55-0.66, hers 0.71-0.88, so only heads at 0.68 or
more skip the neighbor vote. Dark hair's own shadows and ink (darker than the head's hair tone minus
50) kept a red tint on her hair's edges; they are part of the region now (reddish dark hair pixels
left on DeliHeal p21, 26, 48, 50: −45 to −76 %; no other tested archive changed visibly).
"""

from __future__ import annotations

import logging
import threading
import time
import zlib
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

import numpy as np
from huggingface_hub import hf_hub_download
from PIL import Image, ImageFilter

from main.colorizer.skin_hints import HEAD_SCORE, Box, SkinHinter, _session

log = logging.getLogger(__name__)

CCIP_REPO = "deepghs/ccip_onnx"
CCIP_REVISION = "eb2acdd29af1703388d3d0c04221add322bc9110"
CCIP_FILE = "ccip-caformer_b36-24/model_feat.onnx"
CCIP_SIZE = 384
CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)

SEG_HAIR = 3
SEG_SKIN_FACE = (1, 2)

NEIGHBORS = 10  # similar heads on other pages that vote on a head's identity
SELF_WEIGHT = 0.2  # identity = 0.2 * own cover similarity + 0.8 * neighbors' (20 rounds)
MARGIN = 0.02  # best cover character must beat the second by this
TOP_SLACK = 0.12  # ... and be within this of that character's 95th percentile (calibrated for b36-24)
MIN_HEADS = 15  # a character needs this many assigned heads for a profile
EDGES = (0, 60, 120, 170, 210, 256)  # page gray bands
CENTERS = np.array([30, 90, 145, 190, 233], np.float32)
BAND_PIXELS = 200  # hair pixels a band needs in one head to count
BAND_HEADS = 5  # heads a band needs for the profile
BAND0_SHARE = 0.3  # check band 0 (< 60 gray) separately when it holds at least this share of the hair
NEAR = 10.0  # mean chroma distance to the profile that counts as "already right"
STREAK_SAMPLES = 256  # deterministic pixel sample per head to catch partial streaks (< 50 % of a band)
STREAK_DIST = 22.0  # per-pixel chroma distance from profile that counts as a drifted streak
STREAK_SHARE = 0.20  # share of sampled hair pixels above STREAK_DIST (355eed p30:3 = 38 %; clean <= 11 %)
SUPPORT = 0.25  # share of a head's neighbors that must match the profile
MIN_HAIR = 300  # hair pixels a head needs
TONE_RANGE = 25  # half-width of a character's hair tone range, at least (else 1.5 IQR)
# Solid-black hair (median < DARK_SOLID_TONE) is clamped at 0 so its IQR collapses to ~3 and
# `med + TONE_RANGE` rejects glossy screentone close-ups of the same black hair (23a198 p30/p34
# at gray 59-79). Lift the ceiling to DARK_SHADED_TONE (still below brown/blond hair and bald heads).
DARK_SOLID_TONE = 40.0
DARK_SHADED_TONE = 85.0
SKIN_TONE_GAP = 20  # hair this close to the skin's gray can't be told from it ...
# ... unless AnimeSeg cleanly separates abundant hair (>= 30 % of head box) alongside the face
# (white-drawn blonde hair on white skin: 09f31d p13/19/20/24/28/35 measure 45-62 % hair).
SKIN_TONE_MIN_HAIR = 0.30
REGION_TONE = 50  # hair that gets fixed: within this of the head's hair gray ...
HIGHLIGHT_TONE = 150  # ... plus enclosed pixels at least this far from it (white highlights)
DARK_HAIR_TONE = 110  # ... and, for hair drawn darker than this, every darker hair pixel (shadows, ink)
BLACK_LUMA = 60  # cover hair darker than this counts as black ...
BLACK_SHARE = 0.7  # ... when this share of a cover head's hair is
BLACK_PIXELS = 2000  # cover hair a head needs for that
BLACK_CHROMA = 6.0  # largest chroma taken from black cover hair (a blue sheen reads black, not navy)
BLACK_SIMILARITY = 0.68  # own CCIP similarity cap to skip the neighbor vote
# Stylized full-color covers have a larger color-to-gray gap on b36-24 (e.g. 355eed p95=0.59 vs
# non-cover heads <= 0.38); adapt per character down to this floor via p95_own - TOP_SLACK.
BLACK_SIMILARITY_FLOOR = 0.48
# When a black-haired cover character drifts on most pages, a borderline head (0.62-0.679, e.g.
# b630de/3f419e p8, p27, p30) has drifted neighbors so color support fails, even when its neighbors
# are confirmed same-character heads (own >= black_sim) at high cross-page CCIP similarity.
BLACK_NEIGHBOR_SIMILARITY = 0.62
BLACK_NEIGHBOR_PAIR = 0.75
BLACK_NEIGHBOR_MIN = 5
BLACK_NEIGHBOR_SHARE = 0.5
# Turned/upside-down heads of a black-haired cover character have lower gray-to-color similarity
# (fce53c p4-p41: own 0.48-0.62) yet match the grayscale centroid of her confirmed (own >= hi_sim)
# heads at 0.84-0.92, while other characters sit <= 0.75 (b63ac2 second wife: 0.71-0.75).
BLACK_PROTO_MIN = 5
BLACK_PROTO_SIM = 0.80
BLACK_PROTO_MARGIN = 0.08
# Non-black colored cover hair (e.g. 978031 purple catgirl, 11597e indigo heroine, c1cd1d purple
# heroine): Cobra often drifts non-black cover hair to brown/neutral on the majority of pages, so
# page consensus locks in the drifted color. On naturally-lit covers (`is_natural_skin_chroma`),
# an unshared cover head with clear chroma overrides the consensus when the consensus drifted far
# in hue or washed out to near-neutral, using the same identity confirmation gates as black cover
# hair. Off-tone close-ups (c1cd1d p32/37/48 drawn in light screentone when small panels are solid
# black) also qualify when their grayscale prototype gap to every other character is unambiguous.
COVER_HAIR_MIN_CHROMA = 10.0
COVER_HAIR_DRIFT_DIST = 16.0
COVER_HAIR_DRIFT_HUE = 35.0
COVER_HAIR_WASHED_RATIO = 0.40
COVER_HAIR_BAND_HUE = 40.0
COVER_HAIR_BAND_SHARE = 0.04
COVER_OUT_OF_RANGE_MARGIN = 0.25
LOCAL_NEIGHBORS = 15  # candidate cross-page neighbors for unassigned or off-range heads
LOCAL_SIM = 0.78  # minimum CCIP similarity for a same-character local neighbor
LOCAL_MIN_HEADS = 5  # same-tone cross-page neighbors needed to form a local hair profile
LOCAL_NEAR = 16.0  # minimum chroma drift from the local profile (clear drift only)
LOCAL_AGREE = 0.5  # share of those neighbors that must match their own consensus profile
NEUTRAL_DARK_CHROMA = 8.0  # solid-black hair already this neutral is never pulled toward warmer neighbors
SPARSE_HAIR_SHARE = 0.05  # head box below this grayscale AnimeSeg hair share retries on colored page/crop


def ccip_crop(box: Box, size: tuple[int, int]) -> tuple[int, int, int, int]:
    """Square around the head, as wide as its longer side."""
    w, h = size
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    s = max(box[2] - box[0], box[3] - box[1]) / 2
    return int(max(0, cx - s)), int(max(0, cy - s)), int(min(w, cx + s)), int(min(h, cy + s))


class CCIP:
    """deepghs CCIP feature extractor (same preprocessing as imgutils' `ccip_extract_feature`)."""

    def __init__(self) -> None:
        t = time.perf_counter()
        self.session = _session(hf_hub_download(CCIP_REPO, CCIP_FILE, revision=CCIP_REVISION))
        self.input_name = self.session.get_inputs()[0].name
        self._lock = threading.Lock()
        log.info("CCIP loaded in %.1fs", time.perf_counter() - t)

    def feature(self, image: Image.Image) -> np.ndarray:
        rgb = image.convert("RGB").resize((CCIP_SIZE, CCIP_SIZE), Image.BILINEAR)
        data = (np.asarray(rgb, np.float32) / 255.0 - CLIP_MEAN) / CLIP_STD
        with self._lock:
            out = self.session.run(None, {self.input_name: data.transpose(2, 0, 1)[None]})[0]
        return out.reshape(-1).astype(np.float32)


# ---- identity ----


def assign(features: np.ndarray, pages: list[int], covers: np.ndarray) -> np.ndarray:
    """Cover character per page head (-1: none). `features` (heads x d) and `covers` (chars x d)
    are CCIP features; a head's neighbors are the most similar heads on other pages."""
    f = features / np.linalg.norm(features, axis=1, keepdims=True)
    c = covers / np.linalg.norm(covers, axis=1, keepdims=True)
    sim = f @ c.T
    page = np.asarray(pages)
    pair = f @ f.T
    pair[page[:, None] == page[None, :]] = -np.inf
    k = min(NEIGHBORS, len(f) - 1)
    nn = np.argsort(-pair, axis=1)[:, :k]
    valid = np.isfinite(np.take_along_axis(pair, nn, axis=1))
    x = sim.copy()
    for _ in range(20):
        votes = np.where(valid[..., None], x[nn], 0).sum(1) / np.maximum(valid.sum(1), 1)[:, None]
        x = SELF_WEIGHT * sim + (1 - SELF_WEIGHT) * votes
    best = x.argmax(1)
    ordered = np.sort(x, axis=1)
    margin = ordered[:, -1] - ordered[:, -2] if x.shape[1] > 1 else np.full(len(x), np.inf)
    # Per-character 95th percentile over heads closest to that character (so a dominant character
    # on an overlapping cover cannot raise another character's threshold above its own heads).
    top = np.empty(x.shape[1], np.float32)
    for col in range(x.shape[1]):
        mine = (best == col) & (margin >= MARGIN)
        vals = x[mine, col] if mine.any() else x[:, col]
        top[col] = np.percentile(vals, 95) - TOP_SLACK
    ok = (margin >= MARGIN) & (x[np.arange(len(x)), best] >= top[best])
    return np.where(ok, best, -1), nn, valid


# ---- hair regions and colors ----


def _components_touching(mask: np.ndarray, box: Box) -> np.ndarray:
    import cv2  # on the Space only (requirements.txt)

    x1, y1, x2, y2 = (int(v) for v in box[:4])
    _, comp = cv2.connectedComponents(mask.astype(np.uint8), connectivity=4)
    ids = np.unique(comp[y1:y2, x1:x2])
    return np.isin(comp, ids[ids > 0])


def _near_head(shape: tuple[int, int], box: Box) -> np.ndarray:
    h, w = shape
    x1, y1, x2, y2 = box[:4]
    bw, bh = x2 - x1, y2 - y1
    lim = np.zeros(shape, bool)
    top, bottom = int(max(0, y1 - 0.5 * bh)), int(min(h, y2 + 1.5 * bh))
    left, right = int(max(0, x1 - 0.6 * bw)), int(min(w, x2 + 0.6 * bw))
    lim[top:bottom, left:right] = True
    return lim


def hair_region(hair: np.ndarray, box: Box) -> np.ndarray:
    """AnimeSeg hair touching the head box, near the head (for the colors a head has)."""
    return _components_touching(hair, box) & _near_head(hair.shape, box)


def hair_tone(hair: np.ndarray, gray: np.ndarray, box: Box) -> float | None:
    x1, y1, x2, y2 = (int(v) for v in box[:4])
    inside = hair[y1:y2, x1:x2]
    return float(np.median(gray[y1:y2, x1:x2][inside])) if inside.sum() >= 100 else None


def fix_region(hair: np.ndarray, gray: np.ndarray, box: Box) -> np.ndarray:
    """The hair that gets recolored: hair at the head's own gray (so touching hair of another
    color and props AnimeSeg calls hair stay out), plus white highlights it encloses. Dark hair
    also takes its darker shadows and ink, which otherwise keep the drifted tint."""
    import cv2

    tone = hair_tone(hair, gray, box)
    if tone is None:
        return np.zeros(hair.shape, bool)
    lim = _near_head(hair.shape, box)
    near = np.abs(gray - tone) <= REGION_TONE
    if tone < DARK_HAIR_TONE:
        # Solid-black hair (tone ~ 0) is clipped at 0 so +-REGION_TONE only spans [0, 50], dropping
        # dark-gray shading (54-100); give dark hair the same 100-level window as mid-tone hair.
        near |= gray <= max(tone, 2 * REGION_TONE)
    # Bimodal black-inked light hair (e.g. Gitei's blond Yuji: >= 25 % ink < 60 and >= 25 % bright
    # strands >= 180): the median lands in the empty middle (~130), missing white strands (255) by
    # > REGION_TONE and < HIGHLIGHT_TONE. Include both modes while keeping mid-gray props out.
    x1, y1, x2, y2 = (int(v) for v in box[:4])
    in_g = gray[y1:y2, x1:x2][hair[y1:y2, x1:x2]]
    if in_g.size >= 100 and (in_g < 60).mean() >= 0.25 and (in_g >= 180).mean() >= 0.25:
        near |= (gray >= 180) | (gray < 60)
    core = _components_touching(hair & near & lim, box)
    r = max(1, int(hair.shape[1] * 0.012))
    closed = cv2.morphologyEx(core.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=r)
    outside = np.pad(1 - closed, 1, constant_values=1)  # a free border, so every outside part is reachable
    cv2.floodFill(outside, np.zeros((outside.shape[0] + 2, outside.shape[1] + 2), np.uint8), (0, 0), 2)
    filled = (outside != 2)[1:-1, 1:-1]  # the closed region and the holes in it
    return (core | (filled & hair & (np.abs(gray - tone) >= HIGHLIGHT_TONE))) & lim


def band_chroma(ycc: np.ndarray, gray: np.ndarray, region: np.ndarray) -> list[tuple[int, float, float]]:
    """(pixels, median Cb, median Cr) of the region per gray band (chroma centered on 0)."""
    out = []
    for lo, hi in zip(EDGES[:-1], EDGES[1:], strict=True):
        sel = region & (gray >= lo) & (gray < hi)
        n = int(sel.sum())
        if n:
            out.append((n, float(np.median(ycc[..., 1][sel])) - 128, float(np.median(ycc[..., 2][sel])) - 128))
        else:
            out.append((0, 0.0, 0.0))
    return out


_GRID = np.arange(-60, 61, 1.0)


def chroma_mode(points: list[tuple[float, float, float]], sigma: float = 6.0) -> tuple[float, float]:
    """Most common (Cb, Cr) of weighted points (Gaussian kernel density on a 1-unit grid)."""
    gx, gy = np.meshgrid(_GRID, _GRID)
    density = sum(w * np.exp(-((gx - a) ** 2 + (gy - b) ** 2) / (2 * sigma**2)) for a, b, w in points)
    i = np.unravel_index(np.argmax(density), density.shape)
    return float(_GRID[i[1]]), float(_GRID[i[0]])


def profile(bands: list[list[tuple[int, float, float]]]) -> np.ndarray:
    """Per gray band, the most common hair chroma of a character's heads (NaN: too few heads)."""
    rows = []
    for q in range(len(CENTERS)):
        points = [(b[q][1], b[q][2], np.sqrt(b[q][0])) for b in bands if b[q][0] >= BAND_PIXELS]
        rows.append(chroma_mode(points) if len(points) >= BAND_HEADS else (np.nan, np.nan))
    return np.array(rows, np.float32)


def band_distance(bands: list[tuple[int, float, float]], prof: np.ndarray) -> float | None:
    """Chroma distance from the profile: max of the pixel-weighted average over bands above black
    and band 0 alone when band 0 holds at least `BAND0_SHARE` of the hair pixels (catches solid-
    black hair whose dark mass drifted red/blue while thin highlights stayed near, without letting
    neutral black ink dilute drift on lighter hair). None if no band can be compared."""
    total_px = sum(b[0] for b in bands)
    d0 = None
    if (
        total_px > 0
        and bands[0][0] >= BAND_PIXELS
        and bands[0][0] >= BAND0_SHARE * total_px
        and not np.isnan(prof[0, 0])
    ):
        d0 = float(np.hypot(bands[0][1] - prof[0, 0], bands[0][2] - prof[0, 1]))
    used = [q for q in range(1, len(CENTERS)) if bands[q][0] >= BAND_PIXELS and not np.isnan(prof[q, 0])]
    if used:
        d_hi = float(
            np.average(
                [np.hypot(bands[q][1] - prof[q, 0], bands[q][2] - prof[q, 1]) for q in used],
                weights=[bands[q][0] for q in used],
            )
        )
        return max(d0, d_hi) if d0 is not None else d_hi
    return d0


def matches(bands: list[tuple[int, float, float]], prof: np.ndarray) -> bool:
    """Hair chroma within `NEAR` of the profile (`band_distance`)."""
    d = band_distance(bands, prof)
    return d is not None and d <= NEAR


def hair_samples(
    ycc: np.ndarray, gray: np.ndarray, region: np.ndarray, limit: int = STREAK_SAMPLES
) -> np.ndarray | None:
    """Deterministic stride sample of `(gray, Cb - 128, Cr - 128)` inside `region` (None if
    smaller than `MIN_HAIR`), used by `has_partial_streak` without keeping full masks in RAM."""
    ys, xs = np.nonzero(region)
    if len(ys) < MIN_HAIR:
        return None
    stride = max(1, len(ys) // limit)
    ys, xs = ys[::stride][:limit], xs[::stride][:limit]
    return np.stack([gray[ys, xs], ycc[ys, xs, 1] - 128.0, ycc[ys, xs, 2] - 128.0], axis=-1).astype(np.float32)


def has_partial_streak(samples: np.ndarray | None, prof: np.ndarray) -> bool:
    """True when at least `STREAK_SHARE` of sampled hair pixels sit >= `STREAK_DIST` away from
    the character's profile (catches localized purple/red/blond streaks covering < 50 % of a gray
    band, where band medians stay near the profile, e.g. 23a198/355eed p30 top-right nape sheen)."""
    if samples is None or len(samples) == 0:
        return False
    ok = ~np.isnan(prof[:, 0])
    if ok.sum() < 2:
        return False
    cb_t = np.interp(samples[:, 0], CENTERS[ok], prof[ok, 0])
    cr_t = np.interp(samples[:, 0], CENTERS[ok], prof[ok, 1])
    dist = np.hypot(samples[:, 1] - cb_t, samples[:, 2] - cr_t)
    return bool((dist >= STREAK_DIST).mean() >= STREAK_SHARE)


def black_hair(ycc: np.ndarray, region: np.ndarray, others: list[np.ndarray]) -> np.ndarray | None:
    """(Cb, Cr) of a colored cover head's hair if it is black, else None. `others`: the other
    cover heads' hair regions on the same page; hair mostly shared with one describes neither."""
    n = int(region.sum())
    if n < BLACK_PIXELS or any((region & o).sum() > 0.5 * n for o in others):
        return None
    dark = region & (ycc[..., 0] < BLACK_LUMA)
    if dark.sum() < BLACK_SHARE * n:
        return None
    chroma = np.array([np.median(ycc[..., 1][dark]), np.median(ycc[..., 2][dark])], np.float32) - 128
    size = float(np.hypot(*chroma))
    return chroma * min(1.0, BLACK_CHROMA / size) if size > 0 else chroma


def _hue_diff(a: tuple[float, float] | np.ndarray, b: tuple[float, float] | np.ndarray) -> float:
    d = (np.degrees(np.arctan2(a[1], a[0])) - np.degrees(np.arctan2(b[1], b[0])) + 180.0) % 360.0 - 180.0
    return abs(float(d))


def cover_hair(
    ycc: np.ndarray, region: np.ndarray, others: list[np.ndarray], natural_cover: bool = True
) -> tuple[np.ndarray, np.ndarray] | None:
    """(overall_chroma, band_profile) of a non-black colored cover head's hair on a naturally-lit
    cover, or None if shared, too small, black, neutral, or ambient-tinted."""
    if not natural_cover:
        return None
    n = int(region.sum())
    if n < BLACK_PIXELS or any((region & o).sum() > 0.5 * n for o in others):
        return None
    if black_hair(ycc, region, others) is not None:
        return None
    mid = region & (ycc[..., 0] >= 20) & (ycc[..., 0] <= 235)
    sel = mid if int(mid.sum()) >= 1000 else region
    chroma = np.array([np.median(ycc[..., 1][sel]), np.median(ycc[..., 2][sel])], np.float32) - 128.0
    if float(np.hypot(*chroma)) < COVER_HAIR_MIN_CHROMA:
        return None
    bands = band_chroma(ycc, ycc[..., 0], region)
    min_px = max(BLACK_PIXELS, int(COVER_HAIR_BAND_SHARE * n))
    rows = []
    for q, (bpx, bcb, bcr) in enumerate(bands):
        bmag = float(np.hypot(bcb, bcr))
        use_band = bpx >= min_px and (
            (bmag >= 4.0 and _hue_diff((bcb, bcr), chroma) <= COVER_HAIR_BAND_HUE) or (q >= 2 and bmag < 6.0)
        )
        rows.append((bcb, bcr) if use_band else (float(chroma[0]), float(chroma[1])))
    return chroma, np.array(rows, np.float32)


def tone_range(tones: list[float]) -> tuple[float, float]:
    q1, med, q3 = np.percentile(tones, [25, 50, 75])
    half = max(TONE_RANGE, 1.5 * (q3 - q1))
    hi = float(med + half)
    if med < DARK_SOLID_TONE:
        hi = max(hi, DARK_SHADED_TONE)
    return float(med - half), hi


def recolor(colored: Image.Image, gray: np.ndarray, fixes: list[tuple[np.ndarray, np.ndarray]]) -> Image.Image:
    """Hair chroma from the profile by page gray inside each region, feathered; luma kept."""
    ycc = np.asarray(colored.convert("YCbCr"), np.float32).copy()
    cb, cr, inside = (np.zeros(gray.shape, np.float32) for _ in range(3))
    for region, prof in fixes:
        ok = ~np.isnan(prof[:, 0])
        cb[region] = np.interp(gray[region], CENTERS[ok], prof[ok, 0])
        cr[region] = np.interp(gray[region], CENTERS[ok], prof[ok, 1])
        inside[region] = 1
    r = max(1.0, colored.width / 400)

    def blur(a: np.ndarray) -> np.ndarray:
        img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
        return np.asarray(img.filter(ImageFilter.GaussianBlur(r)), np.float32)

    alpha = blur(inside * 255) / 255 * inside
    for c, target in ((1, cb), (2, cr)):
        ycc[..., c] = ycc[..., c] * (1 - alpha) + blur(target + 128) * alpha
    channels = [Image.fromarray(c) for c in np.clip(ycc, 0, 255).astype(np.uint8).transpose(2, 0, 1)]
    out = np.asarray(Image.merge("YCbCr", channels).convert("RGB")).copy()
    keep = alpha <= 0  # a YCbCr round trip shifts colors by a level or two: leave the rest untouched
    out[keep] = np.asarray(colored.convert("RGB"))[keep]
    return Image.fromarray(out)


# ---- the job pass ----


@dataclass
class _Head:
    page: int
    box: Box
    feature: np.ndarray
    bands: list[tuple[int, float, float]]
    tone: float | None
    character: int = -1
    neighbors: list[int] = field(default_factory=list)
    samples: np.ndarray | None = None


def _is_neutral_dark(head: _Head) -> bool:
    """True for solid-black hair that already reads neutral (chroma <= NEUTRAL_DARK_CHROMA):
    local consensus must not pull clean black hair toward slightly brown neighbors."""
    if head.tone is None or head.tone >= DARK_SOLID_TONE:
        return False
    used = [b for b in head.bands if b[0] >= BAND_PIXELS]
    if not used:
        return True
    chroma = float(np.average([np.hypot(b[1], b[2]) for b in used], weights=[b[0] for b in used]))
    return chroma <= NEUTRAL_DARK_CHROMA


def plan(
    heads: list[_Head],
    covers: np.ndarray,
    black: dict[int, np.ndarray] | None = None,
    cover_pages: list[int] | None = None,
    cover_color: dict[int, tuple[np.ndarray, np.ndarray]] | None = None,
) -> tuple[dict[int, list[tuple[Box, int]]], dict[int, np.ndarray]]:
    """Which heads to fix, by page: (head box, profile id), and each profile.
    `black`: the cover's hair chroma of black-haired cover characters (`black_hair`); their
    profile is that color, and their heads that clearly look like the cover head are fixed without
    the neighbor vote (the neighbors drift the same way). `cover_color`: `(chroma, band_profile)`
    from `cover_hair` for non-black colored cover hair on naturally-lit covers; overrides the page
    consensus when Cobra drifted the majority far in hue or washed it out to neutral. Unassigned
    heads (e.g. recurring characters not on any cover, or turned/upside-down heads that miss the
    cover gate) and heads outside their cover character's hair tone range fall back to a local
    CCIP consensus profile from their closest same-tone cross-page neighbors (`LOCAL_SIM`,
    `LOCAL_MIN_HEADS`, `LOCAL_NEAR`). Fills in `character` and `neighbors`."""
    from main.colorizer.clothes import _single_cover_targets, group_covers  # clothes imports this module

    black = black or {}
    cover_color = cover_color or {}
    # Cover heads of one character across different covers (CCIP >= clothes.MERGE, e.g. a cover
    # and its textless copy) are one character, as in the clothes fix; two heads on the same cover
    # page are distinct people and are never merged directly.
    group = group_covers(covers, cover_pages)
    ids = sorted(set(group))
    members = [[i for i, g in enumerate(group) if g == gid] for gid in ids]
    unit = covers / np.linalg.norm(covers, axis=1, keepdims=True)
    covers = np.stack([unit[m].mean(0) for m in members])
    black = {
        c: np.mean([black[i] for i in m if i in black], axis=0).astype(np.float32)
        for c, m in enumerate(members)
        if any(i in black for i in m)
    }
    cover_color = {
        c: (
            np.mean([cover_color[i][0] for i in m if i in cover_color], axis=0).astype(np.float32),
            np.mean([cover_color[i][1] for i in m if i in cover_color], axis=0).astype(np.float32),
        )
        for c, m in enumerate(members)
        if c not in black and any(i in cover_color for i in m)
    }
    features = np.stack([h.feature for h in heads])
    unit_f = features / np.linalg.norm(features, axis=1, keepdims=True)
    characters, nn, valid = assign(features, [h.page for h in heads], covers)
    own = np.stack([(unit_f @ unit[m].T).max(1) for m in members], 1)
    for i, h in enumerate(heads):
        h.character = int(characters[i])
        h.neighbors = [int(j) for j, v in zip(nn[i], valid[i], strict=True) if v]
    profiles, ranges, anchor_gates, gray_protos = {}, {}, {}, {}
    cover_overrides: set[int] = set()
    for c in range(len(covers)):
        mine = [h for h in heads if h.character == c]
        tones = [h.tone for h in mine if h.tone is not None]
        if len(mine) >= MIN_HEADS and len(tones) >= MIN_HEADS:
            profiles[c] = profile([h.bands for h in mine])
            ranges[c] = tone_range(tones)
            c_idx = [
                i
                for i, h in enumerate(heads)
                if h.character == c and h.tone is not None and ranges[c][0] <= h.tone <= ranges[c][1]
            ]
            use_anchor = c in black
            if use_anchor:
                profiles[c] = np.tile(black[c], (len(CENTERS), 1)).astype(np.float32)
            elif c in cover_color:
                b_px = np.array([sum(h.bands[q][0] for h in mine) for q in range(len(CENTERS))], float)
                ok = ~np.isnan(profiles[c][:, 0]) & (b_px > 0)
                if ok.any():
                    ok_hi = ok.copy()
                    ok_hi[0] = False
                    use = ok_hi if (ok_hi.any() and b_px[ok_hi].sum() >= 0.25 * b_px[ok].sum()) else ok
                    cons = np.average(profiles[c][use], axis=0, weights=b_px[use])
                    cov_c, cov_prof = cover_color[c]
                    dist = float(np.hypot(*(cov_c - cons)))
                    cons_mag, cov_mag = float(np.hypot(*cons)), float(np.hypot(*cov_c))
                    hdiff = _hue_diff(cov_c, cons) if cons_mag >= 4.0 else 180.0
                    if dist >= COVER_HAIR_DRIFT_DIST and (
                        hdiff >= COVER_HAIR_DRIFT_HUE or cons_mag < COVER_HAIR_WASHED_RATIO * cov_mag
                    ):
                        profiles[c] = cov_prof
                        cover_overrides.add(c)
                        use_anchor = True
            if use_anchor:
                p95_own = float(np.percentile(own[[i for i, h in enumerate(heads) if h.character == c], c], 95))
                hi_sim = max(BLACK_SIMILARITY_FLOOR, min(BLACK_SIMILARITY, p95_own - TOP_SLACK))
                lo_sim = min(BLACK_NEIGHBOR_SIMILARITY, hi_sim - (BLACK_SIMILARITY - BLACK_NEIGHBOR_SIMILARITY))
                anchor_gates[c] = (hi_sim, lo_sim)
                seeds = [i for i in c_idx if own[i, c] >= hi_sim]
                if len(seeds) >= BLACK_PROTO_MIN:
                    proto = unit_f[seeds].mean(0)
                    norm = float(np.linalg.norm(proto))
                    if norm > 0:
                        gray_protos[c] = (proto / norm).astype(np.float32)
            elif len(c_idx) >= BLACK_PROTO_MIN:
                proto = unit_f[c_idx].mean(0)
                norm = float(np.linalg.norm(proto))
                if norm > 0:
                    gray_protos[c] = (proto / norm).astype(np.float32)
    # On single-cover archives with a recurring second character (e.g. c1cd1d, 11597e), add the
    # 2-means competitor centroid to `gray_protos` so off-tone close-up checks have a real margin.
    if len(covers) == 1 and cover_overrides:
        synth = _single_cover_targets(features, covers[0])
        if synth is not None:
            gray_protos[-1] = synth[1].astype(np.float32)
    anchored = set(black) | cover_overrides
    pages = np.asarray([h.page for h in heads])
    pair = unit_f @ unit_f.T
    pair[pages[:, None] == pages[None, :]] = -np.inf
    # Stage 1 for anchored cover characters: identify high-confidence heads (direct cover match,
    # grayscale prototype match, or borderline own-sim backed by high-sim neighbors). When Cobra
    # drifts most pages of an anchored character, Stage 2 lets these confirmed heads vote in
    # `support` for remaining in-range heads at high cross-page similarity (>= BLACK_NEIGHBOR_PAIR).
    anchor_confirmed: dict[int, set[int]] = {}
    for c in anchored:
        if c not in profiles:
            continue
        hi_sim, lo_sim = anchor_gates[c]
        conf_c: set[int] = set()
        for i, h in enumerate(heads):
            if h.character != c or h.tone is None or not (ranges[c][0] <= h.tone <= ranges[c][1]):
                continue
            ok_c = own[i, c] >= hi_sim
            if not ok_c and c in gray_protos:
                sim_c = float(unit_f[i] @ gray_protos[c])
                other_max = max(
                    (float(unit_f[i] @ p) for o, p in gray_protos.items() if o != c),
                    default=-1.0,
                )
                ok_c = sim_c >= BLACK_PROTO_SIM and sim_c - other_max >= BLACK_PROTO_MARGIN
            if not ok_c and own[i, c] >= lo_sim and len(h.neighbors) >= BLACK_NEIGHBOR_MIN:
                hi_strong = sum(
                    heads[j].character == c
                    and own[j, c] >= hi_sim
                    and heads[j].tone is not None
                    and ranges[c][0] <= heads[j].tone <= ranges[c][1]
                    and pair[i, j] >= BLACK_NEIGHBOR_PAIR
                    for j in h.neighbors
                )
                ok_c = hi_strong >= BLACK_NEIGHBOR_SHARE * len(h.neighbors)
            if ok_c:
                conf_c.add(i)
        anchor_confirmed[c] = conf_c
    k_local = min(LOCAL_NEIGHBORS, len(heads) - 1)
    next_pid = len(covers)
    todo: dict[int, list[tuple[Box, int]]] = {}
    for i, h in enumerate(heads):
        c = h.character
        if h.tone is None:
            continue
        in_range = c in profiles and ranges[c][0] <= h.tone <= ranges[c][1]
        off_range_ok = False
        if not in_range and c in cover_overrides and c in gray_protos:
            sim_c = float(unit_f[i] @ gray_protos[c])
            other_max = max((float(unit_f[i] @ p) for o, p in gray_protos.items() if o != c), default=-1.0)
            has_comp = other_max > -1.0
            if (
                sim_c >= BLACK_PROTO_SIM
                and sim_c - other_max >= COVER_OUT_OF_RANGE_MARGIN
                and (has_comp or own[i, c] >= anchor_gates[c][0])
            ):
                off_range_ok = True
        if in_range or off_range_ok:
            if matches(h.bands, profiles[c]) and not has_partial_streak(h.samples, profiles[c]):
                continue
            if c not in anchored and _is_neutral_dark(h) and not has_partial_streak(h.samples, profiles[c]):
                continue
            conf_c = anchor_confirmed.get(c, ())
            support = (
                np.mean(
                    [
                        matches(heads[j].bands, profiles[c])
                        or (j in conf_c and pair[i, j] >= BLACK_NEIGHBOR_PAIR)
                        for j in h.neighbors
                    ]
                )
                if h.neighbors
                else 0
            )
            anchor_ok = off_range_ok or (in_range and i in conf_c)
            if (in_range and support >= SUPPORT) or anchor_ok:
                todo.setdefault(h.page, []).append((h.box, c))
            continue
        # Heads of a small cover character (< MIN_HEADS) stay untouched; unassigned heads and
        # heads outside their cover character's tone range check local cross-page CCIP consensus.
        if c >= 0 and c not in profiles:
            continue
        if k_local < LOCAL_MIN_HEADS or _is_neutral_dark(h):
            continue
        sims = pair[i]
        cand = np.argsort(-sims)[:k_local]
        lo_t, hi_t = tone_range([h.tone])
        good = [
            int(j)
            for j in cand
            if np.isfinite(sims[j])
            and sims[j] >= LOCAL_SIM
            and heads[j].tone is not None
            and lo_t <= heads[j].tone <= hi_t
        ]
        if len(good) < LOCAL_MIN_HEADS:
            continue
        local_prof = profile([heads[j].bands for j in good])
        if (~np.isnan(local_prof[:, 0])).sum() < 2:
            continue
        dist = band_distance(h.bands, local_prof)
        if dist is None or dist < LOCAL_NEAR:
            continue
        agree = float(
            np.mean([(d := band_distance(heads[j].bands, local_prof)) is not None and d < LOCAL_NEAR for j in good])
        )
        if agree >= LOCAL_AGREE:
            profiles[next_pid] = local_prof
            todo.setdefault(h.page, []).append((h.box, next_pid))
            next_pid += 1
    return todo, profiles


@dataclass
class _PreparedRef:
    covers: list[np.ndarray]
    black: dict[int, np.ndarray]  # index inside `covers` -> chroma
    garments: list[list]
    cover_color: dict[int, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)


@dataclass
class _PreparedPage:
    boxes: list[Box]
    features: list[np.ndarray]
    tones: list[float | None]
    hair_tones: list[float | None]
    hair_mask: np.ndarray | None
    packed_labels: bytes | None


class HairPrefetch:
    """Per-job cache of cover and page identity inputs, filled during GPU calls."""

    def __init__(self, fixer: HairFixer, clothes: bool = True) -> None:
        self._fixer = fixer
        self.clothes = clothes
        self._do_clothes = clothes
        self.refs: dict[int, _PreparedRef] = {}
        self.pages: dict[int, _PreparedPage] = {}
        self.failed = False

    def prepare_reference(self, index: int, ref: Image.Image) -> bool:
        """Extract cover heads, CCIP features and garment anchors; never raises."""
        if self.failed or index in self.refs:
            return not self.failed
        try:
            self.refs[index] = self._fixer._prepare_ref(ref, self.clothes)
            return True
        except Exception as exc:
            log.warning("Hair prefetch skipped: %s", exc)
            self.failed = True
            return False

    def finalize_references(self) -> bool:
        """Lock in whether clothes labels are needed once all covers are prepared.
        Returns True if at least one cover head was found."""
        has_covers = any(r.covers for r in self.refs.values())
        self._do_clothes = self.clothes and any(
            g.anchor for r in self.refs.values() for gs in r.garments for g in gs
        )
        return has_covers

    def prepare_page(self, index: int, page: Image.Image) -> bool:
        """Extract page head boxes, AnimeSeg masks and CCIP features; never raises."""
        if self.failed or index in self.pages:
            return not self.failed
        try:
            self.pages[index] = self._fixer._prepare_page(page, self._do_clothes)
            return True
        except Exception as exc:
            log.warning("Hair prefetch skipped: %s", exc)
            self.failed = True
            return False


class HairFixer:
    """Runs on the CPU with the skin hinter's AnimeSeg and head detector, plus CCIP."""

    def __init__(self, hinter: SkinHinter) -> None:
        self.hinter = hinter
        self._ccip: CCIP | None = None
        self._lock = threading.Lock()

    def _models(self):
        with self._lock:
            if self._ccip is None:
                self._ccip = CCIP()
        return self.hinter._dark_models()[0], self.hinter._models()[1], self._ccip

    def start_prefetch(self, clothes: bool = True) -> HairPrefetch:
        """Create a per-job prefetch cache to fill while GPU calls are in flight."""
        return HairPrefetch(self, clothes=clothes)

    def _prepare_ref(self, ref: Image.Image, do_clothes: bool) -> _PreparedRef:
        from main.colorizer import clothes as C
        from main.colorizer.skin_hints import (
            MIN_REFERENCE_SKIN,
            SEG_ALL_SKIN,
            is_natural_skin_chroma,
            reference_chroma,
        )

        heads_model, segmenter, ccip = self._models()
        rgb = ref.convert("RGB")
        boxes = [b for b in heads_model.detect(rgb, conf=HEAD_SCORE) if b[4] == "head"]
        if not boxes:
            return _PreparedRef([], {}, [])
        ref_labels = segmenter.labels(rgb)
        ref_hair = ref_labels == SEG_HAIR
        ycc = np.asarray(rgb.convert("YCbCr"), np.float32)
        skin_share, scb, scr = reference_chroma(rgb, np.isin(ref_labels, SEG_ALL_SKIN))
        natural_cover = skin_share >= MIN_REFERENCE_SKIN and is_natural_skin_chroma(scb, scr)
        regions = [hair_region(ref_hair, box) for box in boxes]
        garments = C.cover_garments(ref_labels, ycc, boxes) if do_clothes else [[] for _ in boxes]
        covers, black, cover_color = [], {}, {}
        for i, box in enumerate(boxes):
            others = regions[:i] + regions[i + 1 :]
            chroma = black_hair(ycc, regions[i], others)
            if chroma is not None:
                black[len(covers)] = chroma
            else:
                cov_c = cover_hair(ycc, regions[i], others, natural_cover=natural_cover)
                if cov_c is not None:
                    cover_color[len(covers)] = cov_c
            covers.append(ccip.feature(rgb.crop(tuple(int(v) for v in box[:4]))))
        return _PreparedRef(covers, black, garments, cover_color)

    @staticmethod
    def _head_tone(hair: np.ndarray, skin: np.ndarray, g: np.ndarray, box: Box) -> float | None:
        region = hair_region(hair, box)
        tone = hair_tone(hair, g, box) if region.sum() >= MIN_HAIR else None
        x1, y1, x2, y2 = (max(0, int(v)) for v in box[:4])
        in_skin = skin[y1:y2, x1:x2]
        in_hair = hair[y1:y2, x1:x2]
        if tone is not None and in_skin.sum() >= 0.1 * in_skin.size and in_hair.mean() < SKIN_TONE_MIN_HAIR:
            if abs(float(np.median(g[y1:y2, x1:x2][in_skin])) - tone) < SKIN_TONE_GAP:
                tone = None  # sparse hair drawn in the skin's tone: AnimeSeg can't tell them apart
        return tone

    @staticmethod
    def _is_sparse_head(hair: np.ndarray, box: Box) -> bool:
        x1, y1, x2, y2 = (max(0, int(v)) for v in box[:4])
        in_box = hair[y1:y2, x1:x2]
        if not in_box.size:
            return False
        return float(in_box.mean()) < SPARSE_HAIR_SHARE or int(hair_region(hair, box).sum()) < MIN_HAIR

    @classmethod
    def _augment_sparse_hair(
        cls,
        page: Image.Image,
        colored_page: Image.Image,
        boxes: list[Box],
        hair: np.ndarray,
        segmenter,
    ) -> tuple[np.ndarray, np.ndarray | None, bool]:
        """When full-page grayscale AnimeSeg misses a close-up or rotated head (`0 px` or sparse
        hair inside its box, e.g. fce53c p9/p12/p27/p35, 978031 p34), retry on the colored page
        and, if still sparse, on a padded crop around that head. Costs zero extra calls on normal
        pages."""
        if not any(cls._is_sparse_head(hair, b) for b in boxes):
            return hair, None, False
        h, w = hair.shape
        col_rgb = colored_page.convert("RGB")
        if col_rgb.size != (w, h):
            col_rgb = col_rgb.resize((w, h), Image.BILINEAR)
        col_labels = segmenter.labels(col_rgb)
        if col_labels.shape != (h, w):
            return hair, None, False
        aug_hair = hair | (col_labels == SEG_HAIR)
        aug_skin = np.isin(col_labels, SEG_SKIN_FACE)
        gray_rgb = page.convert("RGB")
        if gray_rgb.size != (w, h):
            gray_rgb = gray_rgb.resize((w, h), Image.BILINEAR)
        for box in boxes:
            if not cls._is_sparse_head(aug_hair, box):
                continue
            x1, y1, x2, y2 = box[:4]
            bw, bh = x2 - x1, y2 - y1
            cx1, cy1 = int(max(0, x1 - 0.6 * bw)), int(max(0, y1 - 0.5 * bh))
            cx2, cy2 = int(min(w, x2 + 0.6 * bw)), int(min(h, y2 + 1.0 * bh))
            if cx2 <= cx1 or cy2 <= cy1 or (cx2 - cx1) * (cy2 - cy1) >= 0.85 * h * w:
                continue
            for src in (gray_rgb, col_rgb):
                crop_lab = segmenter.labels(src.crop((cx1, cy1, cx2, cy2)))
                if crop_lab.shape != (cy2 - cy1, cx2 - cx1):
                    break
                aug_hair[cy1:cy2, cx1:cx2] |= crop_lab == SEG_HAIR
                aug_skin[cy1:cy2, cx1:cx2] |= np.isin(crop_lab, SEG_SKIN_FACE)
                if not cls._is_sparse_head(aug_hair, box):
                    break
        return aug_hair, aug_skin, True

    def _prepare_page(self, page: Image.Image, do_clothes: bool) -> _PreparedPage:
        heads_model, segmenter, ccip = self._models()
        rgb = page.convert("RGB")
        boxes = [b for b in heads_model.detect(rgb, conf=HEAD_SCORE) if b[4] == "head"]
        if not boxes:
            return _PreparedPage([], [], [], [], None, None)
        g = np.asarray(page.convert("L"), np.float32)
        labels = segmenter.labels(rgb)
        packed_labels = zlib.compress(labels.tobytes(), 1) if do_clothes else None
        hair = labels == SEG_HAIR
        skin = np.isin(labels, SEG_SKIN_FACE)
        gray_rgb = page.convert("L").convert("RGB")
        features, tones, hair_tones = [], [], []
        for box in boxes:
            features.append(ccip.feature(gray_rgb.crop(ccip_crop(box, page.size))))
            tones.append(self._head_tone(hair, skin, g, box))
            hair_tones.append(hair_tone(hair, g, box))
        return _PreparedPage(boxes, features, tones, hair_tones, np.packbits(hair), packed_labels)

    def fix(
        self,
        pages: Iterable[int],
        gray: Callable[[int], Image.Image],
        colored: Callable[[int], Image.Image],
        references: list[Image.Image],
        hair: bool = True,
        clothes: bool = True,
        prefetch: HairPrefetch | None = None,
        black_override: bool = True,
    ) -> dict[int, Image.Image]:
        """Corrected pages by index (only pages that changed): hair, and with `clothes` garments
        (`main/colorizer/clothes.py`), from one pass over the heads. Never raises: errors mean no fix."""
        try:
            return self._fix(list(pages), gray, colored, references, hair, clothes, prefetch, black_override)
        except Exception as exc:
            log.warning("Hair fix skipped: %s", exc)
            return {}

    def _fix(
        self,
        pages,
        gray,
        colored,
        references,
        do_hair=True,
        do_clothes=True,
        prefetch: HairPrefetch | None = None,
        black_override: bool = True,
    ) -> dict[int, Image.Image]:
        t = time.perf_counter()
        covers, cover_pages, black, cover_color, garments = [], [], {}, {}, []
        ref_ok = prefetch is not None and (not do_clothes or prefetch.clothes)
        for r_idx, ref in enumerate(references):
            prep_ref = prefetch.refs.get(r_idx) if ref_ok else None
            if prep_ref is None:
                prep_ref = self._prepare_ref(ref, do_clothes)
            offset = len(covers)
            covers.extend(prep_ref.covers)
            cover_pages.extend([r_idx] * len(prep_ref.covers))
            garments.extend(prep_ref.garments)
            if black_override:
                for local_i, chroma in prep_ref.black.items():
                    black[offset + local_i] = chroma
                for local_i, cov_c in prep_ref.cover_color.items():
                    cover_color[offset + local_i] = cov_c
        if not covers:
            return {}
        do_clothes = do_clothes and any(g.anchor for gs in garments for g in gs)
        heads: list[_Head] = []
        hair_masks: dict[int, np.ndarray] = {}
        packed_labels: dict[int, bytes] = {}
        hair_tones: list[float | None] = []
        prefetched_pages = 0
        for index in pages:
            prep = prefetch.pages.get(index) if prefetch is not None else None
            if prep is not None:
                prefetched_pages += 1
                if not prep.boxes:
                    continue
                page = gray(index)
            else:
                page = gray(index)
                prep = self._prepare_page(page, do_clothes)
                if not prep.boxes:
                    continue
            g = np.asarray(page.convert("L"), np.float32)
            hair = np.unpackbits(prep.hair_mask, count=g.size).reshape(g.shape).astype(bool)
            if do_clothes:
                if prep.packed_labels is not None:
                    packed_labels[index] = prep.packed_labels
                else:
                    _, segmenter, _ = self._models()
                    packed_labels[index] = zlib.compress(segmenter.labels(page.convert("RGB")).tobytes(), 1)
            col_img = colored(index)
            tones, p_hair_tones, packed_hair = prep.tones, prep.hair_tones, prep.hair_mask
            if do_hair and any(self._is_sparse_head(hair, b) for b in prep.boxes):
                _, segmenter, _ = self._models()
                orig_hair = hair
                hair, aug_skin, augmented = self._augment_sparse_hair(page, col_img, prep.boxes, hair, segmenter)
                if augmented and aug_skin is not None:
                    packed_hair = np.packbits(hair)
                    tones = [
                        self._head_tone(hair, aug_skin, g, b)
                        if (t is None or self._is_sparse_head(orig_hair, b))
                        else t
                        for b, t in zip(prep.boxes, prep.tones, strict=True)
                    ]
                    p_hair_tones = [hair_tone(hair, g, b) for b in prep.boxes]
            ycc = np.asarray(col_img.convert("YCbCr"), np.float32)
            for box, feature, tone, ht in zip(prep.boxes, prep.features, tones, p_hair_tones, strict=True):
                region = hair_region(hair, box)
                heads.append(
                    _Head(index, box, feature, band_chroma(ycc, g, region), tone, samples=hair_samples(ycc, g, region))
                )
                hair_tones.append(ht)
            hair_masks[index] = packed_hair
        if len(heads) < 2:
            return {}

        todo, profiles = (
            plan(heads, np.stack(covers), black, cover_pages=cover_pages, cover_color=cover_color)
            if do_hair
            else ({}, {})
        )
        fixed = {}
        for index, items in todo.items():
            page = gray(index)
            g = np.asarray(page.convert("L"), np.float32)
            hair = np.unpackbits(hair_masks[index], count=g.size).reshape(g.shape).astype(bool)
            fixes = []
            for box, c in items:
                region = fix_region(hair, g, box)
                if region.sum() >= MIN_HAIR and (~np.isnan(profiles[c][:, 0])).sum() >= 2:
                    fixes.append((region, profiles[c]))
            if fixes:
                fixed[index] = recolor(colored(index), g, fixes)
        hair_pages = len(fixed)
        clothes_pages = self._fix_clothes(
            heads, hair_tones, covers, garments, packed_labels, gray, colored, fixed, cover_pages=cover_pages
        )
        log.info(
            "Hair fix: %d heads, %d assigned, %d black-haired cover characters, %d fixed on %d pages; "
            "clothes fixed on %d pages (prefetched %d/%d pages, %.1fs)",
            len(heads),
            sum(h.character >= 0 for h in heads),
            len(black),
            sum(len(v) for v in todo.values()),
            hair_pages,
            clothes_pages,
            prefetched_pages,
            len(pages),
            time.perf_counter() - t,
        )
        return fixed

    @staticmethod
    def _fix_clothes(
        heads, hair_tones, covers, garments, packed_labels, gray, colored, fixed, cover_pages=None
    ) -> int:
        """Clothes drift fix on top of the hair fix (`fixed` is updated); returns the pages changed."""
        from main.colorizer import clothes as C

        if not packed_labels:
            return 0
        group = C.group_covers(np.stack(covers), cover_pages)
        outfits = C.outfits(group, garments)
        chars = C.characters(
            np.stack([h.feature for h in heads]), [h.page for h in heads], np.stack(covers), group, hair_tones
        )
        by_page: dict[int, list] = {}
        for h, c in zip(heads, chars, strict=True):
            by_page.setdefault(h.page, []).append((h.box, int(c)))
        todo = [
            (index, items)
            for index, items in by_page.items()
            if index in packed_labels and any(any(g.anchor for g in outfits.get(c, [])) for _, c in items)
        ]

        def load(index):
            g = np.asarray(gray(index).convert("L"), np.float32)
            labels = np.frombuffer(zlib.decompress(packed_labels[index]), np.uint8).reshape(g.shape)
            base = fixed[index] if index in fixed else colored(index)
            return g, labels, base, np.asarray(base.convert("YCbCr"), np.float32)

        pieces = []
        for index, items in todo:
            g, labels, _, ycc = load(index)
            pieces += C.outfit_pieces(labels, g, ycc, items, outfits)
        outfits = C.calibrate(outfits, pieces)
        changed = 0
        for index, items in todo:
            g, labels, base, ycc = load(index)
            fixes = C.page_fixes(labels, g, ycc, items, outfits)
            if fixes:
                fixed[index] = recolor(base, g, fixes)
                changed += 1
        return changed
