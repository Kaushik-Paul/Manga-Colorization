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

Second pass (2026-12-05): a head whose similar heads had drifted too fails the neighbor vote, so the
first pass skips it; once those neighbors are fixed it passes. The plan runs again on the fixed
pages, toward black or gray profiles only (`neutral`). Measured on the stored outputs of 8 archives:
Netorase Apart p19's wine-red hair and DeliHeal p46's red hair back to black, 23 more heads with no
visible change, nothing worse. Ungated it also fixed toward Gitei's blond profile: blue tints gone
on some of his heads, but the woman's bob on p6 went slightly blond and his golden p13 paler.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

import numpy as np
from huggingface_hub import hf_hub_download
from PIL import Image, ImageFilter

from main.colorizer.skin_hints import HEAD_SCORE, Box, SkinHinter, _session

log = logging.getLogger(__name__)

CCIP_REPO = "deepghs/ccip_onnx"
CCIP_REVISION = "eb2acdd29af1703388d3d0c04221add322bc9110"
CCIP_FILE = "ccip-caformer-24-randaug-pruned/model_feat.onnx"
CCIP_SIZE = 384
CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)

SEG_HAIR = 3
SEG_SKIN_FACE = (1, 2)

NEIGHBORS = 10  # similar heads on other pages that vote on a head's identity
SELF_WEIGHT = 0.2  # identity = 0.2 * own cover similarity + 0.8 * neighbors' (20 rounds)
MARGIN = 0.02  # best cover character must beat the second by this
TOP_SLACK = 0.1  # ... and be within this of that character's 95th percentile
MIN_HEADS = 15  # a character needs this many assigned heads for a profile
EDGES = (0, 60, 120, 170, 210, 256)  # page gray bands
CENTERS = np.array([30, 90, 145, 190, 233], np.float32)
BAND_PIXELS = 200  # hair pixels a band needs in one head to count
BAND_HEADS = 5  # heads a band needs for the profile
NEAR = 10.0  # mean chroma distance to the profile that counts as "already right"
SUPPORT = 0.25  # share of a head's neighbors that must match the profile
MIN_HAIR = 300  # hair pixels a head needs
TONE_RANGE = 25  # half-width of a character's hair tone range, at least (else 1.5 IQR)
SKIN_TONE_GAP = 20  # hair this close to the skin's gray can't be told from it
REGION_TONE = 50  # hair that gets fixed: within this of the head's hair gray ...
HIGHLIGHT_TONE = 150  # ... plus enclosed pixels at least this far from it (white highlights)
DARK_HAIR_TONE = 110  # ... and, for hair drawn darker than this, every darker hair pixel (shadows, ink)
BLACK_LUMA = 60  # cover hair darker than this counts as black ...
BLACK_SHARE = 0.7  # ... when this share of a cover head's hair is
BLACK_PIXELS = 2000  # cover hair a head needs for that
BLACK_CHROMA = 6.0  # largest chroma taken from black cover hair (a blue sheen reads black, not navy)
BLACK_SIMILARITY = 0.68  # own CCIP similarity to the cover head a head needs to skip the neighbor vote
PASSES = 2  # plan again on the fixed pages: fixed neighbors now support heads the first pass left ...
NEUTRAL_CHROMA = 8.0  # ... toward black or gray hair only (profile chroma at most this below gray 170)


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
    top = np.percentile(x, 95, axis=0) - TOP_SLACK
    best = x.argmax(1)
    ordered = np.sort(x, axis=1)
    margin = ordered[:, -1] - ordered[:, -2] if x.shape[1] > 1 else np.full(len(x), np.inf)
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
        near |= gray <= tone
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


def matches(bands: list[tuple[int, float, float]], prof: np.ndarray) -> bool:
    """Hair chroma within `NEAR` of the profile (pixel-weighted over the bands above black)."""
    used = [q for q in range(1, len(CENTERS)) if bands[q][0] >= BAND_PIXELS and not np.isnan(prof[q, 0])]
    if not used:
        return False
    dist = [np.hypot(bands[q][1] - prof[q, 0], bands[q][2] - prof[q, 1]) for q in used]
    return float(np.average(dist, weights=[bands[q][0] for q in used])) <= NEAR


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


def neutral(prof: np.ndarray) -> bool:
    """Black or gray hair: the profile's chroma is small in the bands below gray 170. Later passes
    only fix toward such profiles: on Gitei they also pushed the woman's bob toward the blond
    brother-in-law's profile (5 of 31 labeled heads), and black hair is where Cobra drifts most."""
    dark = prof[:3][~np.isnan(prof[:3, 0])]
    return bool(len(dark)) and bool(np.all(np.hypot(dark[:, 0], dark[:, 1]) <= NEUTRAL_CHROMA))


def tone_range(tones: list[float]) -> tuple[float, float]:
    q1, med, q3 = np.percentile(tones, [25, 50, 75])
    half = max(TONE_RANGE, 1.5 * (q3 - q1))
    return float(med - half), float(med + half)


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


def plan(
    heads: list[_Head], covers: np.ndarray, black: dict[int, np.ndarray] | None = None
) -> tuple[dict[int, list[tuple[Box, int]]], dict[int, np.ndarray]]:
    """Which heads to fix, by page: (head box, character), and each character's profile.
    `black`: the cover's hair chroma of black-haired cover characters (`black_hair`); their
    profile is that color, and their heads that clearly look like the cover head are fixed without
    the neighbor vote (the neighbors drift the same way). Fills in `character` and `neighbors`."""
    black = black or {}
    features = np.stack([h.feature for h in heads])
    characters, nn, valid = assign(features, [h.page for h in heads], covers)
    own = (features / np.linalg.norm(features, axis=1, keepdims=True)) @ (
        covers / np.linalg.norm(covers, axis=1, keepdims=True)
    ).T
    for i, h in enumerate(heads):
        h.character = int(characters[i])
        h.neighbors = [int(j) for j, v in zip(nn[i], valid[i], strict=True) if v]
    profiles, ranges = {}, {}
    for c in range(len(covers)):
        mine = [h for h in heads if h.character == c]
        tones = [h.tone for h in mine if h.tone is not None]
        if len(mine) >= MIN_HEADS and len(tones) >= MIN_HEADS:
            profiles[c] = profile([h.bands for h in mine])
            if c in black:
                profiles[c] = np.tile(black[c], (len(CENTERS), 1)).astype(np.float32)
            ranges[c] = tone_range(tones)
    todo: dict[int, list[tuple[Box, int]]] = {}
    for i, h in enumerate(heads):
        c = h.character
        if c not in profiles or h.tone is None or not ranges[c][0] <= h.tone <= ranges[c][1]:
            continue
        if matches(h.bands, profiles[c]):
            continue
        support = np.mean([matches(heads[j].bands, profiles[c]) for j in h.neighbors]) if h.neighbors else 0
        if support >= SUPPORT or (c in black and own[i, c] >= BLACK_SIMILARITY):
            todo.setdefault(h.page, []).append((h.box, c))
    return todo, profiles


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

    def fix(
        self,
        pages: Iterable[int],
        gray: Callable[[int], Image.Image],
        colored: Callable[[int], Image.Image],
        references: list[Image.Image],
    ) -> dict[int, Image.Image]:
        """Corrected pages by index (only pages that changed). Never raises: errors mean no fix."""
        try:
            return self._fix(list(pages), gray, colored, references)
        except Exception as exc:
            log.warning("Hair fix skipped: %s", exc)
            return {}

    def _fix(self, pages, gray, colored, references) -> dict[int, Image.Image]:
        t = time.perf_counter()
        heads_model, segmenter, ccip = self._models()
        covers, black = [], {}
        for ref in references:
            rgb = ref.convert("RGB")
            boxes = [b for b in heads_model.detect(rgb, conf=HEAD_SCORE) if b[4] == "head"]
            if not boxes:
                continue
            ref_hair = segmenter.labels(rgb) == SEG_HAIR
            ycc = np.asarray(rgb.convert("YCbCr"), np.float32)
            regions = [hair_region(ref_hair, box) for box in boxes]
            for i, box in enumerate(boxes):
                chroma = black_hair(ycc, regions[i], regions[:i] + regions[i + 1 :])
                if chroma is not None:
                    black[len(covers)] = chroma
                covers.append(ccip.feature(rgb.crop(tuple(int(v) for v in box[:4]))))
        if not covers:
            return {}
        heads: list[_Head] = []
        hair_masks: dict[int, np.ndarray] = {}
        for index in pages:
            page = gray(index)
            boxes = [b for b in heads_model.detect(page.convert("RGB"), conf=HEAD_SCORE) if b[4] == "head"]
            if not boxes:
                continue
            g = np.asarray(page.convert("L"), np.float32)
            labels = segmenter.labels(page.convert("RGB"))
            hair = labels == SEG_HAIR
            skin = np.isin(labels, SEG_SKIN_FACE)
            ycc = np.asarray(colored(index).convert("YCbCr"), np.float32)
            gray_rgb = page.convert("L").convert("RGB")
            for box in boxes:
                region = hair_region(hair, box)
                tone = hair_tone(hair, g, box) if region.sum() >= MIN_HAIR else None
                x1, y1, x2, y2 = (int(v) for v in box[:4])
                in_skin = skin[y1:y2, x1:x2]
                if tone is not None and in_skin.sum() >= 0.1 * in_skin.size:
                    if abs(float(np.median(g[y1:y2, x1:x2][in_skin])) - tone) < SKIN_TONE_GAP:
                        tone = None  # hair drawn in the skin's tone: AnimeSeg can't tell them apart
                feature = ccip.feature(gray_rgb.crop(ccip_crop(box, page.size)))
                heads.append(_Head(index, box, feature, band_chroma(ycc, g, region), tone))
            hair_masks[index] = np.packbits(hair)
        if len(heads) < 2:
            return {}

        fixed: dict[int, Image.Image] = {}
        done: set[tuple[int, Box]] = set()
        for n in range(PASSES):
            todo, profiles = plan(heads, np.stack(covers), black)
            ok = {c for c, p in profiles.items() if n == 0 or neutral(p)}
            todo = {i: [(b, c) for b, c in items if (i, b) not in done and c in ok] for i, items in todo.items()}
            todo = {i: items for i, items in todo.items() if items}
            if not todo:
                break
            done |= {(i, b) for i, items in todo.items() for b, _ in items}
            changed = {}
            for index, items in todo.items():
                g = np.asarray(gray(index).convert("L"), np.float32)
                hair = np.unpackbits(hair_masks[index], count=g.size).reshape(g.shape).astype(bool)
                fixes = []
                for box, c in items:
                    region = fix_region(hair, g, box)
                    if region.sum() >= MIN_HAIR and (~np.isnan(profiles[c][:, 0])).sum() >= 2:
                        fixes.append((region, profiles[c]))
                if fixes:
                    changed[index] = recolor(fixed[index] if index in fixed else colored(index), g, fixes)
            fixed.update(changed)
            for index, image in changed.items():  # the next pass sees the fixed colors
                g = np.asarray(gray(index).convert("L"), np.float32)
                hair = np.unpackbits(hair_masks[index], count=g.size).reshape(g.shape).astype(bool)
                ycc = np.asarray(image.convert("YCbCr"), np.float32)
                for h in heads:
                    if h.page == index:
                        h.bands = band_chroma(ycc, g, hair_region(hair, h.box))
        log.info(
            "Hair fix: %d heads, %d assigned, %d black-haired cover characters, %d fixed on %d pages (%.1fs)",
            len(heads),
            sum(h.character >= 0 for h in heads),
            len(black),
            len(done),
            len(fixed),
            time.perf_counter() - t,
        )
        return fixed
