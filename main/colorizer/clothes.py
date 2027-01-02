"""Clothes drift fix: after a job, give a character's garments the colors they have on the cover.

Cobra colors a garment from whatever reference patch a page region retrieves, so one outfit drifts
from page to page: in 410d49 the heroine's halter dress (pink on the cover) came out tan, gray,
pink and blue-gray on consecutive pages, and in 84bfce her jeans (blue on the cover) gray, red,
brown and teal. The skin hints add to it where AnimeSeg calls tight clothes skin (`QUALITY.md`).

Runs in the hair fix's pass (`hair.HairFixer`), on the same heads, CCIP features and AnimeSeg
labels, so it costs no extra model run and no GPU.

1. Cover garments. On each colored page, AnimeSeg clothes below each head (in its body area,
   nearest-head pixels only) are split by chroma into up to three garments (a white tee and blue
   jeans are two). Each keeps its luma range, median chroma and chroma per gray band. Neutral
   garments (white, gray, black) are no anchor (their drift is mild, and a white anchor turns skin
   that AnimeSeg calls clothes gray), but they still claim their tones, so a page piece whose gray
   fits two garments of an outfit is left alone.
2. Characters. Cover heads at CCIP similarity >= 0.75 are one character (a heroine on three
   covers), and page heads are assigned to characters with `hair.assign` on the characters' mean
   features. Heads outside the character's hair tone range are dropped (a blonde friend, a
   black-haired one stays a known limit).
3. Pages. Below an assigned head, inside its panel: AnimeSeg clothes pieces (cut at line art)
   whose median gray fits exactly one anchor garment's range seed a region that grows over
   same-tone clothes (and skin labels, when the character's face is drawn in another tone) up to
   line art. A region whose median chroma is far from the garment's gets the garment's chroma by
   gray band, luma kept. Skipped: garments drawn in the face's tone, regions small next to the head
   (foam, sheets), and pieces only partly selected (a recolored half of a pair of pants reads worse
   than a drifted whole).

Tested on 2026-12-12 (CPU only, on stored outputs, page numbers from 1): see `QUALITY.md` →
Clothes drift.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from main.colorizer.hair import EDGES, assign, hair_tone, tone_range

SEG_SKIN, SEG_FACE, SEG_HAIR, SEG_NOSE, SEG_CLOTHES = 1, 2, 3, 8, 10
REF_AREA = 1280 * 1810  # page size the pixel counts below were tuned at; they scale with the page

MERGE = 0.75  # cover heads this CCIP-similar are one character
MIN_COVER = 3000  # cover garment pixels
CLUSTER_SHARE = 0.15  # a garment holds at least this share of the cover clothes below a head ...
CLUSTER_GAP = 10.0  # ... and is this far (Cb, Cr) from the outfit's other garments
MIN_CHROMA = 10.0  # cover garments with less chroma are no anchor
RANGE_PAD = 10  # page gray fits a garment within its cover luma range (10th-90th percentile) plus this
LINE = 70  # page gray below this is line art: garment pieces stop there
MIN_PIECE = 200  # clothes pieces smaller than this don't vote on a tone
MIN_PAGE = 1500  # page region pixels
FRAG_PIXELS = 3000  # region fragments need this many pixels ...
MIN_FRAG = 0.15  # ... and this share of the region
MIN_RATIO = 0.08  # region pixels per head-box pixel (less: foam, sheets, a sleeve)
NEAR = 12.0  # chroma distance to the garment that counts as already right
SKIN_GAP = 30  # face drawn this close to the garment's gray: skin and garment can't be told apart
HAIR_GARMENT_GAP = 50  # head's hair gray must be at least this far to treat below-head SEG_HAIR as clothes
PIECE_TONE = 20  # a piece: line-bounded area within this of the selection's median gray ...
PIECE_GROW = 2.0  # ... recolored whole when at most this many times the selection, else skipped
HAIR_TONE_HEADS = 5  # heads with hair a character needs for its hair tone gate
HUE_NEAR = 30.0  # degrees: a region in the garment's hue with at least half its chroma isn't drift
MAX_SHARE = 0.7  # a character claiming more of the page heads than this isn't told apart (aab768: 86 %)
# Single-cover archives (1 cover character) have no competing cover head, so `hair.assign` gives
# every head `margin = inf` and assigns 90 %+ of the cast (tripping `MAX_SHARE`). Splitting the
# grayscale page features into 2 clusters creates a synthetic competitor when the manga clearly
# has a second recurring character (aab768: cos=0.703, gap=0.108; c1cd1d: 0.216, 0.293).
SINGLE_COVER_MIN_HEADS = 20
SINGLE_COVER_MIN_SHARE = 0.15
SINGLE_COVER_MAX_COS = 0.85
SINGLE_COVER_COVER_GAP = 0.04
BAND_PIXELS = 300  # pixels a gray band needs for the garment's profile
SUPPORT_NEAR = 15.0  # page pieces this close (Cb, Cr) to a garment already have its color ...
SUPPORT_PIECES = 3  # ... a garment needs this many of them to learn its page tone ...
SUPPORT_TONE = 20  # ... and its range becomes their area-weighted median gray +- this

Box = tuple  # (x1, y1, x2, y2, ...) as the detectors give it


@dataclass
class Garment:
    lo: float  # cover luma range (10th-90th percentile)
    hi: float
    tone: float  # median cover luma
    chroma: tuple[float, float]  # median (Cb, Cr), centered on 0
    profile: np.ndarray  # (Cb, Cr) per gray band (`hair.EDGES`), NaN without pixels
    anchor: bool  # has color: pages get recolored toward it
    pixels: int = 0  # cover pixels


def _components(mask: np.ndarray) -> np.ndarray:
    import cv2  # on the Space only (requirements.txt)

    return cv2.connectedComponents(mask.astype(np.uint8), connectivity=4)[1]


def _touching(mask: np.ndarray, seed: np.ndarray) -> np.ndarray:
    comp = _components(mask | seed)
    ids = np.unique(comp[seed])
    return np.isin(comp, ids[ids > 0])


def body_area(box: Box, shape: tuple[int, int]) -> tuple[tuple[int, int, int, int], np.ndarray]:
    """The torso box just below a head (where its clothes start) and the area its body can cover."""
    h, w = shape
    x1, y1, x2, y2 = box[:4]
    bw, bh = x2 - x1, y2 - y1
    torso = (int(max(0, x1 - 0.25 * bw)), int(y2), int(min(w, x2 + 0.25 * bw)), int(min(h, y2 + bh)))
    area = np.zeros(shape, bool)
    area[int(max(0, y1)) : int(min(h, y2 + 6 * bh)), int(max(0, x1 - 1.5 * bw)) : int(min(w, x2 + 1.5 * bw))] = True
    return torso, area


def owner(shape: tuple[int, int], boxes: list[Box]) -> np.ndarray:
    """Index of the nearest head per pixel, from its bottom center in head heights (a body hangs
    below its head, so distance upward counts 4x as much as downward)."""
    h, w = shape
    yy, xx = np.mgrid[0:h:4, 0:w:4]
    best = np.full(yy.shape, np.inf)
    idx = np.zeros(yy.shape, np.int32)
    for i, b in enumerate(boxes):
        cx, cy, hh = (b[0] + b[2]) / 2, b[3], max(1.0, b[3] - b[1])
        dist = np.hypot(xx - cx, np.maximum(0, yy - cy) * 0.5 + np.maximum(0, cy - yy) * 2) / hh
        closer = dist < best
        best[closer] = dist[closer]
        idx[closer] = i
    return np.kron(idx, np.ones((4, 4), np.int32))[:h, :w]


def _gutters(strip: np.ndarray, axis: int) -> np.ndarray:
    """Positions along a strip whose cross-section is all white with a dark border line nearby."""
    white = (strip >= 240).mean(axis) >= 0.97
    dark = (strip <= 60).mean(axis) >= 0.9
    return white & (np.convolve(dark.astype(float), np.ones(31), "same") > 0)


def panel_cut(gray: np.ndarray, box: Box, area: np.ndarray) -> np.ndarray:
    """`area` clipped at the panel gutters around the head (columns beside it, rows above and below)."""
    x1, y1, x2, y2 = (max(0, int(v)) for v in box[:4])
    out = area.copy()
    if y2 <= y1 or x2 <= x1:
        return out
    cols, rows = _gutters(gray[y1:y2], 0), _gutters(gray[:, x1:x2], 1)
    left, right = np.flatnonzero(cols[:x1]), np.flatnonzero(cols[x2:])
    top, bottom = np.flatnonzero(rows[:y1]), np.flatnonzero(rows[y2:])
    if len(left):
        out[:, : left[-1]] = False
    if len(right):
        out[:, x2 + right[0] :] = False
    if len(top):
        out[: top[-1]] = False
    if len(bottom):
        out[y2 + bottom[0] :] = False
    return out


def clothes_below(labels: np.ndarray, box: Box, mine: np.ndarray, area: np.ndarray) -> np.ndarray:
    """AnimeSeg clothes touching the torso box below a head, within its area and its own pixels."""
    tx1, ty1, tx2, ty2 = body_area(box, labels.shape)[0]
    if ty2 - ty1 < 2 or tx2 <= tx1:
        return np.zeros(labels.shape, bool)
    seed = np.zeros(labels.shape, bool)
    seed[ty1:ty2, tx1:tx2] = True
    clothes = (labels == SEG_CLOTHES) & mine & area
    comp = _components(clothes)
    ids = np.unique(comp[seed & clothes])
    return np.isin(comp, ids[ids > 0])


def _kmeans(x: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """k-means++ with a fixed seed, best of 3 starts (deterministic)."""
    rng = np.random.default_rng(0)
    best = None
    for _ in range(3):
        c = [x[rng.integers(len(x))]]
        for _ in range(1, k):
            d = np.min([((x - ci) ** 2).sum(1) for ci in c], 0)
            c.append(x[rng.choice(len(x), p=d / d.sum())] if d.sum() > 0 else x[rng.integers(len(x))])
        c = np.array(c, np.float32)
        for _ in range(30):
            lab = np.argmin(((x[:, None] - c[None]) ** 2).sum(-1), 1)
            new = np.array([x[lab == i].mean(0) if (lab == i).any() else c[i] for i in range(k)], np.float32)
            if np.allclose(new, c, atol=0.1):
                break
            c = new
        lab = np.argmin(((x[:, None] - c[None]) ** 2).sum(-1), 1)
        inertia = float(((x - c[lab]) ** 2).sum())
        if best is None or inertia < best[0]:
            best = (inertia, c, lab)
    return best[1], best[2]


def chroma_clusters(cb: np.ndarray, cr: np.ndarray) -> np.ndarray:
    """Garment per pixel: up to 3 chroma clusters, each with a fair share and far from the others."""
    x = np.stack([cb, cr], 1).astype(np.float32)
    sample = x[np.random.default_rng(0).permutation(len(x))[:20000]]
    best = np.zeros((1, 2), np.float32) + sample.mean(0)
    for k in (2, 3):
        centers, lab = _kmeans(sample, k)
        share = np.bincount(lab, minlength=k) / len(lab)
        gap = min(np.hypot(*(centers[i] - centers[j])) for i in range(k) for j in range(i))
        if share.min() < CLUSTER_SHARE or gap < CLUSTER_GAP:
            break
        best = centers
    return np.argmin(((x[:, None] - best[None]) ** 2).sum(-1), 1)


def _band_profile(y: np.ndarray, cb: np.ndarray, cr: np.ndarray) -> np.ndarray:
    rows = []
    for lo, hi in zip(EDGES[:-1], EDGES[1:], strict=True):
        m = (y >= lo) & (y < hi)
        rows.append((np.median(cb[m]), np.median(cr[m])) if m.sum() >= BAND_PIXELS else (np.nan, np.nan))
    return np.array(rows, np.float32)


def cover_garments(labels: np.ndarray, ycc: np.ndarray, boxes: list[Box]) -> list[list[Garment]]:
    """Garments below each head of a colored page (`ycc`: YCbCr, float)."""
    near = owner(labels.shape, boxes) if boxes else None
    out = []
    for i, box in enumerate(boxes):
        region = clothes_below(labels, box, near == i, body_area(box, labels.shape)[1])
        garments = []
        if region.sum() >= MIN_COVER:
            y, cb, cr = ycc[..., 0][region], ycc[..., 1][region] - 128, ycc[..., 2][region] - 128
            cluster = chroma_clusters(cb, cr)
            for k in np.unique(cluster):
                m = cluster == k
                if m.sum() < MIN_COVER:
                    continue
                chroma = (float(np.median(cb[m])), float(np.median(cr[m])))
                lo, hi = np.percentile(y[m], [10, 90])
                garments.append(
                    Garment(
                        float(lo),
                        float(hi),
                        float(np.median(y[m])),
                        chroma,
                        _band_profile(y[m], cb[m], cr[m]),
                        bool(np.hypot(*chroma) >= MIN_CHROMA),
                        int(m.sum()),
                    )
                )
        out.append(garments)
    return out


def group_covers(features: np.ndarray, ref_pages: list[int] | None = None) -> list[int]:
    """Character per cover head: heads at CCIP similarity >= MERGE share one (the lowest index).
    When `ref_pages` (reference-page index per cover head) is given, two heads on the same cover
    page are never merged directly (overlapping faces on a night-lit cover like Gitei scored 0.87
    and collapsed both leads into one); multiple promo/collage thumbnails of the same character on
    a second page (e.g. 978031 p81) still merge into the primary cover head when both cross-page
    and same-page similarities meet MERGE."""
    f = features / np.linalg.norm(features, axis=1, keepdims=True)
    sim = f @ f.T
    group = list(range(len(f)))
    for i in range(len(f)):
        for j in range(i):
            if sim[i, j] < MERGE:
                continue
            if ref_pages is not None and ref_pages[i] == ref_pages[j]:
                continue
            old, new = group[i], group[j]
            if old == new:
                continue
            if ref_pages is not None:
                m_old = [k for k, g in enumerate(group) if g == old]
                m_new = [k for k, g in enumerate(group) if g == new]
                if any(ref_pages[a] == ref_pages[b] and sim[a, b] < MERGE for a in m_old for b in m_new):
                    continue
            group = [new if g == old else g for g in group]
    return group


def outfits(group: list[int], garments: list[list[Garment]]) -> dict[int, list[Garment]]:
    """Garments per character from its cover heads' garments; the same garment on two covers (within
    CLUSTER_GAP chroma) counts once, as the one seen larger."""
    pooled: dict[int, list[tuple[int, Garment]]] = {}
    for gid, gs in zip(group, garments, strict=True):
        pooled.setdefault(gid, []).extend((-g.pixels, i, g) for i, g in enumerate(gs))
    out = {}
    for gid, items in pooled.items():
        kept: list[Garment] = []
        for _, _, g in sorted(items, key=lambda x: x[:2]):
            if all(np.hypot(g.chroma[0] - k.chroma[0], g.chroma[1] - k.chroma[1]) > CLUSTER_GAP for k in kept):
                kept.append(g)
        out[gid] = kept
    return out


def _single_cover_targets(features: np.ndarray, cover: np.ndarray) -> np.ndarray | None:
    """When only one character appears on the covers, split the grayscale page head features into
    two clusters to synthesize a competitor centroid `[cover_cluster, other_cluster]` for
    `hair.assign`. Returns None unless both clusters are substantial, distinct (`<= SINGLE_COVER_MAX_COS`)
    and one clearly matches the cover better (`>= SINGLE_COVER_COVER_GAP`)."""
    if len(features) < SINGLE_COVER_MIN_HEADS:
        return None
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    if (norms <= 0).any():
        return None
    unit_f = (features / norms).astype(np.float32)
    centers, lab = _kmeans(unit_f, 2)
    c_norms = np.linalg.norm(centers, axis=1, keepdims=True)
    if (c_norms <= 0).any():
        return None
    centers = centers / c_norms
    share = np.bincount(lab, minlength=2) / len(lab)
    if share.min() < SINGLE_COVER_MIN_SHARE or float(centers[0] @ centers[1]) > SINGLE_COVER_MAX_COS:
        return None
    unit_c = cover / np.linalg.norm(cover)
    sims = centers @ unit_c
    if abs(float(sims[0] - sims[1])) < SINGLE_COVER_COVER_GAP:
        return None
    order = [0, 1] if sims[0] >= sims[1] else [1, 0]
    return centers[order]


def characters(
    features: np.ndarray, pages: list[int], covers: np.ndarray, group: list[int], hair_tones: list[float | None]
) -> np.ndarray:
    """Character (a `group` id) per page head, -1 for none: `hair.assign` on each character's mean
    cover feature, then heads outside the character's hair tone range dropped. On single-cover
    archives (`len(ids) == 1`), 2-means grayscale clustering synthesizes a competitor centroid so
    the lone cover lead is cleanly separated from other recurring characters (e.g. aab768, c1cd1d).
    A character still claiming more than MAX_SHARE of all heads is dropped as a final safety net."""
    c = covers / np.linalg.norm(covers, axis=1, keepdims=True)
    ids = sorted(set(group))
    means = np.stack([c[[i for i, g in enumerate(group) if g == gid]].mean(0) for gid in ids])
    if len(ids) == 1:
        synth = _single_cover_targets(features, means[0])
        if synth is not None:
            raw = assign(features, pages, synth)[0]
            chars = np.where(raw == 0, ids[0], -1)
        else:
            chars = np.array([ids[x] if x >= 0 else -1 for x in assign(features, pages, means)[0]])
    else:
        chars = np.array([ids[x] if x >= 0 else -1 for x in assign(features, pages, means)[0]])
    for gid in ids:
        tones = [t for t, ch in zip(hair_tones, chars, strict=True) if ch == gid and t is not None]
        if len(tones) < HAIR_TONE_HEADS:
            continue
        lo, hi = tone_range(tones)
        for i, (t, ch) in enumerate(zip(hair_tones, chars, strict=True)):
            if ch == gid and t is not None and not lo <= t <= hi:
                chars[i] = -1
    for gid in ids:
        if (chars == gid).sum() > MAX_SHARE * len(chars):
            chars[chars == gid] = -1
    return chars


def _clothes_labels(
    labels: np.ndarray, gray: np.ndarray, box: Box, area: np.ndarray, outfit: list[Garment]
) -> np.ndarray:
    """`labels` with below-head `SEG_HAIR` pixels matching a distinct-tone anchor garment promoted
    to `SEG_CLOTHES`. AnimeSeg sometimes labels a dark/mid-tone sleeveless dress below black hair
    as hair (604df0 p22: 28.9k px at gray 154 vs hair at 12), leaving `clothes_below` empty."""
    ht = hair_tone(labels == SEG_HAIR, gray, box)
    if ht is None:
        return labels
    y2 = max(0, int(box[3]))
    x1, y1, x2 = max(0, int(box[0])), max(0, int(box[1])), min(labels.shape[1], int(box[2]))
    face = labels[y1:y2, x1:x2] == SEG_FACE
    face_tone = float(np.median(gray[y1:y2, x1:x2][face])) if face.sum() >= 200 else None
    promote = np.zeros(labels.shape, bool)
    for k, g in enumerate(outfit):
        if not g.anchor or abs(ht - g.tone) < HAIR_GARMENT_GAP:
            continue
        if face_tone is not None and abs(face_tone - g.tone) < SKIN_GAP:
            continue
        if any(j != k and o.lo - RANGE_PAD <= g.tone <= o.hi + RANGE_PAD for j, o in enumerate(outfit)):
            continue
        promote[y2:] |= (
            area[y2:]
            & (labels[y2:] == SEG_HAIR)
            & (gray[y2:] >= g.lo - RANGE_PAD)
            & (gray[y2:] <= g.hi + RANGE_PAD)
        )
    if not promote.any():
        return labels
    out = labels.copy()
    out[promote] = SEG_CLOTHES
    return out


def _below_heads(
    labels: np.ndarray,
    gray: np.ndarray,
    heads: list[tuple[Box, int]],
    garments: dict[int, list],
    allow_hair_fallback: bool = False,
):
    """Per head of a character with an anchor garment: (box, character, its own pixels, its body
    area inside its panel and outside every head box, the head boxes, its effective labels, its
    clothes, the clothes' line-bounded pieces)."""
    near = owner(labels.shape, [b for b, _ in heads])
    head_boxes = np.zeros(labels.shape, bool)
    for box, _ in heads:
        x1, y1, x2, y2 = (max(0, int(v)) for v in box[:4])
        head_boxes[y1:y2, x1:x2] = True
    line = gray < LINE
    min_piece = MIN_PIECE * gray.size / REF_AREA
    for i, (box, char) in enumerate(heads):
        outfit = garments.get(char, [])
        if not any(g.anchor for g in outfit):
            continue
        mine = near == i
        area = panel_cut(gray, box, body_area(box, labels.shape)[1])
        eff = _clothes_labels(labels, gray, box, area, outfit) if allow_hair_fallback else labels
        seed = clothes_below(eff, box, mine, area)
        area &= ~head_boxes
        seed &= area
        comp = _components(seed & ~line)
        pieces = [comp == cid for cid in np.unique(comp[comp > 0])]
        yield box, char, mine, area, head_boxes, eff, seed, [p for p in pieces if p.sum() >= min_piece]


def outfit_pieces(
    labels: np.ndarray, gray: np.ndarray, ycc: np.ndarray, heads: list[tuple[Box, int]], garments: dict[int, list]
) -> list[tuple[int, float, int, float, float]]:
    """(character, median gray, pixels, median Cb, median Cr) of each clothes piece below the heads
    of characters with an anchor garment, for `calibrate`."""
    out = []
    for _, char, _, _, _, _, _, pieces in _below_heads(labels, gray, heads, garments):
        for piece in pieces:
            out.append(
                (
                    char,
                    float(np.median(gray[piece])),
                    int(piece.sum()),
                    float(np.median(ycc[..., 1][piece]) - 128),
                    float(np.median(ycc[..., 2][piece]) - 128),
                )
            )
    return out


def calibrate(garments: dict[int, list[Garment]], pieces: list[tuple]) -> dict[int, list[Garment]]:
    """Page tone of each anchor garment, learned from the pieces Cobra already colored like it. A
    colored cover can be darker than the drawing (Shinkansen's navy dress: cover luma ~60, drawn at
    ~150), so where those pieces sit outside the cover's luma range, the range moves to them and the
    band profile resets to the garment's cover chroma (stale highlight bands on the cover washed
    fixed dresses gray)."""
    out = {}
    for char, outfit in garments.items():
        mine = [p for p in pieces if p[0] == char]
        new = []
        for g in outfit:
            right = [p for p in mine if np.hypot(p[3] - g.chroma[0], p[4] - g.chroma[1]) <= SUPPORT_NEAR]
            if g.anchor and len(right) >= SUPPORT_PIECES:
                tones = np.array([p[1] for p in right])
                weights = np.array([p[2] for p in right], float)
                order = np.argsort(tones)
                cum = np.cumsum(weights[order])
                t = float(tones[order][np.searchsorted(cum, cum[-1] / 2)])
                if not g.lo - RANGE_PAD <= t <= g.hi + RANGE_PAD:
                    prof = np.tile(np.array(g.chroma, np.float32), (len(g.profile), 1))
                    g = replace(g, lo=t - SUPPORT_TONE, hi=t + SUPPORT_TONE, tone=t, profile=prof)
            new.append(g)
        out[char] = new
    return out


def _same_hue(have, want) -> bool:
    """Same hue, at least half the chroma: Cobra's brighter blue for a navy dress is no drift, and
    recoloring part of it leaves the dress two-toned (432f8b p27, p41)."""
    if np.hypot(*have) < 0.5 * np.hypot(*want):
        return False
    turn = np.degrees(np.arctan2(have[1], have[0]) - np.arctan2(want[1], want[0]))
    return bool(abs((turn + 180) % 360 - 180) <= HUE_NEAR)


def page_fixes(
    labels: np.ndarray,
    gray: np.ndarray,
    ycc: np.ndarray,
    heads: list[tuple[Box, int]],
    garments: dict[int, list[Garment]],
) -> list[tuple[np.ndarray, np.ndarray]]:
    """(region, chroma profile) to recolor on one page. `heads`: every head on the page with its
    character (-1: none); `ycc`: the colored page (YCbCr, float); `garments`: per character."""
    scale = gray.size / REF_AREA
    min_page, frag_pixels = MIN_PAGE * scale, FRAG_PIXELS * scale
    line = gray < LINE
    fixes = []
    for box, char, mine, area, head_boxes, eff, seed, pieces in _below_heads(
        labels, gray, heads, garments, allow_hair_fallback=True
    ):
        outfit = garments[char]
        if seed.sum() < min_page:
            continue
        not_head = ~np.isin(eff, (SEG_FACE, SEG_HAIR, SEG_NOSE))
        x1, y1, x2, y2 = (max(0, int(v)) for v in box[:4])
        face = eff[y1:y2, x1:x2] == SEG_FACE
        face_tone = float(np.median(gray[y1:y2, x1:x2][face])) if face.sum() >= 200 else None
        # each line-bounded clothes piece votes by its median gray: exactly one garment, or none
        which = np.full(gray.shape, -1, np.int32)
        for piece in pieces:
            t = float(np.median(gray[piece]))
            fits = [k for k, g in enumerate(outfit) if g.lo - RANGE_PAD <= t <= g.hi + RANGE_PAD]
            which[piece] = fits[0] if len(fits) == 1 else (-2 if fits else -1)
        for k, g in enumerate(outfit):
            s0 = which == k
            if not g.anchor or s0.sum() < min_page:
                continue
            if face_tone is not None and abs(face_tone - float(np.median(gray[s0]))) < SKIN_GAP:
                continue  # garment drawn in the skin's tone
            allowed = eff == SEG_CLOTHES
            if face_tone is None or abs(face_tone - g.tone) >= SKIN_GAP:
                allowed |= eff == SEG_SKIN  # tight clothes AnimeSeg calls skin
            fits = (gray >= g.lo - RANGE_PAD) & (gray <= g.hi + RANGE_PAD)
            grow = allowed & not_head & fits & ~line & ~((which != -1) & (which != k))
            comp = _components(grow | s0)
            region = np.zeros(gray.shape, bool)
            for cid in np.unique(comp[s0]):
                if cid:
                    part = comp == cid
                    region |= part & area if mine[part].mean() >= 0.5 else part & mine & area
            comp = _components(region)
            count = np.bincount(comp.ravel())
            count[0] = 0
            region = np.isin(comp, np.flatnonzero((count >= frag_pixels) & (count >= MIN_FRAG * count.sum())))
            # whole pieces only: grow each to its same-tone, line-bounded area, or drop it
            comp = _components(region)
            whole = np.zeros(gray.shape, bool)
            for cid in np.unique(comp[comp > 0]):
                piece = comp == cid
                t = float(np.median(gray[piece]))
                full = _touching(~line & ~head_boxes & not_head & (np.abs(gray - t) <= PIECE_TONE), piece)
                if full.sum() <= PIECE_GROW * piece.sum():
                    whole |= full
            region = whole
            n = int(region.sum())
            if n < min_page or n < MIN_RATIO * (x2 - x1) * (y2 - y1):
                continue
            have = np.median(ycc[..., 1][region]) - 128, np.median(ycc[..., 2][region]) - 128
            if np.hypot(have[0] - g.chroma[0], have[1] - g.chroma[1]) <= NEAR or _same_hue(have, g.chroma):
                continue
            profile = g.profile.copy()
            if np.isnan(profile[:, 0]).all():
                profile[:] = g.chroma
            fixes.append((region, profile))
    return fixes
