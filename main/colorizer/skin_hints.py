"""Skin color hints: bare skin found on the grayscale page, handed to Cobra as color hints.

Cobra follows hints strongly and they cost no GPU (`base.hint_inputs`). A skin mask alone also
marks tight clothes, bras and white shirts, so the hint is gated by a body-part detector that
tells bare from covered:

    hint = AnimeSeg skin (eroded) & booru_yolo bare boxes & ~covered boxes

- booru_yolo `yolov8s_aa11` (deepghs, YOLOv8 ONNX): `boob`/`sideb`/`nopan`/`ass` are bare,
  `bust`/`shld`/`belly`/`butt` covered. Run on the full page plus two 60 % crops along the
  long axis, since small figures on a full page are easy to miss.
- AnimeSeg v3 (Mask2Former, `VioletXF/manga-character-parts-coreml` ONNX export): class 1 is
  skin. It runs on every page (faces are hinted without a bare box); it is the slow part.
- Faces (AnimeSeg face + nose, eroded) are hinted too, except their darkest 40 %, which keeps
  blush hatching and shadows the model's own.
- The hint keeps the page's own (blurred) luminance. Its chroma depends on that luminance
  (`SkinColor.ramp`): shaded skin is warmer than lit skin on colored pages, and one flat color
  made shaded faces olive or lit ones white. The ramp comes from the series' colored pages where
  they show enough skin per luminance band, else from the bucket's skin references (`POOL_RAMP`).
- A character whose whole skin is drawn dark (median luminance under `DARK_SKIN_LUMA`, e.g. a
  tanned woman in a flat gray tone) is skin color, not shading: the warm ramp turned her salmon,
  so her body keeps the flat series chroma and her face gets no hint.
- Dark-skinned characters that AnimeSeg labels clothes or background (a dark man not on the
  cover came out teal, gray or blue): the WD14 tagger (`SmilingWolf/wd-swinv2-tagger-v3`) scores
  the page for dark skin; only if it scores, each head (deepghs `anime_head_detection`) is tagged
  on a crop of head and upper body. A dark-skinned head grows a body mask by tone (`head_flood`),
  which gets the flat series chroma where the other hints leave a gap. Hands (deepghs
  `anime_hand_detection`) at that head's tone grow one too (`hand_flood`): a hand resting on
  another character isn't connected to its head, and came out blue.
- Pubic hair came out red, purple, green or cyan. AnimeSeg calls it background and booru_yolo has
  no class for it, so inside `nopan` boxes of light-skinned bodies the dense dark ink is closed into
  patches and hinted a near-neutral dark (`pubic_hair_mask`, `PUBIC_CHROMA`). Where booru_yolo finds
  no `nopan` box, deepghs `anime_censor_detection` (MIT) `pussy` boxes do the same with stricter
  patch rules (`censor_hair_mask`): the patch touches the box, lies mostly outside it, is AnimeSeg
  background and sits on white skin (not a mosaic or a body drawn in a gray tone). Only on pages
  with another hint: a page's first hint shifts all its colors.
- Bodies AnimeSeg misses: on some styles (glossy skin in a gray tone, db9102) it labels no skin at
  all, so no hint was built and the body came out gray or lavender. A bare box with almost no
  AnimeSeg skin grows a mask from its own tone (`bare_flood`): a flood that follows smooth shading,
  stopped by line art, other AnimeSeg labels and the anime-seg character mask (`segment.py`), which
  keeps it off a gray wall the flood reached through a weak outline.

Tested on 15 bad pages from 7 archives (2026-11-28): fixed white bare skin (Tenchou p27,
Kaa-san p5) and purple legs (Osanazuma p20); clothes got no hint and kept their colors. The ramp
and face hints (17 pages, same day) turned olive faces and bodies peach (Osanazuma p20, Tenchou
p35, Hitodzuma p33) and warmed near-white faces. Dark bodies (2026-11-29): Netorase Apart p13
gray man -> brown, p10 and p18 heads brown, no hint on pages without a tagged dark head. Hands
(2026-12-05, GPU A/B): p10's teal body and blue hands and p18's blue hand -> brown. Pubic hair
(2026-12-13, GPU A/B on 17 pages of 3 archives): d1d85f p12, p14, p38, p42 -> dark gray. Censor
boxes (2026-12-19, GPU A/B on 10 pages of 3 archives): d1d85f p24, p43, 0be05c p29, p32 -> dark gray.
Bare-box floods (2026-12-19, GPU A/B on 8 pages): db9102's gray-lavender bodies -> tan on all 8.
Everything runs on the Space's CPU, outside the GPU function. Any failure means "no hint".
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import threading
import time
import zlib
from collections import deque
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download
from PIL import Image, ImageFilter

log = logging.getLogger(__name__)

YOLO_REPO = "deepghs/booru_yolo"
YOLO_REVISION = "0b38996f5c4dd9c391596c5d5579f44b1b8bc083"
YOLO_MODEL = "yolov8s_aa11"
# Explicit/uncensored genital & act detector from the same `deepghs/booru_yolo` repo (same author
# permission under MIT). Finds uncensored penises (`pns`), vulvas (`spr`), and crotch acts
# (`ptr`, `fng`, `cun`) that `anime_censor_detection` (mosaic/bar-only) completely misses.
PP_MODEL = "yolov8m_pp13"
PP_SCORE = 0.30
PP_CENSOR_SCORE = 0.35
PP_SKIN_PNS_SCORE = 0.33  # non-head `pns`; rises to 0.40 when overlapping a head box
PP_SKIN_PNS_HEAD_SCORE = 0.40
PP_SKIN_SPR_SCORE = 0.45
PP_CROTCH_LABELS = frozenset({"spr", "ptr", "fng", "cun"})
PP_EXPLICIT_LABELS = PP_CROTCH_LABELS | frozenset({"pns"})
PP_SKIN_BUBBLE_MED = 230  # shaded organ box median below this skips pure-white speech bubbles
PP_SKIN_BUBBLE_WHITE = 248
PP_HAIR_AROUND = 210  # skin ring around uncensored pubic hair (604df0 p43/44/47 measure 215-235)
PP_HAIR_ABOVE_PAD = 0.03  # share of page width searched directly above a tight `spr` box
PP_HAIR_INSET = 0.08  # trim outer rim of wide act boxes (`ptr`/`fng`/`cun`) off panel borders/SFX
PP_HAIR_MIN_INBOX = 0.15  # minimum share of patch inside touch zone for act boxes
PP_HAIR_MAX_ASPECT = 5  # reject thin vertical/horizontal border lines
BARE = frozenset({"boob", "sideb", "nopan", "ass"})
# Spread-leg and bent-over pose classes that can be clothed on normal pages, so they count as bare
# only when they overlap an explicit `pussy`/`penis` censor box (`CENSOR_POSE_SCORE`): catches
# white/blue bare thighs and butts AnimeSeg misses (23a198 p37/p40, f97957 p23, 33a855 p21/p41)
# with zero effect on clothed pages.
POSE_BARE = frozenset({"split", "sprd", "vsplt", "vsprd", "jacko", "jackx"})
CENSOR_POSE_SCORE = 0.3
COVERED = frozenset({"bust", "shld", "belly", "butt"})
# Close-up bare thighs/butts/bellies/hips (`039c41` p33, `39a28e` p28, `a1d89b` p24, `07c0d6` p78)
# are sometimes labeled `bust`/`belly`/`butt`/`hip` by booru_yolo while overlapping an explicit
# genital box; promote them to bare only when AnimeSeg labels `< CENSOR_COVERED_MAX_CLOTHES` clothes.
CENSOR_COVERED_PROMOTE = frozenset({"bust", "belly", "butt", "hip"})
SEG_CLOTHES = 10
CENSOR_COVERED_MAX_CLOTHES = 0.05
# A bare back/shoulder (`c1cd1d` p10: skin=72 %, cl=0 %) connected to a bare torso shouldn't be
# cut by a `shld` box when AnimeSeg sees overwhelmingly skin and almost no clothes.
BARE_SHLD_MIN_SKIN = 0.50
MIN_SCORE = 0.3  # boxes below this are ignored (lower ones only add noise)
NMS_IOU = 0.7  # imgutils' default for booru_yolo
VIEW_SHARE = 0.6  # the two extra views: this share of the long side, at each end

SEG_REPO = "VioletXF/manga-character-parts-coreml"
SEG_REVISION = "455a6c49d8da28ccdaaa503b292550dea64af747"
SEG_FILE = "body-skin.onnx"
SEG_SIZE = 768
SEG_SKIN = 1
SEG_FACE = (2, 8)  # face, nose (eyes, brows, mouth keep the model's colors)
SEG_ALL_SKIN = (1, 2, 8)
SEG_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
SEG_STD = np.array([0.229, 0.224, 0.225], np.float32)

POOL_CHROMA = (-16.0, 12.0)  # Cb, Cr (minus 128) of the bucket's skin references
MIN_REFERENCE_SKIN = 0.02  # share of a colored page that must be skin to take its chroma
# Luminance bands [edge, next edge) of the chroma ramp; pages brighter than the last band use it.
RAMP_EDGES = np.arange(40, 236, 15)
# Median (Cb, Cr) of the bucket's skin references per band (2026-11-28): shaded skin is warmer.
POOL_RAMP = np.array(
    [(-16, 24), (-15, 23), (-16, 23), (-16, 24), (-16, 24), (-16, 26), (-16, 27),
     (-13, 35), (-14, 32), (-15, 30), (-18, 32), (-22, 19), (-17, 17)],
    np.float32,
)  # fmt: skip
POOL_RAMP.flags.writeable = False
MIN_BAND_PIXELS = 2000  # skin pixels a band needs on the series' pages to take their chroma
SKIN_MAX_CB = -5.0  # cover skin above this is blue, lavender or gray ambient lighting (cdcbd9: +5..+6)
SKIN_MIN_CR = 8.0  # cover skin below this is green, cyan or desaturated gray (604df0 band 2: +4)
LIT_FACE_PERCENTILE = 40  # face pixels darker than this percentile get no hint (blush, shadow)
DARK_SKIN_LUMA = 165  # a character's median skin luminance below this: dark skin, not shading

# Dark-skinned characters that AnimeSeg labels as clothes or background (e.g. a dark-skinned man in a
# flat gray tone): a tagger decides which heads are dark-skinned, and the skin around those heads is
# found by growing from the face over pixels of the same tone.
HEAD_REPO = "deepghs/anime_head_detection"
HEAD_REVISION = "06604feee81983792a57c21081e539c0ae229833"
HEAD_MODEL = "head_detect_v2.0_s"
HEAD_SCORE = 0.5
TAGGER_REPO = "SmilingWolf/wd-swinv2-tagger-v3"
TAGGER_REVISION = "627aef95638667ddcaa3ac8ae625e88ea5b02f51"
DARK_TAGS = ("dark_skin", "dark-skinned_male", "dark-skinned_female")
DARK_PAGE_SCORE = 0.2  # the whole page must score this before its heads are tagged one by one
DARK_HEAD_SCORE = 0.35  # a head (with its body below) at this score is a dark-skinned character
DARK_HEAD_BORDERLINE = 0.2  # once a job confirms dark tones, a matching head here also grows (character-clipped)
DARK_FLOOD_TONE = 20  # grow over pixels within this of the face's median (blurred) tone
DARK_FLOOD_MAX_TONE = 165  # a lighter face is not dark skin (same limit as DARK_SKIN_LUMA)
# Share of the inner head box at the seed's tone. A dark face fills it evenly (0.48-0.81 on Netorase
# Apart); a pale face under black hair next to a dark man (whose crop the tagger also calls dark)
# leaves a mix of white and black (<= 0.28), and growing from it filled the gray panel behind her.
DARK_SEED_SHARE = 0.4
# Hands and arms of a dark-skinned character often aren't connected to the head (a hand on another
# character's body), so they came out blue or teal. On pages with a dark-skinned head, hands are
# detected too (deepghs `anime_hand_detection`, OpenRAIL) and grown like the head.
HAND_REPO = "deepghs/anime_hand_detection"
HAND_REVISION = "dba2c5bec15fcee9ac4909b244a84e8783cf46a2"
HAND_MODEL = "hand_detect_v1.0_s"
HAND_SCORE = 0.35
HAND_TONE = 25  # a hand's seed tone must be this close to a dark-skinned head's on the page
# Pubic hair came out red, purple, green or cyan (d1d85f p12, p14, p38, p42). AnimeSeg calls it
# background and booru_yolo has no class for it, so inside `nopan` boxes of light-skinned bodies the
# dense dark ink is closed into patches and hinted a near-neutral dark (see `pubic_hair_mask`).
PUBIC_BOX = "nopan"
PUBIC_INK = 140  # page gray below this is ink (hair strokes, outlines, text)
PUBIC_LIGHT_BODY = 180  # the box's 75th-percentile gray must be this light (tanned or dark skin: left alone)
PUBIC_KERNEL = 1 / 85  # closing/opening kernel, as a share of the page width (15 px at 1280)
PUBIC_MAX_INK = 0.6  # a patch with more ink is solid (a dark sleeve, a black balloon), not hair
# Largest patch share of the page: real pubic hair measures 0.04-0.64 % across tested pages, while
# screentone shading on thighs/butts or lace bras joined into 3.6-5.8 % neutral-gray blobs
# (23a198 p37, c266e1 p56/p64) that turned entire bare limbs and bras dead gray.
PUBIC_MAX_AREA = 0.015
PUBIC_CHROMA = (-2.0, 4.0)  # Cb, Cr of the hint: near-neutral, a touch warm
# booru_yolo misses many crotches (no `nopan` box on d1d85f p24, p43, 0be05c p29, p32, all with green,
# teal or red hair). deepghs `anime_censor_detection` (MIT) finds the genitals themselves; the hair
# lies next to its box, so patches are searched in the box grown by `CENSOR_GROW` of its size.
CENSOR_REPO = "deepghs/anime_censor_detection"
CENSOR_REVISION = "0cf62fd6b28213b40ae0c0055f92e7ae6a96bdc2"
CENSOR_MODEL = "censor_detect_v1.0_s"
CENSOR_LABEL = "pussy"  # pubic hair searches beside `pussy` boxes only (`censor_hair_mask`)
CENSOR_LABELS = frozenset({"pussy", "penis"})  # genital boxes (hair, ellipse, pose overlap, skin seed)
NIPPLE_LABEL = "nipple_f"
NIPPLE_SCORE = 0.35  # bare-breast confirmation (0 false positives on clothed controls; real hits 0.48-0.76)
NIPPLE_EXPAND = 2.0  # expand standalone nipple_f boxes by 2x their side so inner 60 % samples breast skin
CENSOR_ALL = CENSOR_LABELS | frozenset({NIPPLE_LABEL})  # booru_yolo has none of these names
CENSOR_SCORE = 0.2  # the model's F1 threshold is 0.238; d1d85f p24's hair box scored 0.236
CENSOR_GROW = 1.5  # search area: the box grown by this share of its long side on every side...
CENSOR_MIN_GROW = 0.05  # ...by at least this share of the page width...
CENSOR_MAX_GROW = 0.12  # ...and at most this share, so huge close-ups can't reach up into bras/clothes
CENSOR_MAX_GRAY = 220  # a patch's median gray: lighter is balloon text or a sneaker's outline
CENSOR_BACKGROUND = 0.5  # share of the patch AnimeSeg calls background (fingers, jeans: other labels)
# Median gray of a patch's non-ink pixels. Hair on light skin leaves light gaps (192-241); mosaics
# and toned shading (163-185) turned blue or gray with a neutral hint (d1d85f p19, 0be05c p47).
CENSOR_GAPS = 190
CENSOR_INSIDE = 0.8  # a patch mostly inside the boxes is the genitals or their mosaic, not hair
# Median non-ink gray in a ring of two kernels around the patch: the skin next to the hair. White
# skin measured 227-254; a body drawn in a gray tone 187-205, where the neutral hint spread over the
# skin (33a855 p26 peach -> blue-gray, p31 paler) or took a man's hand (7e77e4 p46).
CENSOR_SKIN = 220
CENSOR_ELLIPSE = 0.45  # genital skin hint: inscribed ellipse radii as a share of the censor box
# AnimeSeg labels penises class 11 (misc foreground), so genital hints skip only hair, face parts and clothes.
CENSOR_SKIN_SKIP = (3, 4, 5, 6, 7, 9, 10)
# High-confidence censor boxes also seed connected AnimeSeg skin (e.g. a naked man's legs beside
# his penis, where booru_yolo has no male bare class); padded slightly across thin line gaps.
CENSOR_SKIN_SEED_SCORE = 0.5
CENSOR_SKIN_SEED_PAD = 0.4
# When AnimeSeg misses a close-up crotch completely (< FALLBACK_SKIN skin, < 5% clothes), flood
# shaded bare thighs flanking/below a high-confidence genital box (not overlapping a head box),
# clipped to its panel and capped below pure white paper/speech bubbles (07c0d6 p25/p50, fce53c p15).
CENSOR_FLOOD_MAX_TONE = 246
CENSOR_FLOOD_TOP_PAD = 0.35

# Bodies AnimeSeg misses (`bare_flood`). db9102's bare boxes held 0-2 % AnimeSeg skin; boxes it
# handles hold far more.
FALLBACK_SKIN = 0.1  # a bare box with less AnimeSeg skin than this share grows its own mask
FALLBACK_STEP = 2.0  # largest gray step between neighbors (blurred page): shading, not an edge
FALLBACK_SEED = 8  # seeds: inner-box pixels within this of the inner box's median gray
FALLBACK_TONES = (60, 250)  # grown pixels outside this gray range are ink or paper, not skin
FALLBACK_CHARACTER = 0.5  # anime-seg character probability a grown pixel needs
SEG_NOT_SKIN = (3, 4, 5, 6, 7, 9, 10, 11)  # AnimeSeg labels a flood never crosses (hair, clothes, ...)

Box = tuple[int, int, int, int, str, float]  # x1, y1, x2, y2, label, score (page pixels)


def cpu_threads() -> int:
    """CPUs this process may really use: the cgroup quota (`os.cpu_count()` reports the host's,
    16 on a 2-vCPU Space), else the affinity mask."""
    try:
        n = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        n = os.cpu_count() or 1
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()[:2]
        if quota != "max":
            n = min(n, max(1, math.ceil(int(quota) / int(period))))
    except (OSError, ValueError):
        pass
    return max(1, n)


def _session(path: str):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = cpu_threads()
    return ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])


# ---- booru_yolo (same pre/post-processing as imgutils' `detect_with_booru_yolo`) ----


def _nms(boxes: np.ndarray, scores: np.ndarray, iou: float) -> list[int]:
    x1, y1, x2, y2 = boxes.T
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        w = np.maximum(0.0, np.minimum(x2[i], x2[order[1:]]) - np.maximum(x1[i], x1[order[1:]]) + 1)
        h = np.maximum(0.0, np.minimum(y2[i], y2[order[1:]]) - np.maximum(y1[i], y1[order[1:]]) + 1)
        inter = w * h
        order = order[1:][inter / (areas[i] + areas[order[1:]] - inter) <= iou]
    return keep


def decode_yolo(
    output: np.ndarray, labels: list[str], size: tuple[int, int], infer_size: tuple[int, int], conf: float
) -> list[Box]:
    """YOLOv8 output [4 + classes, N] (xywh at `infer_size`) -> boxes in `size` pixels."""
    scores = output[4:]
    keep = scores.max(axis=0) > conf
    xywh, scores = output[:4, keep].T, scores[:, keep].T
    if not len(xywh):
        return []
    xyxy = np.concatenate([xywh[:, :2] - xywh[:, 2:] / 2, xywh[:, :2] + xywh[:, 2:] / 2], axis=1)
    (w, h), (iw, ih) = size, infer_size
    out = []
    for i in _nms(xyxy, scores.max(axis=1), NMS_IOU):
        cls = int(scores[i].argmax())
        scale = zip(xyxy[i], (iw, ih) * 2, (w, h) * 2, strict=True)
        x1, y1, x2, y2 = (int(np.clip(v / s * full, 0, full).round()) for v, s, full in scale)
        out.append((x1, y1, x2, y2, labels[cls], float(scores[i, cls])))
    return out


def page_views(size: tuple[int, int]) -> list[tuple[int, int, int, int]]:
    """Crop boxes: the full page plus two `VIEW_SHARE` crops at both ends of the long axis."""
    w, h = size
    if h >= w:
        t = int(h * VIEW_SHARE)
        return [(0, 0, w, h), (0, 0, w, t), (0, h - t, w, h)]
    t = int(w * VIEW_SHARE)
    return [(0, 0, w, h), (0, 0, t, h), (w - t, 0, w, h)]


@dataclass(frozen=True, eq=False)
class SkinColor:
    """The job's skin hint colors: `flat` (Cb, Cr) for dark-skinned characters, and `ramp`
    (Cb, Cr) per `RAMP_EDGES` luminance band for everyone else."""

    flat: tuple[float, float] = POOL_CHROMA
    ramp: np.ndarray = field(default_factory=lambda: POOL_RAMP)


POOL_COLOR = SkinColor()


class BodyPartDetector:
    """A deepghs YOLOv8 ONNX detector; by default booru_yolo (body parts), `head_detector()` for heads."""

    cache_detections: bool = False

    def __init__(
        self,
        repo: str = YOLO_REPO,
        model: str = YOLO_MODEL,
        revision: str = YOLO_REVISION,
        cache_detections: bool = False,
    ) -> None:
        t = time.perf_counter()
        path = hf_hub_download(repo, f"{model}/model.onnx", revision=revision)
        self.session = _session(path)
        meta = self.session.get_modelmeta().custom_metadata_map
        if repo == YOLO_REPO:
            labels = hf_hub_download(repo, f"{model}/meta.json", revision=revision)
            self.labels = json.loads(Path(labels).read_text())["labels"]
        else:  # names = "{0: 'head'}"
            names = dict(item.split(": ") for item in meta["names"].strip("{}").split(", "))
            self.labels = [names[str(i)].strip("'\"") for i in range(len(names))]
        imgsz = meta.get("imgsz")
        self.infer_size = tuple(json.loads(imgsz)) if imgsz else (640, 640)
        self.cache_detections = cache_detections
        self._lock = threading.Lock()
        log.info("%s loaded in %.1fs (input %s)", model, time.perf_counter() - t, self.infer_size)

    def detect(self, image: Image.Image, conf: float = MIN_SCORE) -> list[Box]:
        rgb = image if image.mode == "RGB" else image.convert("RGB")
        cache = _head_cache.get() if self.cache_detections else None
        if cache is None:
            return self._detect(rgb, conf)
        key = (self, rgb.size, hashlib.sha256(rgb.tobytes()).digest(), float(conf))
        with cache.lock:
            cached = cache.entries.get(key)
            if cached is not None:
                cache.hits += 1
                return list(cached)
        boxes = self._detect(rgb, conf)
        with cache.lock:
            if len(cache.entries) < cache.max_entries and key not in cache.entries:
                cache.entries[key] = tuple(boxes)
        return list(boxes)

    def _detect(self, rgb: Image.Image, conf: float) -> list[Box]:
        data = np.asarray(rgb.resize(self.infer_size), np.float32).transpose(2, 0, 1)[None] / 255.0
        with self._lock:
            (output,) = self.session.run(["output0"], {"images": data})
        return decode_yolo(output[0], self.labels, rgb.size, self.infer_size, conf)

    def detect_views(self, image: Image.Image, conf: float = MIN_SCORE) -> list[Box]:
        boxes = []
        for x0, y0, x1, y1 in page_views(image.size):
            view = image if (x0, y0, x1, y1) == (0, 0, *image.size) else image.crop((x0, y0, x1, y1))
            boxes += [(a + x0, b + y0, c + x0, d + y0, lab, s) for a, b, c, d, lab, s in self.detect(view, conf)]
        return boxes


def head_detector() -> BodyPartDetector:
    return BodyPartDetector(HEAD_REPO, HEAD_MODEL, HEAD_REVISION, cache_detections=True)


# ---- WD14 tagger (dark skin) ----


class DarkSkinTagger:
    """SmilingWolf's WD SwinV2 v3 tagger, read for the dark-skin tags only (same preprocessing as
    imgutils' `get_wd14_tags`: pad to a white square, bicubic resize, BGR, 0-255)."""

    def __init__(self) -> None:
        import csv

        t = time.perf_counter()
        self.session = _session(hf_hub_download(TAGGER_REPO, "model.onnx", revision=TAGGER_REVISION))
        tags = hf_hub_download(TAGGER_REPO, "selected_tags.csv", revision=TAGGER_REVISION)
        with open(tags, newline="") as f:
            names = [row["name"] for row in csv.DictReader(f)]
        self.indices = [names.index(tag) for tag in DARK_TAGS]
        inp = self.session.get_inputs()[0]
        self.input_name, self.size = inp.name, inp.shape[1]
        self._lock = threading.Lock()
        log.info("WD tagger loaded in %.1fs", time.perf_counter() - t)

    def dark_score(self, image: Image.Image) -> float:
        """Highest of the dark-skin tag probabilities."""
        rgb = image.convert("RGB")
        side = max(rgb.size)
        square = Image.new("RGB", (side, side), (255, 255, 255))
        square.paste(rgb, ((side - rgb.width) // 2, (side - rgb.height) // 2))
        if side != self.size:
            square = square.resize((self.size, self.size), Image.BICUBIC)
        data = np.asarray(square, np.float32)[:, :, ::-1][None].copy()
        with self._lock:
            (pred,) = self.session.run(None, {self.input_name: data})[:1]
        return float(pred[0, self.indices].max())


def head_crop(box: Box, size: tuple[int, int]) -> tuple[int, int, int, int]:
    """What the tagger sees for one head: the head and the body below it."""
    w, h = size
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    s = max(box[2] - box[0], box[3] - box[1])
    return (
        int(max(0, cx - 1.5 * s)), int(max(0, cy - 1.2 * s)), int(min(w, cx + 1.5 * s)), int(min(h, cy + 3.3 * s))
    )  # fmt: skip


Rect = tuple[float, float, float, float]  # x1, y1, x2, y2 (page pixels)


def tone_flood(gray: np.ndarray, seed_rect: Rect, limit: Rect) -> tuple[np.ndarray, float | None]:
    """Dark skin grown by tone from a seed rectangle: (mask, seed tone), or (empty, None).

    The seed is `seed_rect` without line art or highlights. If its median tone (blurred) is dark
    enough and covers `DARK_SEED_SHARE` of the rectangle, grow over 4-connected pixels within
    `DARK_FLOOD_TONE` of it, inside `limit`. Line art darker than the skin blocks the growth:
    without that barrier it ran into walls and floors of the same gray."""
    import cv2  # on the Space only (requirements.txt)

    h, w = gray.shape
    empty = np.zeros((h, w), bool)
    blur = cv2.GaussianBlur(gray.astype(np.uint8), (0, 0), 1.5 * w / 1200).astype(np.float32)
    seed = np.zeros((h, w), bool)
    x1, y1, x2, y2 = seed_rect
    seed[max(0, int(y1)) : max(0, int(y2)), max(0, int(x1)) : max(0, int(x2))] = True
    area = int(seed.sum())
    seed &= (blur >= 50) & (blur <= 235)
    if seed.sum() < 50:
        return empty, None
    tone = float(np.median(blur[seed]))
    near = (np.abs(blur - tone) <= DARK_FLOOD_TONE).astype(np.uint8)
    if tone >= DARK_FLOOD_MAX_TONE or (seed & (near > 0)).sum() < DARK_SEED_SHARE * area:
        return empty, None
    lines = (gray < min(80, tone - 45)).astype(np.uint8)
    near &= 1 - cv2.dilate(lines, np.ones((3, 3), np.uint8), iterations=max(1, round(w / 1200)))
    inside = np.zeros((h, w), np.uint8)
    x1, y1, x2, y2 = limit
    inside[max(0, int(y1)) : min(h, int(y2)), max(0, int(x1)) : min(w, int(x2))] = 1
    near &= inside
    _, comp = cv2.connectedComponents(near, connectivity=4)
    ids = np.unique(comp[seed & (near > 0)])
    return np.isin(comp, ids[ids > 0]), tone


def head_flood(gray: np.ndarray, box: Box) -> tuple[np.ndarray, float | None]:
    """Skin of a dark-skinned character, grown from the middle of its head box (`tone_flood`):
    seed = the inner 3/4 of the head box, limit = a body-sized box around the head. AnimeSeg hair
    is not left out of the seed: it labels a bald dark head as hair, which left too small a seed."""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    s = max(box[2] - box[0], box[3] - box[1])
    r = s * 0.375
    return tone_flood(gray, (cx - r, cy - r, cx + r, cy + r), (cx - 2.5 * s, cy - 1.5 * s, cx + 2.5 * s, cy + 6 * s))


def dark_flood(gray: np.ndarray, box: Box) -> np.ndarray:
    return head_flood(gray, box)[0]


def hand_flood(gray: np.ndarray, box: Box, tones: list[float]) -> np.ndarray:
    """Skin of a dark-skinned character's hand and arm, grown from a hand box (`tone_flood`):
    seed = the inner 3/4 of the box, limit = one hand size around it. Only a hand at the tone of a
    dark-skinned head on the same page (within `HAND_TONE`): a light character's hand in a gray
    tone, or one in shadow, stays out."""
    x1, y1, x2, y2 = box[:4]
    bw, bh = x2 - x1, y2 - y1
    cx, cy, s = (x1 + x2) / 2, (y1 + y2) / 2, max(bw, bh)
    seed = (cx - 0.375 * bw, cy - 0.375 * bh, cx + 0.375 * bw, cy + 0.375 * bh)
    mask, tone = tone_flood(gray, seed, (x1 - s, y1 - s, x2 + s, y2 + s))
    if tone is None or not any(abs(tone - t) <= HAND_TONE for t in tones):
        return np.zeros(gray.shape, bool)
    return mask


# ---- AnimeSeg skin ----


@dataclass
class _LabelCache:
    # A paused job can always recompute missing labels from the original pages.
    entries: dict[tuple, bytes] = field(default_factory=dict)
    remaining: int = 32 * 1024 * 1024
    hits: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)


_label_cache: ContextVar[_LabelCache | None] = ContextVar("label_cache", default=None)


@dataclass
class _HeadCache:
    # Successful head detections (including empty lists) for one worker run; recomputed on a miss or resume.
    entries: dict[tuple, tuple[Box, ...]] = field(default_factory=dict)
    max_entries: int = 2048
    hits: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)


_head_cache: ContextVar[_HeadCache | None] = ContextVar("head_cache", default=None)


@contextmanager
def reuse_heads():
    """Share exact head detections between skin hints and hair/clothes correction for one worker run."""
    cache = _HeadCache()
    token = _head_cache.set(cache)
    try:
        yield
    finally:
        _head_cache.reset(token)
        log.info("Head detector reused %d results, cached %d", cache.hits, len(cache.entries))


@contextmanager
def reuse_labels():
    """Share lossless AnimeSeg results between skin hints and hair correction for one worker run."""
    cache = _LabelCache()
    token = _label_cache.set(cache)
    try:
        yield
    finally:
        _label_cache.reset(token)
        log.info("AnimeSeg reused %d label maps, cached %d", cache.hits, len(cache.entries))


class SkinSegmenter:
    def __init__(self) -> None:
        t = time.perf_counter()
        self.session = _session(hf_hub_download(SEG_REPO, SEG_FILE, revision=SEG_REVISION))
        self.input_name = self.session.get_inputs()[0].name
        self._lock = threading.Lock()
        log.info("AnimeSeg loaded in %.1fs", time.perf_counter() - t)

    def labels(self, image: Image.Image) -> np.ndarray:
        """Class per pixel (uint8, shape (H, W) of `image`): letterboxed on white to SEG_SIZE."""
        rgb = image if image.mode == "RGB" else image.convert("RGB")
        cache = _label_cache.get()
        if cache is None:
            return self._predict(rgb)
        key = (self, rgb.size, hashlib.sha256(rgb.tobytes()).digest())
        with cache.lock:
            packed = cache.entries.get(key)
            if packed is not None:
                cache.hits += 1
        if packed is not None:
            return np.frombuffer(zlib.decompress(packed), dtype=np.uint8).reshape(rgb.height, rgb.width)
        labels = self._predict(rgb)
        packed = zlib.compress(labels, level=1)
        with cache.lock:
            if len(packed) <= cache.remaining and key not in cache.entries:
                cache.entries[key] = packed
                cache.remaining -= len(packed)
        return labels

    def _predict(self, rgb: Image.Image) -> np.ndarray:
        import cv2

        img = np.asarray(rgb, np.float32) / 255.0
        h0, w0 = img.shape[:2]
        s = SEG_SIZE / max(h0, w0)
        h, w = max(1, round(h0 * s)), max(1, round(w0 * s))
        canvas = np.ones((SEG_SIZE, SEG_SIZE, 3), np.float32)
        y, x = (SEG_SIZE - h) // 2, (SEG_SIZE - w) // 2
        canvas[y : y + h, x : x + w] = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        inp = ((canvas - SEG_MEAN) / SEG_STD).transpose(2, 0, 1)[None].astype(np.float32)
        with self._lock:
            out = self.session.run(None, {self.input_name: inp})[0][0]
        lab = out[y : y + h, x : x + w].astype(np.uint8)
        return cv2.resize(lab, (w0, h0), interpolation=cv2.INTER_NEAREST)


# ---- hint building (pure, tested without models) ----


def box_mask(boxes: list[Box], labels: frozenset[str], shape: tuple[int, int]) -> np.ndarray:
    m = np.zeros(shape, bool)
    for x1, y1, x2, y2, label, score in boxes:
        if label in labels and score >= MIN_SCORE:
            m[max(0, y1) : y2, max(0, x1) : x2] = True
    return m


def erode(mask: np.ndarray, k: int) -> np.ndarray:
    """Binary erosion with a k x k square (separable min; edges replicated)."""
    r = k // 2
    out = mask
    for axis in (0, 1):
        pad = [(0, 0), (0, 0)]
        pad[axis] = (r, r)
        windows = np.lib.stride_tricks.sliding_window_view(np.pad(out, pad, mode="edge"), k, axis=axis)
        out = windows.min(axis=-1)
    return out


def _overlaps(a: Box, b: Box) -> bool:
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def bare_boxes(boxes: list[Box], labels: np.ndarray | None = None) -> list[Box]:
    """Bare body-part boxes (`BARE` >= `MIN_SCORE`), plus:
    - pose boxes (`POSE_BARE` >= `MIN_SCORE`) overlapping a `pussy`/`penis` box (>= `CENSOR_POSE_SCORE`),
    - `bust` boxes (`>= MIN_SCORE`) overlapping a `nipple_f` box (`>= NIPPLE_SCORE`),
    - standalone `nipple_f` boxes (`>= NIPPLE_SCORE`) not overlapping any bare/promoted chest box,
      expanded by `NIPPLE_EXPAND` x their side so `bare_flood`'s inner 60 % samples the breast skin,
    - `bust`/`belly`/`butt` boxes (`>= MIN_SCORE`) overlapping a `pussy`/`penis` box (`>= CENSOR_SCORE`)
      when `labels` is given and AnimeSeg labels `< CENSOR_COVERED_MAX_CLOTHES` of the box clothes."""
    censors = [
        b
        for b in boxes
        if (b[4] in CENSOR_LABELS and b[5] >= CENSOR_POSE_SCORE)
        or (b[4] in PP_EXPLICIT_LABELS and b[5] >= PP_CENSOR_SCORE)
    ]
    censors_any = [
        b
        for b in boxes
        if (b[4] in CENSOR_LABELS and b[5] >= CENSOR_SCORE)
        or (b[4] in PP_EXPLICIT_LABELS and b[5] >= PP_CENSOR_SCORE)
    ]
    nipples = [b for b in boxes if b[4] == NIPPLE_LABEL and b[5] >= NIPPLE_SCORE]
    out = [b for b in boxes if b[4] in BARE and b[5] >= MIN_SCORE]
    if censors:
        for b in boxes:
            if b[4] in POSE_BARE and b[5] >= MIN_SCORE and any(_overlaps(b, c) for c in censors):
                out.append(b)
    if nipples:
        for b in boxes:
            if b[4] == "bust" and b[5] >= MIN_SCORE and any(_overlaps(b, n) for n in nipples):
                out.append(b)
        chest = [b for b in out if b[4] in ("boob", "sideb", "bust")]
        for n in nipples:
            if not any(_overlaps(n, c) for c in chest):
                x1, y1, x2, y2, _, sc = n
                pad = int(NIPPLE_EXPAND * max(x2 - x1, y2 - y1))
                out.append((max(0, x1 - pad), max(0, y1 - pad), x2 + pad, y2 + pad, NIPPLE_LABEL, sc))
    if labels is not None:
        h, w = labels.shape
        for b in boxes:
            if b[4] == "belly" and b[5] >= MIN_SCORE and b not in out:
                x1, y1, x2, y2 = max(0, int(b[0])), max(0, int(b[1])), min(w, int(b[2])), min(h, int(b[3]))
                inside = labels[y1:y2, x1:x2]
                if (
                    inside.size
                    and float((inside == SEG_CLOTHES).mean()) < CENSOR_COVERED_MAX_CLOTHES
                    and float((inside == SEG_SKIN).mean()) >= BARE_SHLD_MIN_SKIN
                ):
                    out.append(b)
    if labels is not None and censors_any:
        h, w = labels.shape
        for b in boxes:
            if b[4] in CENSOR_COVERED_PROMOTE and b[5] >= MIN_SCORE and b not in out:
                if any(_overlaps(b, c) for c in censors_any):
                    x1, y1, x2, y2 = max(0, int(b[0])), max(0, int(b[1])), min(w, int(b[2])), min(h, int(b[3]))
                    inside = labels[y1:y2, x1:x2]
                    if inside.size and float((inside == SEG_CLOTHES).mean()) < CENSOR_COVERED_MAX_CLOTHES:
                        out.append(b)
    return out


def gate_mask(skin: np.ndarray, boxes: list[Box], labels: np.ndarray | None = None) -> np.ndarray:
    """Eroded AnimeSeg skin inside bare boxes, plus any connected component of `(skin & ~covered)`
    touching a bare box or a high-confidence censor box (`CENSOR_SKIN_SEED_SCORE`, padded slightly
    so a thin outline next to a penis/pussy doesn't sever a naked limb). Covered boxes always
    split and block growth (a box both bare and covered is bare); clothed pages with no bare or
    high-confidence censor box get nothing."""
    import cv2  # on the Space only (requirements.txt)

    h, w = skin.shape
    k = max(3, int(w * 0.012)) | 1
    bare = np.zeros((h, w), bool)
    for x1, y1, x2, y2, _, _ in bare_boxes(boxes, labels):
        bare[max(0, y1) : y2, max(0, x1) : x2] = True
    covered = np.zeros((h, w), bool)
    for x1, y1, x2, y2, label, score in boxes:
        if label in COVERED and score >= MIN_SCORE:
            if label == "shld" and labels is not None:
                inside = labels[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)]
                if (
                    inside.size
                    and float((inside == SEG_CLOTHES).mean()) < CENSOR_COVERED_MAX_CLOTHES
                    and float((inside == SEG_SKIN).mean()) >= BARE_SHLD_MIN_SKIN
                ):
                    continue
            covered[max(0, y1) : y2, max(0, x1) : x2] = True
    covered &= ~bare
    cens = np.zeros((h, w), bool)
    for x1, y1, x2, y2, label, score in boxes:
        if label in CENSOR_LABELS and score >= CENSOR_SKIN_SEED_SCORE:
            px, py = int((x2 - x1) * CENSOR_SKIN_SEED_PAD), int((y2 - y1) * CENSOR_SKIN_SEED_PAD)
            cens[max(0, int(y1) - py) : min(h, int(y2) + py), max(0, int(x1) - px) : min(w, int(x2) + px)] = True
    seeds = bare | cens
    if not seeds.any():
        return np.zeros((h, w), bool)
    clean_skin = skin & ~covered
    _, comp = cv2.connectedComponents(clean_skin.astype(np.uint8), connectivity=4)
    hit = np.unique(comp[seeds & clean_skin])
    hit = hit[hit > 0]
    grown = np.isin(comp, hit) if len(hit) else np.zeros((h, w), bool)
    return erode(grown, k) | (erode(skin, k) & bare & ~covered)


def blurred_luma(page: Image.Image, radius: float) -> np.ndarray:
    gray = page.convert("L")
    return np.asarray(gray.filter(ImageFilter.GaussianBlur(radius)), np.float32)


def ramp_band(luma: np.ndarray) -> np.ndarray:
    return np.clip(np.digitize(luma, RAMP_EDGES[:-1]) - 1, 0, len(RAMP_EDGES) - 2)


def _ink_patches(gray: np.ndarray, rect: tuple[int, int, int, int]):
    """Ink patches of a light-skinned body inside `rect` (clipped to the page): yields (sub-slices,
    gray crop, ink crop, patch mask) for each patch big enough and not mostly solid ink. Ink pixels
    are closed and opened with a ~15 px disc; thin outlines don't survive Cobra's 1/8 hint grid
    anyway, and sleeves and balloons fail the ink share. Nothing for a body drawn dark or tanned."""
    import cv2  # on the Space only (requirements.txt)

    h, w = gray.shape
    x1, y1, x2, y2 = max(0, rect[0]), max(0, rect[1]), min(w, rect[2]), min(h, rect[3])
    sub = gray[y1:y2, x1:x2]
    if sub.size == 0 or np.percentile(sub, 75) < PUBIC_LIGHT_BODY:
        return
    k = max(3, round(w * PUBIC_KERNEL))
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    ink = (sub < PUBIC_INK).astype(np.uint8)
    patch = cv2.morphologyEx(cv2.morphologyEx(ink, cv2.MORPH_CLOSE, disc), cv2.MORPH_OPEN, disc)
    n, comp, stats, _ = cv2.connectedComponentsWithStats(patch)
    max_area = PUBIC_MAX_AREA * h * w
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < (2 * k) ** 2 or area > max_area:
            continue
        part = comp == i
        if ink[part].mean() <= PUBIC_MAX_INK:
            yield (slice(y1, y2), slice(x1, x2)), sub, ink, part


def pubic_hair_mask(gray: np.ndarray, boxes: list[Box]) -> np.ndarray:
    """Pubic hair patches inside each `nopan` box of a light-skinned body (`_ink_patches`)."""
    out = np.zeros(gray.shape, bool)
    for b in boxes:
        if b[4] == PUBIC_BOX and b[5] >= MIN_SCORE:
            for at, _, _, part in _ink_patches(gray, tuple(int(v) for v in b[:4])):
                out[at] |= part
    return out


def censor_hair_mask(gray: np.ndarray, boxes: list[Box], labels: np.ndarray) -> np.ndarray:
    """Pubic hair next to `anime_censor_detection` boxes (`CENSOR_LABEL`), for crotches booru_yolo
    gives no `nopan` box. Ink patches (`_ink_patches`) in each box grown by `CENSOR_GROW`, kept when
    they touch the box, lie mostly outside all boxes, are AnimeSeg background, aren't too light
    (balloon text), sit on light skin (`CENSOR_GAPS`: a mosaic or toned shading is mid-gray) and
    have white skin around them (`CENSOR_SKIN`)."""
    import cv2  # on the Space only (requirements.txt)

    h, w = gray.shape
    ring = np.ones((4 * max(3, round(w * PUBIC_KERNEL)) + 1,) * 2, np.uint8)
    out = np.zeros((h, w), bool)
    found = [tuple(int(v) for v in b[:4]) for b in boxes if b[4] == CENSOR_LABEL and b[5] >= CENSOR_SCORE]
    inside = np.zeros((h, w), bool)
    for x1, y1, x2, y2 in found:
        inside[max(0, y1) : y2, max(0, x1) : x2] = True
    for x1, y1, x2, y2 in found:
        m = int(min(max(CENSOR_GROW * max(x2 - x1, y2 - y1), CENSOR_MIN_GROW * w), CENSOR_MAX_GROW * w))
        for at, sub, ink, part in _ink_patches(gray, (x1 - m, y1 - m, x2 + m, y2 + m)):
            box = np.zeros(part.shape, bool)
            box[max(0, y1 - at[0].start) : y2 - at[0].start, max(0, x1 - at[1].start) : x2 - at[1].start] = True
            gaps = sub[part & (ink == 0)]
            around = sub[(cv2.dilate(part.astype(np.uint8), ring) > 0) & ~part & (ink == 0)]
            if (
                (part & box).any()
                and inside[at][part].mean() <= CENSOR_INSIDE
                and (labels[at][part] == 0).mean() >= CENSOR_BACKGROUND
                and np.median(sub[part]) <= CENSOR_MAX_GRAY
                and gaps.size
                and np.median(gaps) >= CENSOR_GAPS
                and around.size
                and np.median(around) >= CENSOR_SKIN
            ):
                out[at] |= part
    return out


def censor_skin_mask(gray: np.ndarray, boxes: list[Box], labels: np.ndarray) -> np.ndarray:
    """Genitals, mosaics and bare nipples inside `anime_censor_detection` (`pussy`/`penis` >=
    `CENSOR_SCORE`, `nipple_f` >= `NIPPLE_SCORE`) and uncensored `yolov8m_pp13` anatomical boxes
    (`pns` >= `PP_SKIN_PNS_SCORE` / `PP_SKIN_PNS_HEAD_SCORE` near heads, `spr` >=
    `PP_SKIN_SPR_SCORE`): an inscribed ellipse per box (corners often land on clothes or pubic
    hair), excluding AnimeSeg hair, face parts and clothes (`CENSOR_SKIN_SKIP`, keeping class 0
    and class 11 where AnimeSeg puts penises and shaded areolas) and solid dark ink/bars
    (`blur < FALLBACK_TONES[0]`). For shaded `pp13` boxes (`inner median < PP_SKIN_BUBBLE_MED`,
    e.g. `604df0` p61), pure-white pixels (`blur >= PP_SKIN_BUBBLE_WHITE`) are skipped so
    overlapping speech bubbles stay white."""
    import cv2  # on the Space only (requirements.txt)

    h, w = gray.shape
    heads = [b for b in boxes if b[4] == "head" and b[5] >= MIN_SCORE]
    found = []
    for b in boxes:
        lbl, sc = b[4], b[5]
        if (lbl in CENSOR_LABELS and sc >= CENSOR_SCORE) or (lbl == NIPPLE_LABEL and sc >= NIPPLE_SCORE):
            found.append((b, False))
        elif lbl == "spr" and sc >= PP_SKIN_SPR_SCORE:
            found.append((b, True))
        elif lbl == "pns":
            need = PP_SKIN_PNS_HEAD_SCORE if any(_overlaps(b, hd) for hd in heads) else PP_SKIN_PNS_SCORE
            if sc >= need:
                found.append((b, True))
    if not found:
        return np.zeros((h, w), bool)
    blur = cv2.GaussianBlur(np.ascontiguousarray(gray, np.uint8), (0, 0), 1.5 * w / 1200)
    out = np.zeros((h, w), bool)
    for b, guard_bubble in found:
        x1, y1, x2, y2 = max(0, int(b[0])), max(0, int(b[1])), min(w, int(b[2])), min(h, int(b[3]))
        bw, bh = x2 - x1, y2 - y1
        if bw < 8 or bh < 8:
            continue
        yy, xx = np.ogrid[y1:y2, x1:x2]
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        ell = ((xx - cx) / (CENSOR_ELLIPSE * bw)) ** 2 + ((yy - cy) / (CENSOR_ELLIPSE * bh)) ** 2 <= 1.0
        if guard_bubble:
            sub_blur = blur[y1:y2, x1:x2]
            iy, ix = bh // 5, bw // 5
            inner = sub_blur[iy : bh - iy, ix : bw - ix]
            if inner.size and float(np.median(inner)) < PP_SKIN_BUBBLE_MED:
                ell &= sub_blur < PP_SKIN_BUBBLE_WHITE
        out[y1:y2, x1:x2] |= ell
    return out & ~np.isin(labels, CENSOR_SKIN_SKIP) & (blur >= FALLBACK_TONES[0])


def pp_hair_mask(gray: np.ndarray, boxes: list[Box], labels: np.ndarray) -> np.ndarray:
    """Pubic hair inside or just above uncensored `yolov8m_pp13` crotch boxes (`spr`, `ptr`,
    `fng`, `cun` >= `PP_SCORE`, plus non-head `pns` >= `PP_SCORE`). Unlike mosaic censor boxes,
    uncensored crotch boxes enclose the pubic hair itself; panel clipping (`clothes.panel_cut`),
    page-margin exclusion, head exclusion, rim trimming on wide act boxes, and aspect/tone guards
    keep panel borders, speech bubbles and SFX out (`604df0` p43/p44, `df4a4c` p44, `11597e` p6,
    `a1d89b` p24/p32)."""
    import cv2  # on the Space only (requirements.txt)

    from main.colorizer.clothes import panel_cut
    from main.colorizer.postprocess import paper_margin_mask

    h, w = gray.shape
    head_list = [b for b in boxes if b[4] == "head" and b[5] >= MIN_SCORE]
    found = [
        b
        for b in boxes
        if (b[4] in PP_CROTCH_LABELS and b[5] >= PP_SCORE)
        or (b[4] == "pns" and b[5] >= PP_SCORE and not any(_overlaps(b, hd) for hd in head_list))
    ]
    if not found:
        return np.zeros((h, w), bool)
    ring = np.ones((4 * max(3, round(w * PUBIC_KERNEL)) + 1,) * 2, np.uint8)
    heads = np.zeros((h, w), bool)
    for x1, y1, x2, y2, _, _ in head_list:
        heads[max(0, int(y1)) : min(h, int(y2)), max(0, int(x1)) : min(w, int(x2))] = True
    paper = paper_margin_mask(gray) > 0.1
    gray_f = gray.astype(np.float32)
    out = np.zeros((h, w), bool)
    above_pad = max(12, round(PP_HAIR_ABOVE_PAD * w))
    for b in found:
        x1, y1, x2, y2 = (int(v) for v in b[:4])
        lb = b[4]
        bw, bh = x2 - x1, y2 - y1
        m = int(min(max(0.5 * max(bw, bh), CENSOR_MIN_GROW * w), CENSOR_MAX_GROW * w))
        area = np.zeros((h, w), bool)
        area[max(0, y1 - m) : min(h, y2 + m), max(0, x1 - m) : min(w, x2 + m)] = True
        area = panel_cut(gray_f, b, area) & ~paper
        is_act = lb in ("ptr", "fng", "cun")
        inset_x = int(PP_HAIR_INSET * bw) if is_act else 0
        inset_bot = int(PP_HAIR_INSET * bh) if is_act else 0
        for at, sub, ink, part in _ink_patches(gray, (x1 - m, y1 - m, x2 + m, y2 + m)):
            if area[at][part].mean() < 0.90:
                continue
            touch_box = np.zeros(part.shape, bool)
            ty1 = max(0, (y1 - above_pad if lb == "spr" else y1) - at[0].start)
            ty2 = max(0, (y2 - inset_bot) - at[0].start)
            tx1 = max(0, (x1 + inset_x) - at[1].start)
            tx2 = max(0, (x2 - inset_x) - at[1].start)
            touch_box[ty1:ty2, tx1:tx2] = True
            if not (part & touch_box).any():
                continue
            if is_act and float(touch_box[part].mean()) < PP_HAIR_MIN_INBOX:
                continue
            if heads[at][part].mean() > 0.05:
                continue
            lab_p = labels[at][part]
            if (lab_p == 0).mean() < CENSOR_BACKGROUND or (lab_p == SEG_CLOTHES).mean() > 0.10:
                continue
            ys, xs = np.nonzero(part)
            ph, pw = int(ys.max() - ys.min() + 1), int(xs.max() - xs.min() + 1)
            if max(ph, pw) > PP_HAIR_MAX_ASPECT * max(1, min(ph, pw)):
                continue
            gaps = sub[part & (ink == 0)]
            around = sub[(cv2.dilate(part.astype(np.uint8), ring) > 0) & ~part & (ink == 0)]
            if (
                np.median(sub[part]) <= CENSOR_MAX_GRAY
                and gaps.size
                and np.median(gaps) >= CENSOR_GAPS
                and around.size
                and np.median(around) >= PP_HAIR_AROUND
            ):
                out[at] |= part
    return out


def censor_adjacent_mask(gray: np.ndarray, boxes: list[Box], labels: np.ndarray) -> np.ndarray:
    """Shaded bare thighs/groin flanking or below a high-confidence `pussy`/`penis` box where
    AnimeSeg missed the whole panel (`< FALLBACK_SKIN` skin and `< CENSOR_COVERED_MAX_CLOTHES`
    clothes inside the box). Skips blowjob panels (genital box overlapping a `head` box), clips
    each expanded region to the censor box's panel (`clothes.panel_cut`), and stops below pure
    white paper/speech bubbles (`CENSOR_FLOOD_MAX_TONE`)."""
    from main.colorizer.clothes import panel_cut
    from main.colorizer.postprocess import paper_margin_mask

    h, w = gray.shape
    out = np.zeros((h, w), bool)
    heads = [b for b in boxes if b[4] == "head" and b[5] >= MIN_SCORE]
    cands = []
    for b in boxes:
        x1, y1, x2, y2, lbl, sc = b
        if lbl not in CENSOR_LABELS or sc < CENSOR_SKIN_SEED_SCORE:
            continue
        if any(_overlaps(b, hd) for hd in heads):
            continue
        x1i, y1i, x2i, y2i = max(0, int(x1)), max(0, int(y1)), min(w, int(x2)), min(h, int(y2))
        sub = labels[y1i:y2i, x1i:x2i]
        if (
            sub.size
            and float((sub == SEG_CLOTHES).mean()) < CENSOR_COVERED_MAX_CLOTHES
            and float((sub == SEG_SKIN).mean()) < FALLBACK_SKIN
        ):
            cands.append((b, x1i, y1i, x2i, y2i))
    if not cands:
        return out
    paper = paper_margin_mask(gray)
    gray_f = gray.astype(np.float32)
    for b, x1i, y1i, x2i, y2i in cands:
        bw, bh = x2i - x1i, y2i - y1i
        s = max(bw, bh)
        exp = (
            max(0, x1i - s),
            max(0, y1i - int(CENSOR_FLOOD_TOP_PAD * bh)),
            min(w, x2i + s),
            min(h, y2i + s),
            b[4],
            b[5],
        )
        in_exp = np.zeros((h, w), bool)
        in_exp[exp[1] : exp[3], exp[0] : exp[2]] = True
        in_exp = panel_cut(gray_f, b, in_exp)
        flank = bare_flood(gray, labels, exp, max_tone=CENSOR_FLOOD_MAX_TONE, paper=paper)
        out |= flank & in_exp
    return out


def missed_bare_boxes(boxes: list[Box], labels: np.ndarray) -> list[Box]:
    """Bare boxes (incl. censor-overlapping pose/unclothed boxes) holding < `FALLBACK_SKIN` AnimeSeg skin."""
    out = []
    for b in bare_boxes(boxes, labels):
        x1, y1, x2, y2 = (max(0, int(v)) for v in b[:4])
        inside = labels[y1:y2, x1:x2]
        if inside.size and (inside == SEG_SKIN).mean() < FALLBACK_SKIN:
            out.append(b)
    return out


def bare_flood(
    gray: np.ndarray, labels: np.ndarray, box: Box, max_tone: int = FALLBACK_TONES[1], paper: np.ndarray | None = None
) -> np.ndarray:
    """Skin grown from a bare box AnimeSeg missed. Seeds are inner-box pixels (the middle 60 %)
    near its median gray; the flood (cv2 floating range) follows neighbors within `FALLBACK_STEP`,
    so smooth shading and glossy highlights join while line art (darker than the skin by 50,
    dilated), AnimeSeg's non-skin labels and white page margins stop it, inside the box grown by
    its long side. A fixed tone range missed most of a glossy body (db9102 p44: 19-27 % of the box
    within +-20)."""
    import cv2  # on the Space only (requirements.txt)

    h, w = gray.shape
    x1, y1, x2, y2 = (max(0, int(v)) for v in box[:4])
    x2, y2 = min(w, x2), min(h, y2)
    s = max(x2 - x1, y2 - y1)
    blur = cv2.GaussianBlur(np.ascontiguousarray(gray, np.uint8), (0, 0), 1.5 * w / 1200)
    iy, ix = (y2 - y1) // 5, (x2 - x1) // 5
    inner = (slice(max(0, y1 + iy), max(0, y2 - iy)), slice(max(0, x1 + ix), max(0, x2 - ix)))
    if blur[inner].size == 0:
        return np.zeros((h, w), bool)
    tone = float(np.median(blur[inner]))
    lines = (gray < min(110, tone - 50)).astype(np.uint8)
    barrier = cv2.dilate(lines, np.ones((3, 3), np.uint8), iterations=max(1, round(w / 800)))
    barrier |= np.isin(labels, SEG_NOT_SKIN).astype(np.uint8)
    if paper is not None:
        barrier |= (paper > 0.1).astype(np.uint8)
    fill = np.ones((h + 2, w + 2), np.uint8)  # nonzero: not filled (floodFill's mask convention)
    fill[1 + max(0, y1 - s) : 1 + min(h, y2 + s), 1 + max(0, x1 - s) : 1 + min(w, x2 + s)] = 0
    fill[1:-1, 1:-1] |= barrier
    ys, xs = np.nonzero((np.abs(blur[inner].astype(np.float32) - tone) <= FALLBACK_SEED) & (barrier[inner] == 0))
    stride = max(1, len(ys) // 40)
    flags = 4 | cv2.FLOODFILL_MASK_ONLY | (255 << 8)
    for y, x in zip(ys[::stride] + inner[0].start, xs[::stride] + inner[1].start, strict=True):
        if not fill[y + 1, x + 1]:
            cv2.floodFill(blur, fill, (int(x), int(y)), 0, FALLBACK_STEP, FALLBACK_STEP, flags)
    return (fill[1:-1, 1:-1] == 255) & (blur >= FALLBACK_TONES[0]) & (blur <= max_tone)


def fallback_mask(gray: np.ndarray, boxes: list[Box], labels: np.ndarray, character: np.ndarray) -> np.ndarray:
    """`bare_flood` from each of `boxes` (`missed_bare_boxes`). Outside a bare box, grown skin
    still needs the anime-seg character mask and `blur <= FALLBACK_TONES[1]` (stops leaks onto
    gray gutters or white paper). Inside the bare box itself, keep the flood even when anime-seg
    misses grayscale manga art (`f97957` p24/37/38, `a75e82` p43) and allow glossy white skin up
    to 255 (`a75e82` p68), with page margins blocked by `paper_margin_mask`."""
    from main.colorizer.postprocess import paper_margin_mask

    h, w = gray.shape
    out = np.zeros((h, w), bool)
    if not boxes:
        return out
    paper = paper_margin_mask(gray)
    blur = None
    for b in boxes:
        grown = bare_flood(gray, labels, b, max_tone=255, paper=paper)
        if not grown.any():
            continue
        if blur is None:
            import cv2

            blur = cv2.GaussianBlur(np.ascontiguousarray(gray, np.uint8), (0, 0), 1.5 * w / 1200)
        x1, y1, x2, y2 = (max(0, int(v)) for v in b[:4])
        in_box = np.zeros((h, w), bool)
        in_box[y1 : min(h, y2), x1 : min(w, x2)] = True
        outside_ok = (character >= FALLBACK_CHARACTER) & (blur <= FALLBACK_TONES[1])
        out |= grown & (in_box | outside_ok)
    return out


def hint_image(
    page: Image.Image,
    mask: np.ndarray,
    color: SkinColor,
    flat: np.ndarray | None = None,
    neutral: np.ndarray | None = None,
) -> Image.Image:
    """RGBA hint: the page's blurred luminance with the skin chroma for that luminance (the flat
    chroma where `flat`, `PUBIC_CHROMA` where `neutral`); alpha = mask | neutral. Luminance is
    capped so the color stays inside RGB: clipping turned light hints near white and the skin pale."""
    y = blurred_luma(page, page.width / 200)
    band = ramp_band(y)
    cb, cr = color.ramp[band, 0].astype(np.float32), color.ramp[band, 1].astype(np.float32)
    if flat is not None:
        cb, cr = np.where(flat, color.flat[0], cb), np.where(flat, color.flat[1], cr)
    if neutral is not None:
        cb, cr = np.where(neutral, PUBIC_CHROMA[0], cb), np.where(neutral, PUBIC_CHROMA[1], cr)
        mask = mask | neutral
    y = np.minimum(y, 253 - np.maximum.reduce([1.402 * cr, 1.772 * cb, -0.344 * cb - 0.714 * cr, 0 * cr]))
    planes = [y, 128 + cb, 128 + cr]
    ycc = Image.merge("YCbCr", [Image.fromarray(np.clip(c, 0, 255).astype(np.uint8)) for c in planes])
    hint = ycc.convert("RGB").convert("RGBA")
    hint.putalpha(Image.fromarray(mask.astype(np.uint8) * 255))
    return hint


def lit_face(labels: np.ndarray, luma: np.ndarray) -> np.ndarray:
    """Face and nose pixels (eroded like the body mask), without the darkest ones."""
    face = erode(np.isin(labels, SEG_FACE), max(3, int(labels.shape[1] * 0.012)) | 1)
    if face.any():
        face &= luma >= np.percentile(luma[face], LIT_FACE_PERCENTILE)
    return face


def _components(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """4-connected labels (1..n) of a small mask."""
    out = np.zeros(mask.shape, np.int32)
    n = 0
    h, w = mask.shape
    for y0, x0 in zip(*np.nonzero(mask), strict=True):
        if out[y0, x0]:
            continue
        n += 1
        out[y0, x0] = n
        queue = deque([(y0, x0)])
        while queue:
            y, x = queue.popleft()
            for v, u in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                if 0 <= v < h and 0 <= u < w and mask[v, u] and not out[v, u]:
                    out[v, u] = n
                    queue.append((v, u))
    return out, n


def dark_skin(labels: np.ndarray, luma: np.ndarray) -> np.ndarray:
    """Regions of characters whose skin (body, face, nose) has a median luminance under
    `DARK_SKIN_LUMA`. Regions are found at 1/8 scale, joined across thin lines."""
    skin = np.isin(labels, SEG_ALL_SKIN)
    h, w = skin.shape
    small = Image.fromarray(skin.astype(np.uint8) * 255).resize((max(1, w // 8), max(1, h // 8)), Image.BOX)
    regions, n = _components(np.asarray(small.filter(ImageFilter.MaxFilter(5))) > 64)
    regions = np.asarray(Image.fromarray(regions).resize((w, h), Image.NEAREST))
    dark = np.zeros(skin.shape, bool)
    for k in range(1, n + 1):
        region = regions == k
        values = luma[region & skin]
        if values.size and np.median(values) < DARK_SKIN_LUMA:
            dark |= region
    return dark


def is_natural_skin_chroma(cb: float, cr: float) -> bool:
    """True when (Cb, Cr) offsets from 128 are warm peach/tan/brown rather than night-blue,
    lavender, green or gray ambient cover lighting."""
    return cb <= SKIN_MAX_CB and cr >= SKIN_MIN_CR


def reference_ramp(pages: list[tuple[Image.Image, np.ndarray]]) -> np.ndarray:
    """(Cb, Cr) per luminance band from colored pages' skin pixels; `POOL_RAMP` where a band has
    fewer than `MIN_BAND_PIXELS` or non-warm ambient lighting (`is_natural_skin_chroma`)."""
    ramp = POOL_RAMP.copy()
    if not pages:
        return ramp
    ycc = [np.asarray(img.convert("RGB").convert("YCbCr"), np.float32)[skin] for img, skin in pages]
    y, cb, cr = np.concatenate(ycc).T
    band = np.digitize(y, RAMP_EDGES) - 1
    for b in range(len(ramp)):
        sel = band == b
        if sel.sum() >= MIN_BAND_PIXELS:
            cb_m, cr_m = float(np.median(cb[sel]) - 128), float(np.median(cr[sel]) - 128)
            if is_natural_skin_chroma(cb_m, cr_m):
                ramp[b] = cb_m, cr_m
    return ramp


def reference_chroma(image: Image.Image, skin: np.ndarray) -> tuple[float, float, float]:
    """(skin share, median Cb - 128, median Cr - 128) of a colored page's skin pixels."""
    share = float(skin.mean())
    if not skin.any():
        return share, *POOL_CHROMA
    ycc = np.asarray(image.convert("RGB").convert("YCbCr"), np.float32)
    return share, float(np.median(ycc[..., 1][skin] - 128)), float(np.median(ycc[..., 2][skin] - 128))


class SkinHinter:
    """What the worker and the probe use. Models load on first use; one instance per process."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._detector: BodyPartDetector | None = None
        self._segmenter: SkinSegmenter | None = None
        self._heads: BodyPartDetector | None = None
        self._tagger: DarkSkinTagger | None = None
        self._hands: BodyPartDetector | None = None
        self._censor: BodyPartDetector | None = None
        self._pp: BodyPartDetector | None = None

    def _models(self) -> tuple[BodyPartDetector, SkinSegmenter]:
        with self._lock:
            if self._detector is None:
                self._detector = BodyPartDetector()
            if self._segmenter is None:
                self._segmenter = SkinSegmenter()
            return self._detector, self._segmenter

    def _dark_models(self) -> tuple[BodyPartDetector, DarkSkinTagger]:
        with self._lock:
            if self._heads is None:
                self._heads = head_detector()
            if self._tagger is None:
                self._tagger = DarkSkinTagger()
            return self._heads, self._tagger

    def _hand_model(self) -> BodyPartDetector:
        with self._lock:
            if self._hands is None:
                self._hands = BodyPartDetector(HAND_REPO, HAND_MODEL, HAND_REVISION)
            return self._hands

    def character(self, page: Image.Image) -> np.ndarray:
        """anime-seg character probability (`segment.py`, shared with the palette guard); all zero
        (nothing grown) on any error."""
        try:
            from main.colorizer.segment import get_segmenter

            return get_segmenter().mask(page)
        except Exception as exc:
            log.warning("Character mask skipped: %s", exc)
            return np.zeros((page.height, page.width), np.float32)

    def censor_boxes(self, page: Image.Image) -> list[Box]:
        """`anime_censor_detection` boxes (all views, at `CENSOR_SCORE`); empty on any error."""
        try:
            with self._lock:
                if self._censor is None:
                    self._censor = BodyPartDetector(CENSOR_REPO, CENSOR_MODEL, CENSOR_REVISION)
            return [b for b in self._censor.detect_views(page, CENSOR_SCORE) if b[4] in CENSOR_ALL]
        except Exception as exc:
            log.warning("Censor detection skipped: %s", exc)
            return []

    def pp_boxes(self, page: Image.Image, existing: list[Box] = ()) -> list[Box]:
        """`deepghs/booru_yolo` `yolov8m_pp13` explicit uncensored genital/act boxes; empty on any
        error. Always runs the full-page view (~0.67 s on 2 vCPU) so standalone uncensored pages
        (`604df0` p61, `b63ac2` p17) are caught even without `aa11`/censor boxes; adds the two 60 %
        crop views only when the page already carries a bare, pose, censor, nipple, or full-page
        `pp13` signal so clothed dialog pages stay fast."""
        try:
            with self._lock:
                if self._pp is None:
                    self._pp = BodyPartDetector(YOLO_REPO, PP_MODEL, YOLO_REVISION)
            full = [b for b in self._pp.detect(page, PP_SCORE) if b[4] in PP_EXPLICIT_LABELS]
            has_signal = bool(full) or any(
                (b[4] in BARE and b[5] >= MIN_SCORE)
                or (b[4] in POSE_BARE and b[5] >= MIN_SCORE)
                or (b[4] in CENSOR_LABELS and b[5] >= CENSOR_SCORE)
                or (b[4] == NIPPLE_LABEL and b[5] >= NIPPLE_SCORE)
                for b in existing
            )
            if not has_signal:
                return full
            crops = []
            for x0, y0, x1, y1 in page_views(page.size)[1:]:
                view = page.crop((x0, y0, x1, y1))
                crops += [
                    (a + x0, b + y0, c + x0, d + y0, lab, s)
                    for a, b, c, d, lab, s in self._pp.detect(view, PP_SCORE)
                    if lab in PP_EXPLICIT_LABELS
                ]
            return full + crops
        except Exception as exc:
            log.warning("Explicit genital detection skipped: %s", exc)
            return []

    def dark_bodies(
        self, page: Image.Image, labels: np.ndarray, dark_tones: list[float] | None = None
    ) -> np.ndarray:
        """Skin of dark-skinned characters (`head_flood` from each head the tagger calls
        dark-skinned, `hand_flood` from hands at those heads' tone), eroded like the body mask.
        Empty on pages the tagger finds no dark skin on, and on any error. The page is tagged first
        (one call); its heads only when it scores, and hands only once a head has grown a mask (or
        on a dark-tagged page of a job that already confirmed `dark_tones`, clipped outside each
        box to the character mask so headless pages catch dark hands and borderline heads don't
        leak onto gray walls)."""
        empty = np.zeros(labels.shape, bool)
        try:
            heads_model, tagger = self._dark_models()
            if tagger.dark_score(page) < DARK_PAGE_SCORE:
                return empty
            heads = [b for b in heads_model.detect(page, conf=HEAD_SCORE) if b[4] == "head"]
            known = list(dark_tones) if dark_tones else []
            if not heads and not known:
                return empty
            gray = np.asarray(page.convert("L"))
            out, tones = empty.copy(), []
            char: np.ndarray | None = None

            def clip_to_character(mask: np.ndarray, box: Box) -> np.ndarray:
                nonlocal char
                if not mask.any():
                    return mask
                if char is None:
                    char = self.character(page)
                h, w = mask.shape
                x1, y1, x2, y2 = (max(0, int(v)) for v in box[:4])
                in_box = np.zeros((h, w), bool)
                in_box[y1 : min(h, y2), x1 : min(w, x2)] = True
                return mask & (in_box | (char >= FALLBACK_CHARACTER))

            for box in heads:
                score = tagger.dark_score(page.crop(head_crop(box, page.size)))
                if score >= DARK_HEAD_SCORE:
                    mask, tone = head_flood(gray, box)
                    if tone is not None:
                        out |= mask
                        tones.append(tone)
                elif known and score >= DARK_HEAD_BORDERLINE:
                    mask, tone = head_flood(gray, box)
                    if tone is not None and any(abs(tone - t) <= HAND_TONE for t in known):
                        clipped = clip_to_character(mask, box)
                        if clipped.any():
                            out |= clipped
                            tones.append(tone)
            if dark_tones is not None:
                for t in tones:
                    if not any(abs(t - old) <= 5.0 for old in dark_tones):
                        dark_tones.append(t)
            hand_tones = tones or known
            if hand_tones:
                for box in self._hand_model().detect(page, conf=HAND_SCORE):
                    mask = hand_flood(gray, box, hand_tones)
                    if not tones:
                        mask = clip_to_character(mask, box)
                    out |= mask
            return erode(out, max(3, int(page.width * 0.006)) | 1) if out.any() else out
        except Exception as exc:
            log.warning("Dark skin search skipped: %s", exc)
            return empty

    def skin_color(self, references: list[Image.Image]) -> SkinColor:
        """Flat chroma of the series' colored page with the most skin (else `POOL_CHROMA`), and
        the ramp from all colored pages with enough skin (else `POOL_RAMP`)."""
        try:
            _, segmenter = self._models()
            pages, best = [], None
            for ref in references:
                skin = segmenter.labels(ref) == SEG_SKIN
                share, cb, cr = reference_chroma(ref, skin)
                if share >= MIN_REFERENCE_SKIN:
                    pages.append((ref, skin))
                    if is_natural_skin_chroma(cb, cr) and (best is None or share > best[0]):
                        best = (share, cb, cr)
            return SkinColor((best[1], best[2]) if best else POOL_CHROMA, reference_ramp(pages))
        except Exception as exc:
            log.warning("Skin color from references failed, using the pool's: %s", exc)
            return POOL_COLOR

    def inputs(
        self, page: Image.Image, dark_tones: list[float] | None = None
    ) -> tuple[list[Box], np.ndarray, np.ndarray]:
        """The model outputs a hint is built from: booru_yolo boxes (`aa11`), `censor_boxes`,
        `pp_boxes` (`yolov8m_pp13`), AnimeSeg labels and the tagged dark bodies (`dark_bodies`).
        Raises on booru_yolo or AnimeSeg errors."""
        detector, segmenter = self._models()
        boxes = detector.detect_views(page) + self.censor_boxes(page)
        boxes = boxes + self.pp_boxes(page, boxes)
        labels = segmenter.labels(page)
        return boxes, labels, self.dark_bodies(page, labels, dark_tones=dark_tones)

    def hint(
        self, page: Image.Image, color: SkinColor, dark_tones: list[float] | None = None
    ) -> Image.Image | None:
        """RGBA hint for one grayscale page, or None (no bare skin or face found, or any error)."""
        try:
            t = time.perf_counter()
            boxes, labels, dark = self.inputs(page, dark_tones=dark_tones)
            mask, flat, stats = hint_mask(page, boxes, labels, dark)
            gray = np.asarray(page.convert("L"))
            missed = missed_bare_boxes(boxes, labels)
            grown = fallback_mask(gray, missed, labels, self.character(page)) & ~flat if missed else None
            if grown is not None:
                mask = mask | grown
            pubic = pubic_hair_mask(gray, boxes)
            if mask.any() or pubic.any():  # a page's first hint shifts all its colors (7e77e4 p48)
                pubic |= censor_hair_mask(gray, boxes, labels)
                pubic |= pp_hair_mask(gray, boxes, labels)
            genital = censor_skin_mask(gray, boxes, labels) & ~pubic & ~flat
            flank = censor_adjacent_mask(gray, boxes, labels) & ~pubic & ~flat
            mask = mask | genital | flank
            log.info(
                "Skin hint: %.1f%% of the page, %.1f%% dark skin, %.1f%% tagged dark bodies, "
                "%.2f%% pubic hair, %.1f%% grown from missed bare boxes, %.2f%% genital (%.1fs)",
                *(100 * v for v in stats),
                100 * float(pubic.mean()),
                100 * float(grown.mean()) if grown is not None else 0.0,
                100 * float(genital.mean()),
                time.perf_counter() - t,
            )
            if not (mask.any() or pubic.any()):
                return None
            return hint_image(page, mask, color, flat=flat, neutral=pubic)
        except Exception as exc:
            log.warning("Skin hint skipped: %s", exc)
            return None


def hint_mask(
    page: Image.Image, boxes: list[Box], labels: np.ndarray, dark_bodies: np.ndarray
) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float]]:
    """(hinted pixels, pixels that take the flat chroma, (hinted, dark skin, tagged dark body) page
    shares) from `SkinHinter.inputs`. Pure, so hints can be rebuilt offline from saved inputs."""
    body = np.zeros(labels.shape, bool)
    has_seed = bool(bare_boxes(boxes, labels)) or any(
        b[4] in CENSOR_LABELS and b[5] >= CENSOR_SKIN_SEED_SCORE for b in boxes
    )
    if has_seed:
        body = gate_mask(labels == SEG_SKIN, boxes, labels)
    luma = blurred_luma(page, max(1.0, page.width / 400))
    dark = dark_skin(labels, luma)
    warm = (body | lit_face(labels, luma)) & ~dark
    extra = dark_bodies & ~warm
    mask = warm | (body & dark) | extra
    return mask, dark | extra, (float(mask.mean()), float((mask & dark).mean()), float(extra.mean()))


@cache
def get_skin_hinter() -> SkinHinter:
    return SkinHinter()
