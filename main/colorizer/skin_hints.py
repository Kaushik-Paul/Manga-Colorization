"""Skin color hints: bare skin found on the grayscale page, handed to Cobra as color hints.

Cobra follows hints strongly and they cost no GPU (`base.hint_inputs`). A skin mask alone also
marks tight clothes, bras and white shirts, so the hint is gated by a body-part detector that
tells bare from covered:

    hint = AnimeSeg skin (eroded) & booru_yolo bare boxes & ~covered boxes

- booru_yolo `yolov8s_aa11` (deepghs, YOLOv8 ONNX): `boob`/`sideb`/`nopan`/`ass` are bare,
  `bust`/`shld`/`belly`/`butt` covered. Run on the full page plus two 60 % crops along the
  long axis, since small figures on a full page are easy to miss.
- AnimeSeg v3 (Mask2Former, `VioletXF/manga-character-parts-coreml` ONNX export): class 1 is
  skin. It only runs on pages that have a bare box, as it is the slow part.
- The hint color keeps the page's own (blurred) luminance, with the chroma of the skin on the
  series' colored pages (the one with the most skin), or `POOL_CHROMA` if they show little skin.

Tested on 15 bad pages from 7 archives (2026-11-28): fixed white bare skin (Tenchou p27,
Kaa-san p5) and purple legs (Osanazuma p20); clothes got no hint and kept their colors.
Everything runs on the Space's CPU, outside the GPU function. Any failure means "no hint".
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
from functools import cache
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download
from PIL import Image, ImageFilter

log = logging.getLogger(__name__)

YOLO_REPO = "deepghs/booru_yolo"
YOLO_REVISION = "0b38996f5c4dd9c391596c5d5579f44b1b8bc083"
YOLO_MODEL = "yolov8s_aa11"
BARE = frozenset({"boob", "sideb", "nopan", "ass"})
COVERED = frozenset({"bust", "shld", "belly", "butt"})
MIN_SCORE = 0.3  # boxes below this are ignored (lower ones only add noise)
NMS_IOU = 0.7  # imgutils' default for booru_yolo
VIEW_SHARE = 0.6  # the two extra views: this share of the long side, at each end

SEG_REPO = "VioletXF/manga-character-parts-coreml"
SEG_REVISION = "455a6c49d8da28ccdaaa503b292550dea64af747"
SEG_FILE = "body-skin.onnx"
SEG_SIZE = 768
SEG_SKIN = 1
SEG_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
SEG_STD = np.array([0.229, 0.224, 0.225], np.float32)

POOL_CHROMA = (-16.0, 12.0)  # Cb, Cr (minus 128) of the bucket's skin references
MIN_REFERENCE_SKIN = 0.02  # share of a colored page that must be skin to take its chroma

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


class BodyPartDetector:
    def __init__(self) -> None:
        t = time.perf_counter()
        path = hf_hub_download(YOLO_REPO, f"{YOLO_MODEL}/model.onnx", revision=YOLO_REVISION)
        meta = hf_hub_download(YOLO_REPO, f"{YOLO_MODEL}/meta.json", revision=YOLO_REVISION)
        self.labels = json.loads(Path(meta).read_text())["labels"]
        self.session = _session(path)
        imgsz = self.session.get_modelmeta().custom_metadata_map.get("imgsz")
        self.infer_size = tuple(json.loads(imgsz)) if imgsz else (640, 640)
        self._lock = threading.Lock()
        log.info("booru_yolo loaded in %.1fs (input %s)", time.perf_counter() - t, self.infer_size)

    def detect(self, image: Image.Image, conf: float = MIN_SCORE) -> list[Box]:
        rgb = image.convert("RGB")
        data = np.asarray(rgb.resize(self.infer_size), np.float32).transpose(2, 0, 1)[None] / 255.0
        with self._lock:
            (output,) = self.session.run(["output0"], {"images": data})
        return decode_yolo(output[0], self.labels, rgb.size, self.infer_size, conf)

    def detect_views(self, image: Image.Image) -> list[Box]:
        boxes = []
        for x0, y0, x1, y1 in page_views(image.size):
            view = image if (x0, y0, x1, y1) == (0, 0, *image.size) else image.crop((x0, y0, x1, y1))
            boxes += [(a + x0, b + y0, c + x0, d + y0, lab, s) for a, b, c, d, lab, s in self.detect(view)]
        return boxes


# ---- AnimeSeg skin ----


class SkinSegmenter:
    def __init__(self) -> None:
        t = time.perf_counter()
        self.session = _session(hf_hub_download(SEG_REPO, SEG_FILE, revision=SEG_REVISION))
        self.input_name = self.session.get_inputs()[0].name
        self._lock = threading.Lock()
        log.info("AnimeSeg loaded in %.1fs", time.perf_counter() - t)

    def labels(self, image: Image.Image) -> np.ndarray:
        """Class per pixel (uint8, shape (H, W) of `image`): letterboxed on white to SEG_SIZE."""
        import cv2  # on the Space only (requirements.txt); the local tooling has no OpenCV

        img = np.asarray(image.convert("RGB"), np.float32) / 255.0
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


def gate_mask(skin: np.ndarray, boxes: list[Box]) -> np.ndarray:
    """Eroded skin inside bare boxes and outside covered ones (a box both bare and covered is bare)."""
    w = skin.shape[1]
    k = max(3, int(w * 0.012)) | 1
    eroded = erode(skin, k)
    bare = box_mask(boxes, BARE, skin.shape)
    covered = box_mask(boxes, COVERED, skin.shape) & ~bare
    return eroded & bare & ~covered


def hint_image(page: Image.Image, mask: np.ndarray, chroma: tuple[float, float]) -> Image.Image:
    """RGBA hint: the page's blurred luminance with the skin chroma; alpha = mask."""
    gray = page.convert("L")
    y = np.asarray(gray.filter(ImageFilter.GaussianBlur(gray.width / 200)), np.float32)
    planes = [y, np.full_like(y, 128 + chroma[0]), np.full_like(y, 128 + chroma[1])]
    ycc = Image.merge("YCbCr", [Image.fromarray(np.clip(c, 0, 255).astype(np.uint8)) for c in planes])
    hint = ycc.convert("RGB").convert("RGBA")
    hint.putalpha(Image.fromarray(mask.astype(np.uint8) * 255))
    return hint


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

    def _models(self) -> tuple[BodyPartDetector, SkinSegmenter]:
        with self._lock:
            if self._detector is None:
                self._detector = BodyPartDetector()
            if self._segmenter is None:
                self._segmenter = SkinSegmenter()
            return self._detector, self._segmenter

    def chroma(self, references: list[Image.Image]) -> tuple[float, float]:
        """Skin chroma of the series' colored page with the most skin, or `POOL_CHROMA`."""
        best = None
        try:
            _, segmenter = self._models()
            for ref in references:
                share, cb, cr = reference_chroma(ref, segmenter.labels(ref) == SEG_SKIN)
                if share >= MIN_REFERENCE_SKIN and (best is None or share > best[0]):
                    best = (share, cb, cr)
        except Exception as exc:
            log.warning("Skin chroma from references failed, using the pool's: %s", exc)
        return (best[1], best[2]) if best else POOL_CHROMA

    def hint(self, page: Image.Image, chroma: tuple[float, float]) -> Image.Image | None:
        """RGBA hint for one grayscale page, or None (no bare skin found, or any error)."""
        try:
            t = time.perf_counter()
            detector, segmenter = self._models()
            boxes = detector.detect_views(page)
            if not any(b[4] in BARE and b[5] >= MIN_SCORE for b in boxes):
                log.info("Skin hint: no bare box (%.1fs)", time.perf_counter() - t)
                return None
            mask = gate_mask(segmenter.labels(page) == SEG_SKIN, boxes)
            log.info("Skin hint: %.1f%% of the page (%.1fs)", 100 * mask.mean(), time.perf_counter() - t)
            return hint_image(page, mask, chroma) if mask.any() else None
        except Exception as exc:
            log.warning("Skin hint skipped: %s", exc)
            return None


@cache
def get_skin_hinter() -> SkinHinter:
    return SkinHinter()
