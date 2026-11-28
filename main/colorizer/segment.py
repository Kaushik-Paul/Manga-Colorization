"""Character mask: anime-seg (ISNet, Apache-2.0) via ONNX Runtime. Used by the palette guard
(stray cool colors on characters) and the experimental two-pass mode.

Runs on the Space's CPU, outside the ZeroGPU function, so it costs no GPU quota.
It is applied to the first-pass *colored* page, which looks like the anime
illustrations the model was trained on, rather than to the grayscale source.
"""

from __future__ import annotations

import logging
import time
from functools import cache

import cv2
import numpy as np
from huggingface_hub import hf_hub_download
from PIL import Image

SEG_REPO = "skytnt/anime-seg"
SEG_REVISION = "493cb60893f47441b26ec4fb9a306bce9e342982"
SEG_FILE = "isnetis.onnx"
SEG_SIZE = 1024
log = logging.getLogger(__name__)


class CharacterSegmenter:
    def __init__(self) -> None:
        import onnxruntime as ort

        t = time.perf_counter()
        path = hf_hub_download(SEG_REPO, SEG_FILE, revision=SEG_REVISION)
        self.session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        log.info("anime-seg loaded in %.1fs", time.perf_counter() - t)

    def mask(self, image: Image.Image) -> np.ndarray:
        """Foreground (character) probability in [0, 1], shape (H, W) of `image`."""
        img = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
        h0, w0 = img.shape[:2]
        s = SEG_SIZE
        h, w = (s, int(s * w0 / h0)) if h0 > w0 else (int(s * h0 / w0), s)
        ph, pw = s - h, s - w
        canvas = np.zeros((s, s, 3), dtype=np.float32)
        canvas[ph // 2 : ph // 2 + h, pw // 2 : pw // 2 + w] = cv2.resize(img, (w, h))
        out = self.session.run(None, {self.input_name: canvas.transpose(2, 0, 1)[None]})[0][0, 0]
        out = out[ph // 2 : ph // 2 + h, pw // 2 : pw // 2 + w]
        return np.clip(cv2.resize(out, (w0, h0)), 0.0, 1.0)


@cache
def get_segmenter() -> CharacterSegmenter:
    """One shared instance, loaded on first use (~1 s per page on CPU after that)."""
    return CharacterSegmenter()


def character_mask(image: Image.Image) -> np.ndarray:
    return get_segmenter().mask(image)
