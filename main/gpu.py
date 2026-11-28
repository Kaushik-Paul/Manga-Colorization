"""GPU runtime: model weights, color library, embedding caches and the one ZeroGPU function.

Import this module before anything else that touches torch: it imports `spaces` first, as
ZeroGPU requires. Weights load on the CPU side at import; CUDA work only happens inside
`_colorize_on_gpu`, which ZeroGPU runs in a forked worker. Caches live in this (main)
process: the worker returns new cache entries instead of mutating state it can't persist.

ZeroGPU bills the quota of whoever made the *HTTP request* the GPU call runs under. Background
jobs have no browser request, so they reach the GPU through `gpu_handoff`: the worker parks its
pages in `HANDOFF`, then calls this Space's own `/gpu_handoff` endpoint with the owner's
HF_TOKEN (see `main/gpu_client.py`). Only an id crosses HTTP; pages stay in memory.
"""

from __future__ import annotations

import logging
import secrets
import threading
import time
from dataclasses import dataclass, field

# `spaces` must be imported before torch / CUDA on ZeroGPU.
import spaces  # before anything that imports torch (third-party block, ahead of main.*)
from PIL import Image

from main.colorizer.base import TILE_GRID, ColorizeParams
from main.colorizer.cobra import CobraColorizer
from main.colorizer.library import load_library
from main.config import settings

log = logging.getLogger(__name__)
Image.MAX_IMAGE_PIXELS = settings.max_image_pixels

BACKEND = CobraColorizer()  # loads all weights at startup (CPU side on ZeroGPU)
LIBRARY = load_library()  # module global: visible to the forked ZeroGPU worker, never pickled per call
# CLIP embeddings per library set, filled by the first GPU call that uses the set and reused after.
LIBRARY_EMB: dict = {}
# Reference CLIP embeddings by (content hash, resolution); same main-process pattern as LIBRARY_EMB.
REFERENCE_EMB: dict = {}
REFERENCE_EMB_MAX = 512
_CACHE_LOCK = threading.Lock()

DEFAULT_TOP_K = 2
# 4 ("lib_heavy") looked most varied but let scene colors leak into characters (406030: hair turned
# blue on one page, blue share 14% -> 35%); 2 matched cover-only on character colors.
DEFAULT_LIBRARY_TOP_K = 2
# Guided SR only sharpens the raw output; `_detail` (the product output) takes line art from the source
# page, and skipping SR changed it by PSNR 41-45 dB (not visible) while cutting GPU time per page ~30%.
DEFAULT_SUPER_RESOLUTION = False
# One patch per quadrant from the skin references (colored pages with natural bare skin, which `Worker`
# loads from storage). When the only colored page is a cover of clothed characters, bare skin otherwise
# comes out white or takes the clothes' color (white sweater, green apron). Tested 2026-11-28.
DEFAULT_SKIN_TOP_K = 1
# CLIP indexing per reference tile (`ColorizeParams.reference_tiles`), measured 2026-11-28: 27 tiles
# added ~3 s to the first call of a job; later calls reuse the cached embeddings.
TILE_SECONDS = 0.1
SERIES_SAFE_SETS = ("scenes",)  # with series refs, never let generic characters steer character colors


def default_library_sets(has_references: bool) -> tuple[str, ...]:
    """Scenes only when the series has colored references; every set (incl. generic people) without."""
    if has_references:
        return tuple(s for s in SERIES_SAFE_SETS if s in LIBRARY)
    return tuple(LIBRARY)


def _gpu_duration(
    pages, references, params, library_sets=(), library_embs=None, chain_references=(), ref_embs=None,
    skin_references=(), hints=None,
):
    tiles = len(references) * TILE_GRID**2 if params.reference_tiles else 0
    estimate = (
        settings.gpu_base_seconds
        + (len(references) + len(chain_references) + len(skin_references)) * settings.gpu_seconds_per_reference
        + tiles * TILE_SECONDS
        + len(pages) * settings.gpu_seconds_per_page_10_steps * params.steps / 10
    )
    if params.background_pass:
        estimate *= 2
    uses_library = params.library_top_k > 0 or params.background_pass
    if uses_library and any(name not in (library_embs or {}) for name in library_sets):
        estimate += 10  # one-time CLIP indexing of the library
    return int(min(settings.gpu_max_duration, max(20, estimate)))


@spaces.GPU(duration=_gpu_duration)
def _colorize_on_gpu(
    pages: list[Image.Image],
    references: list[Image.Image],
    params: ColorizeParams,
    library_sets: tuple[str, ...] = (),
    library_embs: dict | None = None,
    chain_references: list[Image.Image] = (),
    ref_embs: dict | None = None,
    skin_references: list[Image.Image] = (),
    hints: list[Image.Image | None] | None = None,
):
    """Only CUDA work happens here. Inputs/outputs are PIL images and plain dicts
    (picklable, CPU-side) so nothing CUDA crosses the ZeroGPU process boundary."""
    import torch

    entered = time.time()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    library, library_emb, new_embs = None, None, {}
    if (params.library_top_k > 0 or params.background_pass) and library_sets:
        library_embs = dict(library_embs or {})
        for name in library_sets:
            if name not in library_embs:
                new_embs[name] = library_embs[name] = BACKEND.index_library(LIBRARY[name])
        library = [img for name in library_sets for img in LIBRARY[name]]
        library_emb = torch.cat([library_embs[name] for name in library_sets])
    ref_cache = dict(ref_embs or {})
    results = BACKEND.colorize_batch(
        pages,
        references,
        params,
        library=library,
        library_emb=library_emb,
        chain_references=list(chain_references),
        embedding_cache=ref_cache,
        skin_references=list(skin_references),
        hints=hints,
    )
    new_ref_embs = {k: v for k, v in ref_cache.items() if k not in (ref_embs or {})}
    gpu_info = {
        "gpu_entered_unix": entered,
        "gpu_function_seconds": round(time.perf_counter() - t, 3),
    }
    if torch.cuda.is_available():
        gpu_info["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        gpu_info["gpu_name"] = torch.cuda.get_device_name(0)
    return [(r.image, r.background, r.timings, r.info) for r in results], gpu_info, new_embs, new_ref_embs


@spaces.GPU(duration=10)
def anchor_on_gpu() -> dict:
    """The smallest real GPU call: starts the daily quota clock at the anchor time
    (`main.quota_anchor`). Costs a few seconds of quota, mostly ZeroGPU's per-call overhead."""
    import torch

    t = time.perf_counter()
    value = float(torch.ones(1, device="cuda").sum().item()) if torch.cuda.is_available() else 0.0
    return {"gpu_function_seconds": round(time.perf_counter() - t, 3), "value": value}


def run_batch(
    pages: list[Image.Image],
    references: list[Image.Image],
    params: ColorizeParams,
    library_sets: tuple[str, ...],
    chain_references: list[Image.Image] = (),
    skin_references: list[Image.Image] = (),
    hints: list[Image.Image | None] | None = None,
):
    """Call the GPU function with this process's caches and keep what it computed.
    Must run inside a Gradio request (ZeroGPU bills that request's user).
    Returns (results, gpu_info, library_cached_before)."""
    with _CACHE_LOCK:
        library_embs = {name: LIBRARY_EMB[name] for name in library_sets if name in LIBRARY_EMB}
        ref_embs = dict(REFERENCE_EMB)
    results, gpu_info, new_embs, new_ref_embs = _colorize_on_gpu(
        pages, references, params, library_sets, library_embs, list(chain_references), ref_embs,
        list(skin_references), hints,
    )
    with _CACHE_LOCK:
        LIBRARY_EMB.update(new_embs)
        if len(REFERENCE_EMB) + len(new_ref_embs) > REFERENCE_EMB_MAX:
            REFERENCE_EMB.clear()  # simple bound; entries are cheap to recompute
        REFERENCE_EMB.update(new_ref_embs)
    return results, gpu_info, sorted(library_embs)


# ---- handoff for background jobs (see module docstring) ----


@dataclass
class HandoffRequest:
    pages: list[Image.Image]
    references: list[Image.Image]
    chain: list[Image.Image]
    params: ColorizeParams
    library_sets: tuple[str, ...]
    skin: list[Image.Image] = field(default_factory=list)
    hints: list[Image.Image | None] | None = None  # per page, RGBA color hints (`base.hint_inputs`)
    created: float = field(default_factory=time.time)
    result: tuple | None = None
    error: BaseException | None = None
    done: threading.Event = field(default_factory=threading.Event)


class Handoff:
    """In-process rendezvous: the worker thread parks a request under a random id; the
    `/gpu_handoff` endpoint (same process, but inside an HTTP request) runs it."""

    MAX_AGE = 3600.0

    def __init__(self) -> None:
        self._items: dict[str, HandoffRequest] = {}
        self._lock = threading.Lock()

    def put(self, request: HandoffRequest) -> str:
        handoff_id = secrets.token_urlsafe(16)
        with self._lock:
            now = time.time()
            for key in [k for k, v in self._items.items() if now - v.created > self.MAX_AGE]:
                del self._items[key]
            self._items[handoff_id] = request
        return handoff_id

    def get(self, handoff_id: str) -> HandoffRequest | None:
        with self._lock:
            return self._items.get(handoff_id)

    def pop(self, handoff_id: str) -> HandoffRequest | None:
        with self._lock:
            return self._items.pop(handoff_id, None)

    def execute(self, handoff_id: str) -> dict:
        """Run a parked request (called by the endpoint). Errors are stored for the worker
        and re-raised so the HTTP caller sees them too (quota messages included)."""
        request = self.get(handoff_id)
        if request is None or request.done.is_set():
            raise KeyError("Unknown or already used handoff id")
        try:
            request.result = run_batch(
                request.pages,
                request.references,
                request.params,
                request.library_sets,
                request.chain,
                request.skin,
                request.hints,
            )
            return {"pages": len(request.pages), "gpu_function_seconds": request.result[1]["gpu_function_seconds"]}
        except BaseException as exc:
            request.error = exc
            raise
        finally:
            request.done.set()


HANDOFF = Handoff()


def job_params(options, has_references: bool, has_skin: bool = False) -> tuple[ColorizeParams, tuple[str, ...]]:
    """Product defaults for an archive job (`main.jobs.JobOptions`).

    With skin references, their patch takes one of the library's slots, so a page gets as many
    reference patches (and costs as much GPU) as without them: 2 series + 1 skin + 1 library."""
    use_library = options.background_variety or not has_references  # no refs: the library is the palette
    skin_top_k = DEFAULT_SKIN_TOP_K if has_skin else 0
    params = ColorizeParams(
        style=options.style,
        steps=options.steps,
        top_k=DEFAULT_TOP_K,
        library_top_k=max(1, DEFAULT_LIBRARY_TOP_K - skin_top_k) if use_library else 0,
        chain_top_k=1,
        skin_top_k=skin_top_k,
        super_resolution=DEFAULT_SUPER_RESOLUTION,
    )
    return params, default_library_sets(has_references) if use_library else ()
