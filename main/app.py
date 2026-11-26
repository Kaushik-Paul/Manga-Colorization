"""Manga Colorization — ZeroGPU feasibility probe (Gradio).

This is the gate-G1/G2/G4 test app, not the product UI. It exposes one GPU function
that colorizes a small chunk of pages against a set of colored reference images and
reports per-stage timings, so `main/scripts/benchmark.py` can measure real
ZeroGPU cost per page before the batch pipeline is built.

Usage:
    Local (CPU, slow):  uv run python main/app.py
    Space:              app_file in README.md front matter points here.
"""

from __future__ import annotations

import sys
from pathlib import Path

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

# `spaces` must be imported before torch / CUDA on ZeroGPU.
import spaces  # noqa: E402,I001

import json  # noqa: E402
import logging  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402

import gradio as gr  # noqa: E402
from PIL import Image  # noqa: E402

from main.config import settings  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%H:%M:%S")
for _lib in ("httpx", "httpcore", "PIL", "transformers", "torch", "gradio", "urllib3"):
    logging.getLogger(_lib).setLevel(logging.WARNING)
log = logging.getLogger("app")

Image.MAX_IMAGE_PIXELS = settings.max_image_pixels

from main.colorizer.base import ColorizeParams  # noqa: E402
from main.colorizer.cobra import CobraColorizer  # noqa: E402
from main.colorizer.library import load_library  # noqa: E402
from main.colorizer.postprocess import (  # noqa: E402
    DEFAULT_PRESET,
    PRESETS,
    composite_passes,
    enhance_color,
    restore_original_detail,
)
from main.colorizer.segment import CharacterSegmenter  # noqa: E402

BACKEND = CobraColorizer()  # loads all weights at startup (CPU side on ZeroGPU)
LIBRARY = load_library()  # module global: visible to the forked ZeroGPU worker, never pickled per call
# CLIP embeddings per library set, filled by the first GPU call that uses the set and reused after.
# Lives in the main process: the GPU worker returns new embeddings instead of mutating state.
LIBRARY_EMB: dict = {}
# Reference CLIP embeddings by (content hash, resolution); same main-process pattern as LIBRARY_EMB.
REFERENCE_EMB: dict = {}
REFERENCE_EMB_MAX = 512
SEGMENTER = CharacterSegmenter()  # CPU (ONNX Runtime); used only for the two-pass background mode
DEFAULT_TOP_K = 2
# 4 ("lib_heavy") looked most varied but let scene colors leak into characters (406030: hair turned
# blue on one page, blue share 14% -> 35%); 2 matched cover-only on character colors.
DEFAULT_LIBRARY_TOP_K = 2
# Guided SR only sharpens the raw output; `_detail` (the product output) takes line art from the source
# page, and skipping SR changed it by PSNR 41-45 dB (not visible) while cutting GPU time per page ~30%.
DEFAULT_SUPER_RESOLUTION = False
SERIES_SAFE_SETS = ("scenes",)  # with series refs, never let generic characters steer character colors


def _gpu_duration(pages, references, params, library_sets=(), library_embs=None, chain_references=(), ref_embs=None):
    estimate = (
        settings.gpu_base_seconds
        + (len(references) + len(chain_references)) * settings.gpu_seconds_per_reference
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
        pages, references, params, library=library, library_emb=library_emb,
        chain_references=list(chain_references), embedding_cache=ref_cache,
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


def _name_retrieved(info: dict, refs, library_sets) -> dict:
    """Replace retrieved patch indices with readable source names (5 patches per image)."""
    library = [img for name in library_sets for img in LIBRARY[name]]
    sources = {
        "retrieved_per_quadrant": [name for name, _ in refs],
        "library_retrieved_per_quadrant": [img.info.get("library_name", "?") for img in library],
        "background_retrieved_per_quadrant": [img.info.get("library_name", "?") for img in library],
    }
    out = dict(info)
    for key, names in sources.items():
        if key in out:
            out[key] = [[f"{names[j // 5]}#{j % 5}" if j // 5 < len(names) else j for j in q] for q in out[key]]
    return out


def _open(files) -> list[tuple[str, Image.Image]]:
    out = []
    for f in files or []:
        path = f if isinstance(f, str) else f.name
        img = Image.open(path)
        img.load()
        out.append((Path(path).name, img))
    return out


def colorize_pages(
    page_files,
    reference_files,
    style,
    steps,
    top_k,
    seed,
    preserve_detail,
    color_preset=DEFAULT_PRESET,
    library_top_k=DEFAULT_LIBRARY_TOP_K,
    library_sets=None,
    background_pass=False,
    super_resolution=DEFAULT_SUPER_RESOLUTION,
    chain_files=None,
    chain_top_k=1,
):
    """API: /colorize_pages. Returns (output files, JSON report string).
    `chain_files`: recently colorized pages, used as a separate low-weight reference pool."""
    pages = _open(page_files)
    refs = _open(reference_files)
    chain = _open(chain_files)
    if not pages:
        raise gr.Error("Upload at least one page.")
    if len(pages) > settings.max_pages_per_call:
        raise gr.Error(f"At most {settings.max_pages_per_call} pages per call (MAX_PAGES_PER_CALL).")
    if len(refs) > settings.max_reference_images:
        raise gr.Error(f"At most {settings.max_reference_images} reference images (MAX_REFERENCE_IMAGES).")

    if color_preset not in PRESETS:
        raise gr.Error(f"Unknown color preset {color_preset!r}; choose one of {sorted(PRESETS)}.")
    enhance = PRESETS[color_preset]
    if library_sets is None:  # default: scenes only when the series has refs; everything when it has none
        library_sets = [s for s in SERIES_SAFE_SETS if s in LIBRARY] if refs else list(LIBRARY)
    library_sets = tuple(library_sets)
    unknown = sorted(set(library_sets) - set(LIBRARY))
    if unknown:
        raise gr.Error(f"Unknown library sets {unknown}; available: {sorted(LIBRARY)}.")
    if background_pass and not library_sets:
        raise gr.Error("The background pass needs at least one library set.")
    if not refs and not chain and not (library_sets and int(library_top_k) > 0):
        raise gr.Error("Upload at least one colored reference image, or enable the color library.")
    params = ColorizeParams(
        style=style,
        steps=int(steps),
        top_k=int(top_k),
        seed=int(seed),
        library_top_k=int(library_top_k),
        background_pass=bool(background_pass),
        super_resolution=bool(super_resolution),
        chain_top_k=int(chain_top_k),
    )
    requested = time.time()
    cached = {name: LIBRARY_EMB[name] for name in library_sets if name in LIBRARY_EMB}
    results, gpu_info, new_embs, new_ref_embs = _colorize_on_gpu(
        [p for _, p in pages], [r for _, r in refs], params, library_sets, cached,
        [c for _, c in chain], dict(REFERENCE_EMB),
    )
    LIBRARY_EMB.update(new_embs)
    if len(REFERENCE_EMB) + len(new_ref_embs) > REFERENCE_EMB_MAX:
        REFERENCE_EMB.clear()  # simple bound; entries are cheap to recompute
    REFERENCE_EMB.update(new_ref_embs)
    returned = time.time()

    out_dir = Path(tempfile.mkdtemp(prefix="colorized_"))
    files, page_reports = [], []
    for (name, src), (image, background, timings, info) in zip(pages, results, strict=True):
        stem = Path(name).stem
        if background is not None:
            # Two-pass: characters from the series-guided pass, the rest from the library pass.
            t = time.perf_counter()
            mask = SEGMENTER.mask(image)
            timings["segmentation_cpu"] = round(time.perf_counter() - t, 3)
            info["character_fraction"] = round(float(mask.mean()), 3)
            restore_original_detail(src, image, enhance).save(out_dir / f"{stem}_charpass.png")
            Image.fromarray((mask * 255).astype("uint8")).save(out_dir / f"{stem}_mask.png")
            files += [str(out_dir / f"{stem}_charpass.png"), str(out_dir / f"{stem}_mask.png")]
            image = composite_passes(image, background, mask)
        raw_path = out_dir / f"{stem}.png"
        enhance_color(image, enhance).save(raw_path)
        files.append(str(raw_path))
        if preserve_detail:
            detail_path = out_dir / f"{stem}_detail.png"
            restore_original_detail(src, image, enhance).save(detail_path)
            files.append(str(detail_path))
        page_reports.append({"page": name, "timings": timings, **_name_retrieved(info, refs, library_sets)})

    report = {
        "backend": BACKEND.describe(),
        "params": params.to_dict(),
        "color_preset": {"name": color_preset, **enhance.to_dict()},
        "library_sets": {name: len(LIBRARY[name]) for name in library_sets},
        "pages": len(pages),
        "references": len(refs),
        # Wall time from requesting the GPU to getting results back: includes queueing and
        # ZeroGPU acquisition. Quota is charged on effective GPU time, which is at least
        # gpu_function_seconds; check the HF billing page for the authoritative number.
        "request_to_return_seconds": round(returned - requested, 3),
        "queue_and_acquire_seconds": round(gpu_info["gpu_entered_unix"] - requested, 3),
        **{k: v for k, v in gpu_info.items() if k != "gpu_entered_unix"},
        "requested_duration_seconds": _gpu_duration(pages, refs, params, library_sets, cached, chain),
        "chain_references": len(chain),
        "library_index_cached": sorted(cached),
        "page_reports": page_reports,
    }
    return files, json.dumps(report, indent=2)


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Manga Colorization Probe") as demo:
        gr.Markdown(
            "## Manga Colorization — feasibility probe (Cobra on ZeroGPU)\n"
            "Upload grayscale pages and colored reference images of the same series. "
            f"Up to {settings.max_pages_per_call} pages per run; every run uses your ZeroGPU quota."
        )
        with gr.Row():
            with gr.Column():
                page_files = gr.File(label="Pages (grayscale)", file_count="multiple", file_types=["image"])
                reference_files = gr.File(label="Colored references", file_count="multiple", file_types=["image"])
                style = gr.Radio(list(BACKEND.styles), value=next(iter(BACKEND.styles)), label="Input style",
                                 info="shadow = screentoned manga pages, line = clean line art")
                with gr.Row():
                    steps = gr.Slider(1, 50, value=10, step=1, label="Steps")
                    top_k = gr.Slider(1, 50, value=DEFAULT_TOP_K, step=1, label="Top-K refs per quadrant")
                    seed = gr.Number(value=0, precision=0, label="Seed")
                preserve_detail = gr.Checkbox(
                    value=True, label="Also output a version with original line art/text detail"
                )
                color_preset = gr.Radio(
                    list(PRESETS), value=DEFAULT_PRESET, label="Color boost",
                    info="CPU post-process: richer, deeper colors (no extra GPU time)",
                )
                with gr.Row():
                    library_top_k = gr.Slider(
                        0, 10, value=DEFAULT_LIBRARY_TOP_K, step=1, label="Library refs per quadrant",
                        info="Extra color variety from the generic scene library (0 = off)",
                    )
                    background_pass = gr.Checkbox(
                        value=False, label="Two-pass backgrounds (experimental, ~2x GPU)",
                        info="Characters from your references, backgrounds from a library-only pass",
                    )
                    library_sets = gr.CheckboxGroup(
                        list(LIBRARY), value=[s for s in SERIES_SAFE_SETS if s in LIBRARY], label="Library sets",
                        info="Use \"people\" only when there are no colored references",
                    )
                super_resolution = gr.Checkbox(
                    value=DEFAULT_SUPER_RESOLUTION, label="Guided super-resolution (+~1.3 s GPU/page)",
                    info="Only sharpens the raw output. The original-detail version takes its line art from the "
                    "page and looks the same without it (PSNR 41-45 dB on 8 test pages)",
                )
                with gr.Row():
                    chain_files = gr.File(label="Chain references (recent colored pages)", file_count="multiple",
                                          file_types=["image"])
                    chain_top_k = gr.Slider(0, 4, value=1, step=1, label="Chain refs per quadrant")
                run = gr.Button("Colorize", variant="primary")
            with gr.Column():
                outputs = gr.File(label="Results", file_count="multiple")
                report = gr.Code(label="Report", language="json")
        run.click(
            colorize_pages,
            inputs=[
                page_files, reference_files, style, steps, top_k, seed, preserve_detail, color_preset,
                library_top_k, library_sets, background_pass, super_resolution, chain_files, chain_top_k,
            ],
            outputs=[outputs, report],
            api_name="colorize_pages",
        )
    return demo


if __name__ == "__main__":
    build_ui().queue(default_concurrency_limit=1).launch()
