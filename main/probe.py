"""Probe/benchmark API: colorize a few loose pages with full control over every knob.

Registered as hidden endpoints in the app (`/colorize_pages`) for `main/scripts/benchmark.py`.
The Space is public, so every call needs the internal key (`main.auth.internal_key()`).
"""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

import gradio as gr
from PIL import Image

from main import auth
from main.colorizer.base import TILE_GRID, ColorizeParams
from main.colorizer.postprocess import (
    DEFAULT_PRESET,
    PRESETS,
    composite_passes,
    enhance_color,
    guard_cool_colors,
    guard_hinted_skin,
    reference_palette,
    restore_original_detail,
)
from main.colorizer.skin_hints import HEAD_SCORE, get_skin_hinter, reuse_heads, reuse_labels
from main.config import settings
from main.gpu import (
    BACKEND,
    DEFAULT_LIBRARY_TOP_K,
    DEFAULT_SUPER_RESOLUTION,
    LIBRARY,
    SERIES_SAFE_SETS,
    _gpu_duration,
    run_batch,
)


def _segmenter():
    """anime-seg (CPU, ONNX), shared with the worker's palette guard; loaded on first use."""
    from main.colorizer.segment import get_segmenter

    return get_segmenter()


def _name_retrieved(info: dict, refs, library_sets, skin=(), tiles: bool = False) -> dict:
    """Replace retrieved patch indices with readable source names (5 patches per image).
    With `tiles`, the series pool continues with each reference's tiles (`name~t<row><col>`)."""
    library = [img for name in library_sets for img in LIBRARY[name]]
    series = [name for name, _ in refs]
    if tiles:
        series += [f"{name}~t{r}{c}" for name in list(series) for r in range(TILE_GRID) for c in range(TILE_GRID)]
    sources = {
        "retrieved_per_quadrant": series,
        "skin_retrieved_per_quadrant": [name for name, _ in skin],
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
    skin_files=None,
    skin_top_k=1,
    reference_tiles=True,
    palette_guard=True,
    hint_files=None,
    skin_hints=False,
    api_key="",
):
    """API: /colorize_pages. Returns (output files, JSON report string).
    `chain_files`: recently colorized pages, used as a separate low-weight reference pool.
    `skin_files`: colored pages with natural bare skin, their own pool (`skin_top_k` per quadrant).
    `reference_tiles`: also offer 3x3 half-size crops of each reference (`ColorizeParams.reference_tiles`).
    `palette_guard`: tone down stray cool colors on characters, as the worker does (`guard_cool_colors`).
    `hint_files`: RGBA color hints (`base.hint_inputs`), matched to pages by file stem.
    `skin_hints`: compute skin hints as the worker does (`skin_hints.SkinHinter`) for pages without a hint file.
    `api_key`: `main.auth.internal_key()` (the Space is public; this endpoint spends GPU quota)."""
    if not auth.verify_internal(api_key):
        raise gr.Error("Unauthorized.")
    pages = _open(page_files)
    refs = _open(reference_files)
    chain = _open(chain_files)
    skin = _open(skin_files)
    hint_by_stem = {Path(name).stem: img for name, img in _open(hint_files)}
    hints = [hint_by_stem.get(Path(name).stem) for name, _ in pages]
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
    hint_seconds = 0.0
    if skin_hints:  # after the checks above: this runs CPU models
        t = time.perf_counter()
        hinter = get_skin_hinter()
        skin_color = hinter.skin_color([r for _, r in refs])
        dark_tones: list[float] = []
        hints = [
            h if h is not None else hinter.hint(img.convert("RGB"), skin_color, dark_tones=dark_tones)
            for h, (_, img) in zip(hints, pages, strict=True)
        ]
        hint_seconds = round(time.perf_counter() - t, 2)
    params = ColorizeParams(
        style=style,
        steps=int(steps),
        top_k=int(top_k),
        seed=int(seed),
        library_top_k=int(library_top_k),
        background_pass=bool(background_pass),
        super_resolution=bool(super_resolution),
        chain_top_k=int(chain_top_k),
        skin_top_k=int(skin_top_k),
        reference_tiles=bool(reference_tiles),
    )
    requested = time.time()
    results, gpu_info, cached = run_batch(
        [p for _, p in pages], [r for _, r in refs], params, library_sets, [c for _, c in chain], [s for _, s in skin],
        hints if any(h is not None for h in hints) else None,
    )
    returned = time.time()

    palette = reference_palette([r for _, r in refs]) if palette_guard else None
    out_dir = Path(tempfile.mkdtemp(prefix="colorized_"))
    files, page_reports = [], []
    for (name, src), (image, background, timings, info), hint in zip(pages, results, hints, strict=True):
        stem = Path(name).stem
        if background is not None:
            # Two-pass: characters from the series-guided pass, the rest from the library pass.
            t = time.perf_counter()
            mask = _segmenter().mask(image)
            timings["segmentation_cpu"] = round(time.perf_counter() - t, 3)
            info["character_fraction"] = round(float(mask.mean()), 3)
            restore_original_detail(src, image, enhance, protect_hint=hint).save(out_dir / f"{stem}_charpass.png")
            Image.fromarray((mask * 255).astype("uint8")).save(out_dir / f"{stem}_mask.png")
            files += [str(out_dir / f"{stem}_charpass.png"), str(out_dir / f"{stem}_mask.png")]
            image = composite_passes(image, background, mask)
        if palette is not None:
            t = time.perf_counter()
            image, info["palette_guard_fraction"] = guard_cool_colors(image, palette, lambda im: _segmenter().mask(im))
            timings["palette_guard_cpu"] = round(time.perf_counter() - t, 3)
        if palette_guard and hint is not None:
            image, info["skin_guard_fraction"] = guard_hinted_skin(image, hint)
        raw_path = out_dir / f"{stem}.png"
        enhance_color(image, enhance).save(raw_path)
        files.append(str(raw_path))
        if preserve_detail:
            detail_path = out_dir / f"{stem}_detail.png"
            restore_original_detail(src, image, enhance, protect_hint=hint).save(detail_path)
            files.append(str(detail_path))
        named = _name_retrieved(info, refs, library_sets, skin, params.reference_tiles)
        page_reports.append({"page": name, "timings": timings, **named})

    report = {
        "backend": BACKEND.describe(),
        "params": params.to_dict(),
        "color_preset": {"name": color_preset, **enhance.to_dict()},
        "library_sets": {name: len(LIBRARY[name]) for name in library_sets},
        "pages": len(pages),
        "references": len(refs),
        "skin_hint_seconds": hint_seconds,
        "hinted_pages": sum(h is not None for h in hints),
        # Wall time from requesting the GPU to getting results back: includes queueing and
        # ZeroGPU acquisition. Quota is charged on effective GPU time, which is at least
        # gpu_function_seconds; check the HF billing page for the authoritative number.
        "request_to_return_seconds": round(returned - requested, 3),
        "queue_and_acquire_seconds": round(gpu_info["gpu_entered_unix"] - requested, 3),
        **{k: v for k, v in gpu_info.items() if k != "gpu_entered_unix"},
        "requested_duration_seconds": _gpu_duration(
            pages, refs, params, library_sets, dict.fromkeys(cached), chain, None, skin
        ),
        "chain_references": len(chain),
        "skin_references": len(skin),
        "library_index_cached": cached,
        "page_reports": page_reports,
    }
    return files, json.dumps(report, indent=2)


def skin_hint_inputs(page_files, reference_files, api_key=""):
    """API: /skin_hint_inputs. CPU only, no GPU quota. Per page, what `SkinHinter.hint` builds the
    hint from, so gates can be tuned offline with `skin_hints.hint_mask`: `<stem>_labels.png`
    (AnimeSeg class per pixel), `<stem>_dark.png` (tagged dark bodies, 0/255), `<stem>_character.png`
    (anime-seg character probability, 0-255) and `<stem>_hint.png` (the hint the worker would use,
    if any). The JSON report holds the boxes per page and the job's skin color from
    `reference_files`."""
    if not auth.verify_internal(api_key):
        raise gr.Error("Unauthorized.")
    pages, refs = _open(page_files), _open(reference_files)
    if not pages or len(pages) > settings.max_pages_per_call:
        raise gr.Error(f"Upload 1 to {settings.max_pages_per_call} pages.")
    hinter = get_skin_hinter()
    color = hinter.skin_color([r for _, r in refs])
    out_dir = Path(tempfile.mkdtemp(prefix="skin_inputs_"))
    files, report = [], {"flat": list(color.flat), "ramp": color.ramp.tolist(), "pages": {}}
    dark_tones: list[float] = []
    with reuse_labels(), reuse_heads():
        for name, img in pages:
            stem, rgb = Path(name).stem, img.convert("RGB")
            page_tones = list(dark_tones)
            boxes, labels, dark = hinter.inputs(rgb, dark_tones=dark_tones)
            Image.fromarray(labels).save(out_dir / f"{stem}_labels.png")
            Image.fromarray(dark.astype("uint8") * 255).save(out_dir / f"{stem}_dark.png")
            character = (_segmenter().mask(rgb) * 255).round().astype("uint8")
            Image.fromarray(character).save(out_dir / f"{stem}_character.png")
            files += [str(out_dir / f"{stem}_{kind}.png") for kind in ("labels", "dark", "character")]
            hint = hinter.hint(rgb, color, dark_tones=page_tones)
            if hint is not None:
                hint.save(out_dir / f"{stem}_hint.png")
                files.append(str(out_dir / f"{stem}_hint.png"))
            report["pages"][name] = [[int(v) for v in b[:4]] + [b[4], round(float(b[5]), 3)] for b in boxes]
    return files, json.dumps(report)


def identity_inputs(page_files, reference_files, api_key=""):
    """API: /identity_inputs. CPU only, no GPU quota. What the hair fix sees, for tuning job-level
    fixes offline: per image, the heads (`anime_head_detection`) with their CCIP features (page
    heads from the gray page with `hair.ccip_crop`, reference heads from the colored page's box,
    as `HairFixer` does) and `<stem>_labels.png` (AnimeSeg class per pixel; references get a
    `ref_` prefix). Pages are optional, so the references can be sent once per job."""
    from main.colorizer.hair import HairFixer, ccip_crop

    if not auth.verify_internal(api_key):
        raise gr.Error("Unauthorized.")
    pages, refs = _open(page_files), _open(reference_files)
    if len(pages) + len(refs) == 0 or len(pages) > settings.max_pages_per_call:
        raise gr.Error(f"Upload up to {settings.max_pages_per_call} pages.")
    heads_model, segmenter, ccip = HairFixer(get_skin_hinter())._models()
    out_dir = Path(tempfile.mkdtemp(prefix="identity_inputs_"))
    files, report = [], {"pages": {}, "refs": {}}
    for kind, items in (("refs", refs), ("pages", pages)):
        for name, img in items:
            rgb = img.convert("RGB")
            src = rgb if kind == "refs" else img.convert("L").convert("RGB")
            heads = []
            for box in heads_model.detect(rgb, conf=HEAD_SCORE):
                if box[4] != "head":
                    continue
                crop = tuple(int(v) for v in box[:4]) if kind == "refs" else ccip_crop(box, rgb.size)
                feature = ccip.feature(src.crop(crop))
                heads.append({"box": [round(float(v), 1) for v in box[:4]], "feature": feature.round(5).tolist()})
            report[kind][name] = heads
            path = out_dir / f"{'ref_' if kind == 'refs' else ''}{Path(name).stem}_labels.png"
            Image.fromarray(segmenter.labels(rgb)).save(path)
            files.append(str(path))
    return files, json.dumps(report)


def register(gpu_concurrency_id: str) -> None:
    """Hidden components + endpoint, inside the caller's `gr.Blocks` context."""
    with gr.Column(visible=False):
        page_files = gr.File(file_count="multiple")
        reference_files = gr.File(file_count="multiple")
        style = gr.Textbox(value="shadow")
        steps = gr.Number(value=10, precision=0)
        top_k = gr.Number(value=2, precision=0)
        seed = gr.Number(value=0, precision=0)
        preserve_detail = gr.Checkbox(value=True)
        color_preset = gr.Textbox(value=DEFAULT_PRESET)
        library_top_k = gr.Number(value=DEFAULT_LIBRARY_TOP_K, precision=0)
        library_sets = gr.Dropdown(choices=list(LIBRARY), multiselect=True, value=list(SERIES_SAFE_SETS))
        background_pass = gr.Checkbox(value=False)
        super_resolution = gr.Checkbox(value=DEFAULT_SUPER_RESOLUTION)
        chain_files = gr.File(file_count="multiple")
        chain_top_k = gr.Number(value=1, precision=0)
        skin_files = gr.File(file_count="multiple")
        skin_top_k = gr.Number(value=1, precision=0)
        reference_tiles = gr.Checkbox(value=True)
        palette_guard = gr.Checkbox(value=True)
        hint_files = gr.File(file_count="multiple")
        skin_hints = gr.Checkbox(value=False)
        api_key = gr.Textbox()
        files = gr.File(file_count="multiple")
        report = gr.Textbox()
        run = gr.Button()
    with gr.Column(visible=False):
        hint_pages = gr.File(file_count="multiple")
        hint_refs = gr.File(file_count="multiple")
        hint_key = gr.Textbox()
        hint_out = gr.File(file_count="multiple")
        hint_report = gr.Textbox()
        hint_run = gr.Button()
    hint_run.click(
        skin_hint_inputs,
        inputs=[hint_pages, hint_refs, hint_key],
        outputs=[hint_out, hint_report],
        api_name="skin_hint_inputs",
        concurrency_limit=1,
    )
    with gr.Column(visible=False):
        id_pages = gr.File(file_count="multiple")
        id_refs = gr.File(file_count="multiple")
        id_key = gr.Textbox()
        id_out = gr.File(file_count="multiple")
        id_report = gr.Textbox()
        id_run = gr.Button()
    id_run.click(
        identity_inputs,
        inputs=[id_pages, id_refs, id_key],
        outputs=[id_out, id_report],
        api_name="identity_inputs",
        concurrency_limit=1,
    )
    run.click(
        colorize_pages,
        inputs=[
            page_files,
            reference_files,
            style,
            steps,
            top_k,
            seed,
            preserve_detail,
            color_preset,
            library_top_k,
            library_sets,
            background_pass,
            super_resolution,
            chain_files,
            chain_top_k,
            skin_files,
            skin_top_k,
            reference_tiles,
            palette_guard,
            hint_files,
            skin_hints,
            api_key,
        ],  # fmt: skip
        outputs=[files, report],
        api_name="colorize_pages",
        concurrency_limit=1,
        concurrency_id=gpu_concurrency_id,
    )
