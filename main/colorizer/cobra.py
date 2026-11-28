"""Cobra (https://github.com/zhuang2002/Cobra) colorization backend.

A port of the upstream `app.py` inference path with the Gradio UI calls removed.
Image processing and numeric thresholds are kept identical to upstream on purpose:
the feasibility test should measure Cobra as published, not a modified variant.

Differences from upstream:
- PixArt is downloaded without its 19 GB T5 text encoder (Cobra uses precomputed prompt embeddings).
- Both style checkpoints can be resident at once (no global swapping between requests).
- Reference CLIP embeddings are computed once per output resolution per batch.
- Runs on CPU in float32 when no GPU is present (only useful for smoke tests).

Importing this module loads every model. On ZeroGPU, import `spaces` before this module.
"""

from __future__ import annotations

import hashlib
import logging
import os
import random
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_VENDOR = _HERE.parent / "vendor"
if str(_VENDOR) not in sys.path:
    sys.path.insert(0, str(_VENDOR))
os.environ.setdefault("COBRA_PROMPT_DIR", str(_HERE / "assets" / "prompt_tensor"))

import diffusers  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402
from peft import LoraConfig  # noqa: E402
from PIL import Image  # noqa: E402
from torchvision import transforms  # noqa: E402
from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection  # noqa: E402

if not Path(diffusers.__file__).resolve().is_relative_to(_VENDOR):
    raise ImportError(
        f"Expected the vendored Cobra diffusers fork from {_VENDOR}, got {diffusers.__file__}. "
        "Import main.colorizer.cobra before anything that imports diffusers, and don't install diffusers."
    )

from diffusers import (  # noqa: E402
    CausalSparseDiTControlModel,
    CausalSparseDiTModel,
    CobraPixArtAlphaPipeline,
    PixArtTransformer2DModel,
)

from main.colorizer.base import ColorizeParams, PageResult, hint_inputs, reference_tiles  # noqa: E402
from main.colorizer.cobra_utils import (  # noqa: E402
    MultiHiddenResNetModel,
    get_pixart_config,
    init_causal_dit,
    process_image,
    process_image_Q_varres,
    process_image_ref_varres,
    res_skip,
)
from main.config import settings  # noqa: E402

log = logging.getLogger(__name__)

# Upstream output buckets (width, height). Cobra picks the closest aspect ratio.
RATIO_LIST = [
    (800, 800), (768, 896), (704, 928), (672, 960), (640, 1024), (608, 1056), (576, 1088), (576, 1184),
    (896, 768), (928, 704), (960, 672), (1024, 640), (1056, 608), (1088, 576), (1184, 576),
]  # fmt: skip

STYLE_DIRS = {
    "shadow": ("shadow_GSRP", "shadow_ckpt"),
    "line": ("line_GSRP", "line_ckpt"),
}

LORA_RANK = 128
LORA_TARGETS = [
    "to_k", "to_q", "to_v", "to_out.0", "proj_in", "proj_out",
    "ff.net.0.proj", "ff.net.2", "proj", "linear", "linear_1", "linear_2",
]  # fmt: skip

_TO_TENSOR = transforms.Compose(
    [transforms.ToTensor(), transforms.Normalize(mean=[0.5] * 3, std=[0.5] * 3)]
)


def _on_zero_gpu() -> bool:
    return os.environ.get("SPACES_ZERO_GPU", "").lower() in {"1", "true"}


DEVICE = "cuda" if (_on_zero_gpu() or torch.cuda.is_available()) else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32


def closest_resolution(image: Image.Image) -> tuple[int, int]:
    rate = image.size[0] / image.size[1]
    return min(RATIO_LIST, key=lambda wh: abs(rate - wh[0] / wh[1]))


def fix_random_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _download(*args, attempts: int = 5, **kwargs) -> str:
    """snapshot_download with retries: a transient Hub error (e.g. 504) at startup would
    otherwise leave the Space in RUNTIME_ERROR until someone restarts it."""
    for attempt in range(1, attempts + 1):
        try:
            return snapshot_download(*args, **kwargs)
        except Exception as exc:  # network / 5xx; files already fetched are reused next try
            if attempt == attempts:
                raise
            wait = 10 * attempt
            log.warning("Weight download failed (%s), retrying in %ds (%d/%d)", exc, wait, attempt, attempts)
            time.sleep(wait)
    raise AssertionError("unreachable")


def _download_weights() -> tuple[str, str]:
    cobra_dir = _download(
        settings.cobra_repo,
        revision=settings.cobra_revision,
        allow_patterns=[
            "LE/*",
            "image_encoder/*",
            *[f"{d}/*" for s in settings.styles for d in STYLE_DIRS[s]],
        ],
    )
    pixart_dir = _download(
        settings.pixart_repo,
        revision=settings.pixart_revision,
        allow_patterns=[
            "model_index.json",
            "scheduler/*",
            "vae/*",
            "transformer/config.json",
            "transformer/*.safetensors",
        ],
    )
    return cobra_dir, pixart_dir


def _dit_kwargs(cfg: dict) -> dict:
    keys = [
        "num_attention_heads", "attention_head_dim", "in_channels", "out_channels", "num_layers",
        "dropout", "norm_num_groups", "cross_attention_dim", "attention_bias", "sample_size",
        "patch_size", "activation_fn", "num_embeds_ada_norm", "upcast_attention", "norm_type",
        "norm_elementwise_affine", "norm_eps", "caption_channels", "attention_type",
    ]  # fmt: skip
    return {k: cfg.get(k) for k in keys}


def _load(path: str) -> dict:
    return torch.load(path, map_location="cpu", weights_only=True)


@dataclass
class _StyleModels:
    pipeline: CobraPixArtAlphaPipeline
    gsrp: MultiHiddenResNetModel  # guided super-resolution head


LIBRARY_CANONICAL_RES = (704, 1024)  # library images are generated at this aspect
LIBRARY_PATCHES_PER_IMAGE = 5  # full image + 2x2 overlapping crops (process_image_ref_varres)


def image_digest(img: Image.Image) -> str:
    """Content hash for caching reference embeddings across calls."""
    h = hashlib.sha1(f"{img.mode}{img.size}".encode())
    h.update(img.tobytes())
    return h.hexdigest()


def _library_patch_getter(library: list[Image.Image], resolution: tuple[int, int]) -> Callable[[int], Image.Image]:
    """Build only the retrieved library patches, at the page's resolution."""
    w, h = resolution
    built: dict[int, list[Image.Image]] = {}  # per library image: its 5 patches, built once per page batch

    def get(j: int) -> Image.Image:
        i = j // LIBRARY_PATCHES_PER_IMAGE
        if i not in built:
            built[i] = process_image_ref_varres(process_image(library[i], w, h), w, h)
        return built[i][j % LIBRARY_PATCHES_PER_IMAGE].convert("RGB")

    return get

class CobraColorizer:
    name = "cobra"

    def __init__(self) -> None:
        t0 = time.perf_counter()
        self.cobra_dir, self.pixart_dir = _download_weights()
        t_dl = time.perf_counter()

        self.line_model = res_skip()
        self.line_model.load_state_dict(_load(os.path.join(self.cobra_dir, "LE", "erika.pth")))
        self.line_model.eval().to(DEVICE)

        self.image_processor = CLIPImageProcessor()
        self.image_encoder = CLIPVisionModelWithProjection.from_pretrained(
            os.path.join(self.cobra_dir, "image_encoder")
        ).to(DEVICE)  # upstream keeps the CLIP encoder in fp32

        base_transformer = PixArtTransformer2DModel.from_pretrained(self.pixart_dir, subfolder="transformer")
        self.styles: dict[str, _StyleModels] = {}
        vae = None
        for style in settings.styles:
            self.styles[style] = self._load_style(style, base_transformer, vae)
            vae = self.styles[style].pipeline.vae  # share one VAE across styles
        del base_transformer

        self.load_seconds = {"download": t_dl - t0, "load": time.perf_counter() - t_dl}
        log.info("Cobra loaded on %s (%s): %s", DEVICE, DTYPE, self.load_seconds)

    def _load_style(self, style: str, base_transformer, vae) -> _StyleModels:
        gsrp_dir, ckpt_dir = STYLE_DIRS[style]
        cfg = get_pixart_config()

        gsrp = MultiHiddenResNetModel([128, 128, 256, 512, 512], 5)
        gsrp.load_state_dict(_load(os.path.join(self.cobra_dir, gsrp_dir, "MultiResNetModel.bin")), strict=True)
        gsrp.to(DEVICE, dtype=DTYPE)

        causal_dit = init_causal_dit(CausalSparseDiTModel(**_dit_kwargs(cfg)), base_transformer)
        causal_dit.add_adapter(
            LoraConfig(
                r=LORA_RANK,
                lora_alpha=LORA_RANK,
                init_lora_weights="gaussian",
                target_modules=LORA_TARGETS,
            )
        )
        missing = causal_dit.load_state_dict(
            _load(os.path.join(self.cobra_dir, ckpt_dir, "transformer_lora_pos.bin")), strict=False
        )
        if missing.unexpected_keys:
            raise RuntimeError(f"Unexpected LoRA keys for style {style}: {missing.unexpected_keys[:5]}")

        controlnet = CausalSparseDiTControlModel(cond_chanels=9, **_dit_kwargs(cfg))
        controlnet.load_state_dict(_load(os.path.join(self.cobra_dir, ckpt_dir, "controlnet.bin")), strict=True)

        causal_dit.to(DEVICE, dtype=DTYPE)
        controlnet.to(DEVICE, dtype=DTYPE)

        extra = {"vae": vae} if vae is not None else {}
        pipeline = CobraPixArtAlphaPipeline.from_pretrained(
            self.pixart_dir,
            transformer=causal_dit,
            controlnet=controlnet,
            torch_dtype=DTYPE,
            **extra,
        ).to(DEVICE)
        pipeline.set_progress_bar_config(disable=True)
        return _StyleModels(pipeline=pipeline, gsrp=gsrp)

    def describe(self) -> dict:
        return {
            "backend": self.name,
            "device": DEVICE,
            "dtype": str(DTYPE),
            "styles": list(self.styles),
            "cobra_repo": settings.cobra_repo,
            "cobra_revision": settings.cobra_revision,
            "pixart_repo": settings.pixart_repo,
            "pixart_revision": settings.pixart_revision,
            "load_seconds": self.load_seconds,
        }

    # ---- preprocessing (upstream: extract_lines / extract_sketch_line_image) ----

    @torch.no_grad()
    def _extract_lines(self, image: Image.Image) -> Image.Image:
        src = np.array(image.convert("L"))
        rows = int(np.ceil(src.shape[0] / 16)) * 16
        cols = int(np.ceil(src.shape[1] / 16)) * 16
        patch = np.ones((1, 1, rows, cols), dtype="float32")
        patch[0, 0, : src.shape[0], : src.shape[1]] = src
        y = self.line_model(torch.from_numpy(patch).to(DEVICE))
        yc = y.float().cpu().numpy()[0, 0]
        yc = np.clip(yc, 0, 255)[: src.shape[0], : src.shape[1]].astype(np.uint8)
        return Image.fromarray(yc)

    def _sketch(self, page: Image.Image, style: str, resolution: tuple[int, int]) -> Image.Image:
        """Line-extracted conditioning image. Upstream feeds the same image as the
        diffusion condition, the (empty) colour-hint image and the super-resolution guide."""
        query = page.resize(resolution).convert("L").convert("RGB")
        sketch = np.array(self._extract_lines(query).convert("L").convert("RGB"))
        if style == "shadow":  # upstream 'line + shadow' screentone handling
            black_rate, black_value, gray_rate, up_bound = 74, 18, 155, 145
            q = np.array(query)
            sketch[q <= black_rate] = black_value
            sketch[(sketch > gray_rate) & (q < up_bound) & (q > black_rate)] = gray_rate
        return Image.fromarray(sketch.astype(np.uint8)).convert("RGB")

    # ---- retrieval (upstream: first half of colorize_image) ----

    @torch.no_grad()
    def _embed(self, patches: list[Image.Image]) -> torch.Tensor:
        pixels = self.image_processor(images=patches, return_tensors="pt").pixel_values
        return self.image_encoder(pixels.to(DEVICE, dtype=self.image_encoder.dtype)).image_embeds

    def _reference_index(self, references: list[Image.Image], resolution: tuple[int, int], cache: dict | None):
        """Patches (always rebuilt; CPU, cheap) and CLIP embeddings (GPU; reused from `cache`,
        keyed by image content and resolution, so identical inputs give identical embeddings)."""
        w, h = resolution
        cache = {} if cache is None else cache
        patches: list[Image.Image] = []
        keys, missing = [], []
        for ref in references:
            ref_patches = [p.convert("RGB") for p in process_image_ref_varres(process_image(ref, w, h), w, h)]
            key = (image_digest(ref), resolution)
            if key not in cache:
                missing.append((key, ref_patches))
            keys.append(key)
            patches += ref_patches
        if missing:
            emb = self._embed([p for _, ps in missing for p in ps]).float().cpu()
            for i, (key, ps) in enumerate(missing):
                cache[key] = emb[i * len(ps) : (i + 1) * len(ps)]
        return patches, torch.cat([cache[k] for k in keys]).to(DEVICE)

    def _retrieve(self, page: Image.Image, pools: list[tuple[str, Callable[[int], Image.Image], torch.Tensor, int]],
                  resolution):
        """pools: (name, get_patch, embeddings, top_k). Per quadrant, each pool contributes its
        own top-k, series references first, so a generic library can add color variety
        without crowding out the series' character references."""
        w, h = resolution
        query_patches = process_image_Q_varres(page.resize((w, h)), w, h)  # 2x2 overlapping 3/4 crops
        query_emb = self._embed(query_patches)
        cond_refs: list[list[Image.Image]] = [[] for _ in range(4)]  # upstream: first 4 query crops
        info: dict = {}
        for name, get_patch, emb, top_k in pools:
            k = min(top_k, emb.shape[0])
            if k <= 0:
                continue
            emb = emb.to(query_emb.device, dtype=query_emb.dtype)
            sims = F.cosine_similarity(query_emb.unsqueeze(1), emb.unsqueeze(0), dim=-1)
            order = torch.argsort(sims, descending=True, dim=1)
            for i in range(4):
                cond_refs[i] += [get_patch(j).resize((w // 2, h // 2)).convert("RGB") for j in order[i, :k].tolist()]
            prefix = "" if name == "series" else f"{name}_"
            info[f"{prefix}top_similarity_per_quadrant"] = [round(s, 4) for s in sims.max(dim=1).values[:4].tolist()]
            # Patch indices actually used, for diagnosing color drift (which reference drove a region).
            info[f"{prefix}retrieved_per_quadrant"] = order[:4, :k].tolist()
        return cond_refs, info

    # ---- diffusion + guided super-resolution (upstream: second half of colorize_image) ----

    @torch.no_grad()
    def _generate(self, models: _StyleModels, sketch, cond_refs, resolution, params: ColorizeParams, hint=None):
        hint_mask, hint_color = hint_inputs(sketch, hint)
        generator = torch.Generator(device=DEVICE).manual_seed(params.seed)
        low = models.pipeline(
            cond_input=sketch,
            cond_refs=cond_refs,
            hint_mask=hint_mask,
            hint_color=hint_color,
            num_inference_steps=params.steps,
            generator=generator,
        )[0][0]
        return low

    @torch.no_grad()
    def _super_resolve(self, models: _StyleModels, low: Image.Image, sketch: Image.Image, resolution):
        w, h = resolution
        guide = sketch.resize((int(w * 1.5), int(h * 1.5)))
        vae = models.pipeline.vae
        color = _TO_TENSOR(low.resize(guide.size)).unsqueeze(0).to(DEVICE, dtype=DTYPE)
        bw = _TO_TENSOR(guide).unsqueeze(0).to(DEVICE, dtype=DTYPE)
        h_color, hidden_color = vae._encode(color, return_dict=False, hidden_flag=True)
        _, hidden_bw = vae._encode(bw, return_dict=False, hidden_flag=True)
        hidden = models.gsrp([torch.cat((c, b), dim=1) for c, b in zip(hidden_color, hidden_bw, strict=True)])
        out = vae._decode(h_color.sample(), return_dict=False, hidden_list=hidden)[0]
        out = out.clamp(-1, 1)[0].float()
        arr = ((out * 0.5 + 0.5).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        return Image.fromarray(arr).convert("RGB")

    # ---- public API ----

    @torch.no_grad()
    def index_library(self, library: list[Image.Image]) -> torch.Tensor:
        """CLIP embeddings (CPU, fp32) of every library patch at one canonical resolution.
        CLIP center-crops to 224 px, so the embedding barely depends on the page's
        resolution bucket. Computing it once per Space start instead of once per call
        and resolution saves ~6.7 s per call; only the selected patches are then built
        at page resolution."""
        w, h = LIBRARY_CANONICAL_RES
        embs = []
        for img in library:
            patches = [p.convert("RGB") for p in process_image_ref_varres(process_image(img, w, h), w, h)]
            assert len(patches) == LIBRARY_PATCHES_PER_IMAGE
            embs.append(self._embed(patches).float().cpu())
        return torch.cat(embs)

    def colorize_batch(
        self,
        pages: list[Image.Image],
        references: list[Image.Image],
        params: ColorizeParams,
        library: list[Image.Image] | None = None,
        library_emb: torch.Tensor | None = None,
        chain_references: list[Image.Image] | None = None,
        embedding_cache: dict | None = None,
        skin_references: list[Image.Image] | None = None,
        hints: list[Image.Image | None] | None = None,
    ) -> list[PageResult]:
        """`library_emb`: output of `index_library(library)`; computed here if omitted.
        Callers should compute it once and reuse it across calls.

        `chain_references`: recently colorized pages of the same archive. They get their own
        pool (`params.chain_top_k` per quadrant) so they carry the chapter's palette forward
        without displacing the series references (the anchor against drift).

        `embedding_cache`: reference embeddings by (content hash, resolution); new entries are
        added in place so callers can keep them across calls.

        `skin_references`: colored manga pages with natural bare skin, from any series. Their own
        pool (`params.skin_top_k` per quadrant) gives bare skin a color source when the series
        references show little of it (a cover with clothed characters), without crowding them out.

        With `params.reference_tiles`, the series pool also holds `reference_tiles(references)`,
        appended after the references (patch indices past `5 * len(references)` are tiles).

        `hints`: per page, None or an RGBA color hint (`base.hint_inputs`)."""
        chain_references = chain_references or []
        skin_references = skin_references or []
        if params.style not in self.styles:
            raise ValueError(f"Style {params.style!r} not loaded; available: {list(self.styles)}")
        use_library = bool(library) and params.library_top_k > 0
        if not references and not chain_references and not skin_references and not use_library:
            raise ValueError("Cobra needs colored reference images, or the color library enabled.")
        if params.background_pass and not library:
            raise ValueError("background_pass needs the color library.")
        if params.background_pass and library_emb is None and not use_library:
            library_emb = self.index_library(library)
        if params.reference_tiles and references:
            references = list(references) + reference_tiles(references)
        models = self.styles[params.style]
        index_cache: dict[tuple[str, tuple[int, int]], tuple] = {}
        library_getters: dict[tuple[int, int], Callable[[int], Image.Image]] = {}
        results: list[PageResult] = []
        sync = torch.cuda.synchronize if DEVICE == "cuda" else (lambda: None)
        library_index_seconds = 0.0
        if use_library and library_emb is None:
            t = time.perf_counter()
            library_emb = self.index_library(library)
            library_index_seconds = time.perf_counter() - t

        hints = list(hints) if hints else [None] * len(pages)
        for page, hint in zip(pages, hints, strict=True):
            page = page.convert("RGB")
            timings: dict[str, float] = {}
            fix_random_seeds(params.seed)
            resolution = closest_resolution(page)

            t = time.perf_counter()
            pools = []
            # No series references (archive without color pages): the library alone sets the palette.
            ref_pools = (
                ("series", references, params.top_k),
                ("skin", skin_references, params.skin_top_k),
                ("chain", chain_references, params.chain_top_k),
            )
            for name, refs, k in ref_pools:
                if not refs or k <= 0:
                    continue
                if (name, resolution) not in index_cache:
                    index_cache[name, resolution] = self._reference_index(refs, resolution, embedding_cache)
                    sync()
                    timings["reference_index"] = timings.get("reference_index", 0.0) + time.perf_counter() - t
                    t = time.perf_counter()
                patches, emb = index_cache[name, resolution]
                pools.append((name, patches.__getitem__, emb, k))
            ref_patches = index_cache.get(("series", resolution), ([], None))[0]
            if use_library:
                if library_index_seconds:
                    timings["library_index"], library_index_seconds = library_index_seconds, 0.0
                if resolution not in library_getters:
                    library_getters[resolution] = _library_patch_getter(library, resolution)
                pools.append(("library", library_getters[resolution], library_emb, params.library_top_k))

            t = time.perf_counter()
            sketch = self._sketch(page, params.style, resolution)
            sync()
            timings["line_extraction"] = time.perf_counter() - t

            t = time.perf_counter()
            cond_refs, retrieval_info = self._retrieve(page, pools, resolution)
            sync()
            timings["retrieval"] = time.perf_counter() - t

            t = time.perf_counter()
            low = self._generate(models, sketch, cond_refs, resolution, params, hint)
            if hint is not None:
                retrieval_info["hinted"] = True
            sync()
            timings["diffusion"] = time.perf_counter() - t

            image = low
            if params.super_resolution:
                t = time.perf_counter()
                image = self._super_resolve(models, low, sketch, resolution)
                sync()
                timings["super_resolution"] = time.perf_counter() - t

            background = None
            if params.background_pass:
                t = time.perf_counter()
                bg_getter = library_getters.get(resolution) or _library_patch_getter(library, resolution)
                bg_pool = [("background", bg_getter, library_emb, params.background_top_k)]
                bg_refs, bg_info = self._retrieve(page, bg_pool, resolution)
                retrieval_info.update(bg_info)
                low_bg = self._generate(models, sketch, bg_refs, resolution, params)
                background = (
                    self._super_resolve(models, low_bg, sketch, resolution) if params.super_resolution else low_bg
                )
                sync()
                timings["background_pass"] = time.perf_counter() - t
            timings["page_total"] = sum(timings.values())

            results.append(
                PageResult(
                    image=image,
                    background=background,
                    timings={k: round(v, 3) for k, v in timings.items()},
                    info={
                        "model_resolution": list(resolution),
                        "output_size": list(image.size),
                        "input_size": list(page.size),
                        "reference_patches": len(ref_patches),
                        "chain_patches": len(index_cache.get(("chain", resolution), ([], None))[0]),
                        "skin_patches": len(index_cache.get(("skin", resolution), ([], None))[0]),
                        "library_patches": int(library_emb.shape[0]) if use_library else 0,
                        **retrieval_info,
                    },
                )
            )
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
        return results
