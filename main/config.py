"""Runtime settings, read from environment variables (and `.env` locally)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:  # python-dotenv is a dev convenience; the Space sets real env vars.
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except ImportError:
    pass


def _int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


def _float(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


def _list(name: str, default: str) -> list[str]:
    return [s.strip() for s in os.environ.get(name, default).split(",") if s.strip()]


@dataclass(frozen=True)
class Settings:
    # Model weights
    cobra_repo: str = os.environ.get("COBRA_REPO", "JunhaoZhuang/Cobra")
    # Pin to a commit sha once a run is accepted, so later upstream pushes can't change results.
    cobra_revision: str | None = os.environ.get("COBRA_REVISION") or None
    pixart_repo: str = os.environ.get("PIXART_REPO", "PixArt-alpha/PixArt-XL-2-1024-MS")
    pixart_revision: str | None = os.environ.get("PIXART_REVISION") or None
    # Which Cobra checkpoints to load: "shadow" (grayscale/screentone pages) and/or "line" (pure line art).
    styles: list[str] = field(default_factory=lambda: _list("COBRA_STYLES", "shadow,line"))

    # ZeroGPU call sizing. Effective (actual) GPU seconds are charged; the requested
    # duration only affects queue priority and the hard timeout of a call.
    max_pages_per_call: int = _int("MAX_PAGES_PER_CALL", 4)
    gpu_base_seconds: float = _float("GPU_BASE_SECONDS", 15)
    gpu_seconds_per_page_10_steps: float = _float("GPU_SECONDS_PER_PAGE_10_STEPS", 15)
    gpu_max_duration: int = _int("GPU_MAX_DURATION", 120)

    # Input limits
    max_reference_images: int = _int("MAX_REFERENCE_IMAGES", 64)
    max_image_pixels: int = _int("MAX_IMAGE_PIXELS", 40_000_000)


settings = Settings()
