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
    # Each call is charged ~1.5-2.7 s beyond the function's own time, plus per-call setup inside it.
    # Measured 2026-11-27 (same 16 pages, quota drop on the Hub): charged 5.5 s/page at 1 page per
    # call, 3.2-3.6 at 4, 3.1-3.6 at 8, 2.9 at 16 (~10 % less than 4). A restart loses at most one call.
    max_pages_per_call: int = _int("MAX_PAGES_PER_CALL", 16)
    # Measured (2026-11-26, 10 steps): ~2.9 s/page without guided SR, ~4.4 s with it, plus ~0.35 s
    # per reference image to embed. Defaults keep ~1.5-2x headroom; a call that overruns is killed.
    gpu_base_seconds: float = _float("GPU_BASE_SECONDS", 10)
    gpu_seconds_per_page_10_steps: float = _float("GPU_SECONDS_PER_PAGE_10_STEPS", 6)
    gpu_seconds_per_reference: float = _float("GPU_SECONDS_PER_REFERENCE", 0.75)
    gpu_max_duration: int = _int("GPU_MAX_DURATION", 120)

    # Storage: GCS when credentials are set (Space secrets), else a local folder for development.
    gcp_credentials_b64: str = field(
        default_factory=lambda: os.environ.get("GCP_SERVICE_ACCOUNT_BASE64", ""), repr=False
    )
    gcp_bucket: str = os.environ.get("GCP_BUCKET_NAME", "")
    storage_prefix: str = os.environ.get("STORAGE_PREFIX", "colorization")
    local_storage: str = os.environ.get("LOCAL_STORAGE_DIR", "output/storage")

    # Jobs
    # Fallback guard (rolling 24 h of our own measured use) for when the Hub's quota numbers
    # can't be read; normally the real quota from main/quota.py decides.
    daily_gpu_budget_minutes: float = _float("DAILY_GPU_BUDGET_MINUTES", 36)  # ZeroGPU PRO quota is 40
    # Never let jobs take the real quota below this: past zero ZeroGPU may bill prepaid credits.
    gpu_quota_reserve_minutes: float = _float("GPU_QUOTA_RESERVE_MINUTES", 3)
    # Keep the daily quota reset at this local time (main/quota_anchor.py): a tiny GPU call right
    # after each refill starts the next 24 h clock. "" or "off" disables it.
    quota_anchor_time: str = os.environ.get("QUOTA_ANCHOR_TIME", "00:30")
    quota_anchor_tz: str = os.environ.get("QUOTA_ANCHOR_TZ", "Asia/Kolkata")
    # A reset that drifted further than this past the anchor time isn't pinged, so the next
    # anchor time moves it back exactly.
    quota_anchor_tolerance_minutes: float = _float("QUOTA_ANCHOR_TOLERANCE_MINUTES", 60)
    work_dir: str = os.environ.get("WORK_DIR", "/tmp/manga-colorizer")
    max_upload_mb: int = _int("MAX_UPLOAD_MB", 1024)

    # Input limits
    max_reference_images: int = _int("MAX_REFERENCE_IMAGES", 64)
    max_image_pixels: int = _int("MAX_IMAGE_PIXELS", 40_000_000)

    # Optional Colab GPU fallback (main/colab.py): off by default (exact ZeroGPU-only behavior).
    colab_fallback: bool = os.environ.get("COLAB_FALLBACK", "off").lower() in {"1", "true", "on", "yes"}
    colab_gpu: str = os.environ.get("COLAB_GPU", "T4")
    colab_idle_stop_seconds: int = _int("COLAB_IDLE_STOP_SECONDS", 300)


settings = Settings()
