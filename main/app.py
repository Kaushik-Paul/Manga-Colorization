"""Manga Colorizer: Gradio app on a ZeroGPU Space (entry point).

Upload ZIP/CBZ archives, get them back colored under the exact same name. Jobs run in a
background worker and live in storage (GCS), so closing the tab, opening another one or a
Space restart never loses progress. The page is password protected (APP_PASSWORD secret);
a signed session token is remembered in the browser's localStorage.

This module builds the backend (storage, job store, quota, worker), registers the hidden
internal APIs and hands everything to the frontend in `main/ui/`.

Usage:
    Space:  app_file in the Space header (SPACE_METADATA in main/scripts/deploy_space.py) points here.
    Local:  uv run python -m main.scripts.ui_dev   (fake GPU, local storage: UI work only)
"""

from __future__ import annotations

import sys
from pathlib import Path

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import logging  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%H:%M:%S")
for _lib in ("httpx", "httpcore", "PIL", "transformers", "torch", "gradio", "urllib3", "google"):
    logging.getLogger(_lib).setLevel(logging.WARNING)

import main.gpu as gpu  # noqa: E402,I001  (imports `spaces` before torch, loads the model)

import os  # noqa: E402

import gradio as gr  # noqa: E402

from main import auth, probe, ui  # noqa: E402
from main import storage as storage_mod  # noqa: E402
from main.colorizer.segment import character_mask  # noqa: E402
from main.colorizer.skin_hints import get_skin_hinter  # noqa: E402
from main.config import settings  # noqa: E402
from main.gpu_client import DirectGpuClient, SpaceGpuClient  # noqa: E402
from main.jobs import Budget, JobStore, Worker  # noqa: E402
from main.quota import HubQuota  # noqa: E402

log = logging.getLogger("app")

GPU_CONCURRENCY = "gpu"  # one GPU call at a time, whichever endpoint asks


def _gpu_client():
    space_id, token = os.environ.get("SPACE_ID"), os.environ.get("HF_TOKEN")
    if space_id and token:
        return SpaceGpuClient(space_id, token)
    log.warning("SPACE_ID/HF_TOKEN not set: GPU calls run in-process (local development only)")
    return DirectGpuClient()


STORAGE = storage_mod.from_settings()
STORE = JobStore(STORAGE)
STORE.load()
BUDGET = Budget(STORAGE, settings.daily_gpu_budget_minutes * 60)  # fallback when the Hub can't be read
QUOTA_RESERVE_S = settings.gpu_quota_reserve_minutes * 60
QUOTA = HubQuota(os.environ.get("HF_TOKEN"), QUOTA_RESERVE_S, fallback=BUDGET)  # real ZeroGPU quota

CALL_TIMES = ui.CallTimes()  # GPU call times for the job cards' ETA
WORKER = Worker(
    STORE,
    _gpu_client(),
    Path(settings.work_dir),
    chunk_size=settings.max_pages_per_call,
    on_progress=CALL_TIMES.record,
    budget=QUOTA,
    call_base_seconds=settings.gpu_base_seconds,
    call_page_seconds=3.5,
    character_mask=character_mask,
    skin_hinter=get_skin_hinter(),
)
WORKER.start()
SERVICES = ui.Services(STORAGE, STORE, WORKER, QUOTA, QUOTA_RESERVE_S, CALL_TIMES)


def gpu_handoff(handoff_id: str, key: str) -> dict:
    """Hidden endpoint the background worker calls on its own Space (see main/gpu.py)."""
    if not auth.verify_internal(key):
        raise gr.Error("Unauthorized.")
    try:
        return gpu.HANDOFF.execute(handoff_id)
    except KeyError as exc:
        raise gr.Error(str(exc)) from exc


def _register_internal_apis() -> None:
    """Hidden, key-protected endpoints: the worker's GPU handoff and the benchmark probe."""
    with gr.Column(visible=False):
        handoff_id, key, handoff_out = gr.Textbox(), gr.Textbox(), gr.JSON()
        handoff_btn = gr.Button()
    handoff_btn.click(
        gpu_handoff,
        inputs=[handoff_id, key],
        outputs=handoff_out,
        api_name="gpu_handoff",
        concurrency_limit=1,
        concurrency_id=GPU_CONCURRENCY,
    )
    probe.register(GPU_CONCURRENCY)


def build_ui() -> gr.Blocks:
    return ui.build_ui(SERVICES, register_apis=_register_internal_apis)


if __name__ == "__main__":
    build_ui().queue(default_concurrency_limit=4).launch(
        show_api=False,
        ssr_mode=False,
        max_file_size=f"{settings.max_upload_mb}mb",
        blocked_paths=[settings.work_dir],
    )
