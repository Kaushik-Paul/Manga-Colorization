"""Manga Colorization: Gradio app on a ZeroGPU Space.

Usage:
    Space:  app_file in README.md front matter points here.
    Local:  uv run python main/app.py   (CPU only; slow, for UI work)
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

import gradio as gr  # noqa: E402

from main import auth, probe  # noqa: E402

GPU_CONCURRENCY = "gpu"  # one GPU call at a time, whichever endpoint asks


def gpu_handoff(handoff_id: str, key: str) -> dict:
    """Hidden endpoint the background worker calls on its own Space (see main/gpu.py)."""
    if not auth.verify_internal(key):
        raise gr.Error("Unauthorized.")
    try:
        return gpu.HANDOFF.execute(handoff_id)
    except KeyError as exc:
        raise gr.Error(str(exc)) from exc


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Manga Colorizer") as demo:
        gr.Markdown("## Manga Colorizer\nThe app UI is on its way.")
        with gr.Column(visible=False):
            handoff_id, key, out = gr.Textbox(), gr.Textbox(), gr.JSON()
            run = gr.Button()
        run.click(
            gpu_handoff,
            inputs=[handoff_id, key],
            outputs=out,
            api_name="gpu_handoff",
            concurrency_limit=1,
            concurrency_id=GPU_CONCURRENCY,
        )
        probe.register(GPU_CONCURRENCY)
    return demo


if __name__ == "__main__":
    build_ui().queue(default_concurrency_limit=4).launch(show_api=False, ssr_mode=False)
