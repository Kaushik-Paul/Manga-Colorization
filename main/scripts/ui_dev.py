"""Run the app UI locally with a fake GPU: no model, no GPU, no cloud (CPU tint only).

Jobs go to output/ui_dev/storage instead of the bucket, and "colorizing" maps gray levels
to a warm palette with a short delay so progress, previews and downloads can be checked.

Usage:
    uv run python -m main.scripts.ui_dev            # http://127.0.0.1:7861, password "dev"
"""

from __future__ import annotations

import os
import sys
import time
import types

# Must happen before main.config is imported (it loads .env without overriding set vars).
os.environ["APP_PASSWORD"] = os.environ.get("UI_DEV_PASSWORD", "dev")
os.environ["GCP_SERVICE_ACCOUNT_BASE64"] = ""
os.environ["GCP_BUCKET_NAME"] = ""
os.environ["LOCAL_STORAGE_DIR"] = "output/ui_dev/storage"
os.environ["WORK_DIR"] = "output/ui_dev/work"
os.environ.pop("SPACE_ID", None)

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from main.jobs import GpuResult  # noqa: E402


def _tint(page: Image.Image) -> Image.Image:
    g = np.asarray(page.convert("L"), dtype=np.float32) / 255.0
    lo, hi = np.array([40, 30, 90], np.float32), np.array([255, 226, 196], np.float32)
    rgb = lo + (hi - lo) * g[..., None]
    return Image.fromarray(rgb.clip(0, 255).astype(np.uint8))


class FakeGpu:
    def colorize(self, pages, references, chain, options, skin=(), hints=None):
        time.sleep(0.8 * len(pages))
        return GpuResult(images=[_tint(p) for p in pages], gpu_seconds=0.6 * len(pages))


fake = types.ModuleType("main.gpu")
fake.HANDOFF = None
fake.BACKEND = None
fake.LIBRARY = {"scenes": [], "people": []}
fake.DEFAULT_LIBRARY_TOP_K = 2
fake.DEFAULT_SUPER_RESOLUTION = False
fake.SERIES_SAFE_SETS = ("scenes",)
fake._gpu_duration = lambda *a, **k: 0
fake.run_batch = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no GPU in ui_dev"))
sys.modules["main.gpu"] = fake

import main.gpu_client as gpu_client  # noqa: E402

gpu_client.DirectGpuClient = FakeGpu

from main import app  # noqa: E402

if __name__ == "__main__":
    print(f"Password: {os.environ['APP_PASSWORD']}")
    app.build_ui().queue(default_concurrency_limit=4).launch(
        server_port=int(os.environ.get("UI_DEV_PORT", 7861)), show_api=False, ssr_mode=False
    )
