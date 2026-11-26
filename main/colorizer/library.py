"""Generic color library: people-free, colored scene images that give Cobra more
background color variety than a series' own references (often just one cover).

Layout: main/colorizer/assets/library/<set name>/*.jpg (e.g. `scenes/`). Images are
generated once with FLUX.2 [klein] 4B (Apache-2.0; prompts, seeds and model revision in
library.json) and committed. Loaded once at startup, so GPU calls only pass set names.
"""

from __future__ import annotations

import logging
from pathlib import Path

from PIL import Image

LIBRARY_DIR = Path(__file__).resolve().parent / "assets" / "library"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
log = logging.getLogger(__name__)


def load_library(root: Path = LIBRARY_DIR) -> dict[str, list[Image.Image]]:
    sets: dict[str, list[Image.Image]] = {}
    if not root.is_dir():
        return sets
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        images = []
        for f in sorted(folder.iterdir()):
            if f.suffix.lower() in IMAGE_EXTS:
                with Image.open(f) as img:
                    rgb = img.convert("RGB")
                rgb.info["library_name"] = f"{folder.name}/{f.stem}"
                images.append(rgb)
        if images:
            sets[folder.name] = images
    log.info("color library: %s", {k: len(v) for k, v in sets.items()} or "empty")
    return sets
