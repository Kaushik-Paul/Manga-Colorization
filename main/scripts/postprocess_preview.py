"""Compare color-enhance presets on already-colorized pages. CPU only, no model, no quota.

Takes the raw model outputs from a benchmark run plus the original grayscale pages,
and writes one side-by-side JPEG per page (one panel per preset, all using the
original-detail merge) so you can pick a strength by eye.

Usage:
    uv run python -m main.scripts.postprocess_preview \
        --colored output/benchmarks/t2_554383/colored \
        --sources manga_testing/prepared/<slug>/pages \
        --presets off subtle medium
"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw

from main.colorizer.postprocess import PRESETS, restore_original_detail

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
PANEL_HEIGHT = 1200


def _panel(img: Image.Image, label: str) -> Image.Image:
    w = round(img.width * PANEL_HEIGHT / img.height)
    panel = img.resize((w, PANEL_HEIGHT), Image.LANCZOS)
    draw = ImageDraw.Draw(panel)
    draw.rectangle((0, 0, 14 + 9 * len(label), 26), fill="black")
    draw.text((7, 7), label, fill="white")
    return panel


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--colored", type=Path, required=True, help="folder with raw model outputs (<stem>.png)")
    parser.add_argument("--sources", type=Path, required=True, help="folder with the original pages (same stems)")
    parser.add_argument("--presets", nargs="+", default=["off", "subtle", "medium"], choices=sorted(PRESETS))
    parser.add_argument("--out", type=Path, help="default: <colored>/../enhance_preview")
    args = parser.parse_args()

    sources = {p.stem: p for p in args.sources.iterdir() if p.suffix.lower() in IMAGE_EXTS}
    out = args.out or args.colored.parent / "enhance_preview"
    out.mkdir(parents=True, exist_ok=True)
    done = 0
    for raw in sorted(args.colored.glob("*.png")):
        if raw.stem.endswith("_detail") or raw.stem not in sources:
            continue
        colored = Image.open(raw).convert("RGB")
        source = Image.open(sources[raw.stem])
        panels = [_panel(restore_original_detail(source, colored, PRESETS[name]), name) for name in args.presets]
        sheet = Image.new("RGB", (sum(p.width for p in panels) + 8 * (len(panels) - 1), PANEL_HEIGHT), "white")
        x = 0
        for p in panels:
            sheet.paste(p, (x, 0))
            x += p.width + 8
        sheet.save(out / f"{raw.stem}_compare.jpg", quality=90)
        done += 1
    print(f"{done} comparison sheets -> {out}")


if __name__ == "__main__":
    main()
