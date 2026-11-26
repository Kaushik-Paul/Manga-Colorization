"""Compare benchmark runs on the same pages: side-by-side sheets + color-variety metrics.

CPU only, no model. For each page present in every run, writes one JPEG with a panel per
run (the `_detail` output when present), and prints per-run metrics computed over
colored pixels:
  distinct_hues  hue bins (of 24) holding at least 3% of colored pixels; higher = more variety
  hue_entropy    Shannon entropy of the hue histogram in bits (max log2(24) = 4.58)
  mean_chroma    average color strength over the whole page

Usage:
    uv run python -m main.scripts.compare_runs output/benchmarks/run_a output/benchmarks/run_b \
        --out output/benchmarks/compare_ab
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HUE_BINS = 24
COLORED_CHROMA = 10.0  # YCbCr chroma above which a pixel counts as colored
PANEL_HEIGHT = 1100
DEBUG_SUFFIXES = ("_mask", "_charpass")  # two-pass debug outputs, not final pages


def variety(img: Image.Image) -> dict:
    small = img.convert("RGB")
    small.thumbnail((512, 512))
    ycc = np.asarray(small.convert("YCbCr"), dtype=np.float32)
    cb, cr = ycc[..., 1] - 128.0, ycc[..., 2] - 128.0
    chroma = np.hypot(cb, cr)
    hsv = np.asarray(small.convert("HSV"), dtype=np.float32)
    hue = hsv[..., 0][chroma > COLORED_CHROMA]
    out = {"mean_chroma": float(chroma.mean()), "colored_fraction": float((chroma > COLORED_CHROMA).mean())}
    if hue.size == 0:
        return out | {"distinct_hues": 0, "hue_entropy": 0.0}
    hist = np.bincount((hue * HUE_BINS / 256).astype(int).clip(0, HUE_BINS - 1), minlength=HUE_BINS)
    p = hist / hist.sum()
    nz = p[p > 0]
    return out | {"distinct_hues": int((p >= 0.03).sum()), "hue_entropy": float(-(nz * np.log2(nz)).sum())}


def outputs(run: Path) -> dict[str, Path]:
    colored = run / "colored"
    found: dict[str, Path] = {}
    for f in sorted(colored.glob("*.png")):
        if f.stem.endswith(DEBUG_SUFFIXES):
            continue
        stem = f.stem.removesuffix("_detail")
        if f.stem.endswith("_detail") or stem not in found:
            found[stem] = f
    return found


def panel(img: Image.Image, label: str) -> Image.Image:
    w = round(img.width * PANEL_HEIGHT / img.height)
    out = img.convert("RGB").resize((w, PANEL_HEIGHT), Image.LANCZOS)
    draw = ImageDraw.Draw(out)
    draw.rectangle((0, 0, 14 + 7 * len(label), 26), fill="black")
    draw.text((7, 7), label, fill="white")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, help="where to write sheets (default: no sheets, metrics only)")
    args = parser.parse_args()

    per_run = {run: outputs(run) for run in args.runs}
    metrics = {}
    for run, files in per_run.items():
        rows = [variety(Image.open(f)) for f in files.values()]
        metrics[run.name] = {k: round(float(np.mean([r[k] for r in rows])), 2) for k in rows[0]} if rows else {}
        metrics[run.name]["pages"] = len(rows)
    print(json.dumps(metrics, indent=2))

    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        common = set.intersection(*(set(f) for f in per_run.values()))
        for stem in sorted(common):
            panels = [panel(Image.open(per_run[run][stem]), run.name) for run in args.runs]
            sheet = Image.new("RGB", (sum(p.width for p in panels) + 8 * (len(panels) - 1), PANEL_HEIGHT), "white")
            x = 0
            for p in panels:
                sheet.paste(p, (x, 0))
                x += p.width + 8
            sheet.save(args.out / f"{stem}_compare.jpg", quality=88)
        (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2))
        print(f"{len(common)} sheets -> {args.out}")


if __name__ == "__main__":
    main()
