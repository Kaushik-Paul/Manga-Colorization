"""Turn ZIP/CBZ archives into benchmark folders: pages/ (grayscale pages) and refs/ (pages
that are already in color, e.g. covers). Lightweight: reads the archives and computes
256-px thumbnails. No model runs here.

Usage:
    uv run python -m main.scripts.prepare_test_set manga_testing/*.zip manga_testing/*.cbz
    -> manga_testing/prepared/<archive-stem>/{pages,refs}/
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from main.archive import ArchiveError, read_pages
from main.references import color_fraction


def slug(name: str, limit: int = 40) -> str:
    stem = re.sub(r"\.(cbz|zip)$", "", name, flags=re.I)
    stem = re.sub(r"\.(cbz|zip)$", "", stem, flags=re.I)
    return re.sub(r"[^A-Za-z0-9]+", "_", stem).strip("_")[:limit]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("archives", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, default=Path("manga_testing/prepared"))
    parser.add_argument("--threshold", type=float, default=0.02, help="color-pixel fraction to count as a color page")
    args = parser.parse_args()

    for archive in args.archives:
        try:
            pages = read_pages(archive)
        except ArchiveError as exc:
            print(f"SKIP {archive.name}: {exc}")
            continue
        dest = args.out / slug(archive.name)
        (dest / "pages").mkdir(parents=True, exist_ok=True)
        (dest / "refs").mkdir(parents=True, exist_ok=True)
        manifest = []
        for page in pages:
            frac = color_fraction(page.open())
            is_color = frac >= args.threshold
            folder = "refs" if is_color else "pages"
            out_name = f"{page.index:03d}{page.ext}"
            (dest / folder / out_name).write_bytes(page.data)
            manifest.append(
                {"index": page.index, "source": page.name, "color_fraction": round(frac, 4), "is_color": is_color}
            )
        (dest / "manifest.json").write_text(json.dumps(manifest, indent=2))
        colored = [m["index"] for m in manifest if m["is_color"]]
        print(f"{dest.name}: {len(pages)} pages, color pages -> refs: {colored or 'NONE'}")


if __name__ == "__main__":
    main()
