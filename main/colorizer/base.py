"""Backend-neutral types for colorization.

The batch pipeline and UI should depend only on these, so the model behind them
(Cobra today, possibly another one if Cobra fails the feasibility gates) can be swapped.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Protocol

from PIL import Image


@dataclass(frozen=True)
class ColorizeParams:
    style: str = "shadow"  # "shadow" = grayscale/screentone manga, "line" = clean line art
    steps: int = 10
    top_k: int = 2  # reference patches retrieved per page quadrant (4 quadrants -> 4*top_k refs)
    library_top_k: int = 2  # extra patches per quadrant from the generic color library (0 = off)
    chain_top_k: int = 1  # patches per quadrant from recently colorized pages (only if the caller passes any)
    # Patches per quadrant from the skin references (colored manga pages with natural bare skin; only if
    # the caller passes any). A single cover rarely shows skin, so without them bare skin comes out white.
    skin_top_k: int = 1
    # Also offer half-size crops of each series reference (a 3x3 grid, see `reference_tiles`), so a
    # quadrant can retrieve one character or garment instead of a whole cover. Same patch count per
    # quadrant, so no extra diffusion time; only ~0.1 s of CLIP indexing per tile, once per job.
    reference_tiles: bool = True
    # Second, library-only pass per page for backgrounds; the caller composites it behind the
    # characters of the first pass using a character mask. About doubles GPU time per page.
    background_pass: bool = False
    background_top_k: int = 3  # library patches per quadrant in the background pass
    # Cobra's guided super-resolution (VAE + GSRP, ~1.3 s/page). The `_detail` output keeps only
    # the model's chroma and low-frequency shading, so callers that only use `_detail` skip it.
    super_resolution: bool = True  # upstream behaviour; the app turns it off
    seed: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


TILE_GRID = 3  # tiles per side; 9 per reference


def reference_tiles(images: list[Image.Image], grid: int = TILE_GRID) -> list[Image.Image]:
    """Half-width, half-height crops of each image on a `grid` x `grid` layout (overlapping for
    grid 3), image by image, row by row. Cobra cuts every reference into a few large patches
    (full + 3/4 crops), so a cover with two characters always mixes their colors; these smaller
    crops let a page region retrieve just the character or garment that matches it."""
    tiles = []
    for img in images:
        w, h = img.size
        tw, th = w // 2, h // 2
        for r in range(grid):
            for c in range(grid):
                x, y = c * (w - tw) // (grid - 1), r * (h - th) // (grid - 1)
                tiles.append(img.crop((x, y, x + tw, y + th)))
    return tiles


@dataclass
class PageResult:
    image: Image.Image  # colorized output at the model's output resolution
    background: Image.Image | None = None  # library-only pass, when params.background_pass
    timings: dict[str, float] = field(default_factory=dict)
    info: dict = field(default_factory=dict)


class ColorizationBackend(Protocol):
    name: str

    def colorize_batch(
        self,
        pages: list[Image.Image],
        references: list[Image.Image],
        params: ColorizeParams,
        library: list[Image.Image] | None = None,
    ) -> list[PageResult]:
        """`references`: colored images of this series (characters' colors come from here).
        `library`: optional generic color library (e.g. people-free backgrounds) that adds
        color variety; used only when `params.library_top_k > 0`."""
        ...

    def describe(self) -> dict: ...
