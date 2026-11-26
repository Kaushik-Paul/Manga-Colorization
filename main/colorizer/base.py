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
    top_k: int = 3  # reference patches retrieved per page quadrant (4 quadrants -> 4*top_k refs)
    seed: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class PageResult:
    image: Image.Image  # colorized output at the model's output resolution
    timings: dict[str, float] = field(default_factory=dict)
    info: dict = field(default_factory=dict)


class ColorizationBackend(Protocol):
    name: str

    def colorize_batch(
        self,
        pages: list[Image.Image],
        references: list[Image.Image],
        params: ColorizeParams,
    ) -> list[PageResult]: ...

    def describe(self) -> dict: ...
