from PIL import Image

from main.colorizer.base import TILE_GRID, ColorizeParams, hint_inputs, reference_tiles


def test_reference_tiles_cover_the_image_in_order():
    img = Image.new("RGB", (101, 200))
    for x in range(101):
        for y in range(200):
            img.putpixel((x, y), (x, y % 256, 0))
    tiles = reference_tiles([img, img.copy()])
    assert len(tiles) == 2 * TILE_GRID**2
    assert all(t.size == (50, 100) for t in tiles)
    # Row by row: top-left, top-middle, ..., bottom-right; the last one ends at the image's corner.
    origins = [t.getpixel((0, 0))[:2] for t in tiles[: TILE_GRID**2]]
    assert origins == [(x, y) for y in (0, 50, 100) for x in (0, 25, 51)]
    assert tiles[TILE_GRID**2 - 1].getpixel((49, 99))[:2] == (100, 199)


def test_reference_tiles_on_by_default():
    assert ColorizeParams().reference_tiles
    assert reference_tiles([]) == []


def test_hint_inputs_without_hint_is_an_empty_mask_and_the_sketch():
    sketch = Image.new("RGB", (64, 48), "white")
    mask, color = hint_inputs(sketch, None)
    assert mask.size == (8, 6) and mask.getextrema() == ((0, 0), (0, 0), (0, 0))
    assert color is sketch


def test_hint_inputs_paints_hinted_squares_and_marks_latent_cells():
    sketch = Image.new("RGB", (64, 48), "white")
    hint = Image.new("RGBA", (32, 24), (0, 0, 0, 0))  # half size: scaled to the sketch
    hint.paste((230, 180, 150, 255), (0, 0, 8, 8))  # top-left 16x16 at full size
    mask, color = hint_inputs(sketch, hint)
    assert color.size == sketch.size and mask.size == (8, 6)
    assert color.getpixel((5, 5)) == (230, 180, 150)
    assert color.getpixel((40, 40)) == (255, 255, 255)
    m = [mask.getpixel((x, y))[0] for y in range(6) for x in range(8)]
    assert sum(v == 255 for v in m) == 4  # the 2x2 latent cells under the square
    assert mask.getpixel((0, 0)) == (255, 255, 255) and mask.getpixel((2, 0)) == (0, 0, 0)
