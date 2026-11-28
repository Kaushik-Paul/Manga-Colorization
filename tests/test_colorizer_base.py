from PIL import Image

from main.colorizer.base import TILE_GRID, ColorizeParams, reference_tiles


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
