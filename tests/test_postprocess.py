import numpy as np
from PIL import Image

from main.colorizer.postprocess import guard_cool_colors, reference_palette


def _ycc(img):
    a = np.asarray(img.convert("YCbCr"), dtype=np.float32)
    return a[..., 1] - 128, a[..., 2] - 128


def _cover():
    """Peach skin on one half, dark red on the other: no cool colors."""
    img = Image.new("RGB", (200, 100), (240, 190, 160))
    img.paste((150, 40, 50), (100, 0, 200, 100))
    return img


def test_palette_finds_reference_colors():
    palette = reference_palette([_cover()])
    assert palette is not None
    for rgb in [(240, 190, 160), (150, 40, 50)]:
        cb, cr = _ycc(Image.new("RGB", (1, 1), rgb))
        assert np.hypot(palette[:, 0] - cb[0, 0], palette[:, 1] - cr[0, 0]).min() < 2


def test_palette_none_without_color():
    assert reference_palette([Image.new("RGB", (64, 64), (128, 128, 128))]) is None
    assert reference_palette([]) is None


def test_cyan_on_character_moves_toward_palette():
    palette = reference_palette([_cover()])
    page = Image.new("RGB", (60, 60), (120, 220, 230))  # cyan skin
    out, frac = guard_cool_colors(page, palette, lambda im: np.ones((im.height, im.width)))
    cb0, cr0 = _ycc(page)
    cb1, cr1 = _ycc(out)
    d = lambda cb, cr: np.hypot(palette[:, 0] - cb[0, 0], palette[:, 1] - cr[0, 0]).min()  # noqa: E731
    assert frac > 0.9
    assert d(cb1, cr1) < 10 < d(cb0, cr0)


def test_background_and_warm_colors_unchanged():
    palette = reference_palette([_cover()])
    cyan = Image.new("RGB", (60, 60), (120, 220, 230))
    out, frac = guard_cool_colors(cyan, palette, lambda im: np.zeros((im.height, im.width)))  # no character
    assert frac == 0 and np.array_equal(np.asarray(out), np.asarray(cyan))

    calls = []
    orange = Image.new("RGB", (60, 60), (250, 160, 20))  # warm, not in the palette
    out, frac = guard_cool_colors(orange, palette, lambda im: calls.append(1) or np.ones((im.height, im.width)))
    assert frac == 0 and out is orange
    assert not calls  # no outliers: the character mask is never computed


def test_no_palette_no_change():
    page = Image.new("RGB", (10, 10), (120, 220, 230))
    assert guard_cool_colors(page, None, lambda im: 1 / 0) == (page, 0.0)
