import numpy as np
from PIL import Image

from main.colorizer.postprocess import (
    PRESETS,
    guard_cool_colors,
    paper_margin_mask,
    reference_palette,
    restore_original_detail,
)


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


def test_restore_detail_cleans_tinted_white_margins_and_keeps_panel_interior():
    # White outer margin + black panel frame + white-drawn interior skin + 2px line gap.
    src = np.full((120, 120), 255, dtype=np.uint8)
    src[15:105, 15:105] = 0
    src[19:101, 19:101] = 250  # bright white-drawn panel interior
    src[15:19, 59:61] = 255  # 2 px gap in top panel outline
    # Cobra tints the whole page salmon-pink (both margin and interior).
    colored = Image.new("RGB", (120, 120), (255, 210, 200))
    out = np.asarray(restore_original_detail(Image.fromarray(src), colored, PRESETS["subtle"]))
    # Outer margin stays crisp pure white.
    assert tuple(out[5, 5]) == (255, 255, 255)
    assert tuple(out[114, 114]) == (255, 255, 255)
    # Interior stays warm peach/pink (2px gap did not leak).
    interior = out[60, 60]
    assert int(interior[0]) - int(interior[2]) > 25


def test_paper_margin_mask_skips_corner_full_bleed_blob():
    # Full-bleed dark/shaded page with a white limb touching only one corner (~20 % of right & bottom).
    src = np.full((100, 100), 160, dtype=np.uint8)
    src[80:, 80:] = 255
    mask = paper_margin_mask(src)
    assert mask.max() == 0.0


def test_palette_drops_tiny_logo_clusters_and_guards_indigo_blue():
    # Warm cover with a tiny 0.5 % cyan logo in the corner.
    cover = _cover()
    cover.paste((0, 220, 230), (0, 0, 10, 10))  # 100 / 20000 = 0.5 %
    palette = reference_palette([cover])
    assert palette is not None
    # Cyan logo cluster must be dropped (no cool entry left).
    assert (palette[:, 1] > -5).all()
    # Cobalt/indigo blue (high Cb, near-zero Cr) is now caught too, while pink/magenta stays untouched.
    indigo = Image.new("RGB", (60, 60), (95, 105, 195))
    out, frac = guard_cool_colors(indigo, palette, lambda im: np.ones((im.height, im.width)))
    assert frac > 0.9
    cb0, _ = _ycc(indigo)
    cb1, _ = _ycc(out)
    assert cb1[0, 0] < cb0[0, 0] - 10
    pink = Image.new("RGB", (60, 60), (240, 140, 195))
    out_p, frac_p = guard_cool_colors(pink, palette, lambda im: np.ones((im.height, im.width)))
    assert frac_p == 0.0 and out_p is pink
