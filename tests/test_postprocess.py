import numpy as np
from PIL import Image

from main.colorizer.postprocess import (
    BOOTSTRAP_COOL_MIN_SHARE,
    PRESETS,
    guard_cool_colors,
    guard_hinted_skin,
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


def test_restore_detail_protects_hinted_skin_from_open_panel_margin_leak():
    # White page with an open panel border so paper_margin_mask floods into white-drawn bare skin.
    src = np.full((120, 120), 255, dtype=np.uint8)
    src[15:105, 15:19] = 0
    src[15:19, 15:105] = 0
    colored = Image.new("RGB", (120, 120), (248, 212, 185))
    # Without protect_hint, the open interior is erased to pure white.
    unprotected = np.asarray(restore_original_detail(Image.fromarray(src), colored, PRESETS["subtle"]))
    assert tuple(unprotected[60, 60]) == (255, 255, 255)
    # With protect_hint covering the bare body inside the panel, the skin stays warm peach while the margin stays white.
    hint = Image.new("RGBA", (120, 120), (0, 0, 0, 0))
    hint.paste((240, 200, 175, 255), (40, 40, 90, 90))
    protected = np.asarray(
        restore_original_detail(Image.fromarray(src), colored, PRESETS["subtle"], protect_hint=hint)
    )
    assert tuple(protected[5, 5]) == (255, 255, 255)
    px = protected[60, 60]
    assert int(px[0]) - int(px[2]) > 30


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


def test_bootstrap_cool_min_share_drops_stray_cyan_and_guard_pulls_all_the_way():
    # Warm page with a 3 % stray cyan streak (kept on real covers at 0.02, dropped at 0.05 for 0-cover bootstrap).
    page = _cover()
    page.paste((140, 225, 225), (0, 0, 20, 30))  # 600 / 20000 = 3 %
    real_pal = reference_palette([page])
    boot_pal = reference_palette([page], cool_min_share=BOOTSTRAP_COOL_MIN_SHARE)
    assert real_pal is not None and boot_pal is not None
    assert (real_pal[:, 1] < -5).any()
    assert (boot_pal[:, 1] > -2).all()

    # Strong cyan outlier is pulled all the way to the nearest warm cluster so `_enhance` won't re-amplify cyan.
    cyan = Image.new("RGB", (60, 60), (120, 220, 230))
    guarded, _ = guard_cool_colors(cyan, boot_pal, lambda im: np.ones((im.height, im.width)))
    enhanced = restore_original_detail(Image.new("L", (60, 60), 200), guarded, PRESETS["subtle"])
    _, cr1 = _ycc(enhanced)
    assert cr1.mean() > 0


def test_guard_cool_colors_full_pull_at_mid_character_confidence():
    palette = reference_palette([_cover()])
    cyan = Image.new("RGB", (60, 60), (120, 220, 230))
    # Mid-confidence character (0.55, like 4e07d1 p148) gets full pull; background (0.10) stays put.
    mid, frac_mid = guard_cool_colors(cyan, palette, lambda im: np.full((im.height, im.width), 0.55, np.float32))
    bg, frac_bg = guard_cool_colors(cyan, palette, lambda im: np.full((im.height, im.width), 0.10, np.float32))
    assert frac_mid > 0.9 and _ycc(mid)[1].mean() > 0
    assert frac_bg == 0.0 and np.array_equal(np.asarray(bg), np.asarray(cyan))


def test_guard_hinted_skin_fixes_cool_patch_inside_warm_hint_only():
    # Sky-blue patch on left half (hinted warm skin) and blue dress on right half (unhinted).
    page = Image.new("RGB", (100, 100), (110, 140, 200))
    hint = Image.new("RGBA", (100, 100), (0, 0, 0, 0))
    hint.paste((240, 195, 165, 255), (0, 0, 50, 100))  # warm skin hint on left half
    hint.paste((120, 122, 118, 255), (50, 0, 75, 100))  # neutral pubic-hair hint: must not trigger
    out, frac = guard_hinted_skin(page, hint)
    assert frac > 0.4
    cb, cr = _ycc(out)
    assert cb[50, 25] < -8 and cr[50, 25] > 10  # hinted bare skin pulled to warm peach
    assert cb[50, 62] > 15 and cb[50, 88] > 15  # neutral hint and unhinted blue dress untouched
    # Already-warm bare skin is untouched.
    warm = Image.new("RGB", (100, 100), (242, 198, 170))
    out_w, frac_w = guard_hinted_skin(warm, hint)
    assert frac_w == 0.0 and np.array_equal(np.asarray(out_w), np.asarray(warm))


def test_restore_detail_preserves_hue_on_white_drawn_skin_and_fluids():
    # White-drawn bare skin (src=255) colored warm peach (252, 224, 186 -> Y=228, Cb=-21, Cr=+17)
    # previously clipped R at 255 and rotated ~15 deg into lemon-yellow (Cr/(-Cb) ~ 0.30).
    src = Image.new("L", (40, 40), 255)
    colored = Image.new("RGB", (40, 40), (252, 224, 186))
    cb0, cr0 = _ycc(colored)
    out = restore_original_detail(src, colored, PRESETS["subtle"], clean_margins=False)
    cb1, cr1 = _ycc(out)
    h0 = float(np.degrees(np.arctan2(cr0[20, 20], cb0[20, 20])))
    h1 = float(np.degrees(np.arctan2(cr1[20, 20], cb1[20, 20])))
    assert abs(h1 - h0) < 2.0  # hue preserved instead of rotating into yellow
    assert cr1[20, 20] > 0.65 * (-cb1[20, 20])  # stays warm peach, not lemon-yellow
    # Bright white fluid (model Y=246, mild warm cast) stays clean near-white instead of neon yellow.
    fluid = Image.new("RGB", (40, 40), (255, 245, 218))
    out_f = restore_original_detail(src, fluid, PRESETS["subtle"], clean_margins=False)
    cb_f, cr_f = _ycc(out_f)
    assert float(np.hypot(cb_f[20, 20], cr_f[20, 20])) < 14.0


def test_yellow_green_guard_fixes_chartreuse_skin_and_keeps_golden_blonde():
    palette = reference_palette([_cover()])
    # Neon yellow-green hand (e.g. 4e07d1 p73: RGB ~(232, 238, 175) -> Cb=-27, Cr=+2) moves to warm peach.
    chartreuse = Image.new("RGB", (60, 60), (232, 238, 175))
    out, frac = guard_cool_colors(chartreuse, palette, lambda im: np.ones((im.height, im.width)))
    assert frac > 0.9
    _, cr1 = _ycc(out)
    assert cr1[30, 30] > 12.0

    # Golden blonde hair (09f31d p13: RGB ~(250, 230, 145) -> Cb=-38, Cr=+13) stays untouched.
    blonde = Image.new("RGB", (60, 60), (250, 230, 145))
    out_b, frac_b = guard_cool_colors(blonde, palette, lambda im: np.ones((im.height, im.width)))
    assert frac_b == 0.0 and out_b is blonde

    # Inside a warm skin hint, neon yellow-green is pulled to warm peach while healthy tan skin stays put.
    hint = Image.new("RGBA", (60, 60), (240, 195, 165, 255))
    out_h, frac_h = guard_hinted_skin(chartreuse, hint)
    assert frac_h > 0.9 and _ycc(out_h)[1][30, 30] > 12.0
    tan = Image.new("RGB", (60, 60), (240, 210, 165))
    out_t, frac_t = guard_hinted_skin(tan, hint)
    assert frac_t == 0.0 and np.array_equal(np.asarray(out_t), np.asarray(tan))
