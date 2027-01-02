"""Clothes drift fix: cover garments, characters and page regions (no models)."""

import numpy as np

from main.colorizer import clothes as C

HEAD = (150, 40, 250, 140, "head", 0.9)


def _layout(size=400, tone=150.0):
    """A head (face drawn at 240) with a garment below it, outlined in line art, on white."""
    gray = np.full((size, size), 255, np.float32)
    labels = np.zeros((size, size), np.uint8)
    gray[40:140, 150:250], labels[40:140, 150:250] = 240, C.SEG_FACE
    gray[140:380, 120:280], labels[140:380, 120:280] = tone, C.SEG_CLOTHES
    gray[140:380, 118:120] = gray[140:380, 280:282] = gray[380:382, 118:282] = 0  # outline
    return gray, labels


def _ycc(gray, region, cb, cr):
    ycc = np.stack([gray, np.full_like(gray, 128), np.full_like(gray, 128)], -1)
    ycc[region, 1], ycc[region, 2] = 128 + cb, 128 + cr
    return ycc


def test_cover_garments_split_an_outfit_and_only_colored_ones_anchor():
    gray, labels = _layout()
    ycc = _ycc(gray, labels == C.SEG_CLOTHES, 0, 0)  # a white top ...
    ycc[260:380, 120:280, 0] = 100
    ycc[260:380, 120:280, 1:] = 128 + np.array([15, -11])  # ... over blue jeans
    (garments,) = C.cover_garments(labels, ycc, [HEAD])
    assert len(garments) == 2
    jeans = next(g for g in garments if g.anchor)
    assert jeans.chroma == (15.0, -11.0) and jeans.lo <= 100 <= jeans.hi
    assert not next(g for g in garments if not g.anchor).anchor  # white: claims its tones, no color


def test_page_fixes_recolor_a_drifted_garment_and_leave_a_right_one():
    gray, labels = _layout()
    cover = C.cover_garments(labels, _ycc(gray, labels == C.SEG_CLOTHES, 1, 42), [HEAD])[0]  # pink dress
    dress = labels == C.SEG_CLOTHES
    (region, profile), = C.page_fixes(labels, gray, _ycc(gray, dress, -15, 17), [(HEAD, 0)], {0: cover})  # tan
    assert region[dress].mean() > 0.95 and not region[~dress].any()
    assert np.allclose(np.nanmean(profile, 0), (1, 42))
    assert C.page_fixes(labels, gray, _ycc(gray, dress, 3, 40), [(HEAD, 0)], {0: cover}) == []  # already pink
    assert C.page_fixes(labels, gray, _ycc(gray, dress, -15, 17), [(HEAD, -1)], {0: cover}) == []  # unknown head


def test_page_fixes_skip_garments_drawn_in_the_skin_tone_and_small_ones():
    gray, labels = _layout(tone=225)  # face at 240: AnimeSeg's clothes may be skin
    cover = C.cover_garments(labels, _ycc(gray, labels == C.SEG_CLOTHES, 1, 42), [HEAD])[0]
    assert C.page_fixes(labels, gray, _ycc(gray, labels == C.SEG_CLOTHES, -15, 17), [(HEAD, 0)], {0: cover}) == []
    gray, labels = _layout()
    cover = C.cover_garments(labels, _ycc(gray, labels == C.SEG_CLOTHES, 1, 42), [HEAD])[0]
    labels[150:380] = 0  # only a sliver of clothes left (foam, a sleeve)
    assert C.page_fixes(labels, gray, _ycc(gray, labels == C.SEG_CLOTHES, -15, 17), [(HEAD, 0)], {0: cover}) == []


def test_page_fixes_take_whole_pieces_or_none():
    gray, labels = _layout()
    cover = C.cover_garments(labels, _ycc(gray, labels == C.SEG_CLOTHES, 1, 42), [HEAD])[0]
    labels[260:380, 120:280] = 0  # AnimeSeg labels only the top half of the dress: the rest joins by tone
    dress = gray == 150
    (region, _), = C.page_fixes(labels, gray, _ycc(gray, dress, -15, 17), [(HEAD, 0)], {0: cover})
    assert region[dress].mean() > 0.95
    gray[140:380, 280:282] = 150  # the outline opens into a same-tone wall 4x the garment's size
    gray[:, 282:], labels[140:260, 282:] = 150, 0
    assert C.page_fixes(labels, gray, _ycc(gray, dress, -15, 17), [(HEAD, 0)], {0: cover}) == []


def test_panel_cut_stops_at_gutters_beside_the_head():
    gray = np.full((300, 300), 180, np.float32)
    gray[:, 100:110] = 255  # gutter ...
    gray[:, 98:100] = gray[:, 110:112] = 0  # ... between two panel borders
    area = np.ones((300, 300), bool)
    cut = C.panel_cut(gray, (150, 20, 200, 70), area)
    assert not cut[:, :100].any() and cut[:, 120:].all()
    assert C.panel_cut(np.full((300, 300), 255, np.float32), (150, 20, 200, 70), area).all()  # a white wall


def test_group_covers_and_characters():
    a, b = np.eye(4)[0], np.eye(4)[1]
    group = C.group_covers(np.stack([a, a + 0.1 * b, b]))
    assert group == [0, 0, 2]
    # Two similar heads on the SAME cover page (overlapping night-lit faces) stay separate characters.
    assert C.group_covers(np.stack([a, a + 0.1 * b, b]), ref_pages=[0, 0, 1]) == [0, 1, 2]
    assert C.group_covers(np.stack([a, a + 0.1 * b, b]), ref_pages=[0, 1, 1]) == [0, 0, 2]
    # Multiple thumbnails of the same character on a second promo page (978031 p81) all merge into
    # the primary cover head when both cross-page and same-page similarities >= MERGE, while two
    # dissimilar heads on the same page stay blocked from transitive merging.
    assert C.group_covers(np.stack([a, a + 0.1 * b, a - 0.1 * b]), ref_pages=[0, 1, 1]) == [0, 0, 0]
    x = np.array([1.0, 0.0, 0.0, 0.0], np.float32)
    y = np.array([0.5, np.sqrt(0.75), 0.0, 0.0], np.float32)
    mid = (x + y) / np.linalg.norm(x + y)  # mid @ x == mid @ y == 0.866 >= 0.75, x @ y == 0.5 < 0.75
    assert C.group_covers(np.stack([mid, x, y]), ref_pages=[0, 1, 1]) == [0, 0, 2]
    rng = np.random.default_rng(0)
    feats = np.vstack([a + 0.05 * rng.standard_normal((8, 4)), b + 0.05 * rng.standard_normal((8, 4))])
    tones = [40.0] * 7 + [200.0] + [100.0] * 8  # one of her heads has blond hair: someone else
    chars = C.characters(feats, list(range(16)), np.stack([a, a, b]), group, tones)
    assert list(chars[:7]) == [0] * 7 and chars[7] == -1 and (chars[8:] == 2).all()
    # a lone cover character that claims nearly every head isn't told apart from the rest
    alone = C.characters(feats[:7], list(range(7)), np.stack([a]), [0], tones[:7])
    assert (alone == -1).all()


def test_characters_single_cover_splits_cast_by_grayscale_clustering():
    # Single cover character `a` plus a second recurring character `b` not on the cover (e.g.
    # aab768 Tenchou + man in glasses): 2-means grayscale clustering separates `a` from `b`
    # cleanly instead of assigning 90%+ of heads and tripping MAX_SHARE.
    rng = np.random.default_rng(7)
    cover = np.array([1.0, 0.0, 0.0, 0.0], np.float32)
    lead = np.array([0.85, 0.52, 0.0, 0.0], np.float32)  # cos to cover = 0.85
    other = np.array([0.65, 0.0, 0.76, 0.0], np.float32)  # cos to cover = 0.65, cos to lead = 0.55
    feats = np.vstack(
        [lead + 0.03 * rng.standard_normal((15, 4)), other + 0.03 * rng.standard_normal((12, 4))]
    ).astype(np.float32)
    tones = [40.0] * 27  # same black hair tone: CCIP alone must tell them apart
    chars = C.characters(feats, list(range(27)), cover[None], [0], tones)
    assert (chars[:15] == 0).all()
    assert (chars[15:] == -1).all()
    # A solo cast of one character (clusters cos > SINGLE_COVER_MAX_COS) still trips MAX_SHARE.
    solo = (lead + 0.03 * rng.standard_normal((24, 4))).astype(np.float32)
    assert (C.characters(solo, list(range(24)), cover[None], [0], [40.0] * 24) == -1).all()


def test_hair_fixer_pass_fixes_clothes_with_its_own_models(monkeypatch):
    """The clothes fix rides on the hair fix's heads, labels and CCIP features (models stubbed)."""
    from PIL import Image

    monkeypatch.setattr(C, "MAX_SHARE", 1.0)  # every stub head is the cover character

    from main.colorizer import hair as H

    gray, labels = _layout()
    dress = labels == C.SEG_CLOTHES

    def rgb(cb, cr):
        ycc = _ycc(gray, dress, cb, cr).clip(0, 255).astype(np.uint8)
        return Image.merge("YCbCr", [Image.fromarray(ycc[..., c]) for c in range(3)]).convert("RGB")

    class Heads:
        def detect(self, image, conf):
            return [HEAD]

    class Seg:
        def labels(self, image):
            return labels

    class Ccip:
        def feature(self, image):
            return np.array([1.0, 0.0, 0.0])

    fixer = H.HairFixer(hinter=None)
    fixer._models = lambda: (Heads(), Seg(), Ccip())
    page = Image.fromarray(gray.astype(np.uint8))
    tan = rgb(-15, 17)
    out = fixer.fix([0, 1], gray=lambda i: page, colored=lambda i: tan, references=[rgb(1, 42)])
    assert sorted(out) == [0, 1]
    _, cb, cr = out[0].convert("YCbCr").getpixel((200, 300))
    assert abs(cb - 129) <= 3 and abs(cr - 170) <= 3  # the cover's pink
    assert fixer.fix([0, 1], gray=lambda i: page, colored=lambda i: tan, references=[rgb(1, 42)], clothes=False) == {}


def _garment(lo, hi, chroma, pixels=5000):
    return C.Garment(lo, hi, (lo + hi) / 2, chroma, np.full((5, 2), np.nan, np.float32), True, pixels)


def test_outfits_count_a_garment_on_two_covers_once():
    navy, navy2, red = _garment(40, 80, (14, -10), 9000), _garment(45, 85, (12, -8), 4000), _garment(90, 130, (0, 40))
    out = C.outfits([0, 0, 2], [[navy], [navy2], [red]])
    assert out[0] == [navy] and out[2] == [red]


def test_calibrate_moves_a_garment_to_the_tone_its_right_pieces_are_drawn_at():
    navy = _garment(43, 81, (14, -10))  # the cover is darker than the drawing
    navy.profile[2] = (10.0, -1.0)  # stale washed-out highlight band on the cover
    right = [(0, 150.0, 5000, 10.0, -8.0)] * 3  # Cobra got it right at gray ~150 three times
    wrong = [(0, 150.0, 5000, -10.0, 20.0)] * 5
    (moved,) = C.calibrate({0: [navy]}, right + wrong)[0]
    assert (moved.lo, moved.hi, moved.tone) == (130.0, 170.0, 150.0) and moved.chroma == navy.chroma
    assert np.allclose(moved.profile, (14.0, -10.0))  # profile resets to cover chroma, not stale gray band
    assert C.calibrate({0: [navy]}, right[:2] + wrong)[0] == [navy]  # too little evidence
    assert C.calibrate({0: [navy]}, [(0, 70.0, 5000, 10.0, -8.0)] * 3)[0] == [navy]  # already in range
    assert C.calibrate({0: [navy]}, [(1, 150.0, 5000, 10.0, -8.0)] * 3)[0] == [navy]  # someone else's pieces


def test_page_fixes_recovers_dress_mislabeled_as_hair_when_hair_tone_differs():
    gray, labels = _layout(tone=150.0)
    cover = C.cover_garments(labels, _ycc(gray, labels == C.SEG_CLOTHES, 14, -10), [HEAD])[0]  # navy dress
    # Head has solid-black hair (gray 15); AnimeSeg mislabels the mid-gray (150) dress below as SEG_HAIR.
    gray[40:90, 150:250], labels[40:90, 150:250] = 15, C.SEG_HAIR
    labels[140:380, 120:280] = C.SEG_HAIR
    dress = (gray == 150) & (np.arange(400)[:, None] >= 140)
    (region, _), = C.page_fixes(labels, gray, _ycc(gray, dress, -13, 7), [(HEAD, 0)], {0: cover})  # olive drift
    assert region[dress].mean() > 0.95 and not region[40:90, 150:250].any()  # dress fixed, hair untouched
    # When hair is drawn at the same gray tone as the dress (within HAIR_GARMENT_GAP), do not touch SEG_HAIR.
    gray[40:90, 150:250] = 140
    assert C.page_fixes(labels, gray, _ycc(gray, dress, -13, 7), [(HEAD, 0)], {0: cover}) == []


def test_same_hue_is_no_drift():
    navy = (14.0, -10.0)
    assert C._same_hue((30.0, -20.0), navy)  # Cobra's brighter blue for a navy dress
    assert not C._same_hue((-15.0, -5.0), navy)  # green
    assert not C._same_hue((5.0, -3.0), navy)  # nearly gray: too little chroma
    assert C._same_hue((-170.0, 5.0), (-170.0, -5.0))  # hue wraps around +-180
