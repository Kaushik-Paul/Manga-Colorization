"""Hair drift fix: the decision logic and recoloring (no models)."""

import numpy as np
from PIL import Image

from main.colorizer import hair as H


def _features(rng, center, n, noise=0.05):
    return center + noise * rng.standard_normal((n, len(center)))


def test_assign_votes_with_similar_heads_and_skips_unclear_ones():
    rng = np.random.default_rng(0)
    a, b = np.eye(8)[0], np.eye(8)[1]
    feats = np.vstack([_features(rng, a, 12), _features(rng, b, 12), [(a + b) / 2]])
    pages = list(range(len(feats)))  # one head per page
    chars, nn, valid = H.assign(feats, pages, np.stack([a, b]))
    assert (chars[:12] == 0).all() and (chars[12:24] == 1).all()
    assert chars[24] == -1  # halfway between both characters
    assert valid.all() and nn.shape == (25, H.NEIGHBORS)


def test_assign_ignores_heads_on_the_same_page():
    feats = np.array([[1.0, 0.0], [1.0, 0.01], [0.0, 1.0]])
    _, nn, valid = H.assign(feats, [0, 0, 1], np.array([[1.0, 0.0], [0.0, 1.0]]))
    for i, page in enumerate([0, 0, 1]):
        assert all(page != [0, 0, 1][j] for j, v in zip(nn[i], valid[i], strict=True) if v)


def test_assign_per_character_threshold_not_inflated_by_overlapping_dominant_character():
    # Cover 0 (minor char) and Cover 1 (dominant char) overlap strongly (cos ~ 0.87).
    # Dominant char's 40 heads score ~0.95 on Cover 1 and ~0.82 on Cover 0, while minor char's
    # 10 heads score ~0.58 on Cover 0 and ~0.42 on Cover 1. Minor char's threshold must come
    # from its own best==0 heads, not dominant char's higher scores on Cover 0.
    rng = np.random.default_rng(42)
    c1 = np.array([1.0, 0.0, 0.0], np.float32)
    c0 = np.array([0.87, 0.49, 0.0], np.float32)
    dom = np.array([0.96, 0.05, 0.27], np.float32)  # dom@c1=0.96, dom@c0=0.86
    minor = np.array([0.42, 0.44, 0.79], np.float32)  # minor@c0=0.58, minor@c1=0.42
    feats = np.vstack([dom + 0.01 * rng.standard_normal((40, 3)), minor + 0.01 * rng.standard_normal((10, 3))])
    chars, _, _ = H.assign(feats, list(range(50)), np.stack([c0, c1]))
    assert (chars[:40] == 1).all()
    assert (chars[40:] == 0).all()


def _black_hair_page():
    """Black hair (0) with a white highlight inside, a brown-haired neighbor (110) touching it,
    and a mid-gray eye mask (125) the segmenter also calls hair."""
    gray = np.full((200, 200), 240, np.float32)
    hair = np.zeros((200, 200), bool)
    gray[20:80, 40:100] = 0
    hair[20:80, 40:100] = True
    gray[40:44, 60:80] = 250  # highlight
    gray[60:70, 45:95] = 125  # eye mask
    gray[20:80, 100:150] = 110  # neighbor's hair
    hair[20:80, 100:150] = True
    return gray, hair


def test_fix_region_keeps_neighbors_and_props_out():
    gray, hair = _black_hair_page()
    box = (40, 20, 100, 80, "head", 0.9)
    region = H.fix_region(hair, gray, box)
    assert region[30, 50] and region[42, 70]  # the hair and its enclosed highlight
    assert not region[65, 70]  # the eye mask
    assert not region[50, 120]  # the brown-haired neighbor
    assert H.hair_region(hair, box)[50, 120]  # ... which the color measurement does include


def test_fix_region_includes_white_strands_of_bimodal_inked_blond_hair():
    # Alternating black ink (0) and white blond strands (255) -> median lands around 128,
    # yet white strands must be included while a mid-gray (120) touching neighbor stays out.
    gray = np.full((200, 200), 240, np.float32)
    hair = np.zeros((200, 200), bool)
    hair[20:80, 40:100] = True
    gray[20:80, 40:100] = 255
    gray[20:80:2, 40:100] = 0  # 50 % black ink, 50 % white blond strands
    gray[20:80, 100:140], hair[20:80, 100:140] = 120, True  # mid-gray neighbor touching box
    region = H.fix_region(hair, gray, (40, 20, 100, 80, "head", 0.9))
    assert region[21, 50] and region[20, 50]  # both white strand and black ink included
    assert region[21:80:2, 40:100].mean() > 0.95


def test_fix_region_takes_the_shadows_of_dark_hair_only():
    gray = np.full((200, 200), 240, np.float32)
    hair = np.zeros((200, 200), bool)
    gray[20:80, 40:100] = 80  # dark gray hair ...
    gray[60:80, 40:100] = 10  # ... with black shadows below
    gray[20:80, 100:150] = 200  # a light-haired neighbor touching it
    hair[20:80, 40:150] = True
    region = H.fix_region(hair, gray, (40, 20, 100, 80, "head", 0.9))
    assert region[30, 50] and region[70, 50]  # the hair and its shadows
    assert not region[50, 120]
    # Solid-black hair (tone ~ 0) also takes its dark-gray shading (<= 100), not brown neighbors (110).
    gray[20:80, 40:100], gray[60:80, 40:100], gray[20:80, 100:150] = 2, 75, 110
    region = H.fix_region(hair, gray, (40, 20, 100, 80, "head", 0.9))
    assert region[30, 50] and region[70, 50] and not region[50, 120]
    gray[20:80, 40:100], gray[20:80, 100:150] = 200, 10  # light hair touching black hair
    region = H.fix_region(hair, gray, (40, 20, 100, 80, "head", 0.9))
    assert region[30, 50] and not region[50, 120]


def test_tone_range_lifts_ceiling_for_solid_black_hair_only():
    lo, hi = H.tone_range([0.0] * 15 + [5.0] * 5)
    assert lo < 0 and hi == H.DARK_SHADED_TONE  # includes glossy dark-gray close-ups (59-79)
    lo_mid, hi_mid = H.tone_range([120.0] * 20)
    assert (lo_mid, hi_mid) == (120.0 - H.TONE_RANGE, 120.0 + H.TONE_RANGE)


def test_profile_takes_the_common_color_and_matches_by_distance():
    yellow = [(1000, -30.0, 10.0)] * 5
    black = [(1000, -2.0, 1.0)] * 5
    heads = [black] * 8 + [yellow] * 2
    prof = H.profile(heads)
    assert np.allclose(prof[1], (-2, 1), atol=1)
    assert H.matches(black, prof) and not H.matches(yellow, prof)
    assert np.isnan(H.profile(heads[:4])).all()  # too few heads for any band


def test_matches_catches_solid_black_band0_drift_without_diluting_lighter_hair():
    prof = np.array([[0.0, 0.0], [-2.0, 4.0], [-4.0, 6.0], [-6.0, 8.0], [-8.0, 8.0]], np.float32)
    # 85 % of pixels are band 0 painted bright red, while thin highlights stay near the profile.
    red_black = [(40000, -11.0, 32.0), (2000, -2.0, 4.0), (1500, -4.0, 6.0), (1500, -6.0, 8.0), (1500, -8.0, 8.0)]
    assert not H.matches(red_black, prof)
    assert H.band_distance(red_black, prof) > 30.0
    # Neutral band-0 ink on a drifted lighter-haired head must not dilute the band 1..4 drift.
    drifted_light = [(10000, 0.0, 0.0), (500, -30.0, 20.0), (500, -30.0, 20.0), (0, 0.0, 0.0), (0, 0.0, 0.0)]
    assert not H.matches(drifted_light, prof)
    # Pure solid-black hair with only band 0 populated still compares against prof[0].
    only_b0 = [(5000, -1.0, 1.0), (0, 0.0, 0.0), (0, 0.0, 0.0), (0, 0.0, 0.0), (0, 0.0, 0.0)]
    assert H.matches(only_b0, prof)


def test_partial_streak_catches_localized_sheen_when_band_medians_match():
    prof = np.array([[0.0, 0.0], [-1.0, 1.0], [-2.0, 2.0], [-2.0, 2.0], [-2.0, 2.0]], np.float32)
    # 65 % neutral black + 35 % bright purple-blue sheen (Cb=+35, Cr=+12): median stays neutral,
    # so matches() is True, yet has_partial_streak() catches it.
    neutral = np.tile([70.0, -1.0, 1.0], (130, 1)).astype(np.float32)
    purple = np.tile([80.0, 35.0, 12.0], (70, 1)).astype(np.float32)
    sheen_samples = np.vstack([neutral, purple])
    clean_samples = np.vstack([np.tile([70.0, -1.0, 1.0], (190, 1)), np.tile([80.0, 35.0, 12.0], (10, 1))]).astype(
        np.float32
    )
    assert H.has_partial_streak(sheen_samples, prof)
    assert not H.has_partial_streak(clean_samples, prof)
    assert not H.has_partial_streak(None, prof)

    # End-to-end inside plan(): head with neutral band medians + partial purple sheen is scheduled.
    rng = np.random.default_rng(13)
    heads = [_head(i, (-1.0, 1.0)) for i in range(18)]
    streaked = _head(25, (-1.0, 1.0))
    streaked.samples = sheen_samples
    clean = _head(26, (-1.0, 1.0))
    clean.samples = clean_samples
    heads += [streaked, clean]
    for h in heads:
        h.feature = h.feature + 0.01 * rng.standard_normal(2)
    todo, _ = H.plan(heads, np.array([[1.0, 0.0], [0.0, 1.0]]))
    assert 25 in todo and 26 not in todo


def _head(page, chroma, tone=10.0, feature=(1.0, 0.0)):
    return H._Head(page, (0, 0, 10, 10, "head", 0.9), np.array(feature), [(1000, *chroma)] * 5, tone)


def test_plan_fixes_drifted_heads_of_a_known_character():
    rng = np.random.default_rng(1)
    heads = [_head(i, (-2.0, 1.0)) for i in range(20)] + [_head(20, (-30.0, 10.0)), _head(21, (-30.0, 10.0), tone=150)]
    for h in heads:
        h.feature = h.feature + 0.01 * rng.standard_normal(2)
    todo, profiles = H.plan(heads, np.array([[1.0, 0.0], [0.0, 1.0]]))
    assert list(todo) == [20]  # page 21's head is drawn far lighter than this character's hair
    assert set(profiles) == {0}
    few = [_head(i, (-2.0, 1.0)) for i in range(H.MIN_HEADS - 2)] + [_head(99, (-30.0, 10.0))]
    assert H.plan(few, np.array([[1.0, 0.0]]))[0] == {}  # too few heads for a profile


def test_plan_fixes_drifted_unassigned_recurring_character_and_protects_clean_black():
    rng = np.random.default_rng(7)
    a, b, c = np.eye(4)[0], np.eye(4)[1], np.eye(4)[2]  # a, b on cover; c is a non-cover recurring character
    heads = (
        [_head(i, (-2.0, 1.0), tone=10.0, feature=a) for i in range(16)]
        + [_head(20 + i, (-10.0, 12.0), tone=130.0, feature=b) for i in range(16)]
        # Non-cover character c (brown hair, tone 120): 6 brown pages + 1 drifted orange page (page 50)
        + [_head(40 + i, (-14.0, 22.0), tone=120.0, feature=c) for i in range(6)]
        + [_head(50, (-34.0, 46.0), tone=120.0, feature=c)]
    )
    for h in heads:
        h.feature = h.feature + 0.01 * rng.standard_normal(4)
    todo, profiles = H.plan(heads, np.stack([a, b]))
    assert 50 in todo
    pid = todo[50][0][1]
    assert np.allclose(profiles[pid][1], (-14.0, 22.0), atol=1.5)
    # Clean neutral solid-black hair must not be pulled toward slightly brown local neighbors.
    d = np.eye(4)[3]
    clean_black_test = (
        heads
        + [_head(60 + i, (-10.0, 20.0), tone=5.0, feature=d) for i in range(6)]
        + [_head(70, (-1.0, 1.0), tone=5.0, feature=d)]
    )
    for h in clean_black_test[-7:]:
        h.feature = h.feature + 0.01 * rng.standard_normal(4)
    todo2, _ = H.plan(clean_black_test, np.stack([a, b]))
    assert 70 not in todo2


def test_black_haired_cover_character_overrides_a_drifted_majority():
    rng = np.random.default_rng(2)
    heads = [_head(i, (-6.0, 14.0)) for i in range(16)] + [_head(16 + i, (5.0, 0.0)) for i in range(4)]
    for h in heads:
        h.feature = h.feature + 0.01 * rng.standard_normal(2)
    covers = np.array([[1.0, 0.0], [0.0, 1.0]])
    # Without black_override (e.g. 0-cover archives), clean neutral solid-black hair must not be
    # pulled brown by a drifted brown majority.
    assert H.plan(heads, covers)[0] == {}
    todo, profiles = H.plan(heads, covers, {0: np.array([5.0, 0.0], np.float32)})
    assert np.allclose(profiles[0], (5, 0))
    assert sorted(todo) == list(range(16))  # every brown head, without a neighbor vote; black ones kept
    brown = heads[:16]
    brown[0].feature = np.array([0.6, 0.8])  # less like the cover head: needs the vote, and no neighbor is black
    todo, _ = H.plan(brown, covers, {0: np.array([5.0, 0.0], np.float32)})
    assert 0 not in todo and 1 in todo


def test_prepare_page_keeps_abundant_white_drawn_blonde_hair_near_skin_tone():
    # White-drawn blonde hair (gray 245) next to white face skin (gray 255): keep tone when
    # AnimeSeg finds abundant hair (>= SKIN_TONE_MIN_HAIR), drop when sparse (blushing face guard).
    gray = np.full((200, 200), 255, np.uint8)
    head = (50, 50, 150, 150, "head", 0.9)  # 100x100 = 10,000 px

    class Heads:
        def detect(self, image, conf):
            return [head]

    class Ccip:
        def feature(self, image):
            return np.array([1.0, 0.0], np.float32)

    def run_with(hair_rows):
        labels = np.zeros((200, 200), np.uint8)
        labels[50 : 50 + hair_rows, 50:150] = H.SEG_HAIR
        labels[120:150, 50:150] = 2  # SEG_FACE (30 % of head box)
        gray[50 : 50 + hair_rows, 50:150] = 245

        class Seg:
            def labels(self, image):
                return labels

        fixer = H.HairFixer(hinter=None)
        fixer._models = lambda: (Heads(), Seg(), Ccip())
        return fixer._prepare_page(Image.fromarray(gray), do_clothes=False).tones[0]

    assert run_with(50) == 245.0  # 50 % hair in box: white-drawn blonde kept
    assert run_with(15) is None  # 15 % sparse hair near skin tone: still guarded


def test_black_haired_cover_borderline_head_uses_confirmed_neighbor_support():
    # Borderline own similarity (0.65 < 0.68) whose neighbors are confirmed cover heads (>= 0.68)
    # at high cross-page CCIP similarity (>= 0.75) gets fixed even when all neighbors also drifted.
    # Use a 3D feature space: cover at (1, 0, 0), confirmed heads around (0.85, 0.52, 0),
    # borderline head at (0.65, 0.76, 0) -> own=0.65, sim to confirmed heads ~ 0.948 >= 0.75.
    rng = np.random.default_rng(11)
    confirmed_dir = np.array([0.85, 0.52, 0.0], np.float32)
    border_dir = np.array([0.65, 0.76, 0.0], np.float32)
    distant_dir = np.array([0.65, 0.0, 0.76], np.float32)  # same own=0.65, but sim to confirmed ~ 0.55 < 0.75
    heads = [_head(i, (-6.0, 22.0), feature=confirmed_dir + 0.01 * rng.standard_normal(3)) for i in range(16)]
    heads.append(_head(20, (-6.0, 28.0), feature=border_dir))
    heads.append(_head(21, (-6.0, 28.0), feature=distant_dir))
    covers = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], np.float32)
    todo, _ = H.plan(heads, covers, {0: np.array([2.0, 0.0], np.float32)})
    assert 20 in todo  # confirmed-neighbor support catches borderline head (like b630de p8/p27/p30)
    assert 21 not in todo  # unrelated character with low similarity to confirmed heads stays untouched


def test_cover_heads_of_one_character_are_merged():
    rng = np.random.default_rng(3)
    heads = [_head(i, (-6.0, 14.0)) for i in range(16)] + [_head(16 + i, (5.0, 0.0)) for i in range(4)]
    for h in heads:
        h.feature = h.feature + 0.01 * rng.standard_normal(2)
    twins = np.array([[1.0, 0.0], [0.999, 0.04], [0.0, 1.0]])  # a cover and its textless copy, one other
    black = {0: np.array([5.0, 0.0], np.float32), 1: np.array([5.0, 2.0], np.float32)}
    todo, profiles = H.plan(heads, twins, black)
    assert sorted(todo) == list(range(16))  # the twins no longer split every head below MARGIN
    assert np.allclose(profiles[0], (5, 1)) and {c for items in todo.values() for _, c in items} == {0}
    assert {h.character for h in heads} == {0}


def test_black_hair_needs_dark_unshared_cover_hair():
    ycc = np.zeros((100, 100, 3), np.float32)
    ycc[..., 0], ycc[..., 1], ycc[..., 2] = 30, 128 + 16, 128  # dark, blue sheen
    region = np.zeros((100, 100), bool)
    region[:60, :60] = True
    chroma = H.black_hair(ycc, region, [])
    assert chroma is not None and np.allclose(chroma, (H.BLACK_CHROMA, 0))  # capped: black, not navy
    assert H.black_hair(ycc, region, [region.copy()]) is None  # two cover heads share this hair
    ycc[..., 0] = 150
    assert H.black_hair(ycc, region, []) is None  # light hair
    small = np.zeros((100, 100), bool)
    small[:10, :10] = True
    assert H.black_hair(ycc, small, []) is None  # too little hair to tell


def test_recolor_changes_chroma_inside_the_region_only():
    colored = Image.new("RGB", (100, 100), (220, 180, 60))  # yellow
    gray = np.full((100, 100), 40, np.float32)
    region = np.zeros((100, 100), bool)
    region[20:80, 20:80] = True
    prof = np.array([[0, 0]] * 5, np.float32)  # neutral
    out = H.recolor(colored, gray, [(region, prof)])
    y_in, cb_in, cr_in = out.convert("YCbCr").getpixel((50, 50))
    assert abs(cb_in - 128) <= 2 and abs(cr_in - 128) <= 2
    assert abs(y_in - colored.convert("YCbCr").getpixel((50, 50))[0]) <= 2  # luma kept
    assert out.getpixel((5, 5)) == colored.getpixel((5, 5))


def test_prefetch_matches_direct_fix_and_skips_recomputing_models(monkeypatch):
    from main.colorizer import clothes as C

    monkeypatch.setattr(C, "MAX_SHARE", 1.0)
    gray = np.full((300, 300), 255, np.float32)
    labels = np.zeros((300, 300), np.uint8)
    head = (100, 30, 200, 130, "head", 0.9)
    gray[30:90, 100:200], labels[30:90, 100:200] = 20, H.SEG_HAIR
    gray[90:130, 110:190], labels[90:130, 110:190] = 240, C.SEG_FACE
    gray[130:280, 90:210], labels[130:280, 90:210] = 150, C.SEG_CLOTHES
    gray[130:280, 88:90] = gray[130:280, 210:212] = gray[280:282, 88:212] = 0

    def rgb(cb, cr):
        ycc = np.stack([gray, np.full_like(gray, 128), np.full_like(gray, 128)], -1)
        ycc[labels == C.SEG_CLOTHES, 1:] = 128 + np.array([cb, cr])
        ycc = ycc.clip(0, 255).astype(np.uint8)
        return Image.merge("YCbCr", [Image.fromarray(ycc[..., c]) for c in range(3)]).convert("RGB")

    counts = {"heads": 0, "seg": 0, "ccip": 0}

    class Heads:
        def detect(self, image, conf):
            counts["heads"] += 1
            return [head]

    class Seg:
        def labels(self, image):
            counts["seg"] += 1
            return labels

    class Ccip:
        def feature(self, image):
            counts["ccip"] += 1
            return np.array([1.0, 0.0, 0.0], np.float32)

    fixer = H.HairFixer(hinter=None)
    fixer._models = lambda: (Heads(), Seg(), Ccip())
    page = Image.fromarray(gray.astype(np.uint8))
    ref, tan = rgb(1, 42), rgb(-15, 17)

    direct = fixer.fix([0, 1, 2], gray=lambda i: page, colored=lambda i: tan, references=[ref])
    assert sorted(direct) == [0, 1, 2]

    # Full prefetch: fix() reuses every cover and page with zero extra model calls.
    counts.update(heads=0, seg=0, ccip=0)
    prefetch = fixer.start_prefetch(clothes=True)
    assert prefetch.prepare_reference(0, ref)
    assert prefetch.finalize_references() is True
    for i in (0, 1, 2):
        assert prefetch.prepare_page(i, page)
    after_prefetch = dict(counts)
    assert after_prefetch == {"heads": 4, "seg": 4, "ccip": 4}
    via_prefetch = fixer.fix(
        [0, 1, 2], gray=lambda i: page, colored=lambda i: tan, references=[ref], prefetch=prefetch
    )
    assert counts == after_prefetch
    for i in (0, 1, 2):
        np.testing.assert_array_equal(np.asarray(via_prefetch[i]), np.asarray(direct[i]))

    # Partial prefetch: only page 0 prefetched, pages 1..2 computed lazily on fix().
    counts.update(heads=0, seg=0, ccip=0)
    partial = fixer.start_prefetch(clothes=True)
    partial.prepare_reference(0, ref)
    partial.finalize_references()
    partial.prepare_page(0, page)
    assert counts == {"heads": 2, "seg": 2, "ccip": 2}
    via_partial = fixer.fix(
        [0, 1, 2], gray=lambda i: page, colored=lambda i: tan, references=[ref], prefetch=partial
    )
    assert counts == {"heads": 4, "seg": 4, "ccip": 4}
    for i in (0, 1, 2):
        np.testing.assert_array_equal(np.asarray(via_partial[i]), np.asarray(direct[i]))


def test_prefetch_swallows_model_errors():
    fixer = H.HairFixer(hinter=None)
    fixer._models = lambda: (_ for _ in ()).throw(RuntimeError("boom"))
    prefetch = fixer.start_prefetch(clothes=True)
    page = Image.new("RGB", (64, 64), (200, 200, 200))
    assert prefetch.prepare_reference(0, page) is False
    assert prefetch.failed is True
    assert prefetch.prepare_page(0, page) is False


def test_plan_black_cover_adapts_to_stylized_cover_similarity_floor():
    """On stylized covers where b36-24's gray-to-color similarity peaks around 0.60 (well below
    BLACK_SIMILARITY=0.68), the per-character gate adapts via p95_own - TOP_SLACK down to
    BLACK_SIMILARITY_FLOOR so drifted black-cover heads are still fixed."""
    cover = np.array([1.0, 0.0, 0.0], np.float32)
    # 16 drifted heroine heads at gray-to-color cosine similarity 0.60 (all drifted red).
    feat = np.array([0.60, 0.80, 0.0], np.float32)
    red = [(0, 0.0, 0.0), (500, -14.0, 26.0), (500, -14.0, 26.0), (0, 0.0, 0.0), (0, 0.0, 0.0)]
    heads = [H._Head(i, (0, 0, 10, 10, "head", 0.9), feat, red, 80.0) for i in range(16)]
    todo, _ = H.plan(heads, cover[None], black={0: np.array([-2.0, 4.0], np.float32)})
    assert len(todo) == 16


def test_plan_black_cover_gray_prototype_catches_turned_heads_only():
    # Cover at [1, 0, 0]; 10 confirmed frontal grayscale heads around [0.75, 0.66, 0] (own=0.75),
    # 8 turned/upside-down heroine heads around [0.54, 0.84, 0] (own=0.54 < lo_sim, yet
    # grayscale-centroid sim ~ 0.96 >= 0.80), and 1 unrelated head at [0.54, 0.30, 0.79] (sim ~ 0.60).
    rng = np.random.default_rng(19)
    cover = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], np.float32)
    frontal = np.array([0.75, 0.66, 0.0], np.float32)
    turned = np.array([0.54, 0.84, 0.0], np.float32)
    other = np.array([0.54, 0.30, 0.79], np.float32)
    red = [(0, 0.0, 0.0), (500, -14.0, 26.0), (500, -14.0, 26.0), (0, 0.0, 0.0), (0, 0.0, 0.0)]
    box = (0, 0, 10, 10, "head", 0.9)
    heads = [H._Head(i, box, frontal + 0.01 * rng.standard_normal(3), red, 80.0) for i in range(10)]
    heads += [H._Head(20 + i, box, turned + 0.01 * rng.standard_normal(3), red, 80.0) for i in range(8)]
    heads.append(H._Head(40, box, other, red, 80.0))
    todo, _ = H.plan(heads, cover, black={0: np.array([-3.0, 4.0], np.float32)})
    assert all(20 + i in todo for i in range(8))
    assert 40 not in todo


def test_plan_local_consensus_tolerates_moderate_neighbor_spread():
    """Unassigned recurring character whose neighbors vary by ~12 chroma around warm brown still
    fixes a clearly drifted navy-blue head (dist > LOCAL_NEAR) instead of failing NEAR=10."""
    cover = np.array([1.0, 0.0, 0.0], np.float32)
    char2 = np.array([0.0, 1.0, 0.0], np.float32)
    black = [(0, 0.0, 0.0), (500, 0.0, 0.0), (500, 0.0, 0.0), (0, 0.0, 0.0), (0, 0.0, 0.0)]
    dark_b = [(0, 0.0, 0.0), (500, -4.0, 4.0), (500, -4.0, 4.0), (0, 0.0, 0.0), (0, 0.0, 0.0)]
    warm_b = [(0, 0.0, 0.0), (500, -11.0, 15.0), (500, -11.0, 15.0), (0, 0.0, 0.0), (0, 0.0, 0.0)]
    blue = [(0, 0.0, 0.0), (500, 16.0, -10.0), (500, 16.0, -10.0), (0, 0.0, 0.0), (0, 0.0, 0.0)]
    heads = [H._Head(i, (0, 0, 10, 10, "head", 0.9), cover, black, 20.0) for i in range(15)]
    # 6 unassigned brown neighbors (~12 chroma apart, so only 2/6 would match within NEAR=10 if
    # the KDE peak sits at dark_b), plus 1 clearly drifted navy-blue head on page 21.
    for i in range(6):
        heads.append(H._Head(15 + i, (0, 0, 10, 10, "head", 0.9), char2, dark_b if i < 2 else warm_b, 70.0))
    heads.append(H._Head(21, (0, 0, 10, 10, "head", 0.9), char2, blue, 70.0))
    todo, _ = H.plan(heads, cover[None])
    assert 21 in todo and all(p not in todo for p in range(15, 21))


def test_cover_hair_extracts_unshared_colored_hair_and_skips_ambient_or_neutral():
    # Purple cover hair (Cb=+12, Cr=+10, Y=100) with a white specular highlight in band 2 (Y=150)
    # and a tiny skin-bleed patch in band 3 (Y=190).
    ycc = np.zeros((120, 120, 3), np.float32)
    ycc[..., 0] = 100.0
    ycc[..., 1] = 128.0 + 12.0
    ycc[..., 2] = 128.0 + 10.0
    ycc[80:105, :100, 0] = 150.0  # 2500 px neutral highlight in band 2
    ycc[80:105, :100, 1] = 128.0
    ycc[80:105, :100, 2] = 128.0
    ycc[105:110, :100, 0] = 190.0  # 500 px pink edge bleed in band 3 (< BLACK_PIXELS)
    ycc[105:110, :100, 1] = 128.0 - 15.0
    ycc[105:110, :100, 2] = 128.0 + 20.0
    region = np.zeros((120, 120), bool)
    region[:110, :100] = True
    res = H.cover_hair(ycc, region, [], natural_cover=True)
    assert res is not None
    chroma, prof = res
    assert np.allclose(chroma, (12.0, 10.0), atol=1.0)
    assert np.allclose(prof[1], (12.0, 10.0), atol=1.0)
    assert np.allclose(prof[2], (0.0, 0.0), atol=1.0)  # clean neutral highlight preserved
    assert np.allclose(prof[3], (12.0, 10.0), atol=1.0)  # noisy band-3 bleed falls back to overall
    # Ambient-tinted / night-lit cover, shared hair, black hair, and neutral hair all return None.
    assert H.cover_hair(ycc, region, [], natural_cover=False) is None
    assert H.cover_hair(ycc, region, [region], natural_cover=True) is None
    black_ycc = ycc.copy()
    black_ycc[..., 0] = 20.0
    assert H.cover_hair(black_ycc, region, [], natural_cover=True) is None
    neutral_ycc = ycc.copy()
    neutral_ycc[..., 1], neutral_ycc[..., 2] = 128.0 + 2.0, 128.0 + 2.0
    assert H.cover_hair(neutral_ycc, region, [], natural_cover=True) is None


def test_plan_colored_cover_overrides_drifted_consensus_and_catches_off_tone_closeups():
    rng = np.random.default_rng(23)
    cover = np.array([1.0, 0.0, 0.0, 0.0], np.float32)
    lead = np.array([0.75, 0.66, 0.0, 0.0], np.float32)
    man = np.array([0.15, 0.0, 0.98, 0.0], np.float32)
    box = (0, 0, 10, 10, "head", 0.9)
    brown = [(500, -4.0, 12.0), (500, -10.0, 22.0), (500, -12.0, 24.0), (500, -12.0, 22.0), (0, 0.0, 0.0)]
    purple = np.array([12.0, 10.0], np.float32)
    purple_prof = np.tile(purple, (len(H.CENTERS), 1))
    # 18 solid-black-drawn heroine heads drifted brown + 1 light-screentone close-up (tone=175)
    # + 12 male heads (different character, 2-means competitor).
    heads = [H._Head(i, box, lead + 0.01 * rng.standard_normal(4), brown, 15.0) for i in range(18)]
    heads.append(H._Head(30, box, lead, brown, 175.0))  # off-tone close-up (outside <= 85)
    heads += [H._Head(40 + i, box, man + 0.01 * rng.standard_normal(4), brown, 150.0) for i in range(12)]
    todo, profs = H.plan(heads, cover[None], cover_color={0: (purple, purple_prof)})
    assert np.allclose(profs[0][1], purple)
    assert all(i in todo for i in range(18))
    assert 30 in todo  # off-tone close-up caught via strict prototype margin against man cluster
    assert all(40 + i not in todo for i in range(12))  # male heads untouched

    # When consensus ALREADY matches the cover hue (brown cover -> brown pages), no override fires.
    brown_cov = np.array([-10.0, 20.0], np.float32)
    todo_match, _ = H.plan(heads, cover[None], cover_color={0: (brown_cov, np.tile(brown_cov, (len(H.CENTERS), 1)))})
    assert len(todo_match) == 0


def test_augment_sparse_hair_recovers_from_colored_page_and_head_crop():
    """When full-page grayscale AnimeSeg misses a head (0 px hair), `_augment_sparse_hair` retries
    on the colored page and, if still sparse, on a padded crop around the head; normal heads do
    zero extra calls."""
    head = (100, 100, 200, 200, "head", 0.9)
    gray_page = Image.new("RGB", (400, 400), (180, 180, 180))
    col_page = Image.new("RGB", (400, 400), (180, 120, 100))

    # Case 1: full-page grayscale already has abundant hair -> 0 extra calls.
    calls = []

    class NoOpSeg:
        def labels(self, image):
            calls.append(image.size)
            return np.zeros((image.height, image.width), np.uint8)

    full_hair = np.zeros((400, 400), bool)
    full_hair[100:160, 100:200] = True
    out_h, out_s, aug = H.HairFixer._augment_sparse_hair(gray_page, col_page, [head], full_hair, NoOpSeg())
    assert aug is False and out_s is None and calls == []

    # Case 2: full-page grayscale missed hair, full-page colored finds it -> 1 call, no crop.
    calls.clear()

    class ColoredSeg:
        def labels(self, image):
            calls.append(image.size)
            lab = np.zeros((image.height, image.width), np.uint8)
            lab[100:150, 100:200] = H.SEG_HAIR
            lab[150:190, 110:190] = 2
            return lab

    empty = np.zeros((400, 400), bool)
    out_h, out_s, aug = H.HairFixer._augment_sparse_hair(gray_page, col_page, [head], empty, ColoredSeg())
    assert aug is True and calls == [(400, 400)]
    assert out_h[120, 150] and out_s[170, 150]

    # Case 3: full-page colored still misses hair, padded grayscale crop finds it -> 2 calls.
    calls.clear()

    class CropSeg:
        def labels(self, image):
            calls.append(image.size)
            lab = np.zeros((image.height, image.width), np.uint8)
            if image.size != (400, 400):  # cropped call
                lab[:, :] = H.SEG_HAIR
            return lab

    out_h, out_s, aug = H.HairFixer._augment_sparse_hair(gray_page, col_page, [head], empty, CropSeg())
    assert aug is True and len(calls) == 2 and calls[0] == (400, 400) and calls[1] != (400, 400)
    assert out_h[150, 150] and not out_h[0, 0]


def test_plan_anchored_stage2_support_catches_extreme_pose_via_confirmed_neighbors():
    """When Cobra drifts every page of an anchored character, an extreme-pose head whose own cover
    similarity and prototype similarity sit below Stage-1 gates still gets fixed in one pass when
    >= SUPPORT of its neighbors are Stage-1 confirmed heads at pair >= BLACK_NEIGHBOR_PAIR, while
    a distant head (< BLACK_NEIGHBOR_PAIR) stays untouched."""
    rng = np.random.default_rng(31)
    cover = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]], np.float32)
    # 12 frontal seeds (own=0.72 -> hi_sim=0.60, lo_sim=0.54, gray_proto ~ [0.72, 0.69, 0, 0])
    frontal = np.array([0.72, 0.69, 0.0, 0.0], np.float32)
    # 8 turned Stage-1 heads confirmed via own/gray_proto (own=0.64 >= hi_sim)
    turned = np.array([0.64, 0.77, 0.0, 0.0], np.float32)
    # Extreme-pose head: own=0.50 (< lo_sim=0.54), sim to proto ~ 0.77 (< 0.80), assigned ch=0 via
    # neighbor smoothing, and sim to turned Stage-1 heads ~ 0.78 >= BLACK_NEIGHBOR_PAIR (0.75).
    extreme = np.array([0.50, 0.60, 0.62, 0.0], np.float32)
    # Distant head: same own=0.50, but sim to every confirmed head <= 0.50 < 0.75 -> stays untouched!
    distant = np.array([0.50, 0.20, -0.84, 0.0], np.float32)
    red = [(0, 0.0, 0.0), (500, -14.0, 26.0), (500, -14.0, 26.0), (0, 0.0, 0.0), (0, 0.0, 0.0)]
    box = (0, 0, 10, 10, "head", 0.9)
    heads = [H._Head(i, box, frontal + 0.01 * rng.standard_normal(4), red, 80.0) for i in range(12)]
    heads += [H._Head(20 + i, box, turned + 0.01 * rng.standard_normal(4), red, 80.0) for i in range(8)]
    heads.append(H._Head(40, box, extreme, red, 80.0))
    heads.append(H._Head(41, box, distant, red, 80.0))
    todo, _ = H.plan(heads, cover, black={0: np.array([-3.0, 4.0], np.float32)})
    assert 40 in todo
    assert 41 not in todo
