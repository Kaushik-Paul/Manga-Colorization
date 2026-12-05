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
    gray[20:80, 40:100], gray[20:80, 100:150] = 200, 10  # light hair touching black hair
    region = H.fix_region(hair, gray, (40, 20, 100, 80, "head", 0.9))
    assert region[30, 50] and not region[50, 120]


def test_profile_takes_the_common_color_and_matches_by_distance():
    yellow = [(1000, -30.0, 10.0)] * 5
    black = [(1000, -2.0, 1.0)] * 5
    heads = [black] * 8 + [yellow] * 2
    prof = H.profile(heads)
    assert np.allclose(prof[1], (-2, 1), atol=1)
    assert H.matches(black, prof) and not H.matches(yellow, prof)
    assert np.isnan(H.profile(heads[:4])).all()  # too few heads for any band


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


def test_black_haired_cover_character_overrides_a_drifted_majority():
    rng = np.random.default_rng(2)
    heads = [_head(i, (-6.0, 14.0)) for i in range(16)] + [_head(16 + i, (5.0, 0.0)) for i in range(4)]
    for h in heads:
        h.feature = h.feature + 0.01 * rng.standard_normal(2)
    covers = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert sorted(H.plan(heads, covers)[0]) == [16, 17, 18, 19]  # the brown majority would turn black heads brown
    todo, profiles = H.plan(heads, covers, {0: np.array([5.0, 0.0], np.float32)})
    assert np.allclose(profiles[0], (5, 0))
    assert sorted(todo) == list(range(16))  # every brown head, without a neighbor vote; black ones kept
    brown = heads[:16]
    brown[0].feature = np.array([0.6, 0.8])  # less like the cover head: needs the vote, and no neighbor is black
    todo, _ = H.plan(brown, covers, {0: np.array([5.0, 0.0], np.float32)})
    assert 0 not in todo and 1 in todo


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


class _FakeHeads:
    def detect(self, image, conf=0.5):
        return [(0, 0, 40, 40, "head", 0.9)]


class _FakeSeg:
    def labels(self, image):
        return np.where(np.asarray(image.convert("L")) < 200, H.SEG_HAIR, 0).astype(np.uint8)


class _FakeCCIP:
    """Feature = a unit vector at an angle read from the page's corner pixel (its id)."""

    def __init__(self, angles):
        self.angles = angles

    def feature(self, image):
        a = self.angles[int(np.asarray(image.convert("L"))[-1, -1])]
        return np.array([np.cos(a), np.sin(a)], np.float32)


def _page(code: int, red: bool = False) -> tuple[Image.Image, Image.Image]:
    """40x40 page: hair at gray 100 and 140 on top, face below, page id in the corner. Colored:
    neutral hair, or red hair when it drifted."""
    g = np.full((40, 40), 230, np.uint8)
    g[0:10], g[10:20], g[-1, -1] = 100, 140, code
    rgb = np.stack([g] * 3, -1).astype(np.int16)
    if red:
        rgb[:20] += np.array([40, -10, -20], np.int16)
    return Image.fromarray(g), Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))


def test_hair_fix_second_pass_reaches_heads_whose_neighbors_were_fixed(monkeypatch):
    """30 right heads, 6 drifted ones next to them (enough right neighbors: fixed at once) and 4
    drifted ones whose neighbors are mostly those 6 (fixed only once those 6 are)."""
    right, first, second = range(30), range(30, 36), range(36, 40)
    angles = {i: i * 1e-4 for i in right} | {i: 0.01 + i * 1e-4 for i in first} | {i: 0.022 + i * 1e-4 for i in second}
    angles = {201 + i: a for i, a in angles.items()} | {255: 0.0}  # by page id; 255 is the cover head
    pages = {i: _page(201 + i, red=i not in right) for i in range(40)}
    cover = Image.fromarray(np.stack([np.asarray(_page(255)[0])] * 3, -1))

    def run(passes):
        monkeypatch.setattr(H, "PASSES", passes)
        fixer = H.HairFixer(hinter=None)
        fixer._models = lambda: (_FakeHeads(), _FakeSeg(), _FakeCCIP(angles))
        return fixer.fix(range(40), lambda i: pages[i][0], lambda i: pages[i][1], [cover])

    assert sorted(run(1)) == list(first)
    fixed = run(2)
    assert sorted(fixed) == list(first) + list(second)
    _, cb, cr = fixed[38].convert("YCbCr").getpixel((20, 5))
    assert abs(cb - 128) <= 3 and abs(cr - 128) <= 3  # red hair back to the neutral majority


def test_neutral_profiles_are_black_or_gray_below_gray_170():
    gray = np.array([[1, 1], [-4, 4], [-5, 5], [np.nan, np.nan], [-12, 10]], np.float32)
    assert H.neutral(gray)  # bright highlights may be tinted
    assert not H.neutral(gray + np.array([-6, 6], np.float32))  # blond or brown
    assert not H.neutral(np.full((5, 2), np.nan, np.float32))
