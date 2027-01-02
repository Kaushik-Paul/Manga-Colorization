import numpy as np
from PIL import Image

from main.colorizer import skin_hints as sh

LABELS = ["head", "bust", "boob"]


def test_decode_yolo_scales_filters_and_suppresses():
    # [4 + classes, N]: xywh at 640x640. Box 0 and 1 overlap (NMS keeps 0); box 2 is below the threshold.
    out = np.zeros((7, 3), np.float32)
    out[:4, 0], out[:, 0][4:] = (320, 320, 64, 128), (0.1, 0.2, 0.9)
    out[:4, 1], out[:, 1][4:] = (322, 320, 64, 128), (0.0, 0.8, 0.1)
    out[:4, 2], out[:, 2][4:] = (100, 100, 20, 20), (0.25, 0.0, 0.0)
    boxes = sh.decode_yolo(out, LABELS, (1280, 1920), (640, 640), conf=0.3)
    assert len(boxes) == 1
    x1, y1, x2, y2, label, score = boxes[0]
    assert (x1, y1, x2, y2) == (576, 768, 704, 1152) and label == "boob" and abs(score - 0.9) < 1e-6
    assert sh.decode_yolo(out[:, 2:], LABELS, (640, 640), (640, 640), conf=0.3) == []


def test_page_views_cover_both_ends_of_the_long_axis():
    assert sh.page_views((1000, 2000)) == [(0, 0, 1000, 2000), (0, 0, 1000, 1200), (0, 800, 1000, 2000)]
    assert sh.page_views((2000, 1000)) == [(0, 0, 2000, 1000), (0, 0, 1200, 1000), (800, 0, 2000, 1000)]


def test_erode_matches_a_square_min_filter():
    m = np.zeros((40, 50), bool)
    m[5:30, 10:45] = True
    e = sh.erode(m, 7)
    assert e[8:27, 13:42].all() and not e[:8].any() and not e[27:].any() and not e[:, :13].any()
    assert e.sum() == (30 - 5 - 6) * (45 - 10 - 6)


def test_gate_mask_keeps_skin_in_bare_boxes_only():
    skin = np.ones((200, 300), bool)
    boxes = [
        (0, 0, 100, 200, "boob", 0.9),  # bare
        (100, 0, 200, 200, "bust", 0.9),  # covered (bra, shirt)
        (200, 0, 300, 200, "boob", 0.2),  # too weak
        (50, 0, 100, 100, "bust", 0.9),  # covered inside a bare box: bare wins
    ]
    m = sh.gate_mask(skin, boxes)
    assert m[:, :100].all() and not m[:, 100:].any()


def test_gate_mask_expands_connected_skin_from_bare_and_high_conf_censor_boxes():
    # Two separate skin blobs: left blob (x 10..120) has a boob box at the top only;
    # right blob (x 180..260) has a high-conf penis box slightly above it (within 0.4x pad).
    skin = np.zeros((200, 300), bool)
    skin[20:180, 10:120] = True
    skin[80:180, 180:260] = True
    boxes = [
        (20, 20, 100, 70, "boob", 0.9),
        (190, 45, 250, 75, "penis", 0.8),
    ]
    m = sh.gate_mask(skin, boxes)
    assert m[150, 60]  # connected torso/legs below boob box are kept
    assert m[130, 220]  # naked legs beside high-conf penis box are kept
    # Weak censor box (< 0.5) does not seed skin on clothed pages.
    m_weak = sh.gate_mask(skin, [(190, 45, 250, 75, "penis", 0.35)])
    assert not m_weak.any()


def test_gate_mask_bare_shoulder_does_not_cut_connected_bare_torso():
    # Continuous bare torso (y 20..180, x 40..160) seeded by bare `ass` at bottom; a `shld` box
    # at top with >= 50 % skin and < 5 % clothes should not slice a seam across the bare back,
    # whereas a clothed `shld` (>= 5 % clothes) or a standalone `shld` with no bare seed still blocks.
    labels = np.zeros((200, 200), np.uint8)
    labels[20:180, 40:160] = sh.SEG_SKIN
    skin = labels == sh.SEG_SKIN
    shld = (40, 20, 160, 90, "shld", 0.8)
    ass = (40, 110, 160, 180, "ass", 0.9)
    m = sh.gate_mask(skin, [shld, ass], labels)
    assert m[50, 100]  # bare shoulder connected to bare torso is kept
    assert not sh.gate_mask(skin, [shld], labels).any()  # shld alone never seeds skin
    clothed_labels = labels.copy()
    clothed_labels[20:40, 40:160] = sh.SEG_CLOTHES  # > 5 % clothes inside shld
    assert not sh.gate_mask(clothed_labels == sh.SEG_SKIN, [shld, ass], clothed_labels)[50, 100]


def test_bare_boxes_promotes_pose_boxes_only_when_overlapping_censor_box():
    split = (20, 100, 260, 190, "split", 0.7)
    jackx = (20, 100, 260, 190, "jackx", 0.4)
    pussy_inside = (120, 120, 160, 160, "pussy", 0.4)
    pussy_far = (0, 0, 15, 15, "pussy", 0.9)
    pussy_weak = (120, 120, 160, 160, "pussy", 0.25)
    assert sh.bare_boxes([split, jackx]) == []  # clothed page: untouched
    assert sh.bare_boxes([split, jackx, pussy_far]) == []  # non-overlapping: untouched
    assert sh.bare_boxes([split, jackx, pussy_weak]) == []  # weak censor box: untouched
    assert sh.bare_boxes([split, jackx, pussy_inside]) == [split, jackx]
    labels = np.zeros((200, 300), np.uint8)
    assert sh.missed_bare_boxes([split, jackx, pussy_inside], labels) == [split, jackx]
    assert sh.missed_bare_boxes([split, jackx], labels) == []


def test_bare_boxes_uses_nipple_f_for_bust_promotion_and_standalone_breasts():
    bust = (40, 40, 160, 140, "bust", 0.6)
    nip_in = (80, 80, 100, 100, "nipple_f", 0.5)
    nip_weak = (80, 80, 100, 100, "nipple_f", 0.25)
    nip_alone = (220, 100, 240, 120, "nipple_f", 0.6)
    # Clothed bust without a strong nipple_f stays covered.
    assert sh.bare_boxes([bust]) == []
    assert sh.bare_boxes([bust, nip_weak]) == []
    # Strong nipple_f inside bust promotes bust (and doesn't emit a duplicate expanded nipple box).
    assert sh.bare_boxes([bust, nip_in]) == [bust]
    # Standalone strong nipple_f expands by 2x its side (20 px -> pad 40 px) to sample breast skin.
    assert sh.bare_boxes([nip_alone]) == [(180, 60, 280, 160, "nipple_f", 0.6)]
    # Promoted bust also overrides COVERED in gate_mask.
    skin = np.ones((200, 300), bool)
    m = sh.gate_mask(skin, [bust, nip_in])
    assert m[90, 100]


def test_bare_boxes_promotes_censor_overlapping_covered_box_only_when_unclothed():
    belly = (40, 40, 160, 160, "belly", 0.5)
    shld = (40, 40, 160, 160, "shld", 0.6)
    pussy = (90, 110, 130, 150, "pussy", 0.23)
    blank = np.zeros((200, 300), np.uint8)
    clothed = np.zeros((200, 300), np.uint8)
    clothed[40:160, 40:160] = sh.SEG_CLOTHES
    # No labels or clothed labels or shld: never promoted.
    assert sh.bare_boxes([belly, pussy]) == []
    assert sh.bare_boxes([belly, pussy], clothed) == []
    assert sh.bare_boxes([shld, pussy], blank) == []
    # Unclothed belly/bust/butt overlapping pussy/penis promotes cleanly and enters missed_bare_boxes.
    assert sh.bare_boxes([belly, pussy], blank) == [belly]
    assert sh.missed_bare_boxes([belly, pussy], blank) == [belly]


def _ycc(hint, xy):
    return hint.convert("RGB").convert("YCbCr").getpixel(xy)


def test_hint_image_keeps_luminance_and_takes_chroma_from_the_ramp():
    page = Image.new("L", (400, 200), 180)
    page.paste(100, (200, 0, 400, 200))
    mask = np.zeros((200, 400), bool)
    mask[50:150, 50:350] = True
    hint = sh.hint_image(page, mask, sh.POOL_COLOR)
    assert hint.mode == "RGBA" and hint.size == (400, 200)
    alpha = np.asarray(hint.getchannel("A"))
    assert alpha[100, 100] == 255 and alpha[10, 10] == 0
    for x, luma in ((60, 180), (340, 100)):
        y, cb, cr = _ycc(hint, (x, 100))
        ecb, ecr = sh.POOL_RAMP[sh.ramp_band(np.array(luma))]
        assert abs(y - luma) <= 2 and abs(cb - 128 - ecb) <= 2 and abs(cr - 128 - ecr) <= 2
    flat = np.zeros((200, 400), bool)
    flat[:, :200] = True
    y, cb, cr = _ycc(sh.hint_image(page, mask, sh.SkinColor((-5.0, 9.0)), flat=flat), (60, 100))
    assert abs(y - 180) <= 2 and abs(cb - 123) <= 2 and abs(cr - 137) <= 2


def _hatch(gray: np.ndarray, x: int, y: int, size: int, dense: bool = False) -> None:
    """Short dark strokes, like hatched pubic hair: 2 px every 6 px (a third ink), or every 4 px with
    a 1 px anti-aliased edge when `dense` (half ink, median gray dark like real hair)."""
    for yy in range(y, y + size, 4 if dense else 6):
        gray[yy : yy + 2, x : x + size] = 30
        if dense:
            gray[yy + 2, x : x + size] = 150


def test_pubic_hair_mask_finds_hatching_in_light_nopan_boxes_only():
    gray = np.full((400, 1280), 245, np.uint8)
    _hatch(gray, 100, 100, 60)  # in a light nopan box: hair
    _hatch(gray, 400, 100, 60)  # in a weak box
    _hatch(gray, 700, 100, 60)  # in a covered box
    gray[100:160, 1000:1060] = 20  # solid ink (a dark sleeve) in a nopan box
    _hatch(gray, 100, 300, 60)  # outside every box
    boxes = [
        (50, 50, 250, 250, "nopan", 0.9),
        (350, 50, 550, 250, "nopan", 0.2),
        (650, 50, 850, 250, "belly", 0.9),
        (950, 50, 1150, 250, "nopan", 0.9),
    ]
    m = sh.pubic_hair_mask(gray, boxes)
    assert m[110:150, 110:150].all()
    assert not m[:, 300:].any() and not m[260:].any()
    # a body drawn dark (tanned, dark skin) is left alone
    dark = np.full((400, 1280), 150, np.uint8)
    _hatch(dark, 100, 100, 60)
    assert not sh.pubic_hair_mask(dark, boxes[:1]).any()
    # a thin outline alone doesn't make a patch
    line = np.full((400, 1280), 245, np.uint8)
    line[60:240, 150:152] = 20
    assert not sh.pubic_hair_mask(line, boxes[:1]).any()


def test_censor_hair_mask_keeps_hair_beside_the_box_on_light_skin_only():
    gray = np.full((400, 1280), 245, np.uint8)
    labels = np.zeros((400, 1280), np.uint8)
    boxes = [(160, 160, 200, 200, "pussy", 0.3)]
    _hatch(gray, 100, 100, 70, dense=True)  # touches the box from above-left: hair
    m = sh.censor_hair_mask(gray, boxes, labels)
    assert m[110:150, 110:150].all() and not m[250:].any()
    assert not sh.censor_hair_mask(gray, [(160, 160, 200, 200, "pussy", 0.1)], labels).any()  # weak box
    assert not sh.censor_hair_mask(gray, [(160, 160, 200, 200, "nopan", 0.9)], labels).any()  # not a censor box
    clothes = labels.copy()
    clothes[100:170, 100:170] = 10  # AnimeSeg calls it clothes (jeans, a hand): left alone
    assert not sh.censor_hair_mask(gray, boxes, clothes).any()
    # the same hatching on mid-gray (a mosaic or toned shading) turned blue with a neutral hint
    toned = np.full((400, 1280), 245, np.uint8)
    toned[90:180, 90:180] = 175
    _hatch(toned, 100, 100, 70, dense=True)
    assert not sh.censor_hair_mask(toned, boxes, labels).any()
    # white gaps, but the body around is drawn in a gray tone: the hint spread over that skin
    body = np.full((400, 1280), 245, np.uint8)
    body[40:240, 40:240] = 200
    body[100:170, 100:170] = 245
    _hatch(body, 100, 100, 70, dense=True)
    assert not sh.censor_hair_mask(body, boxes, labels).any()
    # a patch that doesn't reach the box, or lies inside it, is not the hair next to it
    apart = [(185, 185, 225, 225, "pussy", 0.3)]
    inside = [(95, 95, 175, 175, "pussy", 0.3)]
    assert sh.censor_hair_mask(gray, [(150, 150, 190, 190, "pussy", 0.3)], labels).any()  # control
    assert not sh.censor_hair_mask(gray, apart, labels).any()
    assert not sh.censor_hair_mask(gray, inside, labels).any()


def test_pubic_and_censor_hair_reject_oversized_screentone_or_bra_blobs():
    # A wide screentone thigh or connected lace bra (> PUBIC_MAX_AREA of page) must not turn gray.
    gray = np.full((600, 1000), 245, np.uint8)
    labels = np.zeros((600, 1000), np.uint8)
    _hatch(gray, 100, 100, 140, dense=True)  # 19600 px = 3.27 % of page (> 1.5 %)
    assert not sh.pubic_hair_mask(gray, [(80, 80, 260, 260, "nopan", 0.9)]).any()
    # Censor search margin reaches 120 px (CENSOR_MAX_GROW * 1000), so a box at x=200..280 covers the blob.
    assert not sh.censor_hair_mask(gray, [(200, 200, 280, 280, "pussy", 0.5)], labels).any()
    # A huge close-up pussy box caps its search margin at CENSOR_MAX_GROW of page width.
    tall = np.full((800, 1000), 245, np.uint8)
    tall_labels = np.zeros((800, 1000), np.uint8)
    _hatch(tall, 450, 150, 60, dense=True)  # far above the box (250 px away > 0.12 * 1000 = 120 px)
    _hatch(tall, 470, 210, 40, dense=True)  # bridge down to box at y=400 if search were uncapped
    assert not sh.censor_hair_mask(tall, [(400, 400, 600, 700, "pussy", 0.7)], tall_labels)[150:210, 450:510].any()


def test_hint_image_gives_pubic_hair_a_neutral_chroma():
    page = Image.new("L", (400, 200), 120)
    mask = np.zeros((200, 400), bool)
    mask[:, :200] = True
    neutral = np.zeros((200, 400), bool)
    neutral[50:150, 250:350] = True
    hint = sh.hint_image(page, mask, sh.POOL_COLOR, neutral=neutral)
    alpha = np.asarray(hint.getchannel("A"))
    assert alpha[100, 300] == 255 and alpha[100, 380] == 0 and alpha[100, 100] == 255
    y, cb, cr = _ycc(hint, (300, 100))
    assert abs(y - 120) <= 2 and abs(cb - 128 - sh.PUBIC_CHROMA[0]) <= 2 and abs(cr - 128 - sh.PUBIC_CHROMA[1]) <= 2


def test_hint_image_caps_luminance_inside_rgb():
    # White skin with a warm chroma clips to near white in RGB; the cap keeps the chroma instead.
    hint = sh.hint_image(Image.new("L", (100, 100), 255), np.ones((100, 100), bool), sh.POOL_COLOR)
    r, g, b, _ = hint.getpixel((50, 50))
    assert r < 255 and b < g < r


def test_ramp_band_covers_every_luminance():
    assert sh.ramp_band(np.array([0, 40, 54, 55, 220, 255])).tolist() == [0, 0, 0, 1, 12, 12]
    assert len(sh.POOL_RAMP) == len(sh.RAMP_EDGES) - 1


def test_reference_ramp_needs_enough_pixels_per_band():
    img = Image.new("RGB", (100, 100), (250, 200, 180))  # bright: one band only
    skin = np.ones((100, 100), bool)
    ramp = sh.reference_ramp([(img, skin)])
    y, cb, cr = img.convert("YCbCr").getpixel((0, 0))
    band = int(np.digitize(y, sh.RAMP_EDGES) - 1)
    assert abs(ramp[band, 0] - (cb - 128)) <= 1 and abs(ramp[band, 1] - (cr - 128)) <= 1
    others = [b for b in range(len(ramp)) if b != band]
    assert np.array_equal(ramp[others], sh.POOL_RAMP[others])
    assert np.array_equal(sh.reference_ramp([(img, np.zeros((100, 100), bool))]), sh.POOL_RAMP)
    assert np.array_equal(sh.reference_ramp([]), sh.POOL_RAMP)


def test_lit_face_drops_the_darkest_face_pixels():
    labels = np.zeros((200, 400), np.uint8)
    labels[20:180, 20:380] = 2
    luma = np.full((200, 400), 240, np.float32)
    luma[:, :100] = 150  # shadow / blush hatching
    face = sh.lit_face(labels, luma)
    assert face[100, 200] and not face[100, 60] and not face[5, 5]


def test_dark_skin_marks_whole_characters_by_their_median_tone():
    labels = np.zeros((240, 480), np.uint8)
    labels[40:200, 20:140] = sh.SEG_SKIN  # tanned character
    labels[40:200, 300:460] = 2  # light-skinned character, shaded on one side
    luma = np.full((240, 480), 250, np.float32)
    luma[40:200, 20:140] = 150
    luma[40:200, 300:350] = 150
    dark = sh.dark_skin(labels, luma)
    assert dark[100, 80] and not dark[100, 320] and not dark[100, 400] and not dark[5, 240]


def test_reference_chroma_uses_skin_pixels():
    img = Image.new("RGB", (100, 100), (40, 80, 200))
    img.paste((240, 190, 160), (0, 0, 50, 100))
    skin = np.zeros((100, 100), bool)
    skin[:, :50] = True
    share, cb, cr = sh.reference_chroma(img, skin)
    _, ecb, ecr = Image.new("RGB", (1, 1), (240, 190, 160)).convert("YCbCr").getpixel((0, 0))
    assert share == 0.5 and abs(cb - (ecb - 128)) <= 1 and abs(cr - (ecr - 128)) <= 1
    assert sh.reference_chroma(img, np.zeros((100, 100), bool)) == (0.0, *sh.POOL_CHROMA)


class _Seg:
    def __init__(self, skin_share):
        self.skin_share = skin_share

    def labels(self, image):
        lab = np.zeros(image.size[::-1], np.uint8)
        lab[: int(lab.shape[0] * self.skin_share)] = sh.SEG_SKIN
        return lab


class _Det:
    def __init__(self, boxes):
        self.boxes = boxes

    def detect(self, image, conf=sh.MIN_SCORE):
        return self.boxes

    def detect_views(self, image, conf=sh.MIN_SCORE):
        return self.boxes


def _hinter(boxes, skin_share=1.0, censor=(), pp=()):
    h = sh.SkinHinter()
    h._detector, h._segmenter, h._censor, h._pp = _Det(boxes), _Seg(skin_share), _Det(list(censor)), _Det(list(pp))
    return h


class _FaceSeg:
    def labels(self, image):
        lab = np.zeros(image.size[::-1], np.uint8)
        lab[20:-20, 20:-20] = 2
        return lab


def test_hinter_body_needs_a_bare_box_and_never_raises():
    page = Image.new("RGB", (200, 300), (200, 200, 200))
    assert _hinter([(0, 0, 200, 300, "bust", 0.9)]).hint(page, sh.POOL_COLOR) is None
    hint = _hinter([(0, 0, 200, 300, "boob", 0.9)]).hint(page, sh.POOL_COLOR)
    assert hint is not None and np.asarray(hint.getchannel("A")).mean() > 200
    broken = _hinter([])
    broken._detector = None
    broken._models = lambda: 1 / 0
    assert broken.hint(page, sh.POOL_COLOR) is None
    assert broken.skin_color([page]) is sh.POOL_COLOR


def test_hinter_adds_censor_boxes_and_survives_their_failure():
    page = Image.new("RGB", (200, 300), (200, 200, 200))
    h = _hinter(
        [(0, 0, 200, 300, "boob", 0.9)],
        censor=[(10, 10, 30, 30, "pussy", 0.4), (5, 5, 9, 9, "penis", 0.9), (1, 1, 4, 4, "nipple_f", 0.9)],
    )
    boxes, _, _ = h.inputs(page)
    assert boxes == [
        (0, 0, 200, 300, "boob", 0.9),
        (10, 10, 30, 30, "pussy", 0.4),
        (5, 5, 9, 9, "penis", 0.9),
        (1, 1, 4, 4, "nipple_f", 0.9),
    ]
    h._censor = None
    h._lock = _Raising()
    assert h.censor_boxes(page) == []


def test_censor_skin_mask_hints_ellipse_and_skips_clothes_and_dark_ink():
    gray = np.full((300, 400), 200, np.uint8)
    gray[140:160, 290:310] = 20  # solid black bar / dark ink inside box
    labels = np.zeros((300, 400), np.uint8)
    labels[100:200, 250:350] = 11  # AnimeSeg class 11 (penises): must stay hinted
    labels[100:200, 100:130] = 10  # clothes overlapping box edge: skipped
    boxes = [
        (100, 100, 200, 200, "pussy", 0.3),
        (250, 100, 350, 200, "penis", 0.7),
        (10, 10, 90, 90, "penis", 0.1),  # below CENSOR_SCORE
        (10, 210, 90, 290, "boob", 0.9),  # not a censor box
        (250, 210, 310, 270, "nipple_f", 0.5),  # strong bare nipple (class 0/11): hinted
        (330, 210, 390, 270, "nipple_f", 0.25),  # below NIPPLE_SCORE: skipped
    ]
    m = sh.censor_skin_mask(gray, boxes, labels)
    assert m[150, 150] and not m[102, 102]  # ellipse center in, corner out
    assert not m[150, 115]  # clothes excluded
    assert m[150, 280] and not m[150, 300]  # class 11 kept, solid black ink excluded
    assert m[240, 280] and not m[212, 252]  # nipple_f ellipse center in, corner out
    assert not m[210:270, 330:390].any()  # weak nipple_f skipped
    assert not m[:95, :95].any() and not m[205:, :95].any()


def test_hinter_adds_censor_hair_only_to_pages_with_another_hint():
    gray = np.full((400, 1280), 245, np.uint8)
    _hatch(gray, 100, 100, 70, dense=True)
    page = Image.fromarray(gray).convert("RGB")
    h = _hinter([], skin_share=0.0, censor=[(160, 160, 200, 200, "pussy", 0.3)])
    # Without another hint, censor hair beside the box stays off while the box itself gets a skin hint.
    alpha0 = np.asarray(h.hint(page, sh.POOL_COLOR).getchannel("A"))
    assert alpha0[120, 120] == 0 and alpha0[180, 180] == 255
    h._segmenter = _SmallFaceSeg()  # a face elsewhere gets a hint: now the hair gets one too
    alpha = np.asarray(h.hint(page, sh.POOL_COLOR).getchannel("A"))
    assert alpha[120, 120] == 255 and alpha[340, 650] == 255 and alpha[180, 180] == 255


class _SmallFaceSeg:
    def labels(self, image):
        lab = np.zeros(image.size[::-1], np.uint8)
        lab[300:380, 600:700] = 2
        return lab


class _Raising:
    def __enter__(self):
        raise RuntimeError("no model")

    def __exit__(self, *exc):
        return False


def test_hinter_hints_faces_without_a_bare_box():
    h = _hinter([])
    h._segmenter = _FaceSeg()
    hint = h.hint(Image.new("RGB", (200, 300), (230, 230, 230)), sh.POOL_COLOR)
    assert hint is not None and np.asarray(hint.getchannel("A"))[150, 100] == 255
    # The same face drawn dark (tanned): no face hint.
    assert h.hint(Image.new("RGB", (200, 300), (120, 120, 120)), sh.POOL_COLOR) is None


def test_hinter_skin_color_takes_the_reference_with_most_skin():
    little, lots = Image.new("RGB", (100, 100), (240, 190, 160)), Image.new("RGB", (100, 100), (250, 180, 170))
    h = _hinter([], skin_share=0.5)
    color = h.skin_color([little, lots])  # same share: the first one wins
    assert abs(color.flat[0] - (little.convert("YCbCr").getpixel((0, 0))[1] - 128)) <= 1
    assert not np.array_equal(color.ramp, sh.POOL_RAMP)  # 5000 skin pixels per page in one band
    poor = _hinter([], skin_share=0.01).skin_color([little])  # too little skin
    assert poor.flat == sh.POOL_CHROMA and np.array_equal(poor.ramp, sh.POOL_RAMP)
    # Night-blue or lavender-lit covers must fall back to POOL_CHROMA / POOL_RAMP.
    night = Image.new("RGB", (100, 100), (110, 118, 138))
    lavender = Image.new("RGB", (100, 100), (185, 155, 175))
    for bad in (night, lavender):
        c = _hinter([], skin_share=0.5).skin_color([bad])
        assert c.flat == sh.POOL_CHROMA and np.array_equal(c.ramp, sh.POOL_RAMP)


def test_cpu_threads_is_positive():
    assert sh.cpu_threads() >= 1


def test_head_crop_covers_the_head_and_the_body_below():
    assert sh.head_crop((100, 100, 140, 150, "head", 0.9), (1000, 1000)) == (45, 65, 195, 290)
    assert sh.head_crop((0, 0, 40, 50, "head", 0.9), (100, 120)) == (0, 0, 95, 120)


def _dark_man_page():
    """Gray 120 figure (head + body joined at a thin neck) on a white page, a gray-120 wall panel
    beside it behind a black frame line, and a black outline across the body."""
    gray = np.full((400, 400), 250, np.uint8)
    gray[50:110, 150:210] = 120  # head
    gray[110:120, 175:185] = 120  # neck
    gray[120:300, 130:230] = 120  # body
    gray[200:202, 130:230] = 0  # line art inside the body (no gap: the lower body is cut off)
    gray[:, 260:263] = 0  # panel frame
    gray[:, 263:] = 120  # wall of the same tone, next panel
    return gray


def test_dark_flood_grows_from_the_face_and_stops_at_line_art():
    gray = _dark_man_page()
    m = sh.dark_flood(gray, (150, 50, 210, 110, "head", 0.9))
    assert m[80, 180] and m[150, 180] and m[115, 180]
    assert not m[250, 180]  # behind the line
    assert not m[100, 300] and not m[10, 10]  # the wall and the paper
    # A light face is not dark skin.
    assert not sh.dark_flood(np.full((400, 400), 200, np.uint8), (150, 50, 210, 110, "head", 0.9)).any()


def test_dark_flood_skips_a_pale_face_under_black_hair():
    """The tagger also calls a woman's head dark when a dark man is in her crop. Her head box is
    black hair and white face with only a sliver of mid gray, which must not grow into the gray
    panel behind her."""
    gray = np.full((400, 400), 120, np.uint8)  # gray panel background
    gray[50:80, 150:210] = 20  # hair
    gray[80:110, 150:210] = 250  # face
    gray[78:82, 150:210] = 120  # a sliver of background tone in the box
    assert not sh.dark_flood(gray, (150, 50, 210, 110, "head", 0.9)).any()


class _Heads:
    def __init__(self, boxes):
        self.boxes = boxes

    def detect(self, image, conf=0.3):
        return self.boxes


class _Hands:
    def __init__(self, boxes):
        self.boxes, self.calls = boxes, 0

    def detect(self, image, conf=0.3):
        self.calls += 1
        return self.boxes


class _Tagger:
    """The page is tagged first, then each head crop."""

    def __init__(self, page, head):
        self.page, self.head, self.calls = page, head, 0

    def dark_score(self, image):
        self.calls += 1
        return self.page if self.calls == 1 else self.head


def test_dark_bodies_needs_a_dark_page_and_a_dark_head():
    page = Image.fromarray(_dark_man_page()).convert("RGB")
    labels = np.zeros((400, 400), np.uint8)
    head = (150, 50, 210, 110, "head", 0.9)

    def run(page_score, head_score, boxes=(head,)):
        h = _hinter([])
        h._heads, h._tagger, h._hands = _Heads(list(boxes)), _Tagger(page_score, head_score), _Hands([])
        return h.dark_bodies(page, labels)

    assert run(0.9, 0.9)[150, 180]
    assert not run(0.1, 0.9).any()  # page not dark: heads are never tagged
    assert not run(0.9, 0.2).any()  # this head isn't dark-skinned
    assert not run(0.9, 0.9, boxes=()).any()
    h = _hinter([])
    h._dark_models = lambda: 1 / 0
    assert not h.dark_bodies(page, labels).any()  # errors mean no extra hint


def test_hinter_gives_tagged_dark_bodies_the_flat_chroma():
    page = Image.fromarray(_dark_man_page()).convert("RGB")
    h = _hinter([])
    h._heads, h._tagger, h._hands = _Heads([(150, 50, 210, 110, "head", 0.9)]), _Tagger(0.9, 0.9), _Hands([])
    hint = h.hint(page, sh.SkinColor((-20.0, 24.0)))
    assert hint is not None and hint.getpixel((180, 150))[3] == 255
    _, cb, cr = hint.convert("RGB").convert("YCbCr").getpixel((180, 150))
    assert abs(cb - 108) <= 2 and abs(cr - 152) <= 2


def _dark_hand_page():
    """The dark man of `_dark_man_page` plus a gray-120 hand, cut off from him by a black line
    (it rests on another character), and a lighter gray-170 hand elsewhere."""
    gray = _dark_man_page()
    gray[320:360, 20:60] = 120  # his hand
    gray[318:320, 0:100] = 0  # the line that separates it from the rest
    gray[320:360, 80:120] = 170  # a light character's hand in a gray tone
    return gray


def test_hand_flood_needs_the_tone_of_a_dark_head():
    gray = _dark_hand_page()
    hand = (25, 325, 55, 355, "hand", 0.9)
    assert sh.hand_flood(gray, hand, [120.0])[340, 40]
    assert not sh.hand_flood(gray, hand, [60.0]).any()  # not the dark head's tone
    assert not sh.hand_flood(gray, (85, 325, 115, 355, "hand", 0.9), [170.0]).any()  # too light for dark skin
    assert not sh.hand_flood(gray, hand, [120.0])[100, 300]  # stays near the hand


def test_dark_bodies_grow_hands_only_after_a_dark_head():
    page = Image.fromarray(_dark_hand_page()).convert("RGB")
    labels = np.zeros((400, 400), np.uint8)

    def run(head_score):
        h = _hinter([])
        h._heads, h._tagger = _Heads([(150, 50, 210, 110, "head", 0.9)]), _Tagger(0.9, head_score)
        h._hands = _Hands([(25, 325, 55, 355, "hand", 0.9), (85, 325, 115, 355, "hand", 0.9)])
        return h.dark_bodies(page, labels), h._hands.calls

    mask, calls = run(0.9)
    assert mask[150, 180] and mask[340, 40] and not mask[340, 100]
    mask, calls = run(0.2)
    assert not mask.any() and calls == 0  # no dark head: hands are never detected


def test_dark_bodies_reuses_job_tones_for_headless_hands_and_borderline_heads():
    gray = _dark_hand_page()
    # Connect the body to a gray-120 wall on the right so a borderline head leaks unless character-clipped.
    gray[130:190, 230:270] = 120
    page = Image.fromarray(gray).convert("RGB")
    labels = np.zeros((400, 400), np.uint8)
    char = np.zeros((400, 400), np.float32)
    char[:, :255] = 1.0  # character stops before the wall at x=260

    # 1. Headless dark-tagged page with job-confirmed dark_tones catches matching dark hands only.
    h = _hinter([])
    h._heads, h._tagger = _Heads([]), _Tagger(0.9, 0.0)
    h._hands = _Hands([(25, 325, 55, 355, "hand", 0.9), (85, 325, 115, 355, "hand", 0.9)])
    h.character = lambda _im: char
    tones = [120.0]
    m_hands = h.dark_bodies(page, labels, dark_tones=tones)
    assert m_hands[340, 40] and not m_hands[340, 100] and h._hands.calls == 1

    # 2. Borderline head (0.20 <= score < 0.35) matching job tones grows body, clipped off the gray wall.
    h2 = _hinter([])
    h2._heads, h2._tagger = _Heads([(150, 50, 210, 110, "head", 0.9)]), _Tagger(0.9, 0.22)
    h2._hands = _Hands([(25, 325, 55, 355, "hand", 0.9)])
    h2.character = lambda _im: char
    m_border = h2.dark_bodies(page, labels, dark_tones=[120.0])
    assert m_border[80, 180] and m_border[150, 180] and m_border[340, 40]
    assert not m_border[150, 300]  # gray wall outside character mask is clipped off

    # 3. Same borderline head with mismatched job tone or empty job tones stays rejected.
    h3 = _hinter([])
    h3._heads, h3._tagger, h3._hands = _Heads([(150, 50, 210, 110, "head", 0.9)]), _Tagger(0.9, 0.22), _Hands([])
    h3.character = lambda _im: char
    assert not h3.dark_bodies(page, labels, dark_tones=[60.0]).any()
    assert not h3.dark_bodies(page, labels, dark_tones=[]).any()


def test_label_cache_distinguishes_dimensions_and_falls_back_at_capacity(monkeypatch):
    segmenter = object.__new__(sh.SkinSegmenter)
    calls = []

    def predict(rgb):
        calls.append(rgb.size)
        return np.zeros((rgb.height, rgb.width), np.uint8)

    monkeypatch.setattr(segmenter, "_predict", predict)
    with sh.reuse_labels():
        segmenter.labels(Image.new("RGB", (8, 6)))
        sh._label_cache.get().remaining = 1
        for _ in range(2):
            assert segmenter.labels(Image.new("RGB", (6, 8))).shape == (8, 6)
            assert segmenter.labels(Image.new("RGB", (8, 6))).shape == (6, 8)
    assert calls == [(8, 6), (6, 8), (6, 8)]


def test_head_cache_reuses_exact_inputs_empty_results_preserves_order_and_skips_errors(monkeypatch):
    import pytest

    detector = object.__new__(sh.BodyPartDetector)
    detector.cache_detections = True
    other_detector = object.__new__(sh.BodyPartDetector)
    other_detector.cache_detections = True
    uncached = object.__new__(sh.BodyPartDetector)
    uncached.cache_detections = False

    ordered_boxes = [(10, 20, 40, 50, "head", 0.92), (60, 10, 90, 40, "head", 0.61)]
    calls = []
    fail_once = {"flag": True}

    def fake_detect(rgb, conf):
        calls.append((rgb.size, rgb.getpixel((0, 0)), conf))
        if rgb.getpixel((0, 0)) == (1, 1, 1) and fail_once["flag"]:
            fail_once["flag"] = False
            raise RuntimeError("transient onnx error")
        if rgb.getpixel((0, 0)) == (2, 2, 2):
            return []  # empty detection must be cached too
        return list(ordered_boxes)

    monkeypatch.setattr(detector, "_detect", fake_detect)
    monkeypatch.setattr(other_detector, "_detect", fake_detect)
    monkeypatch.setattr(uncached, "_detect", fake_detect)

    img_a = Image.new("RGB", (8, 6), (100, 100, 100))
    img_a_gray = Image.new("L", (8, 6), 100)
    img_transposed = Image.new("RGB", (6, 8), (100, 100, 100))
    img_empty = Image.new("RGB", (8, 6), (2, 2, 2))
    img_fail = Image.new("RGB", (8, 6), (1, 1, 1))

    # Outside reuse_heads(): never caches.
    assert detector.detect(img_a, conf=sh.HEAD_SCORE) == ordered_boxes
    assert detector.detect(img_a, conf=sh.HEAD_SCORE) == ordered_boxes
    assert len(calls) == 2
    calls.clear()

    with sh.reuse_heads():
        # Exact hit preserves box order; mutating returned list cannot corrupt cache.
        first = detector.detect(img_a, conf=sh.HEAD_SCORE)
        assert first == ordered_boxes
        first.clear()
        assert detector.detect(img_a, conf=sh.HEAD_SCORE) == ordered_boxes
        assert detector.detect(img_a_gray, conf=sh.HEAD_SCORE) == ordered_boxes  # L -> same RGB bytes
        assert len(calls) == 1

        # Empty detection [] is cached and reused without recomputing.
        assert detector.detect(img_empty, conf=sh.HEAD_SCORE) == []
        assert detector.detect(img_empty, conf=sh.HEAD_SCORE) == []
        assert len(calls) == 2

        # Different dimensions, different conf, or different detector instance miss cleanly.
        assert detector.detect(img_transposed, conf=sh.HEAD_SCORE) == ordered_boxes
        assert detector.detect(img_a, conf=0.3) == ordered_boxes
        assert other_detector.detect(img_a, conf=sh.HEAD_SCORE) == ordered_boxes
        assert len(calls) == 5

        # Non-head detector (cache_detections=False) bypasses the cache completely.
        assert uncached.detect(img_a, conf=sh.HEAD_SCORE) == ordered_boxes
        assert uncached.detect(img_a, conf=sh.HEAD_SCORE) == ordered_boxes
        assert len(calls) == 7

        # Failed calls are never cached; retry succeeds and then caches.
        with pytest.raises(RuntimeError, match="transient"):
            detector.detect(img_fail, conf=sh.HEAD_SCORE)
        assert detector.detect(img_fail, conf=sh.HEAD_SCORE) == ordered_boxes
        assert detector.detect(img_fail, conf=sh.HEAD_SCORE) == ordered_boxes
        assert len(calls) == 9

        # At capacity, existing entries still hit while new entries recompute cleanly.
        sh._head_cache.get().max_entries = len(sh._head_cache.get().entries)
        extra = Image.new("RGB", (8, 6), (55, 55, 55))
        assert detector.detect(img_a, conf=sh.HEAD_SCORE) == ordered_boxes
        assert detector.detect(extra, conf=sh.HEAD_SCORE) == ordered_boxes
        assert detector.detect(extra, conf=sh.HEAD_SCORE) == ordered_boxes
        assert len(calls) == 11


def test_hint_mask_rebuilds_the_hint_from_saved_inputs():
    page = Image.new("RGB", (200, 300), (200, 200, 200))
    labels = np.full((300, 200), sh.SEG_SKIN, np.uint8)
    none = np.zeros((300, 200), bool)
    mask, flat, (share, _, extra) = sh.hint_mask(page, [(0, 0, 200, 300, "boob", 0.9)], labels, none)
    assert mask.mean() > 0.8 and share == mask.mean() and not flat.any() and extra == 0
    assert not sh.hint_mask(page, [(0, 0, 200, 300, "bust", 0.9)], labels, none)[0].any()
    dark = none.copy()
    dark[10:20, 10:20] = True
    mask, flat, _ = sh.hint_mask(page, [], np.zeros((300, 200), np.uint8), dark)
    assert mask[15, 15] and flat[15, 15] and mask.sum() == 100


def _glossy_body(size=(400, 300)):
    """A shaded disc (gray 150 at the rim to 245 in the middle) with a black outline on a gray wall."""
    w, h = size
    yy, xx = np.mgrid[:h, :w]
    r = np.hypot(xx - 200, yy - 150)
    gray = np.full((h, w), 170, np.uint8)
    disc = r < 100
    gray[disc] = (245 - 0.95 * r[disc]).astype(np.uint8)
    gray[(r >= 100) & (r < 104)] = 0
    return gray, disc


def test_missed_bare_boxes_needs_a_bare_box_with_little_animeseg_skin():
    labels = np.zeros((300, 400), np.uint8)
    boxes = [(120, 70, 280, 230, "boob", 0.9), (0, 0, 50, 50, "bust", 0.9), (0, 0, 50, 50, "ass", 0.1)]
    assert sh.missed_bare_boxes(boxes, labels) == [boxes[0]]
    labels[70:230, 120:280] = sh.SEG_SKIN
    assert sh.missed_bare_boxes(boxes, labels) == []


def test_bare_flood_follows_shading_and_stops_at_line_art():
    gray, disc = _glossy_body()
    labels = np.zeros(gray.shape, np.uint8)
    grown = sh.bare_flood(gray, labels, (150, 100, 250, 200, "boob", 0.9))
    assert grown[disc].mean() > 0.8  # gray 150..245: no fixed tone range holds all of it
    assert not grown[~disc].any()  # the wall (170, the rim's tone) is behind the outline


def test_bare_flood_stops_at_non_skin_labels_and_fallback_keeps_inside_box():
    gray, disc = _glossy_body()
    labels = np.zeros(gray.shape, np.uint8)
    labels[:, 260:] = 3  # hair
    box = (150, 100, 250, 200, "boob", 0.9)
    assert not sh.bare_flood(gray, labels, box)[:, 260:].any()
    character = np.zeros(gray.shape, np.float32)
    character[:, :200] = 1.0
    grown = sh.fallback_mask(gray, [box], labels, character)
    # Inside the bare box (x in [150, 250)), kept even where anime-seg returns 0 (grayscale manga).
    assert grown[150, 180] and grown[150, 220]
    # Outside the bare box (x >= 250), anime-seg == 0 still blocks growth.
    assert not grown[:, 250:].any()
    # Outside the bare box where anime-seg == 1 (x < 150, still inside the disc), growth is kept.
    assert grown[150, 120]


def test_fallback_mask_covers_glossy_white_inside_bare_box_without_margin_leak():
    # White-drawn breast (gray 253) inside a black outline on a white page margin (gray 255).
    gray = np.full((300, 400), 255, np.uint8)
    yy, xx = np.mgrid[:300, :400]
    r = np.hypot(xx - 200, yy - 150)
    gray[r < 60] = 253
    gray[(r >= 60) & (r < 64)] = 0
    labels = np.zeros(gray.shape, np.uint8)
    box = (130, 80, 270, 220, "boob", 0.9)
    grown = sh.fallback_mask(gray, [box], labels, np.zeros(gray.shape, np.float32))
    assert grown[150, 200]  # bright white skin > 250 inside the bare box is kept
    assert not grown[10, 10] and not grown[90, 140]  # pure white page margin outside outline is blocked


def test_bare_boxes_promotes_unclothed_skin_belly_without_touching_clothed_shirts():
    belly = (40, 40, 160, 160, "belly", 0.8)
    bare_labels = np.zeros((200, 300), np.uint8)
    bare_labels[40:160, 40:160] = sh.SEG_SKIN
    clothed_labels = bare_labels.copy()
    clothed_labels[40:60, 40:160] = sh.SEG_CLOTHES  # > 5 % clothes -> stays covered
    low_skin = np.zeros((200, 300), np.uint8)
    low_skin[40:80, 40:160] = sh.SEG_SKIN  # 33 % skin (< 50 %) -> stays covered
    assert sh.bare_boxes([belly], bare_labels) == [belly]
    assert sh.bare_boxes([belly], clothed_labels) == []
    assert sh.bare_boxes([belly], low_skin) == []
    assert sh.gate_mask(bare_labels == sh.SEG_SKIN, [belly], bare_labels)[100, 100]


def test_censor_adjacent_mask_floods_flanking_thighs_and_skips_blowjobs_and_clothes():
    # Shaded thighs (gray 225) flanking a penis box on white background (gray 255).
    gray = np.full((400, 400), 255, np.uint8)
    gray[150:320, 80:320] = 225
    gray[148:150, 80:320] = gray[320:322, 80:320] = 0
    gray[150:320, 78:80] = gray[150:320, 320:322] = 0
    labels = np.zeros((400, 400), np.uint8)
    penis = (170, 180, 230, 240, "penis", 0.8)
    m = sh.censor_adjacent_mask(gray, [penis], labels)
    assert m[220, 130] and m[220, 270]  # flanking shaded thighs flooded
    assert not m[50, 50] and not m[360, 200]  # pure white background > 246 untouched
    # Blowjob (overlapping head box) is skipped.
    head = (150, 120, 250, 220, "head", 0.8)
    assert not sh.censor_adjacent_mask(gray, [penis, head], labels).any()
    # Clothed penis box (>= 5 % clothes) is skipped.
    clothed = labels.copy()
    clothed[180:240, 170:230] = sh.SEG_CLOTHES
    assert not sh.censor_adjacent_mask(gray, [penis], clothed).any()


def test_censor_skin_mask_handles_pp13_pns_spr_and_skips_overlapping_speech_bubbles():
    # Shaded penis (gray 170) with a pure-white speech bubble (gray 255) overlapping its right side.
    gray = np.full((300, 300), 170, np.uint8)
    gray[60:240, 190:260] = 255  # speech bubble inside the right half of the box
    labels = np.zeros((300, 300), np.uint8)
    pns = (50, 50, 250, 250, "pns", 0.85)
    m = sh.censor_skin_mask(gray, [pns], labels)
    assert m[150, 120]  # shaded shaft is hinted
    assert not m[150, 210]  # overlapping pure-white speech bubble stays unhinted
    # Weak pns (0.35) works away from heads, but requires >= 0.40 when overlapping a head box.
    weak_pns = (50, 50, 250, 250, "pns", 0.35)
    head = (40, 40, 120, 120, "head", 0.9)
    assert sh.censor_skin_mask(gray, [weak_pns], labels)[150, 120]
    assert not sh.censor_skin_mask(gray, [weak_pns, head], labels).any()
    # spr (>= 0.45) is included; act boxes (ptr/fng) are excluded from censor_skin_mask.
    assert sh.censor_skin_mask(gray, [(50, 50, 250, 250, "spr", 0.50)], labels)[150, 120]
    assert not sh.censor_skin_mask(gray, [(50, 50, 250, 250, "ptr", 0.90)], labels).any()


def test_pp_hair_mask_finds_uncensored_pubic_hair_and_rejects_heads_clothes_and_borders():
    gray = np.full((400, 1280), 235, np.uint8)
    labels = np.zeros((400, 1280), np.uint8)
    _hatch(gray, 220, 120, 60, dense=True)  # sits just above a tight `spr` box
    spr = (200, 180, 300, 300, "spr", 0.65)
    m = sh.pp_hair_mask(gray, [spr], labels)
    assert m[130:170, 230:270].all()
    # Inside an act box (`ptr`), pubic hair inside the box is caught too.
    ptr = (180, 100, 340, 300, "ptr", 0.70)
    assert sh.pp_hair_mask(gray, [ptr], labels)[130:170, 230:270].all()
    # Overlapping head box or clothes labels block it.
    assert not sh.pp_hair_mask(gray, [ptr, (200, 100, 300, 200, "head", 0.9)], labels).any()
    clothed = labels.copy()
    clothed[120:180, 220:280] = sh.SEG_CLOTHES
    assert not sh.pp_hair_mask(gray, [ptr], clothed).any()
    # Head-overlapping `pns` (blowjob) is skipped by pp_hair_mask.
    pns = (180, 100, 340, 300, "pns", 0.80)
    assert sh.pp_hair_mask(gray, [pns], labels)[130:170, 230:270].all()
    assert not sh.pp_hair_mask(gray, [pns, (150, 50, 250, 150, "head", 0.9)], labels).any()


def test_bare_boxes_promotes_hip_and_pp13_overlaps_when_unclothed():
    hip = (40, 40, 200, 200, "hip", 0.6)
    jackx = (40, 40, 200, 200, "jackx", 0.7)
    pussy = (100, 100, 150, 150, "pussy", 0.25)
    spr = (100, 100, 150, 150, "spr", 0.40)
    blank = np.zeros((250, 250), np.uint8)
    clothed = np.full((250, 250), sh.SEG_CLOTHES, np.uint8)
    assert sh.bare_boxes([hip], blank) == []  # standalone hip never promotes
    assert sh.bare_boxes([hip, pussy], blank) == [hip]  # unclothed hip overlapping pussy promotes
    assert sh.bare_boxes([hip, pussy], clothed) == []  # clothed hip stays untouched
    assert sh.bare_boxes([jackx, spr], blank) == [jackx]  # pose overlapping pp13 promotes
    assert sh.bare_boxes([hip, spr], blank) == [hip]  # hip overlapping pp13 promotes


def test_pp_boxes_runs_single_view_on_clothed_pages_and_three_views_on_explicit_pages():
    class _StubPP:
        def __init__(self, out):
            self.calls = 0
            self.out = out

        def detect(self, image, conf):
            self.calls += 1
            return list(self.out)

    page = Image.new("RGB", (600, 900), (240, 240, 240))
    hinter = sh.SkinHinter()
    hinter._pp = _StubPP([])
    # Clothed page (only head + bust): runs 1 full-page view only.
    assert hinter.pp_boxes(page, [(10, 10, 100, 100, "head", 0.9), (10, 100, 100, 200, "bust", 0.8)]) == []
    assert hinter._pp.calls == 1
    # Explicit signal (boob): runs 1 full-page + 2 crop views = 3 calls.
    hinter._pp = _StubPP([(20, 20, 80, 80, "spr", 0.6), (20, 20, 80, 80, "orl", 0.9)])
    boxes = hinter.pp_boxes(page, [(10, 10, 100, 100, "boob", 0.8)])
    assert hinter._pp.calls == 3
    assert all(b[4] == "spr" for b in boxes) and len(boxes) == 3  # `orl` filtered out
