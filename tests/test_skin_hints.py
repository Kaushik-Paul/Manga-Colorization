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

    def detect_views(self, image):
        return self.boxes


def _hinter(boxes, skin_share=1.0):
    h = sh.SkinHinter()
    h._detector, h._segmenter = _Det(boxes), _Seg(skin_share)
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


def test_cpu_threads_is_positive():
    assert sh.cpu_threads() >= 1
