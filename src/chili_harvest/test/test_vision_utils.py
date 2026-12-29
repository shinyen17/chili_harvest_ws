import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from chili_harvest import vision_utils as vu  # noqa: E402


def test_labels():
    assert vu.normalize_label('Semi-Ripe') == 'semiripe'
    assert vu.normalize_label('unripe') != vu.normalize_label('ripe')


def test_match_chili():
    assert vu.match_chili([10, 10, 50, 100], [[200, 200, 240, 300], [12, 12, 52, 98]]) == 1
    assert vu.match_chili([10, 10, 50, 100], [[200, 200, 240, 300]]) is None


def _scene():
    # chili hanging at x 40..60, y 50..120; its stem above at x 48..52, y 20..50
    # a second stem far away at x 150..154
    h, w = 200, 200
    chili = np.zeros((h, w), bool)
    chili[50:120, 40:60] = True
    stem = np.zeros((h, w), bool)
    stem[20:50, 48:52] = True
    other = np.zeros((h, w), bool)
    other[20:50, 150:154] = True
    return chili, stem, other


def test_select_and_cut():
    chili, stem, other = _scene()
    idx, attach = vu.select_stem([other, stem], chili_mask=chili, gap_px=5)
    assert idx == 1
    u, v = vu.cut_pixel(stem, attach, ratio=0.5)
    assert 48 <= u < 52 and 30 <= v <= 40   # middle of the stem
    u0, v0 = vu.cut_pixel(stem, attach, ratio=0.0)
    assert v0 >= 44                          # near the chili
    idx, _ = vu.select_stem([other], chili_mask=chili, gap_px=5)
    assert idx is None                       # far stem is rejected


def test_depth():
    chili, stem, _ = _scene()
    depth = np.zeros(chili.shape, np.uint16)
    depth[chili] = 400
    depth[stem] = 900                         # stem "missed", sees background
    zs = vu.robust_depth_mm(depth, stem)
    zc = vu.robust_depth_mm(depth, chili)
    z, src = vu.fuse_depth(zs, zc)
    assert (z, src) == (400.0, 'chili')
    depth[stem] = 410
    z, src = vu.fuse_depth(vu.robust_depth_mm(depth, stem), zc)
    assert (z, src) == (410.0, 'stem')


def test_deproject():
    K = [[500, 0, 320], [0, 500, 240], [0, 0, 1]]
    x, y, z = vu.deproject(320 + 50, 240, 0.5, K)
    assert abs(x - 0.05) < 1e-9 and y == 0 and z == 0.5


def _img(bgr, shape=(200, 200)):
    img = np.zeros(shape + (3,), np.uint8)
    img[:] = bgr
    return img


def test_color_filter_rejects_skin_wood_metal():
    region = np.zeros((200, 200), bool)
    region[50:150, 80:120] = True
    red_chili = vu.chili_color_fraction(_img((30, 30, 200)), region)[0]
    green_chili = vu.chili_color_fraction(_img((40, 160, 50)), region)[0]
    orange_chili = vu.chili_color_fraction(_img((20, 110, 235)), region)[0]
    assert orange_chili > 0.9
    skin = vu.chili_color_fraction(_img((140, 170, 225)), region)[0]      # light skin tone
    wood = vu.chili_color_fraction(_img((60, 100, 140)), region)[0]       # brown table leg
    metal = vu.chili_color_fraction(_img((150, 150, 150)), region)[0]     # grey leg
    assert red_chili > 0.9 and green_chili > 0.9
    assert skin < 0.1 and wood < 0.1 and metal < 0.1


def test_elongation():
    thin = np.zeros((200, 200), bool)
    thin[40:160, 90:110] = True
    blob = np.zeros((200, 200), bool)
    blob[60:140, 60:140] = True
    assert vu.elongation(thin) > 4
    assert vu.elongation(blob) < 1.2


def test_box_area_fraction():
    assert abs(vu.box_area_fraction([0, 0, 100, 100], 200, 200) - 0.25) < 1e-9


def test_tracker_needs_repeated_frames():
    tr = vu.DetectionTracker(window=5, needed=3)
    box = [10, 10, 50, 100]
    assert tr.update([box])[0][0] is False
    assert tr.update([[11, 10, 51, 101]])[0][0] is False
    assert tr.update([[12, 11, 52, 101]])[0][0] is True     # 3rd sighting
    # a one-frame flash elsewhere is never confirmed
    flash = tr.update([[150, 150, 190, 190]])
    assert flash[0][0] is False
    for _ in range(5):
        tr.update([])
    assert tr.tracks == []
