"""Pure numpy / OpenCV helpers for the chili perception node.

Kept free of ROS imports so they can be unit-tested on any PC:
    python3 -m pytest test/test_vision_utils.py
"""
import re

import cv2
import numpy as np


def normalize_label(name):
    """'Semi-Ripe' -> 'semiripe', 'ripe ' -> 'ripe'. Exact match after this
    avoids the classic bug where 'unripe' contains 'ripe'."""
    return re.sub(r'[^a-z0-9]', '', str(name).lower())


def box_iou(a, b):
    """IoU of two boxes [x1, y1, x2, y2]."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def match_chili(ripe_box, chili_boxes, min_iou=0.3):
    """Index of the segmentation 'chili' box that best overlaps a ripeness
    box, or None."""
    best, best_iou = None, min_iou
    for i, cb in enumerate(chili_boxes):
        iou = box_iou(ripe_box, cb)
        if iou >= best_iou:
            best, best_iou = i, iou
    return best


def _box_mask(shape, box):
    m = np.zeros(shape, dtype=bool)
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    m[max(0, y1):max(0, y2), max(0, x1):max(0, x2)] = True
    return m


def select_stem(stem_masks, chili_mask=None, chili_box=None, gap_px=12,
                max_area_ratio=None, require_above=False):
    """Pick the stem attached to one chili.

    Score = number of stem pixels inside the chili region grown by gap_px.
    Uses the chili mask when available, otherwise the ripeness box.
    max_area_ratio: skip "stems" bigger than this share of the chili's area (a real
    stem is thin and small; a leaf mistaken for a stem is not).
    require_above: skip "stems" whose centre is below the chili's centre (a hanging
    chili's stem is at its top end).
    Returns (index, attach_mask) or (None, None).
    """
    if not stem_masks:
        return None, None
    shape = stem_masks[0].shape
    if chili_mask is not None and chili_mask.any():
        region = chili_mask
    elif chili_box is not None:
        region = _box_mask(shape, chili_box)
    else:
        return None, None
    k = max(1, int(gap_px))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
    grown = cv2.dilate(region.astype(np.uint8), kernel).astype(bool)

    region_area = float(region.sum())
    region_cy = float(np.nonzero(region)[0].mean()) if region_area else 0.0
    best, best_score, best_attach = None, 0, None
    for i, sm in enumerate(stem_masks):
        if max_area_ratio and region_area and sm.sum() > max_area_ratio * region_area:
            continue
        if require_above and region_area and sm.any() and np.nonzero(sm)[0].mean() > region_cy:
            continue
        attach = sm & grown
        score = int(attach.sum())
        if score > best_score:
            best, best_score, best_attach = i, score, attach
    return best, best_attach


def cut_pixel(stem_mask, attach_mask, ratio=0.5):
    """Point on the stem, `ratio` of the way from where it joins the chili
    (0.0) to its far end (1.0). Snapped to a real stem pixel. Returns (u, v)."""
    ys, xs = np.nonzero(stem_mask)
    if len(xs) == 0:
        return None
    pts = np.stack([xs, ys], axis=1).astype(float)
    if attach_mask is not None and attach_mask.any():
        ay, ax = np.nonzero(attach_mask)
        a = np.array([ax.mean(), ay.mean()])
    else:
        a = pts.mean(axis=0)
    far = pts[np.argmax(np.linalg.norm(pts - a, axis=1))]
    goal = a + float(np.clip(ratio, 0.0, 1.0)) * (far - a)
    nearest = pts[np.argmin(np.linalg.norm(pts - goal, axis=1))]
    return int(nearest[0]), int(nearest[1])


def robust_depth_mm(depth, mask, min_mm=150, max_mm=1500, min_pixels=5):
    """Median depth (mm) of valid pixels under a mask, or None."""
    if depth is None or mask is None:
        return None
    vals = depth[mask]
    vals = vals[(vals > min_mm) & (vals < max_mm)]
    if vals.size < min_pixels:
        return None
    return float(np.median(vals))


def fuse_depth(z_stem, z_chili, max_jump_mm=30.0):
    """Stem depth if it agrees with the chili body, else the chili depth.
    Returns (z_mm, source) or (None, None)."""
    if z_stem is not None and (z_chili is None or abs(z_stem - z_chili) <= max_jump_mm):
        return z_stem, 'stem'
    if z_chili is not None:
        return z_chili, 'chili'
    return None, None


def deproject(u, v, z_m, K):
    """Pixel + depth (m) -> 3D point (m) in the optical frame of camera K."""
    fx, fy, cx, cy = K[0][0], K[1][1], K[0][2], K[1][2]
    return ((u - cx) * z_m / fx, (v - cy) * z_m / fy, z_m)


# ---------------------------------------------------------------------------
# False-positive filters (hands, table legs, etc.)
# ---------------------------------------------------------------------------
def box_area_fraction(box, w, h):
    """Box area as a fraction of the image area."""
    bw = max(0.0, box[2] - box[0])
    bh = max(0.0, box[3] - box[1])
    return (bw * bh) / float(max(1, w * h))


def chili_color_fraction(img_bgr, region, min_v=40, red_s=90, green_s=60):
    """Fraction of region pixels that look like chili skin.

    Chili skin is strongly saturated red (ripe), vivid orange (turning) or green
    (unripe); semi-ripe is a mix. Skin, wood, metal and grey plastic mostly are not.
    Returns (chili_fraction, red_fraction, green_fraction).
    """
    if region is None or not region.any():
        return 0.0, 0.0, 0.0
    ys, xs = np.nonzero(region)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    hsv = cv2.cvtColor(img_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    m = region[y0:y1, x0:x1]
    h, s, v = hsv[..., 0][m], hsv[..., 1][m], hsv[..., 2][m]
    n = float(h.size)
    bright = v >= min_v
    red = bright & (s >= red_s) & ((h <= 8) | (h >= 165))
    # turning (semi-ripe) chilies are often a vivid orange; skin and wood are duller
    orange = (v >= 110) & (s >= 150) & (h > 8) & (h <= 22)
    green = bright & (s >= green_s) & (h >= 30) & (h <= 90)
    warm = red | orange
    return float((warm | green).sum()) / n, float(warm.sum()) / n, float(green.sum()) / n


def ripeness_from_color(img_bgr, region, min_v=40):
    """Guess ripeness of a chili mask from its skin colour (no ripeness model needed).

    Red skin = ripe, green = unripe, orange or a red/green mix = semiripe.
    Returns (key or None, {'red':, 'orange':, 'green':} as shares of coloured pixels).
    None when too little of the mask has a clear chili colour.
    """
    if region is None or not region.any():
        return None, {}
    ys, xs = np.nonzero(region)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    hsv = cv2.cvtColor(img_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    m = region[y0:y1, x0:x1]
    h, s, v = hsv[..., 0][m], hsv[..., 1][m], hsv[..., 2][m]
    ok = (v >= min_v) & (s >= 70)
    red = ok & ((h <= 8) | (h >= 165))
    orange = ok & (h > 8) & (h <= 28)
    green = ok & (h >= 29) & (h <= 90)
    tot = float(red.sum() + orange.sum() + green.sum())
    if tot < 0.3 * h.size:
        return None, {}
    sh = {'red': red.sum() / tot, 'orange': orange.sum() / tot, 'green': green.sum() / tot}
    if sh['green'] >= 0.7:
        key = 'unripe'
    elif sh['red'] >= 0.7:
        key = 'ripe'
    else:
        key = 'semiripe'
    return key, {k: round(float(x), 2) for k, x in sh.items()}


def elongation(region):
    """Long side / short side of the region's minimum-area rectangle (1 = round)."""
    if region is None or not region.any():
        return 0.0
    cnts, _ = cv2.findContours(region.astype(np.uint8), cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return 0.0
    (_, _), (a, b), _ = cv2.minAreaRect(max(cnts, key=cv2.contourArea))
    short, long_ = min(a, b), max(a, b)
    return float(long_ / short) if short > 0 else 0.0


class DetectionTracker:
    """Confirms a detection only after it is seen in `needed` of the last
    `window` frames at roughly the same place. Flickering one-frame false
    detections never become confirmed."""

    def __init__(self, window=5, needed=3, iou=0.3):
        self.window, self.needed, self.iou = int(window), int(needed), float(iou)
        self.tracks = []          # each: {'box': [...], 'hist': [bool, ...]}

    def configure(self, window, needed):
        self.window, self.needed = max(1, int(window)), max(1, int(needed))

    def update(self, boxes):
        """boxes: list of [x1, y1, x2, y2] seen this frame.
        Returns list of (confirmed: bool, hits: int) in the same order."""
        used, out = set(), []
        for box in boxes:
            best, best_iou = None, self.iou
            for ti, t in enumerate(self.tracks):
                if ti in used:
                    continue
                v = box_iou(box, t['box'])
                if v >= best_iou:
                    best, best_iou = ti, v
            if best is None:
                self.tracks.append({'box': list(box), 'hist': [True]})
                best = len(self.tracks) - 1
            else:
                t = self.tracks[best]
                t['box'] = list(box)
                t['hist'] = (t['hist'] + [True])[-self.window:]
            used.add(best)
            hits = sum(self.tracks[best]['hist'])
            out.append((hits >= min(self.needed, self.window), hits))
        for ti, t in enumerate(self.tracks):
            if ti not in used:
                t['hist'] = (t['hist'] + [False])[-self.window:]
        self.tracks = [t for t in self.tracks if any(t['hist'])]
        return out
