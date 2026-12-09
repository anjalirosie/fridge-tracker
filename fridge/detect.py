"""Find items by comparing today's photo with a photo of the EMPTY fridge.

A fixed camera inside a fridge sees the same background every time, so anything that
differs from the empty-fridge reference is food. Steps:
  1. Lighting compensation: estimate one brightness gain from the median pixel ratio
     (most of the image is still background, so the median ignores the food).
  2. Difference image, threshold, morphological closing to fill holes.
  3. Connected components -> bounding boxes; drop tiny blobs (noise).
"""
from __future__ import annotations

import cv2
import numpy as np


def detect_items(img, reference, thresh=22, min_area=250):
    img_f, ref_f = img.astype(np.float32), reference.astype(np.float32) + 1.0
    gain = np.median(img_f / ref_f)
    diff = np.abs(img_f - ref_f * gain).max(axis=2)
    mask = (diff > thresh).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    boxes = [tuple(int(v) for v in stats[i, :4]) for i in range(1, n) if stats[i, 4] >= min_area]
    return sorted(boxes), mask


def crop(img, box, size=64, pad=4):
    """Square crop around a box (keeps the aspect ratio, which helps tell a milk carton
    from an egg box), resized to size x size."""
    x, y, w, h = box
    side = max(w, h) + 2 * pad
    cx, cy = x + w / 2, y + h / 2
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    padded = cv2.copyMakeBorder(img, side, side, side, side, cv2.BORDER_REPLICATE)
    patch = padded[y0 + side:y0 + 2 * side, x0 + side:x0 + 2 * side]
    return cv2.resize(patch, (size, size), interpolation=cv2.INTER_AREA)


def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    return inter / (aw * ah + bw * bh - inter)
