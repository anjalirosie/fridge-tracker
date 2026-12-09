"""Procedural food sprites and their typical fridge shelf life.

Each category is drawn with simple shapes and random variation (size, colour, angle,
label), so the classifier has to learn the *category*, not one fixed picture.
Sprites are RGBA: alpha marks the item's pixels.
"""
from __future__ import annotations

import cv2
import numpy as np

# Typical fridge life in days once bought/opened. Rough defaults for a demo, NOT food
# safety advice; edit them to taste (and check the label and your nose).
SHELF_LIFE = {
    "milk": 7, "eggs": 28, "apple": 30, "banana": 5, "cheese": 21,
    "yogurt": 10, "lettuce": 5, "leftovers": 4, "juice": 7, "tomato": 7,
}
CATEGORIES = list(SHELF_LIFE)


def _canvas(w, h):
    return np.zeros((h, w, 4), np.uint8)


def _col(rng, base, jitter=18):
    return tuple(int(c) for c in np.clip(np.array(base) + rng.normal(0, jitter, 3), 0, 255)) + (255,)


def draw_item(category: str, rng: np.random.Generator) -> np.ndarray:
    s = rng.uniform(0.85, 1.15)
    if category == "milk":
        w, h = int(46 * s), int(96 * s)
        img = _canvas(w, h)
        cv2.rectangle(img, (0, int(h * 0.22)), (w - 1, h - 1), _col(rng, (240, 240, 235), 8), -1)
        cv2.fillPoly(img, [np.array([[0, int(h * .22)], [w // 2, 0], [w - 1, int(h * .22)]])], _col(rng, (225, 225, 220), 8))
        band = _col(rng, [(40, 90, 200), (200, 40, 40), (40, 160, 70)][rng.integers(3)], 10)
        cv2.rectangle(img, (0, int(h * .45)), (w - 1, int(h * .62)), band, -1)
    elif category == "eggs":
        w, h = int(120 * s), int(40 * s)
        img = _canvas(w, h)
        cv2.rectangle(img, (0, h // 3), (w - 1, h - 1), _col(rng, (190, 180, 160)), -1)
        for i in range(6):
            cv2.circle(img, (int((i + .5) * w / 6), h // 3), int(w / 14), _col(rng, (205, 195, 175), 6), -1)
    elif category == "apple":
        r = int(24 * s)
        img = _canvas(2 * r + 4, 2 * r + 12)
        c = [(200, 30, 35), (120, 190, 50), (220, 60, 40)][rng.integers(3)]
        cv2.circle(img, (r + 2, r + 10), r, _col(rng, c), -1)
        cv2.circle(img, (r - r // 3, r + 2), r // 4, _col(rng, np.array(c) * 0.7 + 70, 5), -1)   # highlight
        cv2.line(img, (r + 2, 10), (r + 5, 0), (90, 60, 30, 255), 3)
    elif category == "banana":
        w, h = int(110 * s), int(50 * s)
        img = _canvas(w, h)
        cv2.ellipse(img, (w // 2, 0), (w // 2 - 4, h - 8), 0, 20, 160, _col(rng, (240, 210, 50)), int(14 * s))
        cv2.circle(img, (8, int(h * .35)), 4, (80, 60, 20, 255), -1)
    elif category == "cheese":
        w, h = int(80 * s), int(50 * s)
        img = _canvas(w, h)
        c = _col(rng, (250, 190, 40) if rng.random() < .5 else (250, 230, 120))
        cv2.fillPoly(img, [np.array([[0, h - 1], [w - 1, h - 1], [w - 1, h // 4], [w // 5, 0]])], c)
        for _ in range(3):
            cv2.circle(img, (int(rng.uniform(.3, .85) * w), int(rng.uniform(.45, .8) * h)), int(4 * s), (200, 150, 30, 255), -1)
    elif category == "yogurt":
        w, h = int(46 * s), int(50 * s)
        img = _canvas(w, h)
        cv2.fillPoly(img, [np.array([[0, 6], [w - 1, 6], [w - 7, h - 1], [6, h - 1]])], _col(rng, (245, 245, 245), 6))
        cv2.rectangle(img, (0, 0), (w - 1, 8), _col(rng, [(220, 60, 120), (90, 60, 200), (240, 150, 30)][rng.integers(3)], 10), -1)
    elif category == "lettuce":
        r = int(36 * s)
        img = _canvas(2 * r, int(1.6 * r))
        for _ in range(7):
            cv2.ellipse(img, (int(r + rng.normal(0, r / 3)), int(.8 * r + rng.normal(0, r / 5))),
                        (int(r * .6), int(r * .45)), rng.uniform(0, 180), 0, 360, _col(rng, (70, 160, 60), 25), -1)
        for _ in range(4):
            a = rng.uniform(0, np.pi)
            cv2.line(img, (r, int(.8 * r)), (int(r + r * .7 * np.cos(a)), int(.8 * r - r * .5 * np.sin(a))), (190, 230, 160, 255), 2)
    elif category == "leftovers":
        w, h = int(100 * s), int(56 * s)
        img = _canvas(w, h)
        cv2.rectangle(img, (0, 8), (w - 1, h - 1), _col(rng, (215, 220, 225), 6), -1)
        cv2.rectangle(img, (6, 18), (w - 7, h - 6), _col(rng, [(170, 90, 40), (200, 130, 50), (150, 60, 40)][rng.integers(3)], 20), -1)
        cv2.rectangle(img, (0, 0), (w - 1, 10), _col(rng, (60, 110, 200), 15), -1)
    elif category == "juice":
        w, h = int(42 * s), int(104 * s)
        img = _canvas(w, h)
        cv2.rectangle(img, (0, int(h * .25)), (w - 1, h - 1), _col(rng, (250, 140, 20)), -1)
        cv2.fillPoly(img, [np.array([[0, int(h * .25)], [w // 3, int(h * .1)], [2 * w // 3, int(h * .1)], [w - 1, int(h * .25)]])], _col(rng, (250, 150, 30)))
        cv2.rectangle(img, (w // 3, 0), (2 * w // 3, int(h * .1)), _col(rng, (30, 120, 40), 10), -1)
        cv2.rectangle(img, (3, int(h * .5)), (w - 4, int(h * .7)), (255, 255, 255, 255), -1)
    elif category == "tomato":
        r = int(18 * s)
        img = _canvas(2 * r + 4, 2 * r + 8)
        cv2.ellipse(img, (r + 2, r + 6), (r, int(r * .85)), 0, 0, 360, _col(rng, (215, 40, 30)), -1)
        for a in np.linspace(0, 2 * np.pi, 5, endpoint=False):
            cv2.line(img, (r + 2, 6), (int(r + 2 + 8 * np.cos(a)), int(6 + 5 * np.sin(a))), (40, 130, 40, 255), 3)
    else:
        raise ValueError(category)
    return img
