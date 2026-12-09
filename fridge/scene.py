"""Simulate a week of fridge photos with exact ground truth.

Every 'day': some items get eaten (removed), new groceries arrive (added), people
nudge things around (small shifts), and the lighting changes a little. We know
exactly which item is where and when it arrived, so we can score every step.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .items import CATEGORIES, draw_item

W, H = 640, 480
SHELVES = [(30, 150), (180, 300), (330, 450)]   # (top, bottom) y of each shelf's space


def empty_fridge(rng=None, light=1.0):
    """The reference image of the empty fridge (white-grey walls, glass shelves)."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    # Light comes from the top-left: brighter there.
    base = 225 - 35 * (yy / H) - 15 * (xx / W)
    img = np.repeat(base[..., None], 3, axis=2) * np.array([0.97, 0.99, 1.0])
    for top, bottom in SHELVES:
        img[bottom:bottom + 8] = [175, 190, 195]           # shelf edge
    img[:, :12] = img[:, -12:] = 160                       # side walls
    return np.clip(img * light, 0, 255).astype(np.uint8)


@dataclass
class Item:
    uid: int
    category: str
    sprite: np.ndarray
    shelf: int
    x: int
    added_day: int


@dataclass
class Fridge:
    seed: int = 0
    items: list = field(default_factory=list)
    day: int = 0
    # Image conditions. Defaults = normal; raise them for a "stress test" (a dim fridge
    # light, a blurry or noisy camera) to see where the models break.
    light_range: tuple = (0.9, 1.08)
    blur: float = 0.7
    noise: float = 3.0

    def __post_init__(self):
        self.rng = np.random.default_rng(self.seed)
        self.next_uid = 0

    def _fits(self, shelf, x, w, ignore=None):
        for it in self.items:
            if it is ignore or it.shelf != shelf:
                continue
            iw = it.sprite.shape[1]
            if x < it.x + iw + 14 and it.x < x + w + 14:    # keep a gap between items
                return False
        return 16 <= x and x + w <= W - 16

    def add_random(self, category=None):
        category = category or CATEGORIES[self.rng.integers(len(CATEGORIES))]
        sprite = draw_item(category, self.rng)
        for _ in range(50):
            shelf = int(self.rng.integers(len(SHELVES)))
            x = int(self.rng.integers(16, W - 16 - sprite.shape[1]))
            if self._fits(shelf, x, sprite.shape[1]):
                self.items.append(Item(self.next_uid, category, sprite, shelf, x, self.day))
                self.next_uid += 1
                return True
        return False                                       # fridge is full

    def next_day(self, eat_prob=0.25, n_new=(1, 4), nudge=20):
        self.day += 1
        self.items = [it for it in self.items if self.rng.random() > eat_prob]
        for it in self.items:                              # people move things a bit
            dx = int(self.rng.integers(-nudge, nudge + 1))
            if self._fits(it.shelf, it.x + dx, it.sprite.shape[1], ignore=it):
                it.x += dx
        for _ in range(int(self.rng.integers(*n_new))):
            self.add_random()

    def render(self):
        """Photo of the fridge plus ground-truth boxes [(uid, category, (x, y, w, h))]."""
        light = self.rng.uniform(*self.light_range)
        img = empty_fridge(light=light).astype(np.float32)
        truth = []
        for it in self.items:
            h, w = it.sprite.shape[:2]
            bottom = SHELVES[it.shelf][1]
            y = bottom - h
            alpha = it.sprite[..., 3:4] / 255.0
            roi = img[y:y + h, it.x:it.x + w]
            img[y:y + h, it.x:it.x + w] = roi * (1 - alpha) + it.sprite[..., :3] * light * alpha
            truth.append((it.uid, it.category, (it.x, y, w, h)))
        img = cv2.GaussianBlur(img, (0, 0), self.blur) + self.rng.normal(0, self.noise, img.shape)
        return np.clip(img, 0, 255).astype(np.uint8), truth
