"""Simulate two weeks of fridge photos and render what the tracker sees and says.

Run:  python demo.py      (writes media/fridge_week.gif and media/day_snapshot.png)
"""
from __future__ import annotations

import cv2
import imageio.v2 as imageio
import numpy as np

from fridge.classify import load
from fridge.pipeline import FridgeTracker
from fridge.scene import Fridge, empty_fridge

GREEN, AMBER, RED = (40, 170, 60), (240, 160, 20), (220, 40, 40)


def draw(img, tracker, day):
    vis = img.copy()
    for it in tracker.inventory.items:
        x, y, w, h = it.box
        left = it.days_left(day)
        c = RED if left < 0 else AMBER if left <= 2 else GREEN
        cv2.rectangle(vis, (x - 3, y - 3), (x + w + 3, y + h + 3), c, 2)
        label = f"{it.category} {left}d" if left >= 0 else f"{it.category} EXPIRED"
        cv2.putText(vis, label, (x - 2, y - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.4, c, 1, cv2.LINE_AA)
    panel = np.full((img.shape[0], 300, 3), 250, np.uint8)
    put = lambda txt, y, c=(30, 30, 30), s=0.5: cv2.putText(panel, txt, (12, y), cv2.FONT_HERSHEY_SIMPLEX, s, c, 1, cv2.LINE_AA)
    put(f"Day {day}", 32, s=0.8)
    put(f"{len(tracker.inventory.items)} items in the fridge", 60)
    put("Use soon:", 96, s=0.6)
    y = 122
    alerts = tracker.inventory.alerts(day)
    for it in alerts[:10]:
        left = it.days_left(day)
        txt = f"- {it.category}: " + ("expired!" if left < 0 else "today" if left == 0 else f"{left} day(s) left")
        put(txt, y, RED if left < 0 else AMBER)
        y += 24
    if not alerts:
        put("nothing, all fresh", y, GREEN)
    today = [f"{'+' if a == 'added' else '-'} {c}" for d, a, c in tracker.inventory.log if d == day]
    put("Changes today:", 380, s=0.6)
    put(", ".join(today)[:38] or "none", 406)
    put(", ".join(today)[38:76], 428)
    return np.hstack([vis, panel])


def main():
    model = load()
    f = Fridge(seed=11)
    for _ in range(9):
        f.add_random()
    tracker = FridgeTracker(model, empty_fridge())
    frames = []
    for d in range(14):
        if d:
            f.next_day(eat_prob=0.15, n_new=(0, 3))
        img, _ = f.render()
        tracker.process(f.day, img)
        frame = draw(img, tracker, f.day)
        frames.append(cv2.resize(frame, None, fx=0.7, fy=0.7, interpolation=cv2.INTER_AREA))
        if d == 9:
            imageio.imwrite("media/day_snapshot.png", frame)
    imageio.mimsave("media/fridge_week.gif", frames, duration=1.2, loop=0)
    print("wrote media/fridge_week.gif and media/day_snapshot.png")


if __name__ == "__main__":
    main()
