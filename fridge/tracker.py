"""Remember each item across days and work out when it will expire.

Each day we get a list of detections (box + predicted category). We match them to
yesterday's inventory with the Hungarian algorithm (optimal one-to-one assignment):
  cost(old, new) = horizontal distance + vertical distance, on the same category,
                   or "impossible" if the category differs or it moved too far.
  * matched     -> same item, keep its original "first seen" day
  * old, unmatched -> it was eaten / thrown out
  * new, unmatched -> new groceries: first seen today
Expiry = first seen + typical shelf life for that category.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from .items import SHELF_LIFE

BIG = 1e6


@dataclass
class Tracked:
    tid: int
    category: str
    box: tuple
    first_seen: int

    def expires(self):
        return self.first_seen + SHELF_LIFE[self.category]

    def days_left(self, today):
        return self.expires() - today


class Inventory:
    def __init__(self, max_move=60):
        self.items: list[Tracked] = []
        self.max_move = max_move
        self.next_id = 0
        self.log = []   # (day, "added"/"removed", category)

    def update(self, day, detections):
        """detections: list of (box, category)."""
        old, new = self.items, detections
        cost = np.full((len(old), len(new)), BIG)
        for i, o in enumerate(old):
            ox, oy = o.box[0] + o.box[2] / 2, o.box[1] + o.box[3] / 2
            for j, (b, cat) in enumerate(new):
                nx, ny = b[0] + b[2] / 2, b[1] + b[3] / 2
                dist = abs(nx - ox) + 3 * abs(ny - oy)   # moving between shelves is unlikely
                if cat == o.category and dist <= self.max_move:
                    cost[i, j] = dist
        matched_old, matched_new = set(), set()
        if len(old) and len(new):
            rows, cols = linear_sum_assignment(cost)
            for i, j in zip(rows, cols):
                if cost[i, j] < BIG:
                    old[i].box = new[j][0]
                    matched_old.add(i); matched_new.add(j)
        survivors = [o for i, o in enumerate(old) if i in matched_old]
        for i, o in enumerate(old):
            if i not in matched_old:
                self.log.append((day, "removed", o.category))
        for j, (b, cat) in enumerate(new):
            if j not in matched_new:
                survivors.append(Tracked(self.next_id, cat, b, day))
                self.next_id += 1
                self.log.append((day, "added", cat))
        self.items = survivors

    def alerts(self, today, warn_days=2):
        """Items that are expired or will expire within warn_days, soonest first."""
        out = [(it.days_left(today), it) for it in self.items if it.days_left(today) <= warn_days]
        return [it for _, it in sorted(out, key=lambda p: p[0])]
