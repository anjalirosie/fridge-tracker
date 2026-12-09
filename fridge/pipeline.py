"""Glue: photo -> detections -> categories -> inventory update -> alerts."""
from __future__ import annotations

from .classify import predict
from .detect import crop, detect_items
from .items import CATEGORIES
from .tracker import Inventory


class FridgeTracker:
    def __init__(self, model, empty_reference, min_confidence=0.5):
        self.model = model
        self.reference = empty_reference
        self.min_confidence = min_confidence
        self.inventory = Inventory()

    def process(self, day, image):
        boxes, _ = detect_items(image, self.reference)
        detections = []
        if boxes:
            idx, conf = predict(self.model, [crop(image, b) for b in boxes])
            # Low-confidence crops are skipped rather than guessed: a wrong label means
            # a wrong expiry date, which is worse than no entry.
            detections = [(b, CATEGORIES[i]) for b, i, c in zip(boxes, idx, conf) if c >= self.min_confidence]
        self.inventory.update(day, detections)
        return self.inventory.alerts(day)
