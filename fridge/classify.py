"""A small CNN that recognises the food category of a crop."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .detect import crop, detect_items, iou
from .items import CATEGORIES
from .scene import Fridge, empty_fridge


class FoodNet(nn.Module):
    """4 conv blocks (conv-BN-ReLU-pool) -> global average pool -> linear classifier.
    About 165k parameters: tiny, trains on a laptop CPU in a few minutes."""

    def __init__(self, n_classes=len(CATEGORIES)):
        super().__init__()
        layers, c = [], 3
        for cout in (24, 48, 96, 128):
            layers += [nn.Conv2d(c, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout),
                       nn.ReLU(inplace=True), nn.MaxPool2d(2)]
            c = cout
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(c, n_classes))

    def forward(self, x):
        return self.classifier(self.features(x).mean(dim=(2, 3)))


def to_tensor(crops):
    x = torch.as_tensor(np.stack(crops)).permute(0, 3, 1, 2).float() / 255.0
    return (x - 0.5) / 0.25


def make_dataset(n_scenes, seed, items_per_scene=12, days=3):
    """Crops exactly as the pipeline will see them: rendered fridge -> detector -> crop,
    labelled by matching each detected box to the ground-truth box (IoU > 0.5)."""
    ref = empty_fridge()
    X, y = [], []
    for s in range(n_scenes):
        f = Fridge(seed=seed * 100_000 + s)
        for _ in range(items_per_scene):
            f.add_random()
        for _ in range(days):
            img, truth = f.render()
            boxes, _ = detect_items(img, ref)
            for b in boxes:
                best = max(truth, key=lambda t: iou(b, t[2]), default=None)
                if best is not None and iou(b, best[2]) > 0.5:
                    X.append(crop(img, b)); y.append(CATEGORIES.index(best[1]))
            f.next_day()
    return np.stack(X), np.array(y)


@torch.no_grad()
def predict(model, crops):
    """Returns (class indices, confidences)."""
    model.eval()
    p = torch.softmax(model(to_tensor(crops)), dim=1)
    conf, idx = p.max(dim=1)
    return idx.numpy(), conf.numpy()


def load(path="weights/foodnet.pt"):
    m = FoodNet()
    m.load_state_dict(torch.load(path, map_location="cpu"))
    return m.eval()
