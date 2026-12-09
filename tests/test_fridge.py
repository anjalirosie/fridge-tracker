import numpy as np
import pytest

from fridge.classify import load, predict
from fridge.detect import crop, detect_items, iou
from fridge.items import CATEGORIES, SHELF_LIFE, draw_item
from fridge.pipeline import FridgeTracker
from fridge.scene import Fridge, empty_fridge
from fridge.tracker import Inventory


def test_every_category_draws_with_alpha():
    rng = np.random.default_rng(0)
    for c in CATEGORIES:
        s = draw_item(c, rng)
        assert s.shape[2] == 4 and (s[..., 3] > 0).mean() > 0.2


def test_iou():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert iou((0, 0, 10, 10), (5, 0, 10, 10)) == pytest.approx(50 / 150)
    assert iou((0, 0, 10, 10), (20, 20, 5, 5)) == 0


def test_empty_fridge_has_no_detections():
    img, _ = Fridge(seed=1).render()
    boxes, _ = detect_items(img, empty_fridge())
    assert boxes == []


def test_detector_finds_items_despite_lighting_change():
    f = Fridge(seed=2, light_range=(0.8, 0.8))
    for _ in range(8):
        f.add_random()
    img, truth = f.render()
    boxes, _ = detect_items(img, empty_fridge())
    found = sum(any(iou(b, t[2]) > 0.5 for b in boxes) for t in truth)
    assert found >= len(truth) - 1


def test_crop_is_square_and_resized():
    img = np.zeros((100, 200, 3), np.uint8)
    assert crop(img, (10, 10, 50, 20)).shape == (64, 64, 3)


def test_inventory_keeps_first_seen_date_when_item_moves():
    inv = Inventory()
    inv.update(0, [((100, 50, 40, 80), "milk")])
    inv.update(1, [((115, 50, 40, 80), "milk"), ((300, 50, 40, 40), "apple")])
    milk = next(i for i in inv.items if i.category == "milk")
    apple = next(i for i in inv.items if i.category == "apple")
    assert milk.first_seen == 0 and apple.first_seen == 1


def test_inventory_removes_eaten_items_and_logs_it():
    inv = Inventory()
    inv.update(0, [((100, 50, 40, 80), "milk")])
    inv.update(1, [])
    assert inv.items == [] and (1, "removed", "milk") in inv.log


def test_category_change_is_a_different_item():
    inv = Inventory()
    inv.update(0, [((100, 50, 40, 40), "apple")])
    inv.update(1, [((100, 50, 40, 40), "tomato")])
    assert [i.first_seen for i in inv.items] == [1]


def test_alerts_sorted_by_urgency():
    inv = Inventory()
    inv.update(0, [((10, 10, 20, 20), "leftovers"), ((100, 10, 20, 20), "eggs")])
    inv.update(2, [((10, 10, 20, 20), "leftovers"), ((100, 10, 20, 20), "eggs")])
    alerts = inv.alerts(today=5)
    assert [a.category for a in alerts] == ["leftovers"]
    assert alerts[0].days_left(5) == SHELF_LIFE["leftovers"] - 5


def test_trained_classifier_recognises_rendered_items():
    model = load()
    f = Fridge(seed=123)
    for _ in range(10):
        f.add_random()
    img, truth = f.render()
    crops = [crop(img, t[2]) for t in truth]
    idx, _ = predict(model, crops)
    acc = np.mean([CATEGORIES[i] == t[1] for i, t in zip(idx, truth)])
    assert acc >= 0.9


def test_end_to_end_alerts_old_leftovers():
    f = Fridge(seed=4)
    f.add_random("leftovers")
    tracker = FridgeTracker(load(), empty_fridge())
    for _ in range(SHELF_LIFE["leftovers"] - 1):
        tracker.process(f.day, f.render()[0])
        f.next_day(eat_prob=0.0, n_new=(0, 1))
    alerts = tracker.process(f.day, f.render()[0])
    assert any(a.category == "leftovers" for a in alerts)
