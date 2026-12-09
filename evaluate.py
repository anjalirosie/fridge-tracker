"""Score every stage against ground truth. Prints the tables used in the README.

Run:  python evaluate.py      (needs weights/foodnet.pt, see train.py)
"""
from __future__ import annotations

import numpy as np

from fridge.classify import load, make_dataset, predict
from fridge.detect import detect_items, iou
from fridge.pipeline import FridgeTracker
from fridge.scene import Fridge, empty_fridge

CONDITIONS = {
    "normal": {},
    "dim light (60-75%)": {"light_range": (0.6, 0.75)},
    "blurry camera": {"blur": 2.5},
    "noisy camera": {"noise": 12.0},
}


def detection_scores(cond, n=30):
    ref = empty_fridge()
    tp = fp = fn = 0
    for s in range(n):
        f = Fridge(seed=5000 + s, **cond)
        for _ in range(12):
            f.add_random()
        img, truth = f.render()
        boxes, _ = detect_items(img, ref)
        used = set()
        for b in boxes:
            m = [i for i, t in enumerate(truth) if i not in used and iou(b, t[2]) > 0.5]
            if m:
                used.add(m[0]); tp += 1
            else:
                fp += 1
        fn += len(truth) - len(used)
    return tp / max(tp + fp, 1), tp / max(tp + fn, 1)


def classification_accuracy(model, cond):
    import fridge.classify as fc
    orig = fc.Fridge
    fc.Fridge = lambda seed: orig(seed=seed, **cond)        # same generator, new conditions
    try:
        X, y = make_dataset(20, seed=9)
    finally:
        fc.Fridge = orig
    pred, _ = predict(model, X)
    return float(np.mean(pred == y))


def end_to_end(model, weeks=10, days=14):
    """Does the tracker know WHEN each item arrived? (That's what the expiry date hangs on.)"""
    correct = total = 0
    alert_tp = alert_fp = alert_fn = 0
    for w in range(weeks):
        f = Fridge(seed=7000 + w)
        for _ in range(8):
            f.add_random()
        tracker = FridgeTracker(model, empty_fridge())
        for d in range(days):
            if d:
                f.next_day()
            img, truth = f.render()
            alerts = tracker.process(f.day, img)
            # Score first-seen days: match tracked items to true items by box overlap.
            true_items = {it.uid: it for it in f.items}
            for uid, cat, box in truth:
                best = max(tracker.inventory.items, key=lambda t: iou(t.box, box), default=None)
                total += 1
                if best and iou(best.box, box) > 0.5 and best.category == cat \
                        and best.first_seen == true_items[uid].added_day:
                    correct += 1
            from fridge.items import SHELF_LIFE
            true_alert = {uid for uid, cat, _ in truth
                          if true_items[uid].added_day + SHELF_LIFE[cat] - f.day <= 2}
            got = set()
            for a in alerts:
                best = max(truth, key=lambda t: iou(a.box, t[2]))
                if iou(a.box, best[2]) > 0.5:
                    got.add(best[0])
                else:
                    alert_fp += 1
            alert_tp += len(got & true_alert); alert_fp += len(got - true_alert)
            alert_fn += len(true_alert - got)
    return correct / total, alert_tp / max(alert_tp + alert_fp, 1), alert_tp / max(alert_tp + alert_fn, 1)


if __name__ == "__main__":
    model = load()
    print(f"{'condition':22s} {'det. precision':>14s} {'det. recall':>11s} {'classif. acc':>12s}")
    for name, cond in CONDITIONS.items():
        p, r = detection_scores(cond)
        acc = classification_accuracy(model, cond)
        print(f"{name:22s} {p:14.1%} {r:11.1%} {acc:12.1%}")
    fs, ap, ar = end_to_end(model)
    print(f"\nEnd to end over 10 simulated fortnights (normal conditions):")
    print(f"  first-seen date correct: {fs:.1%} of item-days")
    print(f"  expiry alerts: precision {ap:.1%}, recall {ar:.1%}")
