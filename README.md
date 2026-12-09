# Fridge Tracker: Know What's in Your Fridge Before It Goes Off

Everyone has found a forgotten container of leftovers at the back of the fridge. This
project is the software for a small camera inside the fridge door. Every time the door
closes it takes a photo, finds each item, recognises what it is, remembers **which day it
first appeared**, and warns you before it's likely to expire.

![Two simulated weeks of fridge photos](media/fridge_week.gif)

*Two simulated weeks. Boxes turn amber two days before an item's typical shelf life runs
out and red after. The panel lists what to use soon and what changed today.*

## How it works

```mermaid
flowchart LR
    A[Fridge photo] --> B[Detect items<br/>difference from empty-fridge photo]
    B --> C[Classify each crop<br/>small CNN, 10 foods]
    C --> D[Track across days<br/>Hungarian matching]
    D --> E[Expiry = first seen + shelf life]
    E --> F[Alerts: use soon / expired]
```

1. **Detection without a detector network.** The camera is fixed and the fridge's back
   wall never changes. Anything that differs from a photo of the empty fridge is food. A
   brightness correction handles the fridge light varying.
2. **Classification** with a ~165k-parameter CNN (PyTorch) that trains in about a minute
   on a laptop CPU.
3. **Tracking.** Today's items are matched to yesterday's with the Hungarian algorithm (same
   category, moved no more than a little). Matched items keep their original date, unmatched
   old items were eaten, and unmatched new ones are new groceries.
4. **Expiry.** First-seen day plus a typical shelf life per food (an editable table in
   `fridge/items.py`; these are rough defaults, not food-safety advice).

## Results (on simulated photos, scored against ground truth)

| Condition | Detection precision | Detection recall | Classification accuracy |
|---|---|---|---|
| Normal | 98.9% | 98.6% | 99.8% |
| Dim light (60 to 75%) | 99.1% | 96.4% | 97.1% |
| Blurry camera | 99.4% | 98.3% | 99.7% |
| Noisy camera | 99.7% | 98.9% | 99.8% |

**End to end over 10 simulated fortnights:** the arrival day is correct for 96.3% of
item-days, and expiry alerts have 96.7% precision and 100% recall.

**Being honest about these numbers:** the foods are drawn procedurally, so they're far
easier to recognise than real groceries in real fridges. The high accuracy shows the
pipeline works and the evaluation is sound. It doesn't mean the model would work on a real
fridge. The stress tests show where it starts to break (dim light hurts most), and real
photos would be the true test.

![Confusion matrix](media/confusion_matrix.png)

## What's inside

| File | What it does |
|---|---|
| `fridge/items.py` | 10 procedurally drawn foods with random variation, and the shelf-life table |
| `fridge/scene.py` | Simulates a fridge over days: eating, shopping, nudging items, lighting, blur, noise |
| `fridge/detect.py` | Background-difference detector with lighting compensation, cropping, IoU |
| `fridge/classify.py` | FoodNet CNN, dataset builder (crops come from the real detector, as at inference) |
| `fridge/tracker.py` | Inventory with Hungarian matching, first-seen dates and alerts |
| `fridge/pipeline.py` | Photo → alerts, skipping low-confidence predictions |
| `train.py` / `evaluate.py` / `demo.py` | Train, score every stage under 4 conditions, render the GIF |
| `weights/foodnet.pt` | Trained weights (about 650 KB) so tests and the demo run without training |
| `tests/` | 11 tests, from geometry up to an end-to-end "old leftovers trigger an alert" |

## Run it

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest
python train.py        # optional, about 1 minute on CPU; weights are included
python evaluate.py     # prints the tables above
python demo.py
```

## Design choices

- **Classical detection, learned recognition.** With a fixed camera, background
  difference finds items almost perfectly with zero training data. The hard question is
  *what* each item is, so that's where the neural network goes. Using ML only where it's
  needed keeps the system simple and debuggable.
- **Train on what inference sees.** Training crops come from the real detector's boxes,
  not perfect ground-truth boxes, so the classifier learns to handle slightly off-centre
  crops.
- **Square crops that keep the aspect ratio.** A tall milk carton and a wide egg box
  differ in shape. Stretching every crop to a square would throw that away.
- **Skip low-confidence predictions.** A wrong label gives a wrong expiry date, which is
  worse than a missing entry.
- **Hungarian matching for tracking.** It gives the globally best one-to-one assignment.
  Greedy matching can steal one item's match from another when two items of the same
  kind sit side by side.
- **Stress tests and an end-to-end metric.** Per-stage accuracy can look great while the
  thing the user cares about ("is this alert right?") is wrong. So I measure both.

## Limitations and next steps

- **Synthetic-to-real gap.** The next step is photos from a real fridge, labelled with a
  tool like Label Studio, fine-tuning a pretrained model (for example MobileNet or a small
  YOLO).
- Items that touch merge into one blob. A learned detector or instance segmentation would
  fix that.
- An item eaten and replaced by the same food in the same spot overnight looks like one
  item, so its date stays old. Reading printed dates with OCR, or noticing the door was
  opened, would help.
- Items hidden behind other items can't be seen. A second camera angle would help.

## License

MIT
