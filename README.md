# fridge-tracker

Leftovers tend to get forgotten at the back of the fridge, so this is a project for a camera inside the fridge. It finds each item, figures out what it is, remembers which day it first showed up, and warns you before it's likely to go bad.

![fridge](media/fridge_week.gif)

Boxes turn yellow 2 days before an item's typical shelf life is up and red after that.

## How it works

1. **Find items:** the camera doesn't move, so I compare each photo to a photo of the empty fridge. Anything different is food. I correct for the light being a bit brighter or darker each time.
2. **Classify:** a small CNN in PyTorch (~165k parameters) sorts each crop into 10 foods.
3. **Track:** today's items get matched to yesterday's using the Hungarian algorithm. A match keeps its original date, an old item with no match was eaten, and a new one with no match was just bought.
4. **Expiry:** first-seen day + a typical shelf life (rough numbers in `fridge/items.py`, not real food safety advice).

## Results

I don't have real fridge photos, so the foods are drawn procedurally and the fridge is simulated. That makes recognition a lot easier than it would be in real life, so the numbers below don't mean it would work on a real fridge.

| condition | detection precision | detection recall | classification accuracy |
|---|---|---|---|
| normal | 98.9% | 98.6% | 99.8% |
| dim light | 99.1% | 96.4% | 97.1% |
| blurry | 99.4% | 98.3% | 99.7% |
| noisy | 99.7% | 98.9% | 99.8% |

Over 10 simulated two-week periods, the arrival day was right 96.3% of the time and the expiry alerts had 96.7% precision and 100% recall.

## Running it

```
pip install -r requirements.txt
python -m pytest
python train.py      # optional, ~1 min on CPU, weights are already included
python evaluate.py
python demo.py
```

## Known problems

- If two items touch, they merge into one blob.
- If you eat something and put the same kind of item back in the same spot, it thinks it's the old one.
- Things hidden behind other things can't be seen.
- It really needs real photos. Next I'd fine-tune a pretrained model on photos of my own fridge.
