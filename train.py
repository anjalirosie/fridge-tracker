"""Train the food classifier. About 2 minutes on a laptop CPU.

Run:  python train.py     (writes weights/foodnet.pt and media/confusion_matrix.png)
"""
from __future__ import annotations

import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from fridge.classify import FoodNet, make_dataset, predict, to_tensor
from fridge.items import CATEGORIES

torch.manual_seed(0)


def augment(x):
    """Flips and small colour/brightness changes: things the real world will throw at us."""
    if torch.rand(1) < 0.5:
        x = torch.flip(x, dims=(3,))
    gain = 1 + 0.15 * (torch.rand(x.shape[0], 3, 1, 1) - 0.5)
    return x * gain + 0.1 * (torch.rand(x.shape[0], 1, 1, 1) - 0.5)


def main(epochs=8, batch=64):
    t0 = time.time()
    Xtr, ytr = make_dataset(120, seed=1)
    Xte, yte = make_dataset(40, seed=2)        # different scenes, different item instances
    print(f"train {len(Xtr)} crops, test {len(Xte)} crops ({time.time() - t0:.0f}s)")
    Xt, yt = to_tensor(Xtr), torch.as_tensor(ytr)
    model = FoodNet()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    steps = epochs * int(np.ceil(len(Xt) / batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=steps)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt))
        losses = []
        for i in range(0, len(Xt), batch):
            idx = perm[i:i + batch]
            loss = F.cross_entropy(model(augment(Xt[idx])), yt[idx], label_smoothing=0.05)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            losses.append(loss.item())
        pred, _ = predict(model, Xte)
        print(f"epoch {ep + 1}: loss {np.mean(losses):.3f}  test accuracy {np.mean(pred == yte):.3f}  "
              f"({time.time() - t0:.0f}s)")
    torch.save(model.state_dict(), "weights/foodnet.pt")

    pred, _ = predict(model, Xte)
    cm = np.zeros((len(CATEGORIES),) * 2, int)
    for t, p in zip(yte, pred):
        cm[t, p] += 1
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.imshow(cm, cmap="Blues")
    for i in range(len(CATEGORIES)):
        for j in range(len(CATEGORIES)):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks(range(len(CATEGORIES)), CATEGORIES, rotation=45, ha="right")
    ax.set_yticks(range(len(CATEGORIES)), CATEGORIES)
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    ax.set_title(f"Test accuracy {np.mean(pred == yte):.1%} on {len(yte)} unseen crops")
    fig.tight_layout(); fig.savefig("media/confusion_matrix.png", dpi=80)
    print("saved weights/foodnet.pt")


if __name__ == "__main__":
    main()
