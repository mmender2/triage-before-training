"""VTaC 1-D CNN on the benchmark inputs (two ECG leads, PLETH, ABP; 10 s before onset). Kept apart from xgboost:
the two in one process crash or hang on this machine.

Run directly to train on the training split (seeds 0-2) and report validation AUROC. The test split is not read.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vt_baselines import cnn_input, events

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


class VTNet(nn.Module):
    def __init__(self, cin=4):
        super().__init__()
        ch = [cin, 16, 32, 64, 64, 96]
        blocks = []
        for i in range(5):
            blocks += [nn.Conv1d(ch[i], ch[i + 1], kernel_size=7, padding=3), nn.BatchNorm1d(ch[i + 1]), nn.ReLU(),
                       nn.MaxPool1d(4 if i < 3 else 2), nn.Dropout(0.1)]
        self.net = nn.Sequential(*blocks)
        self.head = nn.Linear(96 * 2, 1)

    def forward(self, x):
        h = self.net(x)
        return self.head(torch.cat([h.mean(-1), h.amax(-1)], 1)).squeeze(1)


def train_vtnet(x, y, seed, epochs=40, patience=6, init=None, net=None, lr=1e-3):
    """AdamW 1e-3, batch 32, up to 40 epochs, early stopping on an internal 15% split (patience 6)."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(y))
    cut = min(max(1, int(round(0.85 * len(y)))), len(y) - 1)
    tr, va = order[:cut], order[cut:]
    torch.manual_seed(seed)
    model = (net or VTNet)(x.shape[1]).to(DEVICE)
    if init is not None:
        model.load_state_dict(init)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()
    xt, yt = torch.tensor(x), torch.tensor(y, dtype=torch.float32)
    best, bad, state = float("-inf"), 0, None
    for _ in range(epochs):
        model.train()
        perm = rng.permutation(len(tr))
        for s in range(0, len(tr), 32):
            idx = tr[perm[s:s + 32]]
            xb = xt[idx].clone()
            shift = int(rng.integers(-125, 126))
            xb = torch.roll(xb, shifts=shift, dims=-1) * float(rng.uniform(0.9, 1.1))
            opt.zero_grad()
            loss_fn(model(xb.to(DEVICE)), yt[idx].to(DEVICE)).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            score = -float(loss_fn(model(xt[va].to(DEVICE)), yt[va].to(DEVICE)))
        if score > best + 1e-4:
            best, bad, state = score, 0, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if state:
        model.load_state_dict(state)
    return model.cpu().eval()


def predict_vtnet(model, x):
    with torch.no_grad():
        return torch.sigmoid(model(torch.tensor(x))).numpy()


def main() -> None:
    from sklearn.metrics import roc_auc_score

    tr, va = events("train"), events("val")
    x_tr = np.stack([cnn_input(e) for e in tr.event])
    x_va = np.stack([cnn_input(e) for e in va.event])
    preds = []
    for s in (0, 1, 2):
        preds.append(predict_vtnet(train_vtnet(x_tr, tr.y.to_numpy().astype(np.float32), s), x_va))
        print(f"CNN seed {s} validation AUROC {roc_auc_score(va.y, preds[-1]):.3f}", flush=True)
    print(f"CNN seed-mean validation AUROC {roc_auc_score(va.y, np.mean(preds, axis=0)):.3f}", flush=True)


if __name__ == "__main__":
    main()
