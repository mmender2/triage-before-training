"""Z: network fits. No API calls. Kept apart from xgboost (see vt_cnn.py). Design frozen in ANALYSIS_PLAN.md (addendum Z).

  za  VTNet (seeds 0-2) at the PI label budgets 203, 406, 812, 2030 (5 draws), predicting validation and test
  zb  1-D ResNet-18 and VTNet on lead II + PPG, 30 s, the QualityFM input setting, on the full pool
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parents[1] / "results"
sys.path.insert(0, str(HERE))
from vt_baselines import PRED, VT, budget_subsets, cnn_input, events, pool
from vt_cnn import DEVICE, predict_vtnet, train_vtnet

ZA_BUDGETS = (203, 406, 812, 2030)
RUNS = PRED / "cnn_runs"


class Basic(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv1d(cin, cout, 3, stride, 1, bias=False)
        self.b1 = nn.BatchNorm1d(cout)
        self.c2 = nn.Conv1d(cout, cout, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm1d(cout)
        self.down = None if stride == 1 and cin == cout else nn.Sequential(nn.Conv1d(cin, cout, 1, stride, bias=False), nn.BatchNorm1d(cout))

    def forward(self, x):
        h = torch.relu(self.b1(self.c1(x)))
        h = self.b2(self.c2(h))
        return torch.relu(h + (x if self.down is None else self.down(x)))


class ResNet18(nn.Module):
    """1-D ResNet-18: BasicBlock [2, 2, 2, 2], widths 64-512, stem kernel 7 stride 2 (addendum Z)."""

    def __init__(self, cin=2):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(cin, 64, 7, 2, 3, bias=False), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(3, 2, 1))
        layers, c = [], 64
        for w, s in ((64, 1), (128, 2), (256, 2), (512, 2)):
            layers += [Basic(c, w, s), Basic(w, w, 1)]
            c = w
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(512, 1)

    def forward(self, x):
        return self.head(self.body(self.stem(x)).mean(-1)).squeeze(1)


def za():
    p, va, te = pool(), events("val"), events("test")
    x = np.stack([cnn_input(e) for e in p.event])
    x_va = np.stack([cnn_input(e) for e in va.event])
    x_te = np.stack([cnn_input(e) for e in te.event])
    y = p.y.to_numpy().astype(np.float32)
    for (n, d), idx in sorted(budget_subsets(p.y, ZA_BUDGETS).items()):
        if n not in ZA_BUDGETS:
            continue
        for s in (0, 1, 2):
            out = RUNS / f"n{n}_d{d}_s{s}.npz"
            if out.exists():
                continue
            m = train_vtnet(x[idx], y[idx], s)
            np.savez(out, val=predict_vtnet(m, x_va), test=predict_vtnet(m, x_te))
            print(f"za fit n={n} draw={d} seed={s}", flush=True)
    print("za done", flush=True)


def zb():
    from z_compare import qf_input

    p, va, te = pool(), events("val"), events("test")
    y = p.y.to_numpy().astype(np.float32)
    for arch in ("resnet18", "vtnet"):
        x, x_va, x_te = (np.stack([qf_input(e, arch) for e in df.event]) for df in (p, va, te))
        for s in (0, 1, 2):
            out = PRED / "z_runs" / f"{arch}_s{s}.npz"
            if out.exists():
                continue
            out.parent.mkdir(exist_ok=True)
            m = train_vtnet(x, y, s, net=ResNet18 if arch == "resnet18" else None)
            np.savez(out, val=predict_vtnet(m, x_va), test=predict_vtnet(m, x_te))
            print(f"zb fit {arch} seed={s}", flush=True)
    print("zb done", flush=True)


if __name__ == "__main__":
    {"za": za, "zb": zb}[sys.argv[1]]()
