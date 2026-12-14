"""W: CNN fits for every label budget and draw (seeds 0-2), predicting validation and test. No API calls.
Kept apart from xgboost (vt_study.py) because the two in one process crash or hang on this machine. Design frozen
in ANALYSIS_PLAN.md (addendum W). Each fit is saved under data/vtac/cnn_runs, so the script resumes.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1] / "results"
sys.path.insert(0, str(HERE))
from vt_baselines import PRED, VT, budget_subsets, cnn_input, events, pool
from vt_cnn import predict_vtnet, train_vtnet

RUNS = PRED / "cnn_runs"


def main() -> None:
    RUNS.mkdir(exist_ok=True)
    p, va, te = pool(), events("val"), events("test")
    x = np.stack([cnn_input(e) for e in p.event])
    x_va = np.stack([cnn_input(e) for e in va.event])
    x_te = np.stack([cnn_input(e) for e in te.event])
    y = p.y.to_numpy().astype(np.float32)
    subs = budget_subsets(p.y)
    for (n, d), idx in sorted(subs.items()):
        for s in (0, 1, 2):
            out = RUNS / f"n{n}_d{d}_s{s}.npz"
            if out.exists():
                continue
            m = train_vtnet(x[idx], y[idx], s)
            np.savez(out, val=predict_vtnet(m, x_va), test=predict_vtnet(m, x_te))
            print(f"fit n={n} draw={d} seed={s}", flush=True)
    print("CNN fits done", flush=True)


if __name__ == "__main__":
    main()
