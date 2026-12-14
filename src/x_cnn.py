"""X: refit the W full-pool CNN (seeds 0-2) and predict the VTaC test split and the 2015 VT alarms. No API calls.
Kept apart from xgboost; see vt_cnn.py. Design frozen in ANALYSIS_PLAN.md (addendum X).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1] / "results"
sys.path.insert(0, str(HERE))
from vt_baselines import PRED, cnn_input, events, pool
from vt_cnn import predict_vtnet, train_vtnet
from x_c2015 import C15, WIN15, alarms, windows_from


def main() -> None:
    p, te = pool(), events("test")
    x = np.stack([cnn_input(e) for e in p.event])
    x_te = np.stack([cnn_input(e) for e in te.event])
    with windows_from(WIN15):
        x_15 = np.stack([cnn_input(e) for e in alarms().event])
    y = p.y.to_numpy().astype(np.float32)
    for s in (0, 1, 2):
        out = PRED / "x_cnn" / f"x_cnn_s{s}.npz"
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists():
            continue
        m = train_vtnet(x, y, s)
        np.savez(out, vtac_test=predict_vtnet(m, x_te), c2015=predict_vtnet(m, x_15))
        print(f"fit seed {s}", flush=True)
    print("CNN fits done", flush=True)


if __name__ == "__main__":
    main()
