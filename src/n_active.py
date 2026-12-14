"""N: letting the decision model choose which alarms experts label. No API calls. Design frozen in ANALYSIS_PLAN.md
(addendum N).

  train    CNNs from scratch on UNC- and STRAT-selected alarms (N = 100, 250, 1000), and T8 students fine-tuned on
           UNC-selected alarms (N = 100, 250)
  analyze  frozen endpoints against W's random subsets (run in a separate process from training)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1] / "results"
sys.path.insert(0, str(HERE))
from vt_baselines import PRED, VT, cnn_input, events, pool

RUNS = PRED / "n_runs"
NS = (100, 250, 1000)


def scores(p):
    w = {json.loads(l)["event"]: json.loads(l)["p"]["direct"] for l in (HERE / "vt_calls.jsonl").read_text().splitlines() if l.strip()}
    return np.array([w[e] for e in p.event])


def selections(p):
    s = scores(p)
    out = {}
    unc = np.argsort(-(s * (1 - s)), kind="stable")
    edges = np.quantile(s, np.linspace(0, 1, 11))
    dec = np.clip(np.searchsorted(edges, s, side="right") - 1, 0, 9)
    for n in NS:
        out[("UNC", n, 0)] = unc[:n]
        for d in range(5):
            rng = np.random.default_rng([20261330, d])
            out[("STRAT", n, d)] = np.concatenate([rng.choice(np.flatnonzero(dec == k), n // 10, replace=False) for k in range(10)])
    return out


def train():
    import torch
    from vt_cnn import predict_vtnet, train_vtnet

    RUNS.mkdir(exist_ok=True)
    p, va, te = pool(), events("val"), events("test")
    x = np.stack([cnn_input(e) for e in p.event])
    x_va = np.stack([cnn_input(e) for e in va.event])
    x_te = np.stack([cnn_input(e) for e in te.event])
    y = p.y.to_numpy().astype(np.float32)
    for (kind, n, d), idx in sorted(selections(p).items()):
        for s in (0, 1, 2):
            out = RUNS / f"{kind}_n{n}_d{d}_s{s}.npz"
            if not out.exists():
                m = train_vtnet(x[idx], y[idx], s)
                np.savez(out, val=predict_vtnet(m, x_va), test=predict_vtnet(m, x_te))
                print(f"{kind} n={n} draw={d} seed={s}", flush=True)
            if kind == "UNC" and n in (100, 250):
                out = RUNS / f"FTUNC_n{n}_d0_s{s}.npz"
                if not out.exists():
                    m = train_vtnet(x[idx], y[idx], s, init=torch.load(PRED / "r_runs" / f"T8_s{s}.pt"), lr=1e-4)
                    np.savez(out, val=predict_vtnet(m, x_va), test=predict_vtnet(m, x_te))
                    print(f"FTUNC n={n} seed={s}", flush=True)
    print("train done", flush=True)


def analyze():
    from common import holm
    from common import auroc
    from vt_study import cluster_multi

    p, te = pool(), events("test")
    y, g = te.y.to_numpy(), te.record.to_numpy()
    sel = selections(p)
    mean3 = lambda path: np.mean([np.load(str(path).format(s=s))["test"] for s in (0, 1, 2)], axis=0)
    rand = lambda n: np.array([mean3(PRED / "cnn_runs" / f"n{n}_d{d}_s{{s}}.npz") for d in range(5)])
    unc = lambda n: mean3(RUNS / f"UNC_n{n}_d0_s{{s}}.npz")[None]
    strat = lambda n: np.array([mean3(RUNS / f"STRAT_n{n}_d{d}_s{{s}}.npz") for d in range(5)])
    yp = p.y.to_numpy()
    out = {"auroc": {}, "true_share_selected": {}}
    for n in NS:
        for name, f in (("RAND", rand), ("UNC", unc), ("STRAT", strat)):
            out["auroc"][f"{name}_{n}"] = float(np.mean([auroc(y, r) for r in f(n)]))
        out["true_share_selected"][f"UNC_{n}"] = float(yp[sel[("UNC", n, 0)]].mean())
        out["true_share_selected"][f"STRAT_{n}"] = float(np.mean([yp[sel[("STRAT", n, d)]].mean() for d in range(5)]))
    primary = {"N1_UNC_minus_RAND_250": cluster_multi(y, unc(250), rand(250), g),
               "N2_STRAT_minus_RAND_250": cluster_multi(y, strat(250), rand(250), g)}
    out["primary"] = primary
    out["holm"] = holm({k: v["boot_p"] for k, v in primary.items()})
    sec = {}
    for n in (100, 1000):
        sec[f"UNC_minus_RAND_{n}"] = cluster_multi(y, unc(n), rand(n), g)
        sec[f"STRAT_minus_RAND_{n}"] = cluster_multi(y, strat(n), rand(n), g)
    for n in (100, 250):
        ft_unc = mean3(RUNS / f"FTUNC_n{n}_d0_s{{s}}.npz")[None]
        ft_rand = np.array([mean3(PRED / "r_runs" / f"ft_n{n}_d{d}_s{{s}}.npz") for d in range(5)])
        out["auroc"][f"FTUNC_{n}"] = float(auroc(y, ft_unc[0]))
        out["auroc"][f"FTRAND_{n}"] = float(np.mean([auroc(y, r) for r in ft_rand]))
        sec[f"FTUNC_minus_FTRAND_{n}"] = cluster_multi(y, ft_unc, ft_rand, g)
    out["secondary"] = sec
    (HERE / "n_active.json").write_text(json.dumps(out, indent=2, default=float))
    print({k: round(v, 3) for k, v in out["auroc"].items()})
    print("true share selected", {k: round(v, 2) for k, v in out["true_share_selected"].items()})
    for k, v in {**primary, **sec}.items():
        print(f"{k} {v['point']:+.3f} ({v['lo']:+.3f} to {v['hi']:+.3f}) {v['status']}" + (f" Holm p={out['holm'][k]:.3g}" if k in out["holm"] else ""))


if __name__ == "__main__":
    {"train": train, "analyze": analyze}[sys.argv[1]]()
