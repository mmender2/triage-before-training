"""W: VTaC false VT alarms. Fits ans_lr, dsp_xgb, and ans_dsp_xgb at every label budget, reads the CNN fits from
vt_study_cnn.py, and computes the frozen endpoints on the test split. No API calls; no torch (see vt_cnn.py).
Design frozen in ANALYSIS_PLAN.md (addendum W).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parents[1] / "results"
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from common import holm
from common import auroc
from common import train_xgb
from vt_baselines import PRED, BUDGETS, DRAWS, VT, budget_subsets, dsp_features, events, pool
from vt_pilot import QUESTIONS

KEYS = ["direct"] + [f"q{k:02d}" for k in range(len(QUESTIONS))]
N_BOOT = 2000
FULL = 4052


def answers():
    rec = {}
    for line in (HERE / "vt_calls.jsonl").read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            rec[r["event"]] = [r["p"][k] for k in KEYS]
    for line in (HERE / "vt_pilot_calls.jsonl").read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            if r["res"] == "high":
                rec[r["event"]] = [r["p"][k] for k in KEYS]
    return rec


def lr_fit(x, y):
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)).fit(x, y)


def xgb_mean(x, y, targets):
    boosters = [train_xgb(x, y, s) for s in (0, 1, 2)]
    return [np.mean([b.predict(xgb.DMatrix(t)) for b in boosters], axis=0) for t in targets]


def cluster_multi(y, a, b, groups, seed=0):
    """Record-cluster bootstrap of the mean over draws of AUROC(a_d) - AUROC(b_d). a, b: (draws, n)."""
    y, groups = np.asarray(y), np.asarray(groups)
    a, b = np.atleast_2d(a), np.atleast_2d(b)
    d = max(len(a), len(b))
    a, b = np.broadcast_to(a, (d, len(y))), np.broadcast_to(b, (d, len(y)))
    stat = lambda t: float(np.mean([auroc(y[t], a[k, t]) - auroc(y[t], b[k, t]) for k in range(d)]))
    recs = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in recs}
    point = stat(np.arange(len(y)))
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(N_BOOT):
        t = np.concatenate([idx[g] for g in rng.choice(recs, len(recs))])
        if len(set(y[t])) == 2:
            draws.append(stat(t))
    draws = np.array(draws)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    p = float(min(1.0, 2 * min((draws <= 0).mean(), (draws >= 0).mean())))
    eq = lo >= -0.03 and hi <= 0.03
    dif = (lo > 0 or hi < 0) and p < 0.05
    return {"point": point, "lo": float(lo), "hi": float(hi), "boot_p": p,
            "auroc_a": float(np.mean([auroc(y, r) for r in a])), "auroc_b": float(np.mean([auroc(y, r) for r in b])),
            "status": "equivalent" if eq else ("different" if dif else "inconclusive")}


def challenge(y, pred):
    tp = int(((pred == 1) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    return {"tpr": tp / max(tp + fn, 1), "tnr": tn / max(tn + fp, 1), "ppv": tp / max(tp + fp, 1),
            "score": 100 * (tp + tn) / max(tp + tn + fp + 5 * fn, 1)}


def operating_points(y_va, s_va, y_te, s_te, groups):
    cands = np.unique(s_va)
    best = max(cands, key=lambda t: challenge(y_va, (s_va >= t).astype(int))["score"])
    ok = [t for t in cands if challenge(y_va, (s_va >= t).astype(int))["tpr"] >= 0.95]
    t95 = max(ok)
    at95 = challenge(y_te, (s_te >= t95).astype(int))
    recs = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in recs}
    rng = np.random.default_rng(0)
    boot = []
    for _ in range(N_BOOT):
        t = np.concatenate([idx[g] for g in rng.choice(recs, len(recs))])
        c = challenge(y_te[t], (s_te[t] >= t95).astype(int))
        boot.append((c["tnr"], c["tpr"]))
    boot = np.array(boot)
    return {"threshold_max_val_score": float(best), "at_max_val_score": challenge(y_te, (s_te >= best).astype(int)),
            "threshold_val_tpr95": float(t95),
            "at_val_tpr95": {**at95, "tnr_ci": [float(v) for v in np.percentile(boot[:, 0], [2.5, 97.5])],
                             "tpr_ci": [float(v) for v in np.percentile(boot[:, 1], [2.5, 97.5])]}}


def main() -> None:
    ans = answers()
    p, va, te = pool(), events("val"), events("test")
    missing = [e for e in list(p.event) + list(va.event) + list(te.event) if e not in ans]
    if missing:
        raise SystemExit(f"{len(missing)} alarms have no answers; rerun vt_calls.py")
    a_tr, a_va, a_te = (np.array([ans[e] for e in df.event]) for df in (p, va, te))
    f_tr, f_va, f_te = (np.stack([dsp_features(e) for e in df.event]) for df in (p, va, te))
    y, y_va, y_te, groups = p.y.to_numpy(), va.y.to_numpy(), te.y.to_numpy(), te.record.to_numpy()
    subs = budget_subsets(p.y)
    runs = PRED / "cnn_runs"
    preds = {}  # (model, N) -> {"val": (draws, n_val), "test": (draws, n_test)}
    for n in BUDGETS + (FULL,):
        draws = range(DRAWS) if n != FULL else [0]
        acc = {m: {"val": [], "test": []} for m in ("ans_lr", "dsp_xgb", "ans_dsp_xgb", "cnn", "combo")}
        for d in draws:
            idx = subs[(n, d)]
            m = lr_fit(a_tr[idx], y[idx])
            lr_va, lr_te = m.predict_proba(a_va)[:, 1], m.predict_proba(a_te)[:, 1]
            dx_va, dx_te = xgb_mean(f_tr[idx], y[idx], [f_va, f_te])
            both = np.hstack([a_tr, f_tr])
            bx_va, bx_te = xgb_mean(both[idx], y[idx], [np.hstack([a_va, f_va]), np.hstack([a_te, f_te])])
            cnn = [np.load(runs / f"n{n}_d{d}_s{s}.npz") for s in (0, 1, 2)]
            c_va, c_te = np.mean([c["val"] for c in cnn], axis=0), np.mean([c["test"] for c in cnn], axis=0)
            for name, v, t in (("ans_lr", lr_va, lr_te), ("dsp_xgb", dx_va, dx_te), ("ans_dsp_xgb", bx_va, bx_te),
                               ("cnn", c_va, c_te), ("combo", (c_va + lr_va) / 2, (c_te + lr_te) / 2)):
                acc[name]["val"].append(v)
                acc[name]["test"].append(t)
        for name, v in acc.items():
            preds[(name, n)] = {k: np.array(x) for k, x in v.items()}
        print(f"fitted N={n}", flush=True)
    dec0 = {"val": a_va[None, :, 0], "test": a_te[None, :, 0]}

    out = {"n_pool": len(p), "n_test": len(te), "test_records": int(len(np.unique(groups))), "test_true": int(y_te.sum()),
           "auroc_test": {"DEC0": float(auroc(y_te, a_te[:, 0]))},
           "auroc_val": {"DEC0": float(auroc(y_va, a_va[:, 0]))}}
    for (name, n), v in preds.items():
        out["auroc_test"][f"{name}_{n}"] = float(np.mean([auroc(y_te, r) for r in v["test"]]))
        out["auroc_val"][f"{name}_{n}"] = float(np.mean([auroc(y_va, r) for r in v["val"]]))
    cm = lambda a, b: cluster_multi(y_te, a, b, groups)
    primary = {"W1_dec0_minus_dsp_xgb_full": cm(dec0["test"], preds[("dsp_xgb", FULL)]["test"]),
               "W2_ans_lr_minus_cnn_100": cm(preds[("ans_lr", 100)]["test"], preds[("cnn", 100)]["test"]),
               "W3_combo_minus_cnn_full": cm(preds[("combo", FULL)]["test"], preds[("cnn", FULL)]["test"])}
    out["primary"] = primary
    out["holm"] = holm({k: v["boot_p"] for k, v in primary.items()})
    sec = {}
    for n in BUDGETS + (FULL,):
        sec[f"ans_lr_minus_cnn_{n}"] = cm(preds[("ans_lr", n)]["test"], preds[("cnn", n)]["test"])
        sec[f"dec0_minus_cnn_{n}"] = cm(dec0["test"], preds[("cnn", n)]["test"])
        sec[f"combo_minus_cnn_{n}"] = cm(preds[("combo", n)]["test"], preds[("cnn", n)]["test"])
    sec["ans_dsp_xgb_minus_cnn_full"] = cm(preds[("ans_dsp_xgb", FULL)]["test"], preds[("cnn", FULL)]["test"])
    ops = {"DEC0": operating_points(y_va, dec0["val"][0], y_te, dec0["test"][0], groups)}
    for name in ("ans_lr", "dsp_xgb", "ans_dsp_xgb", "cnn", "combo"):
        v = preds[(name, FULL)]
        ops[f"{name}_{FULL}"] = operating_points(y_va, v["val"][0], y_te, v["test"][0], groups)
    sec["operating_points"] = ops
    qa = {(QUESTIONS[int(k[1:])] if k != "direct" else "DIRECT"): float(auroc(y_te, a_te[:, j])) for j, k in enumerate(KEYS)}
    sec["question_auroc_test"] = qa
    sec["published_reference"] = {"rule_based_score": 67.32, "cnn_auroc": 0.936, "fcn_auroc": 0.949, "fcn_score": 80.08}
    out["secondary"] = sec
    (HERE / "vt_study.json").write_text(json.dumps(out, indent=2, default=float))
    cols = {"event": te.event, "record": te.record, "y": y_te, "DEC0": a_te[:, 0]}
    for name in ("ans_lr", "dsp_xgb", "ans_dsp_xgb", "cnn", "combo"):
        cols[f"{name}_{FULL}"] = preds[(name, FULL)]["test"][0]
    pd.DataFrame(cols).to_csv(HERE / "vt_scores_test.csv", index=False)

    at = out["auroc_test"]
    print("test AUROC  DEC0 (no training)", round(at["DEC0"], 3))
    for n in BUDGETS + (FULL,):
        print(f"  N={n:5d} " + " ".join(f"{m} {at[f'{m}_{n}']:.3f}" for m in ("ans_lr", "dsp_xgb", "ans_dsp_xgb", "cnn", "combo")))
    for k, v in primary.items():
        print(f"{k} {v['point']:+.3f} ({v['lo']:+.3f} to {v['hi']:+.3f}) p={v['boot_p']:.3g} {v['status']} Holm p={out['holm'][k]:.3g}")
    for k, v in ops.items():
        s95, sc = v["at_val_tpr95"], v["at_max_val_score"]
        print(f"  {k:16s} score {sc['score']:.1f} (TPR {sc['tpr']:.2f} TNR {sc['tnr']:.2f}) | val-TPR95: test TPR {s95['tpr']:.2f}, "
              f"false alarms suppressed {s95['tnr']:.2f} [{s95['tnr_ci'][0]:.2f}, {s95['tnr_ci'][1]:.2f}]")


if __name__ == "__main__":
    main()
