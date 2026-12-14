"""Independent re-check of the VTaC results (W, X, Y, Z, R, S, P, T) for paper_v5 and paper_v6. No API calls.

Recomputes headline numbers from the raw call logs and saved predictions with separate code (sklearn AUROC, a fresh
Challenge-score function, fresh logistic-regression fits) and runs data-integrity checks. Prints PASS or FAIL per check.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parents[1] / "results"
ROOT = HERE.parent
VT = ROOT / "data" / "vtac"
PRED = ROOT / "results" / "predictions"
FAILS = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")
    if not ok:
        FAILS.append(name)


def close(a, b, tol=0.0015):
    return abs(a - b) <= tol


def jsonl(name):
    return [json.loads(l) for l in (HERE / name).read_text().splitlines() if l.strip()]


def score(y, pred):
    tp = int(((pred == 1) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    return 100 * (tp + tn) / (tp + tn + fp + 5 * fn)


def val_threshold(y_va, s_va):
    best, best_t = -1, None
    for t in np.sort(np.unique(s_va)):
        sc = score(y_va, (s_va >= t).astype(int))
        if sc > best:
            best, best_t = sc, t
    return best_t


def main() -> None:
    lab = pd.read_csv(VT / "event_labels.csv")
    split = pd.read_csv(VT / "benchmark_data_split.csv")
    df = split.merge(lab, on=["record", "event"], how="outer", indicator=True)
    check("labels and split cover the same 5,037 events", (df._merge == "both").all() and len(df) == 5037)
    df["y"] = df.decision.astype(str).str.strip().str.lower().map({"true": 1, "false": 0})
    check("every label parses as true/false", df.y.notna().all(), str(df.decision.unique()))
    check("1,441 true alarms overall", int(df.y.sum()) == 1441, str(int(df.y.sum())))
    rec_sets = {s: set(df[df.split == s].record) for s in ("train", "val", "test")}
    check("no record shared across train/val/test",
          not (rec_sets["train"] & rec_sets["test"]) and not (rec_sets["train"] & rec_sets["val"]) and not (rec_sets["val"] & rec_sets["test"]))
    te, va, tr = (df[df.split == s].set_index("event") for s in ("test", "val", "train"))
    check("test 482 alarms, 137 true, 226 records", len(te) == 482 and te.y.sum() == 137 and te.record.nunique() == 226)
    cal = [c["event"] for c in json.loads((HERE / "vt_calibration.json").read_text())["calibration"]]
    check("8 calibration alarms, all in train", len(cal) == 8 and all(e in tr.index for e in cal))
    pool = tr.drop(index=cal)
    check("pool is 4,052", len(pool) == 4052)

    # The two independent downloads agree where they overlap (10-s window = last 10 s of the 30-s window).
    bad = 0
    for e in df.event:
        a = np.load(VT / "windows" / f"{e}.npz")
        b = np.load(VT / "windows30" / f"{e}.npz")
        if list(a["names"]) != list(b["names"]) or not np.allclose(a["x"][:2500], b["x"][-2500:], equal_nan=True, atol=1e-5):
            bad += 1
    check("10-s and 30-s downloads agree on all 5,037 alarms", bad == 0, f"{bad} mismatches")

    # Call logs: one record per alarm and arm, no conflicting duplicates.
    W = jsonl("vt_calls.jsonl"); P = [r for r in jsonl("vt_pilot_calls.jsonl") if r["res"] == "high"]
    Y = jsonl("y_calls.jsonl"); X = jsonl("x_calls.jsonl"); Z = jsonl("z_calls.jsonl")
    for name, recs, key in (("W", W, lambda r: r["event"]), ("pilot-high", P, lambda r: r["event"]),
                            ("Y", Y, lambda r: (r["pop"], r["event"])), ("X", X, lambda r: r["event"]),
                            ("Z", Z, lambda r: (r["arm"], r["event"]))):
        c = Counter(key(r) for r in recs)
        check(f"{name}: no duplicate calls", max(c.values()) == 1, f"{len(c)} keys")
    w = {r["event"]: r["p"]["direct"] for r in W}
    pv = {r["event"]: r["p"]["direct"] for r in P}
    check("W covers pool + test, pilot covers val", set(w) == set(pool.index) | set(te.index) and set(pv) == set(va.index))
    check("no calibration alarm was scored", not (set(cal) & (set(w) | set(pv))))

    # Headline AUROCs, recomputed with sklearn.
    yt, yv = te.y.to_numpy(), va.y.to_numpy()
    d8t = np.array([w[e] for e in te.index]); d8v = np.array([pv[e] for e in va.index])
    check("8-shot test AUROC 0.945", close(roc_auc_score(yt, d8t), 0.945), f"{roc_auc_score(yt, d8t):.4f}")
    check("8-shot val AUROC 0.917", close(roc_auc_score(yv, d8v), 0.917), f"{roc_auc_score(yv, d8v):.4f}")
    y0 = {(r["pop"], r["event"]): r["p"]["direct"] for r in Y}
    d0t = np.array([y0[("vtac", e)] for e in te.index]); d0v = np.array([y0[("vtac", e)] for e in va.index])
    check("0-shot test AUROC 0.897", close(roc_auc_score(yt, d0t), 0.897), f"{roc_auc_score(yt, d0t):.4f}")
    runs = PRED / "cnn_runs"
    cnn = [np.load(runs / f"n4052_d0_s{s}.npz") for s in (0, 1, 2)]
    ct = np.mean([c["test"] for c in cnn], axis=0); cv = np.mean([c["val"] for c in cnn], axis=0)
    check("CNN (4,052, seed mean) test AUROC 0.972", close(roc_auc_score(yt, ct), 0.972), f"{roc_auc_score(yt, ct):.4f}")
    print("      single-seed CNN test AUROC:", [round(roc_auc_score(yt, c["test"]), 4) for c in cnn])
    sc = pd.read_csv(HERE / "vt_scores_test.csv").set_index("event").loc[te.index]
    check("saved test scores align with labels", (sc.y.to_numpy() == yt).all())
    check("signal features (4,052) test AUROC 0.909", close(roc_auc_score(yt, sc.dsp_xgb_4052), 0.909))

    # Challenge scores at validation thresholds, fresh implementation.
    s8 = score(yt, (d8t >= val_threshold(yv, d8v)).astype(int))
    check("8-shot Challenge score 78.0", abs(s8 - 78.0) < 0.06, f"{s8:.2f}")
    s0 = score(yt, (d0t >= val_threshold(yv, d0v)).astype(int))
    check("0-shot Challenge score 64.5", abs(s0 - 64.5) < 0.06, f"{s0:.2f}")
    scnn = score(yt, (ct >= val_threshold(yv, cv)).astype(int))
    check("CNN (4,052) Challenge score 86.8", abs(scnn - 86.8) < 0.06, f"{scnn:.2f}")

    # Z-A: refit 8-shot answers + LR at 203 labels with fresh code, mean over the five frozen draws.
    sys.path.insert(0, str(HERE))
    from vt_baselines import budget_subsets  # the frozen subset definition
    from vt_study import KEYS

    full = {r["event"]: [r["p"][k] for k in KEYS] for r in W}
    full.update({r["event"]: [r["p"][k] for k in KEYS] for r in P})
    p_ev = list(pool.index)
    A = lambda evs: np.array([full[e] for e in evs])
    a_tr, a_va, a_te = A(p_ev), A(va.index), A(te.index)
    ypool = pool.y.to_numpy()
    subs = budget_subsets(pd.Series(ypool), (203,))
    sc203, cnn203 = [], []
    for d in range(5):
        idx = subs[(203, d)]
        m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)).fit(a_tr[idx], ypool[idx])
        sc203.append(score(yt, (m.predict_proba(a_te)[:, 1] >= val_threshold(yv, m.predict_proba(a_va)[:, 1])).astype(int)))
        c = [np.load(runs / f"n203_d{d}_s{s}.npz") for s in (0, 1, 2)]
        cvv, ctt = np.mean([x["val"] for x in c], axis=0), np.mean([x["test"] for x in c], axis=0)
        cnn203.append(score(yt, (ctt >= val_threshold(yv, cvv)).astype(int)))
    check("decision 8-shot + LR at 203 labels: 77.2", abs(np.mean(sc203) - 77.2) < 0.06, f"{np.mean(sc203):.2f} per draw {np.round(sc203, 1)}")
    check("our CNN at 203 labels: 65.6", abs(np.mean(cnn203) - 65.6) < 0.06, f"{np.mean(cnn203):.2f}")
    check("203-label subsets are stratified at pool prevalence", all(abs(ypool[subs[(203, d)]].mean() - ypool.mean()) < 0.01 for d in range(5)))

    # Z-B: matched-input numbers.
    z = {(r["arm"], r["event"]): r["p"]["direct"] for r in Z}
    zq = np.array([z[("DEC8QF", e)] for e in te.index])
    check("matched-input 8-shot AUROC 0.880", close(roc_auc_score(yt, zq), 0.880), f"{roc_auc_score(yt, zq):.4f}")
    for arch, ref in (("resnet18", 0.860), ("vtnet", 0.950)):
        f = np.mean([np.load(PRED / "z_runs" / f"{arch}_s{s}.npz")["test"] for s in (0, 1, 2)], axis=0)
        check(f"matched-input {arch} AUROC {ref}", close(roc_auc_score(yt, f), ref), f"{roc_auc_score(yt, f):.4f}")

    # X: external set.
    al = pd.read_csv(ROOT / "data" / "challenge2015" / "ALARMS", header=None, names=["event", "type", "y"])
    vt = al[al.type == "Ventricular_Tachycardia"].set_index("event")
    check("2015 set: 341 VT alarms, 89 true", len(vt) == 341 and vt.y.sum() == 89)
    xe = {r["event"]: r["p"]["direct"] for r in X}
    xs = np.array([xe[e] for e in vt.index])
    check("external 8-shot AUROC 0.936", close(roc_auc_score(vt.y, xs), 0.936), f"{roc_auc_score(vt.y, xs):.4f}")
    xz = np.array([y0[("c2015", e)] for e in vt.index])
    check("external 0-shot AUROC 0.882", close(roc_auc_score(vt.y, xz), 0.882), f"{roc_auc_score(vt.y, xz):.4f}")

    # paper_v6 additions: students, other models, robustness, other alarm types.
    stu = np.mean([np.load(PRED / "r_runs" / f"T8_s{s}.npz")["test"] for s in (0, 1, 2)], axis=0)
    check("student of the 8-shot teacher, test AUROC 0.951", close(roc_auc_score(yt, stu), 0.951), f"{roc_auc_score(yt, stu):.4f}")
    ft = [roc_auc_score(yt, np.mean([np.load(PRED / "r_runs" / f"ft_n250_d{d}_s{s}.npz")["test"] for s in (0, 1, 2)], axis=0)) for d in range(5)]
    check("fine-tuned on 250 expert labels, mean AUROC 0.957", close(np.mean(ft), 0.957), f"{np.mean(ft):.4f}")
    S = jsonl("s_calls.jsonl")
    check("S: one call per model, arm, and test alarm", len(S) == 2892 and len({(r["model"], r["arm"], r["event"]) for r in S}) == 2892)
    for model, arm, ref in (("gemini-4-hydrogen", "0shot", 0.959), ("gemini-4-hydrogen", "8shot", 0.966), ("gemma-4-31b-it", "8shot", 0.798)):
        sm = {r["event"]: r["p"] for r in S if r["model"] == model and r["arm"] == arm}
        a = roc_auc_score(yt, [sm[e] for e in te.index])
        check(f"{model} {arm} AUROC {ref}", close(a, ref), f"{a:.4f}")
    Pc = {(r["arm"], r["event"]): r["p"] for r in jsonl("p_calls.jsonl")}
    for arm, ref in (("C1", 0.941), ("C2", 0.952), ("C3", 0.952), ("MIN", 0.940)):
        a = roc_auc_score(yt, [Pc[(arm, e)] for e in te.index])
        check(f"robustness arm {arm} AUROC {ref}", close(a, ref), f"{a:.4f}")
    T = {r["event"]: r["p"] for r in jsonl("t_calls.jsonl")}
    asy = al[al.type == "Asystole"]
    a = roc_auc_score(asy.y, [T[e] for e in asy.event])
    check("asystole 0-shot AUROC 0.920 (122 alarms)", len(asy) == 122 and close(a, 0.920), f"{a:.4f}")

    print(f"\n{len(FAILS)} failed: {FAILS}" if FAILS else "\nall checks passed")


if __name__ == "__main__":
    main()
