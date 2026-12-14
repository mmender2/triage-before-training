"""J: does the decision model agree with individual experts as well as they agree with each other? No API calls.
Design frozen in ANALYSIS_PLAN.md (addendum J).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, roc_auc_score

HERE = Path(__file__).resolve().parents[1] / "results"
sys.path.insert(0, str(HERE))
from vt_baselines import PRED, VT, events, pool


def main() -> None:
    w = {json.loads(l)["event"]: json.loads(l)["p"]["direct"] for l in (HERE / "vt_calls.jsonl").read_text().splitlines() if l.strip()}
    pv = {json.loads(l)["event"]: json.loads(l)["p"]["direct"] for l in (HERE / "vt_pilot_calls.jsonl").read_text().splitlines()
          if l.strip() and json.loads(l)["res"] == "high"}
    va = events("val")
    s_va = np.array([pv[e] for e in va.event])
    th = max(np.unique(s_va), key=lambda t: cohen_kappa_score(va.y, (s_va >= t).astype(int)))

    ann = pd.read_csv(VT / "event_label_per_annotator.csv")
    ann["is_adjudication"] = ann.is_adjudication.astype(str).str.upper().eq("TRUE")
    first = ann[~ann.is_adjudication & ann.decision.astype(str).str.upper().isin(["TRUE", "FALSE"])].copy()
    first["lab"] = first.decision.astype(str).str.upper().eq("TRUE").astype(int)
    two = first.groupby("event").filter(lambda d: len(d) == 2 and d.annotator.nunique() == 2)
    pairs = two.groupby("event").agg(a1=("annotator", "first"), l1=("lab", "first"), a2=("annotator", "last"), l2=("lab", "last"))
    adjudicated = set(ann[ann.is_adjudication].event)

    ev = pd.concat([pool(), events("test")])
    ev = ev[ev.event.isin(pairs.index)].reset_index(drop=True)
    ev = ev.join(pairs, on="event")
    ev["m"] = (np.array([w[e] for e in ev.event]) >= th).astype(int)
    ev["score"] = [w[e] for e in ev.event]

    def kappas(d):
        k_ee = cohen_kappa_score(d.l1, d.l2)
        k_me = cohen_kappa_score(np.r_[d.m, d.m], np.r_[d.l1, d.l2])
        return k_ee, k_me

    def boot(d):
        recs = d.record.unique()
        idx = {r: np.flatnonzero(d.record.to_numpy() == r) for r in recs}
        rng = np.random.default_rng(0)
        diffs = []
        for _ in range(2000):
            t = np.concatenate([idx[r] for r in rng.choice(recs, len(recs))])
            k_ee, k_me = kappas(d.iloc[t])
            diffs.append(k_me - k_ee)
        k_ee, k_me = kappas(d)
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        status = "equivalent" if lo >= -0.05 and hi <= 0.05 else ("different" if lo > 0 or hi < 0 else "inconclusive")
        return {"n": len(d), "kappa_expert_expert": float(k_ee), "kappa_model_expert": float(k_me), "diff": float(k_me - k_ee),
                "lo": float(lo), "hi": float(hi), "status": status}

    out = {"threshold": float(th), "J1_all": boot(ev), "J1_test_only": boot(ev[ev.split == "test"].reset_index(drop=True))}
    per = {}
    for a in (1, 2):
        d1 = ev[ev.a1 == a]
        d2 = ev[ev.a2 == a]
        lab = np.r_[d1.l1, d2.l2]
        other = np.r_[d1.l2, d2.l1]
        model = np.r_[d1.m, d2.m]
        per[str(a)] = {"n": int(len(lab)), "kappa_with_other_expert": float(cohen_kappa_score(lab, other)),
                       "kappa_with_model": float(cohen_kappa_score(lab, model))}
    out["per_annotator"] = per
    unanimous = ev[ev.l1 == ev.l2]
    disputed = ev[ev.l1 != ev.l2]
    out["auroc_unanimous"] = {"n": len(unanimous), "auroc": float(roc_auc_score(unanimous.y, unanimous.score))}
    out["auroc_disputed"] = {"n": len(disputed), "auroc": float(roc_auc_score(disputed.y, disputed.score)),
                             "share_adjudicated_in_file": float(disputed.event.isin(adjudicated).mean())}
    (HERE / "j_agreement.json").write_text(json.dumps(out, indent=2, default=float))
    for k in ("J1_all", "J1_test_only"):
        v = out[k]
        print(f"{k}: n={v['n']}  expert-expert kappa {v['kappa_expert_expert']:.3f}  model-expert kappa {v['kappa_model_expert']:.3f}  "
              f"diff {v['diff']:+.3f} ({v['lo']:+.3f} to {v['hi']:+.3f}) {v['status']}")
    print("per annotator", per)
    print("AUROC unanimous", out["auroc_unanimous"], "disputed", out["auroc_disputed"])


def exploratory_cnn() -> None:
    """Exploratory, not pre-registered: the same kappa comparison for the expert-label CNN, test split only."""
    te, va = events("test"), events("val")
    cnn = [np.load(PRED / "cnn_runs" / f"n4052_d0_s{s}.npz") for s in (0, 1, 2)]
    cv, ct = np.mean([c["val"] for c in cnn], 0), np.mean([c["test"] for c in cnn], 0)
    th = max(np.unique(cv), key=lambda t: cohen_kappa_score(va.y, (cv >= t).astype(int)))
    ann = pd.read_csv(VT / "event_label_per_annotator.csv")
    first = ann[(ann.is_adjudication.astype(str).str.upper() != "TRUE") & ann.decision.astype(str).str.upper().isin(["TRUE", "FALSE"])].copy()
    first["lab"] = first.decision.astype(str).str.upper().eq("TRUE").astype(int)
    two = first.groupby("event").filter(lambda d: len(d) == 2 and d.annotator.nunique() == 2).groupby("event").lab.agg(list)
    d = te.assign(m=(ct >= th).astype(int)).set_index("event").loc[[e for e in te.event if e in two.index]]
    l1 = np.array([two[e][0] for e in d.index]); l2 = np.array([two[e][1] for e in d.index])
    out = {"exploratory_not_preregistered": True, "n": len(d), "kappa_expert_expert": cohen_kappa_score(l1, l2),
           "kappa_cnn_expert": cohen_kappa_score(np.r_[d.m, d.m], np.r_[l1, l2])}
    (HERE / "j_cnn_exploratory.json").write_text(json.dumps(out, indent=1, default=float))
    print(out)


if __name__ == "__main__":
    main()
    exploratory_cnn()
