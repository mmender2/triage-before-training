"""Read the VTaC validation pilot. No API calls; the test split is not read.

For each resolution: AUROC of the direct question and of each descriptive question (oriented), and 5-fold
cross-validated logistic regression within validation, grouped by record, on the answers, on the DSP features, and on
both. These are development numbers for choosing the frozen design.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parents[1] / "results"
sys.path.insert(0, str(HERE))
from vt_baselines import dsp_features, events
from vt_pilot import QUESTIONS


def cv_lr(x, y, groups):
    x = np.where(np.isfinite(x), x, np.nan)
    med = np.nanmedian(x, axis=0)
    miss = np.isnan(x).astype(float)
    x = np.hstack([np.where(np.isnan(x), med, x), miss[:, miss.any(0)]])
    out = np.zeros(len(y))
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(x, y, groups):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)).fit(x[tr], y[tr])
        out[te] = m.predict_proba(x[te])[:, 1]
    return roc_auc_score(y, out)


def main() -> None:
    va = events("val")
    recs = [json.loads(l) for l in (HERE / "vt_pilot_calls.jsonl").read_text().splitlines() if l.strip()]
    y, groups = va.y.to_numpy(), va.record.to_numpy()
    dsp = np.stack([dsp_features(e) for e in va.event])
    keys = ["direct"] + [f"q{k:02d}" for k in range(len(QUESTIONS))]
    out = {"dsp_cv_lr": cv_lr(dsp, y, groups)}
    for res in ("low", "high"):
        by = {r["event"]: r for r in recs if r["res"] == res}
        if len(by) < len(va):
            print(f"{res}: {len(by)}/{len(va)} calls present; skipped")
            continue
        a = np.array([[by[e]["p"][k] for k in keys] for e in va.event])
        per_q = {k: roc_auc_score(y, a[:, j]) for j, k in enumerate(keys)}
        out[res] = {
            "direct_auroc": per_q["direct"],
            "per_question_oriented": {(QUESTIONS[int(k[1:])] if k != "direct" else "DIRECT"): max(v, 1 - v) * (1 if v >= 0.5 else -1)
                                      for k, v in per_q.items()},
            "answers_cv_lr": cv_lr(a, y, groups),
            "answers_plus_dsp_cv_lr": cv_lr(np.hstack([a, dsp]), y, groups),
            "tokens_per_call": float(np.mean([r["input_tokens"] for r in by.values()])),
        }
    (HERE / "vt_pilot.json").write_text(json.dumps(out, indent=2, default=float))
    print(f"DSP features, CV logistic regression within validation: {out['dsp_cv_lr']:.3f}")
    for res in ("low", "high"):
        if res not in out:
            continue
        r = out[res]
        print(f"\n{res}: direct {r['direct_auroc']:.3f}  answers CV-LR {r['answers_cv_lr']:.3f}  answers+DSP CV-LR "
              f"{r['answers_plus_dsp_cv_lr']:.3f}  tokens/call {r['tokens_per_call']:.0f}")
        for q, v in sorted(r["per_question_oriented"].items(), key=lambda kv: -abs(kv[1])):
            print(f"  {v:+.3f}  {q}")


if __name__ == "__main__":
    main()
