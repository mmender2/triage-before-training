"""T: the decision model with zero labels on the other four alarm types of the 2015 Challenge training set, against
XGBoost on signal features with within-type 5-fold cross-validation. Design frozen in ANALYSIS_PLAN.md (addendum T).

  calls    convert the windows and make the 0-shot calls (resumable)
  analyze  per-type AUROC and the frozen endpoints
"""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1] / "results"
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import vt_render
from x_c2015 import WIN15, alarms, convert, windows_from

CALLS = HERE / "t_calls.jsonl"
LEDGER = HERE / "cost_ledger.csv"
PRICE = 0.10 / 1_000_000
CAP = 1.00
LAYOUT = (
    "Each image shows the 10 seconds before an ICU bedside monitor raised {article} {name} alarm; the alarm fired at the "
    "right edge (time 0). Rows are ECG leads and, when recorded, the pulse oximeter waveform (PLETH) and the arterial "
    "blood pressure waveform (ABP). Vertical grid lines are 0.2 s apart. "
)
TYPES = {
    "Asystole": dict(
        article="an", name="asystole",
        body="True asystole is the absence of any QRS complex for at least 4 seconds. Many alarms are false: a "
             "disconnected or flat ECG lead, very low ECG amplitude, or noise that hides the QRS complexes while the "
             "heart keeps beating. Pulses that continue in PLETH or ABP suggest a false alarm.\n"),
    "Bradycardia": dict(
        article="an", name="extreme bradycardia",
        body="True extreme bradycardia is a heart rate below 40 beats per minute for 5 consecutive beats. Many alarms "
             "are false: beats missed because of low ECG amplitude, noise, or a disconnected lead, while the true rate "
             "is higher. The pulse rate in PLETH or ABP can confirm or contradict the ECG rate.\n"),
    "Tachycardia": dict(
        article="an", name="extreme tachycardia",
        body="True extreme tachycardia is a heart rate above 140 beats per minute for 17 consecutive beats. Many "
             "alarms are false: tall T waves counted twice, or noise and motion artifact counted as beats. The pulse "
             "rate in PLETH or ABP can confirm or contradict the ECG rate.\n"),
    "Ventricular_Flutter_Fib": dict(
        article="a", name="ventricular fibrillation or flutter",
        body="True ventricular fibrillation or flutter is a fibrillatory, flutter, or oscillatory ECG waveform for at "
             "least 4 seconds. Many alarms are false: noise, motion artifact, or electrode problems that look chaotic "
             "while the heart keeps beating normally. Pulses that continue in PLETH or ABP suggest a false alarm.\n"),
}


def task(t):
    d = TYPES[t]
    return LAYOUT.format(article=d["article"], name=d["name"]) + d["body"]


def question(t):
    return f"Look only at the TARGET ALARM. Is this a true {TYPES[t]['name']} alarm rather than a false alarm?"


def calls():
    from common import DecisionModel, _load_dotenv

    _load_dotenv()
    df = alarms(tuple(TYPES))
    convert(df)
    with windows_from(WIN15):
        imgs = {e: vt_render.render(e) for e in df.event}
    done, spent = set(), 0.0
    if CALLS.exists():
        for line in CALLS.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                done.add(rec["event"])
                spent += rec["dollars"]
    engine = DecisionModel(resolution="low")

    def call(row):
        event, t = row
        shared = [{"type": "text", "text": task(t)}, {"type": "text", "text": "TARGET ALARM:\n"},
                  {"type": "image", "data": imgs[event], "mime_type": "image/png", "resolution": "high"}]
        last = None
        for attempt in range(6):
            try:
                r = engine.client.decisions.create(model="gemini-decision-1", input=shared,
                                                   questions={"direct": {"type": "noul", "instructions": question(t)}})
                tin = int(r.usage.total_input_tokens or 0)
                return {"event": event, "type": t, "p": float(r.answers["direct"].noul), "input_tokens": tin, "dollars": tin * PRICE}
            except Exception as exc:  # API errors retried with backoff
                last = f"{type(exc).__name__}: {exc}"[:200]
                time.sleep(3 + 5 * attempt)
        return {"event": event, "error": last}

    todo = [(e, t) for e, t in zip(df.event, df.type) if e not in done]
    print(f"calls {len(todo)} to make, spent ${spent:.3f}", flush=True)
    with ThreadPoolExecutor(8) as ex, CALLS.open("a") as out, LEDGER.open("a") as ledger:
        for rec in ex.map(call, todo):
            if "error" in rec:
                print(f"failed {rec['event']}: {rec['error']}", flush=True)
                continue
            spent += rec["dollars"]
            out.write(json.dumps(rec) + "\n")
            ledger.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())},gemini-decision-1,t,{rec['input_tokens']},0,0,"
                         f"{rec['dollars']:.6f},results/t_calls.jsonl,{rec['type']}|{rec['event']}\n")
            if spent >= CAP:
                raise SystemExit(f"STOP at ${spent:.3f}")
    print(f"calls done, spent ${spent:.3f}", flush=True)


def analyze():
    import xgboost as xgb
    from common import holm
    from common import auroc
    from sklearn.model_selection import StratifiedKFold
    from vt_baselines import dsp_features
    from vt_study import cluster_multi
    from z_compare import auroc_ci

    from common import train_xgb

    df = alarms(tuple(TYPES))
    rec = {json.loads(l)["event"]: json.loads(l) for l in CALLS.read_text().splitlines() if l.strip()}
    if any(e not in rec for e in df.event):
        raise SystemExit("calls missing")
    with windows_from(WIN15):
        feats = {e: dsp_features(e) for e in df.event}
    out = {"per_type": {}}
    for t in TYPES:
        d = df[df.type == t].reset_index(drop=True)
        y = d.y.to_numpy()
        dec = np.array([rec[e]["p"] for e in d.event])
        f = np.stack([feats[e] for e in d.event])
        oof = np.zeros(len(d))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(f, y):
            oof[te] = np.mean([train_xgb(f[tr], y[tr], s).predict(xgb.DMatrix(f[te])) for s in (0, 1, 2)], axis=0)
        g = d.event.to_numpy()
        ci_dec, ci_xgb = auroc_ci(y, dec, g), auroc_ci(y, oof, g)
        out["per_type"][t] = {"n": len(d), "n_true": int(y.sum()),
                              "decision_0shot": {"auroc": float(auroc(y, dec)), "ci": [ci_dec["lo"], ci_dec["hi"]]},
                              "xgb_cv": {"auroc": float(auroc(y, oof)), "ci": [ci_xgb["lo"], ci_xgb["hi"]]},
                              "decision_minus_xgb": cluster_multi(y, dec[None], oof[None], d.event.to_numpy())}
    primary = {"T1_asystole": out["per_type"]["Asystole"]["decision_minus_xgb"],
               "T2_bradycardia": out["per_type"]["Bradycardia"]["decision_minus_xgb"]}
    out["primary"] = primary
    out["holm"] = holm({k: v["boot_p"] for k, v in primary.items()})
    out["mean_auroc_four_types"] = {"decision_0shot": float(np.mean([v["decision_0shot"]["auroc"] for v in out["per_type"].values()])),
                                    "xgb_cv": float(np.mean([v["xgb_cv"]["auroc"] for v in out["per_type"].values()]))}
    out["vt_0shot_reference"] = json.loads((HERE / "y_zeroshot.json").read_text())["auroc"]["c2015_0shot"]
    (HERE / "t_types.json").write_text(json.dumps(out, indent=2, default=float))
    for t, v in out["per_type"].items():
        a, b, c = v["decision_0shot"], v["xgb_cv"], v["decision_minus_xgb"]
        print(f"{t:24s} n={v['n']:3d} true={v['n_true']:3d}  decision 0-shot {a['auroc']:.3f} [{a['ci'][0]:.3f}, {a['ci'][1]:.3f}]  "
              f"XGB-CV {b['auroc']:.3f} [{b['ci'][0]:.3f}, {b['ci'][1]:.3f}]  diff {c['point']:+.3f} ({c['lo']:+.3f} to {c['hi']:+.3f}) {c['status']}")
    for k, v in primary.items():
        print(f"{k} {v['point']:+.3f} ({v['lo']:+.3f} to {v['hi']:+.3f}) p={v['boot_p']:.3g} {v['status']} Holm p={out['holm'][k]:.3g}")
    print("mean AUROC over four types", {k: round(v, 3) for k, v in out["mean_auroc_four_types"].items()})


if __name__ == "__main__":
    {"calls": calls, "analyze": analyze}[sys.argv[1]]()
