"""X: external test of the W models on the 341 VT alarms of the PhysioNet/CinC 2015 Challenge training set.

  convert  write 10-s real-time windows in the VTaC format (RESP dropped) to data/challenge2015/windows
  calls    Decision 1 calls, exactly as in W (same prompt, VTaC calibration alarms, resolution high)
  analyze  fit ans_lr / dsp_xgb / ans_dsp_xgb on the VTaC pool, read the CNN fits from x_cnn.py, compute endpoints

Design frozen in ANALYSIS_PLAN.md (addendum X).
"""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1] / "results"
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import vt_baselines
import vt_render

C15 = ROOT / "data" / "challenge2015"
WIN15 = C15 / "windows"
CALLS = HERE / "x_calls.jsonl"
LEDGER = HERE / "cost_ledger.csv"
PRICE = 0.10 / 1_000_000
CAP = 1.00
ONSET, PRE = 75_000, 2_500


@contextmanager
def windows_from(path):
    old = (vt_baselines.WIN, vt_render.WIN)
    vt_baselines.WIN = vt_render.WIN = path
    try:
        yield
    finally:
        vt_baselines.WIN, vt_render.WIN = old


def alarms(types=("Ventricular_Tachycardia",)):
    rows = [l.split(",") for l in (C15 / "ALARMS").read_text().splitlines() if l.strip()]
    df = pd.DataFrame([(r[0], r[1], int(r[2])) for r in rows if r[1] in types], columns=["event", "type", "y"])
    df["record"] = df.event
    return df


def convert(df=None):
    import scipy.io as sio
    from vt_fetch import parse_header

    WIN15.mkdir(exist_ok=True)
    df = alarms() if df is None else df
    for rec in df.event:
        out = WIN15 / f"{rec}.npz"
        if out.exists():
            continue
        fs, nsamp, sigs = parse_header((C15 / "training" / f"{rec}.hea").read_text())
        val = sio.loadmat(C15 / "training" / f"{rec}.mat")["val"]
        if fs != 250 or nsamp < ONSET or val.shape != (len(sigs), nsamp):
            raise SystemExit(f"{rec}: unexpected header or data")
        keep = [j for j, s in enumerate(sigs) if s["name"] != "RESP"]
        x = np.full((3_750, len(keep)), np.nan, np.float32)
        for k, j in enumerate(keep):
            seg = val[j, ONSET - PRE:ONSET].astype(np.float32)
            phys = (seg - sigs[j]["baseline"]) / sigs[j]["gain"]
            phys[seg == -32768] = np.nan
            x[:PRE, k] = phys
        np.savez_compressed(out, x=x, names=np.array([sigs[j]["name"] for j in keep]), units=np.array([sigs[j]["units"] for j in keep]))
    print(f"converted {len(df)} alarms ({df.y.sum()} true)", flush=True)
    return df


def calls():
    from common import DecisionModel, _load_dotenv
    from vt_calls import RES
    from vt_pilot import DIRECT, QUESTIONS, calibration, head

    _load_dotenv()
    df = alarms()
    hd = head(calibration(), RES)  # calibration alarms render from VTaC
    with windows_from(WIN15):
        imgs = {e: vt_render.render(e) for e in df.event}
    qs = {"direct": DIRECT, **{f"q{k:02d}": q for k, q in enumerate(QUESTIONS)}}
    done, spent = set(), 0.0
    if CALLS.exists():
        for line in CALLS.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                done.add(rec["event"])
                spent += rec["dollars"]
    engine = DecisionModel(resolution="low")

    def call(event):
        shared = hd + [{"type": "text", "text": "TARGET ALARM:\n"},
                       {"type": "image", "data": imgs[event], "mime_type": "image/png", "resolution": RES}]
        questions = {k: {"type": "noul", "instructions": f"Look only at the TARGET ALARM. {q}"} for k, q in qs.items()}
        last = None
        for attempt in range(6):
            try:
                r = engine.client.decisions.create(model="gemini-decision-1", input=shared, questions=questions)
                tin = int(r.usage.total_input_tokens or 0)
                return {"event": event, "p": {k: float(r.answers[k].noul) for k in qs}, "input_tokens": tin, "dollars": tin * PRICE}
            except Exception as exc:  # API errors retried with backoff
                last = f"{type(exc).__name__}: {exc}"[:200]
                time.sleep(3 + 5 * attempt)
        return {"event": event, "error": last}

    todo = [e for e in df.event if e not in done]
    print(f"calls {len(todo)} to make, spent ${spent:.3f}", flush=True)
    with ThreadPoolExecutor(8) as ex, CALLS.open("a") as out, LEDGER.open("a") as ledger:
        for rec in ex.map(call, todo):
            if "error" in rec:
                print(f"failed {rec['event']}: {rec['error']}", flush=True)
                continue
            spent += rec["dollars"]
            out.write(json.dumps(rec) + "\n")
            ledger.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())},gemini-decision-1,x,{rec['input_tokens']},0,0,"
                         f"{rec['dollars']:.6f},results/x_calls.jsonl,{rec['event']}\n")
            if spent >= CAP:
                raise SystemExit(f"STOP at ${spent:.3f}")
    print(f"calls done, spent ${spent:.3f}", flush=True)


def analyze():
    from common import holm
    from common import auroc
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from vt_baselines import PRED, dsp_features, pool
    from vt_pilot import QUESTIONS
    from vt_study import KEYS, answers, challenge, cluster_multi, xgb_mean

    df = alarms()
    x_ans = {}
    for line in CALLS.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            x_ans[r["event"]] = [r["p"][k] for k in KEYS]
    if len(x_ans) < len(df):
        raise SystemExit(f"{len(df) - len(x_ans)} calls missing")
    ans = answers()
    p = pool()
    a_tr = np.array([ans[e] for e in p.event])
    f_tr = np.stack([dsp_features(e) for e in p.event])
    with windows_from(WIN15):
        f_x = np.stack([dsp_features(e) for e in df.event])
    a_x = np.array([x_ans[e] for e in df.event])
    y, y_x, groups = p.y.to_numpy(), df.y.to_numpy(), df.record.to_numpy()

    lr = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)).fit(a_tr, y)
    s = {"DEC0": a_x[:, 0], "ans_lr": lr.predict_proba(a_x)[:, 1]}
    s["dsp_xgb"] = xgb_mean(f_tr, y, [f_x])[0]
    s["ans_dsp_xgb"] = xgb_mean(np.hstack([a_tr, f_tr]), y, [np.hstack([a_x, f_x])])[0]
    cnn = [np.load(PRED / "x_cnn" / f"x_cnn_s{k}.npz") for k in (0, 1, 2)]
    s["cnn"] = np.mean([c["c2015"] for c in cnn], axis=0)
    s["combo"] = (s["cnn"] + s["ans_lr"]) / 2
    te = vt_baselines.events("test")
    cnn_vtac_test = float(auroc(te.y.to_numpy(), np.mean([c["vtac_test"] for c in cnn], axis=0)))

    def boot_auc(v):
        recs, rng, out = np.arange(len(y_x)), np.random.default_rng(0), []
        for _ in range(2000):
            t = rng.choice(recs, len(recs))
            if len(set(y_x[t])) == 2:
                out.append(auroc(y_x[t], v[t]))
        return [float(q) for q in np.percentile(out, [2.5, 97.5])]

    res = {"n": len(df), "n_true": int(y_x.sum()), "cnn_refit_vtac_test_auroc": cnn_vtac_test, "w_cnn_vtac_test_auroc": 0.972,
           "auroc": {k: {"point": float(auroc(y_x, v)), "ci": boot_auc(v)} for k, v in s.items()}}
    cm = lambda a, b: cluster_multi(y_x, s[a][None], s[b][None], groups)
    primary = {"X1_dec0_minus_cnn": cm("DEC0", "cnn"), "X2_dec0_minus_dsp_xgb": cm("DEC0", "dsp_xgb")}
    res["primary"] = primary
    res["holm"] = holm({k: v["boot_p"] for k, v in primary.items()})
    sec = {"combo_minus_cnn": cm("combo", "cnn"), "ans_lr_minus_cnn": cm("ans_lr", "cnn"), "ans_dsp_xgb_minus_cnn": cm("ans_dsp_xgb", "cnn")}
    w_ops = json.loads((HERE / "vt_study.json").read_text())["secondary"]["operating_points"]
    ops = {}
    for k, v in s.items():
        frozen = w_ops["DEC0" if k == "DEC0" else f"{k}_4052"]
        t_score, t95 = frozen["threshold_max_val_score"], frozen["threshold_val_tpr95"]
        at95 = challenge(y_x, (v >= t95).astype(int))
        rng, boot = np.random.default_rng(0), []
        for _ in range(2000):
            t = rng.choice(len(y_x), len(y_x))
            c = challenge(y_x[t], (v[t] >= t95).astype(int))
            boot.append((c["tnr"], c["tpr"]))
        boot = np.array(boot)
        ops[k] = {"at_frozen_max_score_threshold": challenge(y_x, (v >= t_score).astype(int)),
                  "at_frozen_tpr95_threshold": {**at95, "tnr_ci": [float(q) for q in np.percentile(boot[:, 0], [2.5, 97.5])],
                                                "tpr_ci": [float(q) for q in np.percentile(boot[:, 1], [2.5, 97.5])]}}
    sec["operating_points"] = ops
    sec["question_auroc"] = {(QUESTIONS[int(k[1:])] if k != "direct" else "DIRECT"): float(auroc(y_x, a_x[:, j])) for j, k in enumerate(KEYS)}
    res["secondary"] = sec
    (HERE / "x_c2015.json").write_text(json.dumps(res, indent=2, default=float))
    pd.DataFrame({"event": df.event, "y": y_x, **s}).to_csv(HERE / "x_scores.csv", index=False)

    print(f"2015 VT alarms: {len(df)} ({y_x.sum()} true). CNN refit on VTaC test: {cnn_vtac_test:.3f} (W: 0.972)")
    for k, v in res["auroc"].items():
        print(f"  {k:12s} AUROC {v['point']:.3f} [{v['ci'][0]:.3f}, {v['ci'][1]:.3f}]")
    for k, v in primary.items():
        print(f"{k} {v['point']:+.3f} ({v['lo']:+.3f} to {v['hi']:+.3f}) p={v['boot_p']:.3g} {v['status']} Holm p={res['holm'][k]:.3g}")
    for k, v in sec.items():
        if isinstance(v, dict) and "point" in v:
            print(f"  {k} {v['point']:+.3f} ({v['lo']:+.3f} to {v['hi']:+.3f}) {v['status']}")
    for k, v in ops.items():
        a, b = v["at_frozen_max_score_threshold"], v["at_frozen_tpr95_threshold"]
        print(f"  {k:12s} score {a['score']:.1f} (TPR {a['tpr']:.2f} TNR {a['tnr']:.2f}) | TPR95 threshold: TPR {b['tpr']:.2f}, "
              f"false alarms suppressed {b['tnr']:.2f} [{b['tnr_ci'][0]:.2f}, {b['tnr_ci'][1]:.2f}]")


if __name__ == "__main__":
    ALL_TYPES = ("Ventricular_Tachycardia", "Asystole", "Bradycardia", "Tachycardia", "Ventricular_Flutter_Fib")
    {"convert": convert, "convert-all": lambda: convert(alarms(ALL_TYPES)), "calls": calls, "analyze": analyze}[sys.argv[1]]()
