"""Y: the decision model with zero prompt examples (DEC0-0) on VTaC validation, test, and training pool, and on the
341 VT alarms of the 2015 Challenge set. Same call as W with the calibration section removed.

  calls    make the 0-shot calls (resumable)
  analyze  compute the frozen endpoints against the saved 8-shot, signal-feature, and CNN scores

Design frozen in ANALYSIS_PLAN.md (addendum Y).
"""

from __future__ import annotations

import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1] / "results"
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import vt_render
from vt_baselines import PRED, events, pool
from x_c2015 import WIN15, alarms, windows_from

CALLS = HERE / "y_calls.jsonl"
LEDGER = HERE / "cost_ledger.csv"
PRICE = 0.10 / 1_000_000
CAP = 1.50
RES = "high"
RENDER_LOCK = threading.Lock()  # pyplot is not thread-safe


def calls():
    from common import DecisionModel, _load_dotenv
    from vt_pilot import DIRECT, QUESTIONS, TEXT

    _load_dotenv()
    jobs = [("vtac", e) for df in (events("val"), events("test"), pool()) for e in df.event]
    with windows_from(WIN15):
        imgs15 = {e: vt_render.render(e) for e in alarms().event}
    jobs += [("c2015", e) for e in imgs15]
    qs = {"direct": DIRECT, **{f"q{k:02d}": q for k, q in enumerate(QUESTIONS)}}
    done, spent = set(), 0.0
    if CALLS.exists():
        for line in CALLS.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                done.add((rec["pop"], rec["event"]))
                spent += rec["dollars"]
    engine = DecisionModel(resolution="low")

    def call(job):
        pop, event = job
        if pop == "c2015":
            img = imgs15[event]
        else:
            with RENDER_LOCK:
                img = vt_render.render(event)
        shared = [{"type": "text", "text": TEXT}, {"type": "text", "text": "TARGET ALARM:\n"},
                  {"type": "image", "data": img, "mime_type": "image/png", "resolution": RES}]
        questions = {k: {"type": "noul", "instructions": f"Look only at the TARGET ALARM. {q}"} for k, q in qs.items()}
        last = None
        for attempt in range(6):
            try:
                r = engine.client.decisions.create(model="gemini-decision-1", input=shared, questions=questions)
                tin = int(r.usage.total_input_tokens or 0)
                return {"pop": pop, "event": event, "p": {k: float(r.answers[k].noul) for k in qs},
                        "input_tokens": tin, "dollars": tin * PRICE}
            except Exception as exc:  # API errors retried with backoff
                last = f"{type(exc).__name__}: {exc}"[:200]
                time.sleep(3 + 5 * attempt)
        return {"pop": pop, "event": event, "error": last}

    todo = [j for j in jobs if j not in done]
    print(f"calls {len(todo)} to make of {len(jobs)}, spent ${spent:.3f}", flush=True)
    with ThreadPoolExecutor(8) as ex, CALLS.open("a") as out, LEDGER.open("a") as ledger:
        for n, rec in enumerate(ex.map(call, todo), 1):
            if "error" in rec:
                print(f"failed {rec['pop']}|{rec['event']}: {rec['error']}", flush=True)
                continue
            spent += rec["dollars"]
            out.write(json.dumps(rec) + "\n")
            out.flush()
            ledger.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())},gemini-decision-1,y,{rec['input_tokens']},0,0,"
                         f"{rec['dollars']:.6f},results/y_calls.jsonl,{rec['pop']}|{rec['event']}\n")
            ledger.flush()
            if n % 1000 == 0:
                print(f"{n}/{len(todo)} spent ${spent:.3f}", flush=True)
            if spent >= CAP:
                raise SystemExit(f"STOP at ${spent:.3f}")
    print(f"calls done, spent ${spent:.3f}", flush=True)


def analyze():
    from common import holm
    from common import auroc
    from vt_baselines import BUDGETS, DRAWS, VT, budget_subsets
    from vt_pilot import QUESTIONS
    from vt_study import FULL, KEYS, answers, cluster_multi, lr_fit, operating_points

    a0 = {}
    for line in CALLS.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            a0[(r["pop"], r["event"])] = [r["p"][k] for k in KEYS]
    p, va = pool(), events("val")
    te = pd.read_csv(HERE / "vt_scores_test.csv")
    x = pd.read_csv(HERE / "x_scores.csv")
    need = [("vtac", e) for e in list(p.event) + list(va.event) + list(te.event)] + [("c2015", e) for e in x.event]
    if any(k not in a0 for k in need):
        raise SystemExit(f"{sum(k not in a0 for k in need)} 0-shot calls missing")
    A = lambda pop, evs: np.array([a0[(pop, e)] for e in evs])
    z_tr, z_va, z_te, z_x = A("vtac", p.event), A("vtac", va.event), A("vtac", te.event), A("c2015", x.event)
    y, y_va, y_te, y_x = p.y.to_numpy(), va.y.to_numpy(), te.y.to_numpy(), x.y.to_numpy()
    g_te, g_x = te.record.to_numpy(), x.event.to_numpy()
    cm = lambda yy, a, b, g: cluster_multi(yy, np.atleast_2d(a), np.atleast_2d(b), g)

    out = {"auroc": {"test_0shot": float(auroc(y_te, z_te[:, 0])), "test_8shot": float(auroc(y_te, te.DEC0)),
                     "val_0shot": float(auroc(y_va, z_va[:, 0])),
                     "c2015_0shot": float(auroc(y_x, z_x[:, 0])), "c2015_8shot": float(auroc(y_x, x.DEC0))}}
    primary = {"Y1_0shot_minus_8shot_test": cm(y_te, z_te[:, 0], te.DEC0.to_numpy(), g_te),
               "Y2_0shot_minus_8shot_c2015": cm(y_x, z_x[:, 0], x.DEC0.to_numpy(), g_x),
               "Y3_0shot_minus_dsp_xgb_full_test": cm(y_te, z_te[:, 0], te[f"dsp_xgb_{FULL}"].to_numpy(), g_te)}
    out["primary"] = primary
    out["holm"] = holm({k: v["boot_p"] for k, v in primary.items()})

    ans8 = answers()
    e_tr = np.array([ans8[e] for e in p.event])
    e_te = np.array([ans8[e] for e in te.event])
    subs = budget_subsets(p.y)
    runs = PRED / "cnn_runs"
    sec = {"budgets": {}}
    for n in BUDGETS + (FULL,):
        draws = range(DRAWS) if n != FULL else [0]
        lr0, lr8, cnn = [], [], []
        for d in draws:
            idx = subs[(n, d)]
            lr0.append(lr_fit(z_tr[idx], y[idx]).predict_proba(z_te)[:, 1])
            lr8.append(lr_fit(e_tr[idx], y[idx]).predict_proba(e_te)[:, 1])
            cnn.append(np.mean([np.load(runs / f"n{n}_d{d}_s{s}.npz")["test"] for s in (0, 1, 2)], axis=0))
        lr0, lr8, cnn = map(np.array, (lr0, lr8, cnn))
        sec["budgets"][str(n)] = {"ans0_lr": float(np.mean([auroc(y_te, r) for r in lr0])),
                                  "ans8_lr": float(np.mean([auroc(y_te, r) for r in lr8])),
                                  "cnn": float(np.mean([auroc(y_te, r) for r in cnn])),
                                  "ans0_lr_minus_cnn": cm(y_te, lr0, cnn, g_te),
                                  "ans0_lr_minus_ans8_lr": cm(y_te, lr0, lr8, g_te)}
    sec["operating_points_0shot"] = operating_points(y_va, z_va[:, 0], y_te, z_te[:, 0], g_te)
    sec["question_auroc_test_0shot"] = {(QUESTIONS[int(k[1:])] if k != "direct" else "DIRECT"): float(auroc(y_te, z_te[:, j]))
                                        for j, k in enumerate(KEYS)}
    recs = [json.loads(l) for l in CALLS.read_text().splitlines() if l.strip()]
    sec["input_tokens_per_call"] = float(np.mean([r["input_tokens"] for r in recs]))
    sec["dollars_per_1000"] = sec["input_tokens_per_call"] * PRICE * 1000
    out["secondary"] = sec
    (HERE / "y_zeroshot.json").write_text(json.dumps(out, indent=2, default=float))

    print({k: round(v, 3) for k, v in out["auroc"].items()})
    for k, v in primary.items():
        print(f"{k} {v['point']:+.3f} ({v['lo']:+.3f} to {v['hi']:+.3f}) p={v['boot_p']:.3g} {v['status']} Holm p={out['holm'][k]:.3g}")
    for n, b in sec["budgets"].items():
        print(f"  N={n:>5} ans0_lr {b['ans0_lr']:.3f} ans8_lr {b['ans8_lr']:.3f} cnn {b['cnn']:.3f} | 0-shot LR - CNN "
              f"{b['ans0_lr_minus_cnn']['point']:+.3f} ({b['ans0_lr_minus_cnn']['status']}) | 0 - 8 {b['ans0_lr_minus_ans8_lr']['point']:+.3f} "
              f"({b['ans0_lr_minus_ans8_lr']['status']})")
    op = sec["operating_points_0shot"]
    print(f"  0-shot ops: score {op['at_max_val_score']['score']:.1f}; at val-TPR95 test TPR {op['at_val_tpr95']['tpr']:.2f}, "
          f"suppressed {op['at_val_tpr95']['tnr']:.2f}; tokens/call {sec['input_tokens_per_call']:.0f}")


if __name__ == "__main__":
    {"calls": calls, "analyze": analyze}[sys.argv[1]]()
