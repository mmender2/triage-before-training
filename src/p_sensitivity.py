"""P: sensitivity of the 8-shot decision model to its examples and its wording, on the VTaC test split.
Design frozen in ANALYSIS_PLAN.md (addendum P).

  calls    arms C1-C3 (new calibration sets), PARA (paraphrased text), MIN (image description only)
  analyze  each arm's AUROC minus W's 8-shot, Holm over five
"""

from __future__ import annotations

import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1] / "results"
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from vt_baselines import channels, events, usable

CALLS = HERE / "p_calls.jsonl"
LEDGER = HERE / "cost_ledger.csv"
PRICE = 0.10 / 1_000_000
CAP = 4.00
SEEDS = {"C1": 20261320, "C2": 20261321, "C3": 20261322}
PARA = (
    "This picture covers the final 10 seconds before a bedside ICU monitor sounded an alarm for ventricular tachycardia "
    "(VT); the alarm went off at the right-hand edge, labeled time 0. Each row is one ECG lead, followed, if available, "
    "by the pulse oximetry trace (PLETH) and the arterial pressure trace (ABP). The vertical grid lines are spaced 0.2 "
    "seconds apart. A real VT episode means at least five ventricular beats in a row, with broad, abnormal-looking QRS "
    "complexes, faster than 100 beats per minute. The majority of these alarms are false, caused by noise, patient "
    "movement, loose or saturated electrodes, or wide-QRS rhythms other than VT, for example bundle branch block, a paced "
    "rhythm, or atrial fibrillation with aberrant conduction. If the PLETH or ABP pulses keep going steadily through the "
    "suspicious stretch of ECG, artifact is the likely cause.\n"
)
RENDER_LOCK = threading.Lock()


def min_text():
    from vt_pilot import TEXT

    return TEXT[:TEXT.index("Vertical grid lines")].rstrip() + "\n"


def calibration_set(seed):
    """4 true + 4 false training alarms with a usable PLETH, excluding the original 8, alternating true and false."""
    from vt_pilot import calibration

    orig = {e for e, _ in calibration()}
    tr = events("train")
    ok = np.array([usable(channels(e)[1]) and e not in orig for e in tr.event])
    rng = np.random.default_rng(seed)
    picks = [list(tr.event.to_numpy()[rng.choice(np.flatnonzero((tr.y.to_numpy() == y) & ok), 4, replace=False)]) for y in (1, 0)]
    return [(picks[k % 2][k // 2], 1 - k % 2) for k in range(8)]


def calls():
    from common import DecisionModel, _load_dotenv
    from vt_pilot import DIRECT, TEXT, calibration
    from vt_render import render

    _load_dotenv()
    arms = {a: (TEXT, calibration_set(s)) for a, s in SEEDS.items()}
    arms["PARA"] = (PARA, calibration())
    arms["MIN"] = (min_text(), calibration())
    heads = {}
    for a, (text, cal) in arms.items():
        h = [{"type": "text", "text": text}]
        for k, (e, y) in enumerate(cal, 1):
            h.append({"type": "text", "text": f"CALIBRATION #{k}: {'TRUE VT ALARM' if y else 'FALSE ALARM'}.\n"})
            h.append({"type": "image", "data": render(e), "mime_type": "image/png", "resolution": "high"})
        heads[a] = h
    json.dump({a: [e for e, _ in cal] for a, (_, cal) in arms.items()}, open(HERE / "p_calibration_sets.json", "w"), indent=1)
    te = events("test")
    done, spent = set(), 0.0
    if CALLS.exists():
        for line in CALLS.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                done.add((rec["arm"], rec["event"]))
                spent += rec["dollars"]
    engine = DecisionModel(resolution="low")
    cache = {}

    def call(job):
        arm, event = job
        with RENDER_LOCK:
            if event not in cache:
                cache[event] = render(event)
        shared = heads[arm] + [{"type": "text", "text": "TARGET ALARM:\n"},
                               {"type": "image", "data": cache[event], "mime_type": "image/png", "resolution": "high"}]
        last = None
        for attempt in range(6):
            try:
                r = engine.client.decisions.create(model="gemini-decision-1", input=shared,
                                                   questions={"direct": {"type": "noul", "instructions": f"Look only at the TARGET ALARM. {DIRECT}"}})
                tin = int(r.usage.total_input_tokens or 0)
                return {"arm": arm, "event": event, "p": float(r.answers["direct"].noul), "input_tokens": tin, "dollars": tin * PRICE}
            except Exception as exc:  # API errors retried with backoff
                last = f"{type(exc).__name__}: {exc}"[:200]
                time.sleep(3 + 5 * attempt)
        return {"arm": arm, "event": event, "error": last}

    todo = [(a, e) for e in te.event for a in arms if (a, e) not in done]
    print(f"calls {len(todo)} to make, spent ${spent:.3f}", flush=True)
    with ThreadPoolExecutor(8) as ex, CALLS.open("a") as out, LEDGER.open("a") as ledger:
        for rec in ex.map(call, todo):
            if "error" in rec:
                print(f"failed {rec['arm']}|{rec['event']}: {rec['error']}", flush=True)
                continue
            spent += rec["dollars"]
            out.write(json.dumps(rec) + "\n")
            ledger.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())},gemini-decision-1,p,{rec['input_tokens']},0,0,"
                         f"{rec['dollars']:.6f},results/p_calls.jsonl,{rec['arm']}|{rec['event']}\n")
            if spent >= CAP:
                raise SystemExit(f"STOP at ${spent:.3f}")
    print(f"calls done, spent ${spent:.3f}", flush=True)


def analyze():
    import pandas as pd
    from common import holm
    from vt_study import cluster_multi
    from z_compare import auroc_ci

    te = events("test")
    y, g = te.y.to_numpy(), te.record.to_numpy()
    w = pd.read_csv(HERE / "vt_scores_test.csv").set_index("event").loc[te.event].DEC0.to_numpy()
    by = {(json.loads(l)["arm"], json.loads(l)["event"]): json.loads(l)["p"] for l in CALLS.read_text().splitlines() if l.strip()}
    arms = ("C1", "C2", "C3", "PARA", "MIN")
    s = {a: np.array([by[(a, e)] for e in te.event]) for a in arms}
    out = {"W_8shot": auroc_ci(y, w, g), "arms": {a: {**auroc_ci(y, v, g), "minus_W": cluster_multi(y, v[None], w[None], g)} for a, v in s.items()}}
    out["holm"] = holm({a: out["arms"][a]["minus_W"]["boot_p"] for a in arms})
    sets = [out["W_8shot"]["point"]] + [out["arms"][a]["point"] for a in ("C1", "C2", "C3")]
    out["example_sets_auroc_sd"] = float(np.std(sets, ddof=1))
    out["example_sets_robust"] = all(out["arms"][a]["minus_W"]["status"] == "equivalent" for a in ("C1", "C2", "C3"))
    (HERE / "p_sensitivity.json").write_text(json.dumps(out, indent=2, default=float))
    print(f"W 8-shot {out['W_8shot']['point']:.3f}")
    for a, v in out["arms"].items():
        d = v["minus_W"]
        print(f"{a:5s} {v['point']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}]  minus W {d['point']:+.3f} ({d['lo']:+.3f} to {d['hi']:+.3f}) {d['status']}  Holm p={out['holm'][a]:.3g}")
    print(f"AUROC SD over the four example sets {out['example_sets_auroc_sd']:.4f}; robust: {out['example_sets_robust']}")


if __name__ == "__main__":
    {"calls": calls, "analyze": analyze}[sys.argv[1]]()
