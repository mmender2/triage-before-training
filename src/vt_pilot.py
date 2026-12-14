"""VTaC pilot on the validation split only: one Decision 1 call per alarm, low and high image resolution.

Each call carries the prompt, 8 labeled calibration alarms from the training split (4 true, 4 false, seed 20261310,
each with a PLETH channel), and one target alarm, with 21 questions: one direct question and 20 descriptive ones.
The pilot picks the resolution and checks whether the answers carry signal. The test split is not read.
"""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1] / "results"
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from common import DecisionModel, _load_dotenv
from vt_baselines import channels, events, usable
from vt_render import render

CALLS = HERE / "vt_pilot_calls.jsonl"
LEDGER = HERE / "cost_ledger.csv"
PRICE = 0.10 / 1_000_000
CAP = 1.50
TEXT = (
    "Each image shows the 10 seconds before an ICU bedside monitor raised a ventricular tachycardia (VT) alarm; "
    "the alarm fired at the right edge (time 0). Rows are ECG leads and, when recorded, the pulse oximeter "
    "waveform (PLETH) and the arterial blood pressure waveform (ABP). Vertical grid lines are 0.2 s apart. "
    "True VT is five or more consecutive ventricular beats, with wide and bizarre QRS complexes, at a rate above "
    "100 beats per minute. Most alarms are false: noise, motion artifact, loose or saturated electrodes, or wide-QRS "
    "rhythms that are not VT, such as bundle branch block, paced rhythm, or atrial fibrillation with aberrant "
    "conduction. Pulses that continue steadily in PLETH or ABP through a suspicious ECG segment suggest artifact.\n"
)
DIRECT = "Is this a true ventricular tachycardia alarm, with a real run of VT in the ECG, rather than a false alarm?"
QUESTIONS = [
    "Is there a run of five or more consecutive wide, bizarre QRS complexes?",
    "Is the rate during the most suspicious ECG segment above 100 beats per minute?",
    "Does the suspicious wide-complex segment appear in every ECG lead at the same time?",
    "Is the ECG dominated by noise or motion artifact?",
    "Is any ECG lead flat, saturated, clipped, or disconnected?",
    "Do the ECG leads disagree with each other about what the heart is doing?",
    "Are the QRS complexes narrow throughout the strip?",
    "Are the QRS complexes wide throughout, including the baseline rhythm, as in bundle branch block?",
    "Are pacemaker spikes visible?",
    "Is the underlying rhythm irregularly irregular, as in atrial fibrillation?",
    "Is a PLETH or ABP waveform shown?",
    "Do PLETH or ABP pulses continue regularly through the most suspicious ECG segment?",
    "Do the PLETH or ABP pulses shrink or disappear during the most suspicious ECG segment?",
    "Does the pulse rate in PLETH or ABP match the ECG rate during the suspicious segment?",
    "Is the PLETH or ABP waveform itself noisy or unreadable?",
    "Is the most suspicious ECG segment within the last 3 seconds before the alarm?",
    "Is there a sudden baseline jump or burst of high-frequency noise that could mimic wide beats?",
    "Are there isolated premature ventricular beats but no sustained run?",
    "Does any ECG segment look like a sine wave or ventricular flutter?",
    "Would an experienced ICU nurse call this a true VT alarm?",
]


def calibration():
    tr = events("train")
    rng = np.random.default_rng(20261310)
    has_pleth = np.array([usable(channels(e)[1]) for e in tr.event])
    picks = []
    for y in (1, 0):
        idx = np.flatnonzero((tr.y.to_numpy() == y) & has_pleth)
        picks.append(list(tr.event.to_numpy()[rng.choice(idx, 4, replace=False)]))
    order = [picks[0][0], picks[1][0], picks[0][1], picks[1][1], picks[0][2], picks[1][2], picks[0][3], picks[1][3]]
    return [(e, int(tr.set_index("event").y[e])) for e in order]


def head(cal, res):
    out = [{"type": "text", "text": TEXT}]
    for k, (e, y) in enumerate(cal, 1):
        out.append({"type": "text", "text": f"CALIBRATION #{k}: {'TRUE VT ALARM' if y else 'FALSE ALARM'}.\n"})
        out.append({"type": "image", "data": render(e), "mime_type": "image/png", "resolution": res})
    return out


def main() -> None:
    _load_dotenv()
    va = events("val")
    cal = calibration()
    heads = {res: head(cal, res) for res in ("low", "high")}
    imgs = {e: render(e) for e in va.event}
    qs = {"direct": DIRECT, **{f"q{k:02d}": q for k, q in enumerate(QUESTIONS)}}
    done = {}
    if CALLS.exists():
        for line in CALLS.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                done[rec["key"]] = rec
    spent = sum(r["dollars"] for r in done.values())
    engine = DecisionModel(resolution="low")

    def call(job):
        res, event = job
        shared = heads[res] + [{"type": "text", "text": "TARGET ALARM:\n"},
                               {"type": "image", "data": imgs[event], "mime_type": "image/png", "resolution": res}]
        questions = {k: {"type": "noul", "instructions": f"Look only at the TARGET ALARM. {q}"} for k, q in qs.items()}
        last = None
        for attempt in range(6):
            try:
                r = engine.client.decisions.create(model="gemini-decision-1", input=shared, questions=questions)
                tin = int(r.usage.total_input_tokens or 0)
                return {"key": f"{res}|{event}", "res": res, "event": event, "p": {k: float(r.answers[k].noul) for k in qs},
                        "input_tokens": tin, "dollars": tin * PRICE}
            except Exception as exc:  # API errors retried with backoff
                last = f"{type(exc).__name__}: {exc}"[:200]
                time.sleep(3 + 5 * attempt)
        return {"key": f"{res}|{event}", "error": last}

    jobs = [(res, e) for res in ("low", "high") for e in va.event if f"{res}|{e}" not in done]
    print(f"calibration {cal}\ncalls {len(jobs)} to make, spent ${spent:.3f}", flush=True)
    with ThreadPoolExecutor(8) as ex, CALLS.open("a") as out, LEDGER.open("a") as ledger:
        for rec in ex.map(call, jobs):
            if "error" in rec:
                print(f"failed {rec['key']}: {rec['error']}", flush=True)
                continue
            spent += rec["dollars"]
            out.write(json.dumps(rec) + "\n")
            ledger.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())},gemini-decision-1,vt_pilot,{rec['input_tokens']},0,0,"
                         f"{rec['dollars']:.6f},src/vt_pilot_calls.jsonl,{rec['key']}\n")
            if spent >= CAP:
                raise SystemExit(f"STOP at ${spent:.3f}")
    print(f"done, spent ${spent:.3f}", flush=True)


if __name__ == "__main__":
    main()
