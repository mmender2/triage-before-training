"""W: Decision 1 calls on the VTaC training pool and test split, resolution high, one alarm per call.

Prompt, calibration alarms, and the 21 questions are the pilot's (vt_pilot.py), unchanged. The 8 calibration alarms
are not scored. Validation answers are the pilot's high-resolution calls. Design frozen in ANALYSIS_PLAN.md
(addendum W).
"""

from __future__ import annotations

import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parents[1] / "results"
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from common import DecisionModel, _load_dotenv
from vt_baselines import events
from vt_pilot import DIRECT, QUESTIONS, calibration, head
from vt_render import render

CALLS = HERE / "vt_calls.jsonl"
LEDGER = HERE / "cost_ledger.csv"
PRICE = 0.10 / 1_000_000
CAP = 7.00
RES = "high"
RENDER_LOCK = threading.Lock()  # pyplot is not thread-safe


def main() -> None:
    _load_dotenv()
    cal = calibration()
    cal_ids = {e for e, _ in cal}
    ev = events()
    ev = ev[ev.split.isin(["train", "test"]) & ~ev.event.isin(cal_ids)]
    hd = head(cal, RES)
    qs = {"direct": DIRECT, **{f"q{k:02d}": q for k, q in enumerate(QUESTIONS)}}
    done = set()
    spent = 0.0
    if CALLS.exists():
        for line in CALLS.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                done.add(rec["event"])
                spent += rec["dollars"]
    todo = [(e, s) for e, s in zip(ev.event, ev.split) if e not in done]
    engine = DecisionModel(resolution="low")

    def call(job):
        event, split = job
        with RENDER_LOCK:
            img = render(event)
        shared = hd + [{"type": "text", "text": "TARGET ALARM:\n"},
                       {"type": "image", "data": img, "mime_type": "image/png", "resolution": RES}]
        questions = {k: {"type": "noul", "instructions": f"Look only at the TARGET ALARM. {q}"} for k, q in qs.items()}
        last = None
        for attempt in range(6):
            try:
                r = engine.client.decisions.create(model="gemini-decision-1", input=shared, questions=questions)
                tin = int(r.usage.total_input_tokens or 0)
                return {"event": event, "split": split, "res": RES, "p": {k: float(r.answers[k].noul) for k in qs},
                        "input_tokens": tin, "dollars": tin * PRICE}
            except Exception as exc:  # API errors retried with backoff
                last = f"{type(exc).__name__}: {exc}"[:200]
                time.sleep(3 + 5 * attempt)
        return {"event": event, "error": last}

    print(f"calls {len(todo)} to make of {len(ev)}, spent ${spent:.3f}", flush=True)
    with ThreadPoolExecutor(8) as ex, CALLS.open("a") as out, LEDGER.open("a") as ledger:
        for n, rec in enumerate(ex.map(call, todo), 1):
            if "error" in rec:
                print(f"failed {rec['event']}: {rec['error']}", flush=True)
                continue
            spent += rec["dollars"]
            out.write(json.dumps(rec) + "\n")
            out.flush()
            ledger.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())},gemini-decision-1,vt,{rec['input_tokens']},0,0,"
                         f"{rec['dollars']:.6f},src/vt_calls.jsonl,{rec['split']}|{rec['event']}\n")
            ledger.flush()
            if n % 500 == 0:
                print(f"{n}/{len(todo)} spent ${spent:.3f}", flush=True)
            if spent >= CAP:
                raise SystemExit(f"STOP at ${spent:.3f}")
    print(f"done, spent ${spent:.3f}", flush=True)


if __name__ == "__main__":
    main()
