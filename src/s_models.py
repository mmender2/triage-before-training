"""S: other vision models on the VTaC test split, with the same images, task text, and calibration alarms as W.
Design frozen in ANALYSIS_PLAN.md (addendum S).

  calls    Hydrogen, Flash-Lite, and Gemma 4 31B, 8-shot and 0-shot, one alarm per call (resumable)
  analyze  AUROC against the decision model (W 8-shot, Y 0-shot) with record-cluster bootstrap
"""

from __future__ import annotations

import base64
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1] / "results"
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from vt_baselines import events

CALLS = HERE / "s_calls.jsonl"
LEDGER = HERE / "cost_ledger.csv"
CAP = 20.00
MODELS = {"gemini-4-hydrogen": (1.50, 7.50, "LOW"), "gemini-3.5-flash-lite": (0.30, 2.50, "MINIMAL"), "gemma-4-31b-it": (0.0, 0.0, None)}
ASK = ('Look only at the TARGET ALARM. Is this a true ventricular tachycardia alarm, with a real run of VT in the ECG, '
       'rather than a false alarm? Reply with only a JSON object {"p_true_vt": p} where p is your probability from 0 to 1.')
NUM = re.compile(r'p_true_vt"?\s*[:=]\s*([0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)')
RENDER_LOCK = threading.Lock()
TPM = {"gemma-4-31b-it": 14_000}  # Gemma allows 16,000 input tokens per minute; stay under it


class TokenBucket:
    """Blocks until a call's input tokens fit under the per-minute limit, counting the last 60 s of calls."""

    def __init__(self, limit):
        self.limit, self.lock, self.log = limit, threading.Lock(), []

    def wait(self, tokens):
        while True:
            with self.lock:
                now = time.time()
                self.log = [(t, n) for t, n in self.log if now - t < 60]
                if sum(n for _, n in self.log) + tokens <= self.limit:
                    self.log.append((now, tokens))
                    return
            time.sleep(1)


def parse(text):
    m = NUM.search(text or "")
    return None if m is None else float(np.clip(float(m.group(1)), 0.0, 1.0))


def calls():
    from google import genai
    from google.genai import types
    from common import _load_dotenv
    from vt_pilot import TEXT, calibration
    from vt_render import render

    _load_dotenv()
    client = genai.Client(http_options={"api_version": "v1beta"})
    cal = [(base64.b64decode(render(e)), y) for e, y in calibration()]
    te = events("test")
    done, spent = set(), 0.0
    if CALLS.exists():
        for line in CALLS.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                done.add((rec["model"], rec["arm"], rec["event"]))
                spent += rec["dollars"]
    cache = {}
    buckets = {m: TokenBucket(v) for m, v in TPM.items()}
    est = {"8shot": 3_000, "0shot": 800}

    def parts(arm, img):
        out = [types.Part.from_text(text=TEXT)]
        if arm == "8shot":
            for k, (b, y) in enumerate(cal, 1):
                out.append(types.Part.from_text(text=f"CALIBRATION #{k}: {'TRUE VT ALARM' if y else 'FALSE ALARM'}.\n"))
                out.append(types.Part.from_bytes(data=b, mime_type="image/png"))
        out += [types.Part.from_text(text="TARGET ALARM:\n"), types.Part.from_bytes(data=img, mime_type="image/png"),
                types.Part.from_text(text=ASK)]
        return out

    def call(job):
        model, arm, event = job
        with RENDER_LOCK:
            if event not in cache:
                cache[event] = base64.b64decode(render(event))
        pin, pout, think = MODELS[model]
        cfg = {"temperature": 0}
        if think:
            cfg["thinking_config"] = types.ThinkingConfig(thinking_level=getattr(types.ThinkingLevel, think))
        texts, tin, tout, tth, last = [], 0, 0, 0, None
        t0 = time.time()
        for attempt in range(4):
            try:
                if model in buckets:
                    buckets[model].wait(est[arm])
                r = client.models.generate_content(model=model, contents=[types.Content(role="user", parts=parts(arm, cache[event]))],
                                                   config=types.GenerateContentConfig(**cfg))
                u = r.usage_metadata
                tin += u.prompt_token_count or 0
                tout += u.candidates_token_count or 0
                tth += getattr(u, "thoughts_token_count", 0) or 0
                texts.append((r.text or "")[:300])
                p = parse(r.text)
                if p is not None:
                    return {"model": model, "arm": arm, "event": event, "p": p, "parsed": True, "attempts": attempt + 1,
                            "text": texts[-1], "input_tokens": tin, "output_tokens": tout, "thinking_tokens": tth,
                            "seconds": time.time() - t0, "dollars": tin / 1e6 * pin + (tout + tth) / 1e6 * pout}
            except Exception as exc:  # API errors retried with backoff
                last = f"{type(exc).__name__}: {exc}"[:200]
            time.sleep(3 + 5 * attempt)
        if not texts:
            return {"model": model, "arm": arm, "event": event, "error": last}
        return {"model": model, "arm": arm, "event": event, "p": 0.5, "parsed": False, "attempts": 4, "text": texts[-1],
                "input_tokens": tin, "output_tokens": tout, "thinking_tokens": tth, "seconds": time.time() - t0,
                "dollars": tin / 1e6 * pin + (tout + tth) / 1e6 * pout}

    jobs = [(m, a, e) for e in te.event for m in MODELS for a in ("8shot", "0shot") if (m, a, e) not in done]
    print(f"calls {len(jobs)} to make, spent ${spent:.3f}", flush=True)
    with ThreadPoolExecutor(12) as ex, CALLS.open("a") as out, LEDGER.open("a") as ledger:
        for n, rec in enumerate(ex.map(call, jobs), 1):
            if "error" in rec:
                print(f"failed {rec['model']}|{rec['arm']}|{rec['event']}: {rec['error']}", flush=True)
                continue
            spent += rec["dollars"]
            out.write(json.dumps(rec) + "\n")
            out.flush()
            ledger.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())},{rec['model']},s,{rec['input_tokens']},{rec['output_tokens']},"
                         f"{rec['thinking_tokens']},{rec['dollars']:.6f},results/s_calls.jsonl,{rec['arm']}|{rec['event']}\n")
            ledger.flush()
            if n % 250 == 0:
                print(f"{n}/{len(jobs)} spent ${spent:.3f}", flush=True)
            if spent >= CAP:
                raise SystemExit(f"STOP at ${spent:.3f}")
    print(f"calls done, spent ${spent:.3f}", flush=True)


def analyze():
    from common import holm
    from common import auroc
    from vt_study import cluster_multi
    from z_compare import auroc_ci

    te = events("test")
    y, g = te.y.to_numpy(), te.record.to_numpy()
    sc = __import__("pandas").read_csv(HERE / "vt_scores_test.csv").set_index("event").loc[te.event]
    y0 = {(json.loads(l)["pop"], json.loads(l)["event"]): json.loads(l)["p"]["direct"] for l in (HERE / "y_calls.jsonl").read_text().splitlines() if l.strip()}
    dec = {"8shot": sc.DEC0.to_numpy(), "0shot": np.array([y0[("vtac", e)] for e in te.event])}
    recs = [json.loads(l) for l in CALLS.read_text().splitlines() if l.strip()]
    by = {(r["model"], r["arm"], r["event"]): r for r in recs}
    out = {"decision_model": {a: auroc_ci(y, v, g) for a, v in dec.items()}, "models": {}}
    for m in MODELS:
        for a in ("8shot", "0shot"):
            rs = [by[(m, a, e)] for e in te.event]
            s = np.array([r["p"] for r in rs])
            n = len(rs)
            out["models"][f"{m}|{a}"] = {
                **auroc_ci(y, s, g), "minus_decision": cluster_multi(y, s[None], dec[a][None], g),
                "parse_failures": int(sum(not r["parsed"] for r in rs)), "tied_share": float(1 - len(np.unique(s)) / n),
                "distinct_scores": int(len(np.unique(s))), "median_seconds": float(np.median([r["seconds"] for r in rs])),
                "dollars_per_1000": float(1000 * np.mean([r["dollars"] for r in rs])),
                "tokens_per_call": {k: float(np.mean([r[k] for r in rs])) for k in ("input_tokens", "output_tokens", "thinking_tokens")}}
    primary = {"S1_hydrogen": out["models"]["gemini-4-hydrogen|8shot"]["minus_decision"],
               "S2_flash_lite": out["models"]["gemini-3.5-flash-lite|8shot"]["minus_decision"],
               "S3_gemma": out["models"]["gemma-4-31b-it|8shot"]["minus_decision"]}
    out["primary"] = primary
    out["holm"] = holm({k: v["boot_p"] for k, v in primary.items()})
    (HERE / "s_models.json").write_text(json.dumps(out, indent=2, default=float))
    print("decision model:", {a: round(v["point"], 3) for a, v in out["decision_model"].items()})
    for k, v in out["models"].items():
        d = v["minus_decision"]
        print(f"{k:32s} AUROC {v['point']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}]  minus decision {d['point']:+.3f} ({d['lo']:+.3f} to {d['hi']:+.3f}) "
              f"{d['status']}  parse fails {v['parse_failures']}  distinct {v['distinct_scores']}  ${v['dollars_per_1000']:.2f}/1k  {v['median_seconds']:.1f}s")
    for k, v in primary.items():
        print(f"{k} {v['point']:+.3f} ({v['lo']:+.3f} to {v['hi']:+.3f}) p={v['boot_p']:.3g} {v['status']} Holm p={out['holm'][k]:.3g}")


if __name__ == "__main__":
    {"calls": calls, "analyze": analyze}[sys.argv[1]]()
