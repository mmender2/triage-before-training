"""Fetch the VTaC alarm windows: 10 s before alarm onset and 5 s after, for all 5,037 labeled events.

VTaC v1.1 (PhysioNet, CC BY-SA 4.0). Each annotated record is 6 minutes at 250 Hz with the alarm onset at sample
75,000. Only the header and the byte range for samples 72,500-76,249 are downloaded. Output per event:
data/vtac/windows/<event>.npz with physical values (float32, NaN where the sample is missing), channel names,
and units. Resumable.
"""

from __future__ import annotations

import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "vtac"
WIN = OUT / "windows"
BASE = "https://physionet.org/files/vtac/1.1"
ONSET, BEFORE, AFTER = 75_000, 2_500, 1_250
WORKERS = 8
LOCAL = threading.local()


def session():
    if getattr(LOCAL, "s", None) is None:
        LOCAL.s = requests.Session()
    return LOCAL.s


def get(url, **kw):
    last = None
    for attempt in range(6):
        try:
            r = session().get(url, timeout=120, **kw)
            if r.status_code in (200, 206):
                return r
            last = f"HTTP {r.status_code}"
        except requests.RequestException as exc:
            last = f"{type(exc).__name__}: {exc}"
            LOCAL.s = None
        time.sleep(2 + 4 * attempt)
    raise RuntimeError(last)


def parse_header(text):
    lines = [l for l in text.splitlines() if l.strip() and not l.startswith("#")]
    name, nsig, fs, nsamp = lines[0].split()[:4]
    sigs = []
    for line in lines[1 : 1 + int(nsig)]:
        p = line.split()
        gain, _, rest = p[2].split("/")[0].partition("(")
        baseline = float(rest.split(")")[0]) if rest else 0.0
        units = p[2].split("/")[1] if "/" in p[2] else ""
        sigs.append({"file": p[0], "fmt": p[1], "gain": float(gain), "baseline": baseline, "units": units, "name": p[-1]})
    return int(fs), int(nsamp), sigs


def fetch(record, event):
    path = WIN / f"{event}.npz"
    if path.exists():
        return event, "cached"
    url = f"{BASE}/annotated_waveforms/{record}/{event}"
    fs, nsamp, sigs = parse_header(get(url + ".hea").text)
    if fs != 250 or nsamp < ONSET + AFTER or len({s["file"] for s in sigs}) != 1 or any(s["fmt"] != "16" for s in sigs):
        return event, f"unsupported header fs={fs} n={nsamp} fmts={[s['fmt'] for s in sigs]}"
    n = len(sigs)
    lo, hi = (ONSET - BEFORE) * n * 2, (ONSET + AFTER) * n * 2 - 1
    raw = get(f"{BASE}/annotated_waveforms/{record}/{sigs[0]['file']}", headers={"Range": f"bytes={lo}-{hi}"}).content
    if len(raw) != hi - lo + 1:
        return event, f"short read {len(raw)}"
    d = np.frombuffer(raw, "<i2").reshape(-1, n).astype(np.float32)
    x = np.empty_like(d)
    for j, s in enumerate(sigs):
        x[:, j] = (d[:, j] - s["baseline"]) / s["gain"]
        x[d[:, j] == -32768, j] = np.nan
    np.savez_compressed(path, x=x, names=np.array([s["name"] for s in sigs]), units=np.array([s["units"] for s in sigs]))
    return event, "ok"


def main() -> None:
    WIN.mkdir(parents=True, exist_ok=True)
    for f in ("event_labels.csv", "benchmark_data_split.csv", "event_label_per_annotator.csv"):
        if not (OUT / f).exists():
            (OUT / f).write_bytes(get(f"{BASE}/{f}").content)
    ev = pd.read_csv(OUT / "event_labels.csv")
    todo = [(r, e) for r, e in zip(ev.record, ev.event) if not (WIN / f"{e}.npz").exists()]
    print(f"{len(ev)} events, {len(todo)} to fetch", flush=True)
    bad = []
    with ThreadPoolExecutor(WORKERS) as ex:
        for i, (event, status) in enumerate(ex.map(lambda a: fetch(*a), todo), 1):
            if status not in ("ok", "cached"):
                bad.append((event, status))
                print(f"skip {event}: {status}", flush=True)
            if i % 250 == 0:
                print(f"{i}/{len(todo)}", flush=True)
    print(f"done; {len(bad)} skipped", flush=True)
    if bad:
        pd.DataFrame(bad, columns=["event", "reason"]).to_csv(OUT / "fetch_skipped.csv", index=False)
        sys.exit(1)


if __name__ == "__main__":
    main()
