"""Z: comparisons with published VTaC competitors. Design frozen in ANALYSIS_PLAN.md (addendum Z).

  fetch    download the 30 s before onset for every VTaC alarm (byte ranges) to data/vtac/windows30
  calls    Z-B decision-model calls on QualityFM-matched images (lead II + PLETH, 30 s), 8-shot and 0-shot
  analyze  Z-A (label efficiency against PI) and Z-B (matched inputs against QualityFM)
"""

from __future__ import annotations

import base64
import io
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

from vt_baselines import PRED, SOS_ECG, SOS_PULSE, VT, events, filt, pool, usable

WIN30 = VT / "windows30"
CALLS = HERE / "z_calls.jsonl"
LEDGER = HERE / "cost_ledger.csv"
PRICE = 0.10 / 1_000_000
CAP = 3.00
ONSET, FS, N30 = 75_000, 250, 7_500
PI = {203: 64.74, 406: 68.90, 812: 73.13, 2030: 78.75, 4052: 85.08}
QF_LARGE, QF_RESNET = 0.9099, 0.9097
QF_INTRO = (
    "Each image shows the 30 seconds before an ICU bedside monitor raised a ventricular tachycardia (VT) alarm, as six "
    "rows: ECG lead II and the pulse oximeter waveform (PLETH), alternating, for 30 to 20, 20 to 10, and 10 to 0 seconds "
    "before the alarm, so the alarm fired at the right edge of the bottom row. "
)
RENDER_LOCK = threading.Lock()


def fetch():
    import pandas as pd
    from vt_fetch import BASE, get, parse_header

    WIN30.mkdir(exist_ok=True)
    ev = pd.read_csv(VT / "event_labels.csv")

    def one(rec_ev):
        record, event = rec_ev
        out = WIN30 / f"{event}.npz"
        if out.exists():
            return "cached"
        url = f"{BASE}/annotated_waveforms/{record}/{event}"
        fs, nsamp, sigs = parse_header(get(url + ".hea").text)
        if fs != FS or nsamp < ONSET or any(s["fmt"] != "16" for s in sigs):
            return f"skip {event}"
        n = len(sigs)
        lo, hi = (ONSET - N30) * n * 2, ONSET * n * 2 - 1
        raw = get(f"{BASE}/annotated_waveforms/{record}/{sigs[0]['file']}", headers={"Range": f"bytes={lo}-{hi}"}).content
        if len(raw) != hi - lo + 1:
            return f"short {event}"
        d = np.frombuffer(raw, "<i2").reshape(-1, n).astype(np.float32)
        x = np.empty_like(d)
        for j, s in enumerate(sigs):
            x[:, j] = (d[:, j] - s["baseline"]) / s["gain"]
            x[d[:, j] == -32768, j] = np.nan
        np.savez_compressed(out, x=x, names=np.array([s["name"] for s in sigs]))
        return "ok"

    todo = [(r, e) for r, e in zip(ev.record, ev.event) if not (WIN30 / f"{e}.npz").exists()]
    print(f"{len(todo)} to fetch", flush=True)
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(one, todo))
    bad = [r for r in res if r not in ("ok", "cached")]
    print(f"fetch done; {len(bad)} problems {bad[:5]}", flush=True)


def two_channels(event):
    z = np.load(WIN30 / f"{event}.npz")
    names = [str(n) for n in z["names"]]
    get = lambda n: z["x"][:, names.index(n)] if n in names else None
    return get("II"), get("PLETH")


def qf_input(event, arch):
    """Network input in the QualityFM setting: lead II + PPG, 30 s. ResNet-18: 300 Hz, min-max. VTNet: 250 Hz, as cnn_input."""
    from scipy.signal import resample_poly

    rows = []
    for sig, sos in zip(two_channels(event), (SOS_ECG, SOS_PULSE)):
        n = 9_000 if arch == "resnet18" else N30
        if not usable(sig):
            rows.append(np.zeros(n, np.float32))
            continue
        if arch == "resnet18":
            y = resample_poly(np.where(np.isfinite(sig), sig, np.nanmedian(sig)), 6, 5)[:n]
            lo, hi = y.min(), y.max()
            y = (y - lo) / (hi - lo + 1e-9)
        else:
            y = filt(sig, sos)
            y = np.nan_to_num((y - np.nanmean(y)) / (np.nanstd(y) + 1e-6))
        rows.append(y.astype(np.float32))
    return np.stack(rows)


def render_qf(event, width=12.0, row=1.15, dpi=100):
    import matplotlib.pyplot as plt
    from vt_render import display

    ii, pl = two_channels(event)
    chans = [("ECG II", display(ii, "II") if ii is not None else None), ("PLETH\n(pulse ox)", display(pl, "PLETH") if pl is not None else None)]
    fig, axes = plt.subplots(6, 1, figsize=(width, row * 6))
    for k, (t0, t1) in enumerate(((-30, -20), (-20, -10), (-10, 0))):
        a, b = (t0 + 30) * FS, (t1 + 30) * FS
        t = np.arange(a, b) / FS - 30
        for c, (label, y) in enumerate(chans):
            ax = axes[2 * k + c]
            finite = y[np.isfinite(y)] if y is not None else np.array([])
            if finite.size:
                ax.plot(t, y[a:b], color="black", lw=0.7)
                lo, hi = np.percentile(finite, [0.5, 99.5])
                pad = 0.15 * (hi - lo if hi > lo else 1.0)
                ax.set_ylim(lo - pad, hi + pad)
            else:
                ax.text(0.5, 0.5, "not recorded", transform=ax.transAxes, ha="center", va="center", color="#888888")
            ax.set_xlim(t0, t1)
            ax.set_xticks(np.arange(t0, t1 + 0.01, 1.0))
            ax.set_xticks(np.arange(t0, t1 + 0.01, 0.2), minor=True)
            ax.grid(True, which="major", axis="x", color="#e08080", lw=0.6, alpha=0.6)
            ax.grid(True, which="minor", axis="x", color="#f0c0c0", lw=0.4, alpha=0.5)
            ax.set_yticks([])
            ax.tick_params(axis="x", labelsize=7)
            ax.set_ylabel(f"{label}\n{t0} to {t1} s", rotation=0, ha="right", va="center", fontsize=8)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
    axes[-1].set_xlabel("seconds before alarm onset", fontsize=9)
    fig.tight_layout(h_pad=0.3)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor="white")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def calls():
    from common import DecisionModel, _load_dotenv
    from vt_pilot import DIRECT, QUESTIONS, TEXT, calibration

    _load_dotenv()
    text = QF_INTRO + TEXT[TEXT.index("Vertical grid lines"):]
    cal = calibration()
    head8 = [{"type": "text", "text": text}]
    for k, (e, y) in enumerate(cal, 1):
        head8.append({"type": "text", "text": f"CALIBRATION #{k}: {'TRUE VT ALARM' if y else 'FALSE ALARM'}.\n"})
        head8.append({"type": "image", "data": render_qf(e), "mime_type": "image/png", "resolution": "high"})
    heads = {"DEC8QF": head8, "DEC0QF": [{"type": "text", "text": text}]}
    evs = list(events("val").event) + list(events("test").event)
    qs = {"direct": DIRECT, **{f"q{k:02d}": q for k, q in enumerate(QUESTIONS)}}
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
                cache[event] = render_qf(event)
            img = cache[event]
        shared = heads[arm] + [{"type": "text", "text": "TARGET ALARM:\n"},
                               {"type": "image", "data": img, "mime_type": "image/png", "resolution": "high"}]
        questions = {k: {"type": "noul", "instructions": f"Look only at the TARGET ALARM. {q}"} for k, q in qs.items()}
        last = None
        for attempt in range(6):
            try:
                r = engine.client.decisions.create(model="gemini-decision-1", input=shared, questions=questions)
                tin = int(r.usage.total_input_tokens or 0)
                return {"arm": arm, "event": event, "p": {k: float(r.answers[k].noul) for k in qs}, "input_tokens": tin, "dollars": tin * PRICE}
            except Exception as exc:  # API errors retried with backoff
                last = f"{type(exc).__name__}: {exc}"[:200]
                time.sleep(3 + 5 * attempt)
        return {"arm": arm, "event": event, "error": last}

    todo = [(a, e) for e in evs for a in ("DEC8QF", "DEC0QF") if (a, e) not in done]
    print(f"calls {len(todo)} to make, spent ${spent:.3f}", flush=True)
    with ThreadPoolExecutor(8) as ex, CALLS.open("a") as out, LEDGER.open("a") as ledger:
        for rec in ex.map(call, todo):
            if "error" in rec:
                print(f"failed {rec['arm']}|{rec['event']}: {rec['error']}", flush=True)
                continue
            spent += rec["dollars"]
            out.write(json.dumps(rec) + "\n")
            ledger.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())},gemini-decision-1,z,{rec['input_tokens']},0,0,"
                         f"{rec['dollars']:.6f},results/z_calls.jsonl,{rec['arm']}|{rec['event']}\n")
            if spent >= CAP:
                raise SystemExit(f"STOP at ${spent:.3f}")
    print(f"calls done, spent ${spent:.3f}", flush=True)


def best_threshold(y_va, s_va):
    from vt_study import challenge

    return max(np.unique(s_va), key=lambda t: challenge(y_va, (s_va >= t).astype(int))["score"])


def score_ci(y, preds, thresholds, groups, seed=0):
    """Challenge score, mean over draws (each draw at its own validation threshold), with a record-cluster bootstrap."""
    from vt_study import challenge

    preds, thresholds = np.atleast_2d(preds), np.atleast_1d(thresholds)
    stat = lambda t: float(np.mean([challenge(y[t], (p[t] >= th).astype(int))["score"] for p, th in zip(preds, thresholds)]))
    recs = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in recs}
    rng = np.random.default_rng(seed)
    boot = [stat(np.concatenate([idx[g] for g in rng.choice(recs, len(recs))])) for _ in range(2000)]
    return {"point": stat(np.arange(len(y))), "lo": float(np.percentile(boot, 2.5)), "hi": float(np.percentile(boot, 97.5))}


def auroc_ci(y, s, groups, seed=0):
    from common import auroc

    recs = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in recs}
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(2000):
        t = np.concatenate([idx[g] for g in rng.choice(recs, len(recs))])
        if len(set(y[t])) == 2:
            boot.append(auroc(y[t], s[t]))
    return {"point": float(auroc(y, s)), "lo": float(np.percentile(boot, 2.5)), "hi": float(np.percentile(boot, 97.5))}


def reading(ci, target):
    return "higher" if ci["lo"] > target else ("lower" if ci["hi"] < target else "comparable")


def analyze():
    from vt_baselines import DRAWS, budget_subsets
    from vt_study import FULL, KEYS, answers, lr_fit

    p, va, te = pool(), events("val"), events("test")
    y, y_va, y_te, g_te = p.y.to_numpy(), va.y.to_numpy(), te.y.to_numpy(), te.record.to_numpy()
    a8 = answers()
    a0 = {}
    for line in (HERE / "y_calls.jsonl").read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            if r["pop"] == "vtac":
                a0[r["event"]] = [r["p"][k] for k in KEYS]
    A = lambda src, df: np.array([src[e] for e in df.event])
    sets = {"ans8_lr": (A(a8, p), A(a8, va), A(a8, te)), "ans0_lr": (A(a0, p), A(a0, va), A(a0, te))}
    out = {"published": {"PI_challenge_score": {str(k): v for k, v in PI.items()}, "QualityFM_large_auroc": QF_LARGE,
                         "QualityFM_resnet18_auroc": QF_RESNET}}

    # Z-A: label efficiency against PI.
    za = {}
    for name, col in (("DEC0_8shot", (A(a8, va)[:, 0], A(a8, te)[:, 0])), ("DEC0_0shot", (A(a0, va)[:, 0], A(a0, te)[:, 0]))):
        th = best_threshold(y_va, col[0])
        za[name] = {"labels": 8 if "8" in name else 0, **score_ci(y_te, col[1], th, g_te)}
    za["DEC0_8shot"]["vs_PI"] = {str(n): reading(za["DEC0_8shot"], PI[n]) for n in PI}
    za["DEC0_0shot"]["vs_PI"] = {str(n): reading(za["DEC0_0shot"], PI[n]) for n in PI}
    subs = budget_subsets(p.y, (203, 406, 812, 2030))
    runs = PRED / "cnn_runs"
    for n in (203, 406, 812, 2030, FULL):
        draws = range(DRAWS) if n != FULL else [0]
        for name in ("ans8_lr", "ans0_lr", "cnn"):
            pv, pt = [], []
            for d in draws:
                idx = subs[(n, d)]
                if name == "cnn":
                    c = [np.load(runs / f"n{n}_d{d}_s{s}.npz") for s in (0, 1, 2)]
                    pv.append(np.mean([x["val"] for x in c], axis=0))
                    pt.append(np.mean([x["test"] for x in c], axis=0))
                else:
                    tr, vv, tt = sets[name]
                    m = lr_fit(tr[idx], y[idx])
                    pv.append(m.predict_proba(vv)[:, 1])
                    pt.append(m.predict_proba(tt)[:, 1])
            th = [best_threshold(y_va, v) for v in pv]
            r = score_ci(y_te, np.array(pt), th, g_te)
            r["vs_PI_same_fraction"] = reading(r, PI[n])
            za[f"{name}_{n}"] = r
        print(f"Z-A N={n} done", flush=True)
    out["ZA"] = za

    # Z-B: matched inputs against QualityFM.
    zc = {}
    for line in CALLS.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            zc[(r["arm"], r["event"])] = r
    zb = {}
    both = np.array([usable(two_channels(e)[0]) and usable(two_channels(e)[1]) for e in te.event])
    for arm in ("DEC8QF", "DEC0QF"):
        sv = np.array([zc[(arm, e)]["p"]["direct"] for e in va.event])
        st = np.array([zc[(arm, e)]["p"]["direct"] for e in te.event])
        ci = auroc_ci(y_te, st, g_te)
        zb[arm] = {**ci, "vs_QualityFM_large": reading(ci, QF_LARGE),
                   "challenge": score_ci(y_te, st, best_threshold(y_va, sv), g_te),
                   "both_channels_subset": auroc_ci(y_te[both], st[both], g_te[both]),
                   "tokens_per_call": float(np.mean([zc[(arm, e)]["input_tokens"] for e in te.event]))}
    for arch in ("resnet18", "vtnet"):
        f = [np.load(PRED / "z_runs" / f"{arch}_s{s}.npz") for s in (0, 1, 2)]
        st, sv = np.mean([x["test"] for x in f], axis=0), np.mean([x["val"] for x in f], axis=0)
        ci = auroc_ci(y_te, st, g_te)
        zb[arch] = {**ci, "challenge": score_ci(y_te, st, best_threshold(y_va, sv), g_te),
                    "single_seed_auroc": [auroc_ci(y_te, x["test"], g_te)["point"] for x in f]}
    zb["resnet18"]["setup_matched"] = zb["resnet18"]["lo"] <= QF_RESNET <= zb["resnet18"]["hi"]
    zb["n_test_both_channels"] = int(both.sum())
    out["ZB"] = zb
    (HERE / "z_compare.json").write_text(json.dumps(out, indent=2, default=float))

    print("Z-A Challenge score on test (95% CI), against PI's mean at the same label fraction:")
    for k, v in za.items():
        extra = v.get("vs_PI_same_fraction") or v.get("vs_PI")
        print(f"  {k:14s} {v['point']:5.1f} [{v['lo']:5.1f}, {v['hi']:5.1f}]  {extra}")
    print("Z-B test AUROC (95% CI):")
    for k in ("DEC8QF", "DEC0QF", "resnet18", "vtnet"):
        v = zb[k]
        print(f"  {k:9s} {v['point']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}]  challenge {v['challenge']['point']:.1f}  "
              f"{v.get('vs_QualityFM_large', '')} {v.get('setup_matched', '')}")


if __name__ == "__main__":
    {"fetch": fetch, "calls": calls, "analyze": analyze}[sys.argv[1]]()
