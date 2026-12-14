"""VTaC baselines that need no model calls: data loading, CNN inputs, and a signal-processing feature set.

Real-time setting: the 10 s before alarm onset. CNN input follows the VTaC benchmark: two ECG leads, PLETH, and ABP
at 250 Hz, each z-normalized per segment, missing channels and samples set to 0. ECG is band-passed 0.5-40 Hz and
the pulsatile channels 0.5-5 Hz before normalization.

Run directly to fit XGBoost on the features (training split) and report validation AUROC. The test split is
not read. The CNN lives in vt_cnn.py: torch and xgboost in one process crash or hang on this machine.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, find_peaks, sosfiltfilt
from scipy.stats import kurtosis

ROOT = Path(__file__).resolve().parents[1]
VT = ROOT / "data" / "vtac"
PRED = ROOT / "results" / "predictions"  # saved network outputs, committed
WIN = VT / "windows"
FS, PRE, N = 250, 2_500, 2_500
ECG_PREF = ("II", "V", "I", "III", "aVR", "aVL", "aVF", "MCL")
SOS_ECG = butter(2, [0.5, 40], btype="band", fs=FS, output="sos")
SOS_QRS = butter(2, [5, 15], btype="band", fs=FS, output="sos")
SOS_PULSE = butter(2, [0.5, 5], btype="band", fs=FS, output="sos")


def events(split=None):
    lab = pd.read_csv(VT / "event_labels.csv")
    df = pd.read_csv(VT / "benchmark_data_split.csv").merge(lab, on=["record", "event"])
    df["y"] = df.decision.astype(str).str.lower().eq("true").astype(int)
    return df if split is None else df[df.split == split].reset_index(drop=True)


def channels(event):
    z = np.load(WIN / f"{event}.npz")
    x, names = z["x"][PRE - N:PRE], [str(n) for n in z["names"]]
    ecg = sorted([j for j, n in enumerate(names) if n not in ("PLETH", "ABP", "RESP", "CVP", "PAP", "ICP")],
                 key=lambda j: ECG_PREF.index(names[j]) if names[j] in ECG_PREF else 99)
    get = lambda n: x[:, names.index(n)] if n in names else None
    return [x[:, j] for j in ecg], get("PLETH"), get("ABP")


def usable(sig):
    return sig is not None and np.isfinite(sig).mean() > 0.5 and np.nanstd(sig) > 1e-6


def filt(sig, sos):
    ok = np.isfinite(sig)
    filled = np.where(ok, sig, np.nanmedian(sig))
    return np.where(ok, sosfiltfilt(sos, filled), np.nan)


def cnn_input(event):
    ecg, pleth, abp = channels(event)
    rows = []
    for sig, sos in ((ecg[0] if len(ecg) > 0 else None, SOS_ECG), (ecg[1] if len(ecg) > 1 else None, SOS_ECG),
                     (pleth, SOS_PULSE), (abp, SOS_PULSE)):
        if not usable(sig):
            rows.append(np.zeros(N, np.float32))
            continue
        y = filt(sig, sos)
        y = (y - np.nanmean(y)) / (np.nanstd(y) + 1e-6)
        rows.append(np.nan_to_num(y).astype(np.float32))
    return np.stack(rows)


def beats(sig, kind):
    if kind == "ecg":
        env = filt(sig, SOS_QRS) ** 2
        dist = int(0.2 * FS)
    else:
        env = filt(sig, SOS_PULSE)
        dist = int(0.3 * FS)
    env = np.nan_to_num(env)
    if env.max() <= 0 and kind == "ecg":
        return env, np.array([], int)
    hi = np.percentile(env, 98)
    peaks, _ = find_peaks(env, distance=dist, height=0.35 * hi if kind == "ecg" else None, prominence=None if kind == "ecg" else 0.3 * np.std(env))
    return env, peaks


def rate_stats(peaks):
    if len(peaks) < 3:
        return [np.nan] * 4
    rr = np.diff(peaks) / FS
    fastest5 = 60 / min(np.mean(rr[i:i + 4]) for i in range(len(rr) - 3)) if len(rr) >= 4 else np.nan
    return [60 / np.median(rr), fastest5, np.std(rr) / np.mean(rr), len(peaks)]


def ecg_feats(sig):
    if not usable(sig):
        return [np.nan] * 10
    ok = np.isfinite(sig)
    raw = np.where(ok, sig, np.nanmedian(sig))
    f = np.fft.rfft(raw - raw.mean())
    freq = np.fft.rfftfreq(len(raw), 1 / FS)
    p = np.abs(f) ** 2
    tot = p.sum() + 1e-12
    env, pk = beats(sig, "ecg")
    width = np.nan
    if len(pk):
        ws = []
        for k in pk:
            half = env[k] / 2
            lo = k
            while lo > 0 and env[lo] > half:
                lo -= 1
            hi = k
            while hi < len(env) - 1 and env[hi] > half:
                hi += 1
            ws.append((hi - lo) / FS * 1000)
        width = float(np.median(ws))
    flat = float(np.mean(np.abs(np.diff(raw)) < 1e-4))
    return [1 - ok.mean(), flat, float(kurtosis(raw)), p[freq > 40].sum() / tot, p[freq < 0.5].sum() / tot, width, *rate_stats(pk)]


def pulse_feats(sig):
    if not usable(sig):
        return [0.0] + [np.nan] * 6
    env, pk = beats(sig, "pulse")
    amp = lambda seg: np.percentile(seg, 95) - np.percentile(seg, 5) if len(seg) else np.nan
    late, early = amp(env[-3 * FS:]), amp(env[: -3 * FS])
    hr, _, cv, n = rate_stats(pk)
    return [1.0, 1 - np.isfinite(sig).mean(), hr, cv, n, late / (early + 1e-9), float(np.nanstd(sig))]


FEATURES = ([f"ecg{i}_{k}" for i in (1, 2) for k in ("nan", "flat", "kurt", "hf", "lf", "qrs_ms", "hr", "fast5", "rr_cv", "beats")]
            + [f"{c}_{k}" for c in ("pleth", "abp") for k in ("present", "nan", "hr", "rr_cv", "beats", "late_amp_ratio", "std")]
            + ["n_ecg", "ecg_lead_corr", "hr_gap_pleth", "hr_gap_abp", "fast5_minus_pleth"])


def dsp_features(event):
    ecg, pleth, abp = channels(event)
    e1 = ecg_feats(ecg[0]) if len(ecg) > 0 else [np.nan] * 10
    e2 = ecg_feats(ecg[1]) if len(ecg) > 1 else [np.nan] * 10
    pl, ab = pulse_feats(pleth), pulse_feats(abp)
    corr = np.nan
    if len(ecg) > 1 and usable(ecg[0]) and usable(ecg[1]):
        a, b = (np.nan_to_num(filt(s, SOS_QRS) ** 2) for s in ecg[:2])
        corr = float(np.corrcoef(a, b)[0, 1])
    ehr = e1[6]
    feats = e1 + e2 + pl + ab
    feats += [len(ecg), corr, abs(ehr - pl[2]) if pl[0] else np.nan, abs(ehr - ab[2]) if ab[0] else np.nan,
              e1[7] - pl[2] if pl[0] else np.nan]
    return np.array(feats, dtype=np.float64)


def main() -> None:
    import xgboost as xgb
    from sklearn.metrics import roc_auc_score

    from common import train_xgb

    tr, va = events("train"), events("val")
    f_tr = np.stack([dsp_features(e) for e in tr.event])
    f_va = np.stack([dsp_features(e) for e in va.event])
    p = np.mean([train_xgb(f_tr, tr.y.to_numpy(), s).predict(xgb.DMatrix(f_va)) for s in (0, 1, 2)], axis=0)
    print(f"DSP features + XGBoost, validation AUROC {roc_auc_score(va.y, p):.3f}", flush=True)


if __name__ == "__main__":
    main()


BUDGETS = (50, 100, 250, 1000)
DRAWS = 5


def pool():
    """Training split minus the 8 calibration alarms (src/vt_calibration.json, from vt_pilot.calibration)."""
    cal = {c["event"] for c in __import__("json").loads((ROOT / "results" / "vt_calibration.json").read_text())["calibration"]}
    tr = events("train")
    return tr[~tr.event.isin(cal)].reset_index(drop=True)


def budget_subsets(y, budgets=BUDGETS):
    """{(N, draw): indices into the pool}. Stratified at the pool's prevalence, nested within each draw (addendum W).
    Addendum Z reuses the same draws with other budgets, so its subsets nest with W's."""
    y = np.asarray(y)
    prev = y.mean()
    out = {(len(y), 0): np.arange(len(y))}
    for d in range(DRAWS):
        rng = np.random.default_rng([20261311, d])
        pos, neg = rng.permutation(np.flatnonzero(y == 1)), rng.permutation(np.flatnonzero(y == 0))
        for n in budgets:
            k = int(round(n * prev))
            out[(n, d)] = np.concatenate([pos[:k], neg[:n - k]])
    return out
