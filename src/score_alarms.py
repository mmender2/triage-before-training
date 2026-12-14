"""Score your own VT alarms with the student CNN from the paper (trained only on decision-model labels from VTaC).

No API key and no internet needed: everything runs locally on CPU, and no data leaves your machine.

Input: a folder of .npz files, one per alarm, each holding
  x      float array, shape (samples, channels), physical units, covering at least the 10 s before alarm onset
         (if longer, the last 10 s are used; the alarm fires at the end of the array)
  names  channel names, e.g. ["II", "V", "PLETH", "ABP"]; ECG leads by name (II, V, I, III, aVR, aVL, aVF, MCL, V1-V6),
         the pulse oximeter as PLETH (or SpO2, PPG), arterial pressure as ABP (or ART, IBP); missing channels are fine
  fs     sampling rate in Hz (resampled to 250 Hz)
Optional: a labels CSV with columns alarm_id,label (1 = true VT alarm, 0 = false), alarm_id = file name without .npz.

Output: scores.csv (alarm_id, score, and the two frozen operating-point decisions) and, with labels, summary.json
(AUROC; sensitivity, specificity, and the share of false alarms suppressed at each operating point).

The operating points were frozen on VTaC validation (results/student_thresholds.json); nothing is tuned on your data.

  python src/score_alarms.py --alarms DIR [--labels labels.csv] [--out OUTDIR]
  python src/score_alarms.py --make-thresholds      # maintainers only: needs data/vtac
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vt_baselines import ECG_PREF, FS, N, PRED, SOS_ECG, SOS_PULSE, filt, usable

THRESHOLDS = ROOT / "results" / "student_thresholds.json"
PULSE = {"PLETH": "PLETH", "SPO2": "PLETH", "PPG": "PLETH", "ABP": "ABP", "ART": "ABP", "IBP": "ABP"}
NON_ECG = {"PLETH", "ABP", "RESP", "CVP", "PAP", "ICP"}


def to_input(x, names, fs):
    """The paper's CNN input (vt_baselines.cnn_input) from raw arrays: two ECG leads, PLETH, ABP; 10 s at 250 Hz."""
    from scipy.signal import resample_poly

    x = np.asarray(x, dtype=np.float64)
    names = [PULSE.get(str(n).upper(), str(n)) for n in names]
    if fs != FS:
        r = Fraction(FS, int(round(fs))).limit_denominator(1000)
        x = np.stack([resample_poly(np.nan_to_num(x[:, j], nan=np.nanmedian(x[:, j]) if np.isfinite(x[:, j]).any() else 0.0),
                                    r.numerator, r.denominator) for j in range(x.shape[1])], axis=1)
    if len(x) < N:
        raise ValueError(f"need at least 10 s before onset, got {len(x) / FS:.1f} s")
    x = x[-N:].astype(np.float32)
    ecg = sorted([j for j, n in enumerate(names) if n not in NON_ECG],
                 key=lambda j: ECG_PREF.index(names[j]) if names[j] in ECG_PREF else 99)
    get = lambda n: x[:, names.index(n)] if n in names else None
    rows = []
    for sig, sos in ((x[:, ecg[0]] if len(ecg) > 0 else None, SOS_ECG), (x[:, ecg[1]] if len(ecg) > 1 else None, SOS_ECG),
                     (get("PLETH"), SOS_PULSE), (get("ABP"), SOS_PULSE)):
        if not usable(sig):
            rows.append(np.zeros(N, np.float32))
            continue
        y = filt(sig, sos)
        y = (y - np.nanmean(y)) / (np.nanstd(y) + 1e-6)
        rows.append(np.nan_to_num(y).astype(np.float32))
    return np.stack(rows)


def load_students():
    import torch
    from vt_cnn import VTNet

    models = []
    for s in (0, 1, 2):
        m = VTNet(4)
        m.load_state_dict(torch.load(PRED / "r_runs" / f"T8_s{s}.pt", map_location="cpu"))
        models.append(m.eval())
    return models


def score(models, x):
    from vt_cnn import predict_vtnet

    return np.mean([predict_vtnet(m, x) for m in models], axis=0)


def rates(y, keep):
    tp, fn = int(((keep == 1) & (y == 1)).sum()), int(((keep == 0) & (y == 1)).sum())
    tn, fp = int(((keep == 0) & (y == 0)).sum()), int(((keep == 1) & (y == 0)).sum())
    return {"sensitivity": tp / max(tp + fn, 1), "specificity_false_alarms_suppressed": tn / max(tn + fp, 1),
            "challenge_score": 100 * (tp + tn) / max(tp + tn + fp + 5 * fn, 1), "true_alarms_missed": fn}


def make_thresholds():
    """Freeze the student's operating points on VTaC validation (W's rules), and report them on VTaC test (exploratory)."""
    from vt_baselines import events
    from vt_study import challenge

    va, te = events("val"), events("test")
    runs = [np.load(PRED / "r_runs" / f"T8_s{s}.npz") for s in (0, 1, 2)]
    sv, st = np.mean([r["val"] for r in runs], axis=0), np.mean([r["test"] for r in runs], axis=0)
    cands = np.unique(sv)
    t_score = float(max(cands, key=lambda t: challenge(va.y.to_numpy(), (sv >= t).astype(int))["score"]))
    t_95 = float(max(t for t in cands if challenge(va.y.to_numpy(), (sv >= t).astype(int))["tpr"] >= 0.95))
    yt = te.y.to_numpy()
    out = {"note": "Student CNN (8-shot teacher) operating points, chosen on VTaC validation. The VTaC test results are exploratory.",
           "threshold_max_challenge_score": t_score, "threshold_val_sensitivity_95": t_95,
           "vtac_test_at_max_challenge_score": rates(yt, (st >= t_score).astype(int)),
           "vtac_test_at_val_sensitivity_95": rates(yt, (st >= t_95).astype(int))}
    THRESHOLDS.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--alarms", type=Path, help="folder of .npz alarm files")
    ap.add_argument("--labels", type=Path, help="optional CSV with alarm_id,label")
    ap.add_argument("--out", type=Path, default=Path("vt_scores"), help="output folder (default ./vt_scores)")
    ap.add_argument("--make-thresholds", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.make_thresholds:
        return make_thresholds()
    if not a.alarms:
        ap.error("--alarms is required")
    th = json.loads(THRESHOLDS.read_text())
    files = sorted(a.alarms.glob("*.npz"))
    if not files:
        sys.exit(f"no .npz files in {a.alarms}")
    ids, xs, skipped = [], [], []
    for f in files:
        z = np.load(f, allow_pickle=False)
        try:
            xs.append(to_input(z["x"], [str(n) for n in z["names"]], float(z["fs"])))
            ids.append(f.stem)
        except (ValueError, KeyError) as e:
            skipped.append((f.stem, str(e)))
    s = score(load_students(), np.stack(xs))
    a.out.mkdir(parents=True, exist_ok=True)
    keep_score = (s >= th["threshold_max_challenge_score"]).astype(int)
    keep_95 = (s >= th["threshold_val_sensitivity_95"]).astype(int)
    with (a.out / "scores.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["alarm_id", "score", "keep_at_max_challenge_score", "keep_at_val_sensitivity_95"])
        w.writerows(zip(ids, np.round(s, 6), keep_score, keep_95))
    summary = {"n_scored": len(ids), "n_skipped": len(skipped), "skipped": skipped[:20]}
    if a.labels:
        lab = {r["alarm_id"]: int(r["label"]) for r in csv.DictReader(a.labels.open())}
        m = np.array([i in lab for i in ids])
        y = np.array([lab[i] for i in np.array(ids)[m]])
        from sklearn.metrics import roc_auc_score

        summary.update({"n_labeled": int(m.sum()), "n_true": int(y.sum()), "auroc": float(roc_auc_score(y, s[m])),
                        "at_max_challenge_score": rates(y, keep_score[m]), "at_val_sensitivity_95": rates(y, keep_95[m])})
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
