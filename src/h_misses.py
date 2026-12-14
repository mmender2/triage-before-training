"""H: what the 8-shot decision model misses at its safety operating point (VTaC test). No API calls.
Design frozen in ANALYSIS_PLAN.md (addendum H). Writes results/h_misses.json and paper/figures/fig4_errors.png.
"""

from __future__ import annotations

import base64
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, mannwhitneyu

HERE = Path(__file__).resolve().parents[1] / "results"
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from vt_baselines import FEATURES, VT, channels, dsp_features, events, usable

QS = {"q00": "run of 5+ wide QRS", "q03": "ECG dominated by noise", "q11": "pulses continue regularly", "q06": "QRS narrow throughout"}


def main() -> None:
    te = events("test")
    w = {json.loads(l)["event"]: json.loads(l)["p"] for l in (HERE / "vt_calls.jsonl").read_text().splitlines() if l.strip()}
    th = json.loads((HERE / "vt_study.json").read_text())["secondary"]["operating_points"]["DEC0"]["threshold_val_tpr95"]
    ann = pd.read_csv(VT / "event_label_per_annotator.csv")
    adjudicated = set(ann[ann.is_adjudication.astype(str).str.upper() == "TRUE"].event)
    rows = []
    for e, y in zip(te.event, te.y):
        _, pleth, abp = channels(e)
        f = dsp_features(e)
        rows.append({"event": e, "y": y, "score": w[e]["direct"], "adjudicated": e in adjudicated, "pleth": usable(pleth),
                     "abp": usable(abp), **{k: w[e][k] for k in QS},
                     "fast5": f[FEATURES.index("ecg1_fast5")], "qrs_ms": f[FEATURES.index("ecg1_qrs_ms")]})
    d = pd.DataFrame(rows)
    true = d[d.y == 1]
    missed, caught = true[true.score < th], true[true.score >= th]
    out = {"threshold": float(th), "n_true": len(true), "n_missed": len(missed), "n_caught": len(caught), "compare": {}}
    for k in ("adjudicated", "pleth", "abp"):
        a, b = int(missed[k].sum()), int(caught[k].sum())
        p = fisher_exact([[a, len(missed) - a], [b, len(caught) - b]])[1]
        out["compare"][k] = {"missed_share": a / max(len(missed), 1), "caught_share": b / len(caught), "fisher_p": float(p)}
    for k in list(QS) + ["fast5", "qrs_ms"]:
        m, c = missed[k].dropna(), caught[k].dropna()
        p = mannwhitneyu(m, c).pvalue if len(m) and len(c) else float("nan")
        out["compare"][QS.get(k, k)] = {"missed_median": float(m.median()), "caught_median": float(c.median()), "mannwhitney_p": float(p)}
    worst_missed = missed.nsmallest(4, "score")
    worst_false = d[d.y == 0].nlargest(4, "score")
    out["figure_missed"] = worst_missed[["event", "score"] + list(QS)].to_dict("records")
    out["figure_false_kept"] = worst_false[["event", "score"] + list(QS)].to_dict("records")
    (HERE / "h_misses.json").write_text(json.dumps(out, indent=2, default=float))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from vt_render import render

    shots = [(r.event, f"Missed true VT  (score {r.score:.2f})") for r in worst_missed.itertuples()] + \
            [(r.event, f"False alarm kept  (score {r.score:.2f})") for r in worst_false.itertuples()]
    imgs = [plt.imread(io.BytesIO(base64.b64decode(render(e))), format="png") for e, _ in shots]
    nrow = (len(imgs) + 1) // 2
    fig, axes = plt.subplots(nrow, 2, figsize=(13, 3.3 * nrow), squeeze=False)
    for ax in axes.ravel():
        ax.set_axis_off()
    for k, (img, (_, title)) in enumerate(zip(imgs, shots)):
        ax = axes[k // 2, k % 2]
        ax.imshow(img)
        ax.set_title(f"{'ABCDEFGH'[k]}  {title}", loc="left", fontsize=9, fontweight="bold")
    fig.tight_layout()
    fig.savefig(ROOT / "paper" / "figures" / "fig4_errors.png", dpi=170, facecolor="white")
    print(f"threshold {th:.3f}: {len(missed)} of {len(true)} true alarms missed")
    for k, v in out["compare"].items():
        print(f"  {k:28s} {v}")


if __name__ == "__main__":
    main()
