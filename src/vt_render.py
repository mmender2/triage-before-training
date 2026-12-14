"""Render a VTaC alarm window as one image: every recorded channel stacked, over the 10 s before alarm onset.

ECG leads are band-passed 0.5-40 Hz for display; PLETH and ABP are drawn raw. Each panel is scaled to its own
0.5-99.5 percentile range with padding, so a saturating artifact runs off the panel edge. The grid has a line every
0.2 s and a labeled tick every second. The real-time setting uses no data after onset.
"""

from __future__ import annotations

import base64
import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, sosfiltfilt

ROOT = Path(__file__).resolve().parents[1]
WIN = ROOT / "data" / "vtac" / "windows"
FS = 250
PRE = 2_500  # samples before onset in the stored window
ORDER = ("II", "I", "III", "V", "aVR", "aVL", "aVF", "MCL", "PLETH", "ABP")
LABEL = {"PLETH": "PLETH\n(pulse ox)", "ABP": "ABP\n(arterial)"}
ECG_SOS = butter(2, [0.5, 40], btype="band", fs=FS, output="sos")


def load(event):
    z = np.load(WIN / f"{event}.npz")
    return z["x"], [str(n) for n in z["names"]], [str(u) for u in z["units"]]


def is_ecg(name):
    return name not in ("PLETH", "ABP", "RESP", "CVP", "PAP", "ICP")


def display(x, name):
    y = x.astype(np.float64)
    ok = np.isfinite(y)
    if is_ecg(name) and ok.sum() > 50:
        filled = np.where(ok, y, np.nanmedian(y) if ok.any() else 0.0)
        y = np.where(ok, sosfiltfilt(ECG_SOS, filled), np.nan)
    return y


def render(event, seconds=10.0, width=12.0, row=1.15, dpi=100):
    x, names, _ = load(event)
    keep = sorted(range(len(names)), key=lambda j: ORDER.index(names[j]) if names[j] in ORDER else 99)
    t0 = PRE - int(seconds * FS)
    t = (np.arange(t0, PRE) - PRE) / FS
    fig, axes = plt.subplots(len(keep), 1, figsize=(width, row * len(keep)), sharex=True, squeeze=False)
    for ax, j in zip(axes[:, 0], keep):
        y = display(x[:, j], names[j])[t0:PRE]
        ax.plot(t, y, color="black", lw=0.7)
        finite = y[np.isfinite(y)]
        if finite.size:
            lo, hi = np.percentile(finite, [0.5, 99.5])
            pad = 0.15 * (hi - lo if hi > lo else 1.0)
            ax.set_ylim(lo - pad, hi + pad)
        else:
            ax.text(0.5, 0.5, "no signal", transform=ax.transAxes, ha="center", va="center", color="#888888")
        ax.set_xticks(np.arange(-seconds, 0.01, 1.0))
        ax.set_xticks(np.arange(-seconds, 0.01, 0.2), minor=True)
        ax.grid(True, which="major", axis="x", color="#e08080", lw=0.6, alpha=0.6)
        ax.grid(True, which="minor", axis="x", color="#f0c0c0", lw=0.4, alpha=0.5)
        ax.set_yticks([])
        ax.set_ylabel(LABEL.get(names[j], f"ECG {names[j]}" if is_ecg(names[j]) else names[j]), rotation=0, ha="right", va="center", fontsize=9)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[-1, 0].set_xlabel("seconds before alarm onset", fontsize=9)
    axes[-1, 0].set_xlim(-seconds, 0)
    fig.tight_layout(h_pad=0.2)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor="white")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()
