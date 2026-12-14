"""Figures for paper/paper.tex from saved results. No API calls.

fig1_examples.png: one true and one false training alarm, exactly as the models see them (needs data/vtac).
fig2_pipeline.png: the labeling pipeline.
fig3_scaling.png: test AUROC against expert labels fitted, including CNNs pre-trained on decision-model labels.
fig4_errors.png is written by src/h_misses.py.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "figures"
BLUE, ORANGE, AQUA, REF, INK = "#2a78d6", "#eb6834", "#1baf7a", "#6b6b6b", "#2b2b2b"


def examples() -> None:
    import base64
    import io

    from vt_render import render

    shots = (("02af26_3585", "A  True VT alarm"), ("009907_0708", "B  False alarm"))
    imgs = [plt.imread(io.BytesIO(base64.b64decode(render(e))), format="png") for e, _ in shots]
    fig, axes = plt.subplots(2, 1, figsize=(9.6, 9.6 * sum(i.shape[0] / i.shape[1] for i in imgs) + 0.6),
                             gridspec_kw={"height_ratios": [i.shape[0] for i in imgs]})
    for ax, img, (_, title) in zip(axes, imgs, shots):
        ax.imshow(img)
        ax.set_axis_off()
        ax.set_title(title, loc="left", fontweight="bold", fontsize=10)
    fig.tight_layout(h_pad=0.6)
    fig.savefig(OUT / "fig1_examples.png", dpi=200, facecolor="white")
    print("wrote", OUT / "fig1_examples.png")


def main() -> None:
    r = json.loads((ROOT / "results" / "vt_study.json").read_text())["auroc_test"]
    ns = [50, 100, 250, 1000, 4052]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for key, label, col, mk, ls in (("cnn", "CNN", REF, "D", "-"),
                                    ("ans_lr", "Decision model + logistic regression", BLUE, "o", "-"),
                                    ("dsp_xgb", "Signal features (XGBoost)", ORANGE, "s", "--")):
        ax.plot(ns, [r[f"{key}_{n}"] for n in ns], color=col, ls=ls, lw=2, marker=mk, ms=7, mec="white", mew=1, label=label)
    ax.axhline(r["DEC0"], color=AQUA, lw=2, ls=(0, (4, 2)), label="Decision model, 8-shot (nothing fitted)")
    y0 = json.loads((ROOT / "results" / "y_zeroshot.json").read_text())["auroc"]["test_0shot"]
    ax.axhline(y0, color=AQUA, lw=1.6, ls=(0, (1, 1.5)), label="Decision model, 0-shot (nothing fitted)")
    ax.set_xscale("log")
    ax.set_xticks(ns)
    ax.set_xticklabels(["50", "100", "250", "1,000", "4,052"])
    ax.set_ylim(0.6, 1.0)
    ax.set_xlabel("Expert-labeled alarms used for fitting")
    ax.set_ylabel("Test AUROC, true vs false VT alarm")
    ax.set_title("VTaC: 482 held-out ICU alarms", loc="left", fontweight="bold", fontsize=10)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(True, axis="y", color="#B0B0B0", alpha=0.25, lw=0.6)
    ax.legend(frameon=False, loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(OUT / "fig12_vtac_scaling.png", dpi=200, facecolor="white")
    print("wrote", OUT / "fig12_vtac_scaling.png")


def pipeline() -> None:
    from matplotlib.patches import FancyBboxPatch

    fig, ax = plt.subplots(figsize=(10.5, 2.3))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 2.3)
    ax.set_axis_off()
    boxes = [(0.1, "8 expert-labeled\nexample alarms", REF), (2.25, "Vision model labels\nevery alarm\n(~$1 per 1,000)", BLUE),
             (4.4, "Small CNN trained\non those labels", AQUA), (6.55, "+ a few hundred\nexpert labels\n(optional fine-tune)", ORANGE),
             (8.7, "On-device filter\nat the bedside", INK)]
    for x, text, col in boxes:
        ax.add_patch(FancyBboxPatch((x, 0.55), 1.7, 1.2, boxstyle="round,pad=0.05", fc="white", ec=col, lw=2))
        ax.text(x + 0.85, 1.15, text, ha="center", va="center", fontsize=8.5, color=INK)
    for x in (1.85, 4.0, 6.15, 8.3):
        ax.annotate("", xy=(x + 0.35, 1.15), xytext=(x, 1.15), arrowprops=dict(arrowstyle="->", color=INK, lw=1.4))
    ax.text(5.25, 0.2, "Beyond the 8 examples, no expert labels are needed to train the bedside model; the vision model never runs at the bedside.",
            ha="center", fontsize=8, color=REF, style="italic")
    fig.tight_layout()
    fig.savefig(OUT / "fig2_pipeline.png", dpi=200, facecolor="white")
    print("wrote", OUT / "fig2_pipeline.png")


def scaling_v6() -> None:
    w = json.loads((ROOT / "results" / "vt_study.json").read_text())["auroc_test"]
    r = json.loads((ROOT / "results" / "r_distill.json").read_text())
    y0 = json.loads((ROOT / "results" / "y_zeroshot.json").read_text())["auroc"]["test_0shot"]
    hyd = json.loads((ROOT / "results" / "s_models.json").read_text())["models"]["gemini-4-hydrogen|0shot"]["point"]
    ns = [50, 100, 250, 1000, 4052]
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    ax.plot(ns, [w[f"cnn_{n}"] for n in ns], color=REF, lw=2, marker="D", ms=7, mec="white", mew=1, label="CNN on expert labels")
    ax.plot([8, 100, 250], [r["auroc_test"]["student_T8"]["point"], r["secondary"]["finetuned_100"]["auroc"], r["secondary"]["finetuned_250"]["auroc"]],
            color=AQUA, lw=2.4, marker="o", ms=8, mec="white", mew=1, label="CNN pre-trained on decision-model labels")
    ax.plot(ns, [w[f"ans_lr_{n}"] for n in ns], color=BLUE, lw=1.6, marker="o", ms=5, alpha=0.8, label="Decision model + logistic regression")
    ax.plot(ns, [w[f"dsp_xgb_{n}"] for n in ns], color=ORANGE, lw=1.6, ls="--", marker="s", ms=5, label="Signal features (XGBoost)")
    ax.axhline(w["DEC0"], color=BLUE, lw=1.4, ls=(0, (4, 2)), label="Decision model alone, 8-shot")
    ax.axhline(y0, color=BLUE, lw=1.2, ls=(0, (1, 1.5)), label="Decision model alone, 0-shot")
    ax.axhline(hyd, color=INK, lw=1.0, ls=(0, (6, 3)), alpha=0.6, label="Frontier model alone (Hydrogen), 0-shot")
    ax.set_xscale("log")
    ax.set_xticks([8] + ns)
    ax.set_xticklabels(["8", "50", "100", "250", "1,000", "4,052"])
    ax.set_ylim(0.6, 1.0)
    ax.set_xlabel("Expert-labeled alarms used for fitting (8 = the decision model's prompt examples only)")
    ax.set_ylabel("Test AUROC, true vs false VT alarm")
    ax.set_title("VTaC: 482 held-out ICU alarms", loc="left", fontweight="bold", fontsize=10)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(True, axis="y", color="#B0B0B0", alpha=0.25, lw=0.6)
    ax.legend(frameon=False, loc="lower right", fontsize=7.8)
    fig.tight_layout()
    fig.savefig(OUT / "fig3_scaling.png", dpi=200, facecolor="white")
    print("wrote", OUT / "fig3_scaling.png")


if __name__ == "__main__":
    examples()
    pipeline()
    scaling_v6()
