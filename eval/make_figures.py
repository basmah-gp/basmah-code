# Draws the evaluation figures for the test set.

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("figures")
OUT.mkdir(parents=True, exist_ok=True)

METHODS = ["keyword", "bm25", "dense-e5", "dense-bge", "hybrid-e5", "hybrid-bge"]
SELECTED = "dense-bge"
LEAK_TYPES = [("EXACT", "EXACT"), ("PARTIAL", "PARTIAL"), ("PARAPHRASE", "PARAPHRASE"),
              ("SUMMARY", "SUMMARY"), ("TRANSLATION_AR_EN", "TRANSLATION AR→EN"),
              ("TRANSLATION_EN_AR", "TRANSLATION EN→AR"), ("OBFUSCATION", "OBFUSCATION")]

INK, MUTED, GRID = "#2B2B2B", "#6B6B6B", "#E6E1DE"
C_P, C_R, C_F = "#C9A9B6", "#8E5873", "#3E1F2E"
SEQ = LinearSegmentedColormap.from_list(
    "plum", ["#FFFFFF", "#EADDE2", "#C9A9B6", "#8E5873", "#3E1F2E"])
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "text.color": INK})


def load(method):
    d = pd.read_csv(DATA / f"decisions_{method}.csv")
    d["flagged"] = d["action"].isin(["WARN", "BLOCK"])
    d["leak"] = d["label"] == "LEAK"
    return d


def confusion(d):
    tp = int((d.leak & d.flagged).sum()); fn = int((d.leak & ~d.flagged).sum())
    fp = int((~d.leak & d.flagged).sum()); tn = int((~d.leak & ~d.flagged).sum())
    return tp, fn, fp, tn


data = {m: load(m) for m in METHODS}

print(f"{'method':<11}{'TP':>4}{'FN':>4}{'FP':>4}{'TN':>4}{'Prec':>7}{'Rec':>7}{'F1':>7}{'Acc':>7}")
scores = {}
for m, d in data.items():
    tp, fn, fp, tn = confusion(d)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn)
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    acc = (tp + tn) / len(d)
    scores[m] = (p, r, f1)
    print(f"{m:<11}{tp:>4}{fn:>4}{fp:>4}{tn:>4}{p:>7.3f}{r:>7.3f}{f1:>7.3f}{acc:>7.3f}")

fig, axes = plt.subplots(2, 3, figsize=(10, 6.6))
for ax, m in zip(axes.flat, METHODS):
    tp, fn, fp, tn = confusion(data[m])
    cm = np.array([[tp, fn], [fp, tn]])
    prop = cm / cm.sum(axis=1, keepdims=True)
    ax.imshow(prop, cmap=SEQ, vmin=0, vmax=1)
    names = [["TP", "FN"], ["FP", "TN"]]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{names[i][j]}\n{cm[i, j]} ({prop[i, j]:.0%})", ha="center", va="center",
                    fontsize=12, fontweight="bold", color="white" if prop[i, j] > .6 else INK)
    ax.set_xticks([0, 1], ["Flagged\n(Warn/Block)", "Not flagged\n(Safe)"], fontsize=8.5)
    ax.set_yticks([0, 1], [f"LEAK\n({tp + fn})", f"SAFE\n({fp + tn})"], fontsize=8.5)
    sel = m == SELECTED
    ax.set_title(m + ("  (selected)" if sel else ""), fontsize=11, fontweight="bold" if sel else "normal")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
fig.supxlabel("System decision"); fig.supylabel("True label")
fig.tight_layout()
fig.savefig(OUT / "fig15_confusion_matrices.png", dpi=200); plt.close(fig)

fig, ax = plt.subplots(figsize=(9, 4.2))
x = np.arange(len(METHODS)); w = 0.26
for k, (name, colour) in enumerate([("Precision", C_P), ("Recall", C_R), ("F1", C_F)]):
    vals = [scores[m][k] for m in METHODS]
    bars = ax.bar(x + (k - 1) * w, vals, w - 0.02, color=colour, label=name)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", fontsize=7.5)
ax.set_xticks(x, METHODS); ax.set_ylim(0, 1.1); ax.set_ylabel("Score on the test set")
ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.12))
fig.tight_layout()
fig.savefig(OUT / "fig16_precision_recall_f1.png", dpi=200); plt.close(fig)

R = np.zeros((len(LEAK_TYPES), len(METHODS))); n = []
for i, (code, _) in enumerate(LEAK_TYPES):
    for j, m in enumerate(METHODS):
        d = data[m]; rows = d[d.ctype == code]
        R[i, j] = rows.flagged.mean()
    n.append(len(data[METHODS[0]].query("ctype == @code")))
fig, ax = plt.subplots(figsize=(9, 4.6))
ax.imshow(R, cmap=SEQ, vmin=0, vmax=1, aspect="auto")
for i in range(R.shape[0]):
    for j in range(R.shape[1]):
        ax.text(j, i, f"{R[i, j]:.2f}", ha="center", va="center", fontsize=9,
                color="white" if R[i, j] > .55 else INK)
ax.set_xticks(range(len(METHODS)), METHODS)
ax.set_yticks(range(len(LEAK_TYPES)), [f"{label} (n={k})" for (_, label), k in zip(LEAK_TYPES, n)])
ax.xaxis.tick_top(); ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
c = METHODS.index(SELECTED)
ax.add_patch(plt.Rectangle((c - 0.5, -0.5), 1, len(LEAK_TYPES), fill=False, ec=INK, lw=1.6))
fig.tight_layout()
fig.savefig(OUT / "fig17_recall_by_type.png", dpi=200); plt.close(fig)

print(f"\nSaved 3 figures in: {OUT.resolve()}")
