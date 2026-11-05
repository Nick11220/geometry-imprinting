#!/usr/bin/env python
# Geometry imprinting: training-free addition of unseen classes from rendered geometry
# Author: Nikzad Motamedi, IMT Nord Europe
"""Builds the paper figures and the numbers quoted in the text from results_paper/runs."""
import json, glob, sys, os, collections
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import pearsonr

src = sys.argv[1]; out = sys.argv[2]
R = []
for f in glob.glob(os.path.join(src, "runs", "*", "*", "*", "results.json")):
    r = json.load(open(f)); r["setting"] = f.replace("\\", "/").split("/")[-4]; R.append(r)
S = ["mnist", "emnist", "qd_shapes", "qd_animals"]
LAB = {"mnist": "MNIST", "emnist": "EMNIST letters", "qd_shapes": "QuickDraw shapes", "qd_animals": "QuickDraw animals"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})

def vals(s, m, k="H"):
    return np.array([r["results"][m][k] for r in R if r["setting"] == s and m in r["results"]])

# ---------------- Fig. main: H per setting
meth = [("glyph_imprint", "GI", "#9ecae1", None), ("glyph_imprint_mp", "GI-MP", "#3182bd", None),
        ("geo_shift_mp", "GS-MP", "#08519c", None), ("real_1shot", "Real 1-shot", "#fdae6b", "//"),
        ("real_5shot", "Real 5-shot", "#e6550d", "//"), ("oracle_mp", "Oracle-MP", "#636363", "xx")]
fig, ax = plt.subplots(figsize=(7.2, 2.7))
w = 0.8 / len(meth)
for j, (m, lab, col, hat) in enumerate(meth):
    mu = [vals(s, m).mean() for s in S]; sd = [vals(s, m).std() for s in S]
    ax.bar(np.arange(4) + (j - len(meth) / 2 + 0.5) * w, mu, w * 0.95, yerr=sd, capsize=1.5, color=col, hatch=hat,
           edgecolor="white", linewidth=0.4, label=lab, error_kw=dict(lw=0.7))
ax.set_xticks(range(4)); ax.set_xticklabels([LAB[s] for s in S]); ax.set_ylim(0.4, 1.0); ax.set_ylabel("harmonic mean H")
ax.grid(axis="y", alpha=0.3); ax.legend(ncol=6, fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.16))
fig.tight_layout(); fig.savefig(os.path.join(out, "fig_main.pdf")); plt.close(fig)

# ---------------- Fig. splits: geometry vs real k-shot, one point per split (mean over seeds)
d = collections.defaultdict(list)
for r in R: d[(r["setting"], ",".join(r["missing"]))].append(r)
mk = {"mnist": "o", "emnist": "s", "qd_shapes": "^", "qd_animals": "D"}
cl = {"mnist": "#1b9e77", "emnist": "#d95f02", "qd_shapes": "#7570b3", "qd_animals": "#e7298a"}
fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.1))
wins = {}
for ax, ref in zip(axs, ["real_1shot", "real_5shot"]):
    for (s, sp), rs in d.items():
        x = np.mean([q["results"][ref]["H"] for q in rs]); y = np.mean([q["results"]["glyph_imprint_mp"]["H"] for q in rs])
        ax.scatter(x, y, marker=mk[s], color=cl[s], s=28, label=LAB[s], edgecolor="k", linewidth=0.3)
        wins.setdefault((s, ref), []).append(y > x)
    ax.plot([0.45, 1], [0.45, 1], "k--", lw=0.7); ax.set_xlim(0.45, 1); ax.set_ylim(0.45, 1)
    ax.set_xlabel(f"H, imprinting from {ref[5]} real sample" + ("s" if ref[5] != "1" else "") + " per class")
    ax.grid(alpha=0.3)
axs[0].set_ylabel("H, geometry only (GI-MP)")
h, l = axs[0].get_legend_handles_labels(); u = dict(zip(l, h))
axs[1].legend(u.values(), u.keys(), fontsize=7.5, frameon=False, loc="lower right")
fig.tight_layout(); fig.savefig(os.path.join(out, "fig_splits.pdf")); plt.close(fig)

# ---------------- Fig. fidelity: cos(predicted, oracle) vs missing accuracy, one point per run
fig, ax = plt.subplots(figsize=(3.5, 3.0))
xs, ys = [], []
for s in S:
    x = vals(s, "geo_shift_mp", "cos_to_oracle"); y = vals(s, "geo_shift_mp", "acc_missing")
    ax.scatter(x, y, marker=mk[s], color=cl[s], s=18, label=LAB[s], edgecolor="k", linewidth=0.3); xs += list(x); ys += list(y)
rr = pearsonr(xs, ys)[0]
ax.set_xlabel("cosine between predicted and oracle weight"); ax.set_ylabel("accuracy on missing classes")
ax.grid(alpha=0.3); ax.legend(fontsize=7, frameon=False, loc="upper left"); ax.text(0.97, 0.05, f"r = {rr:.2f}", transform=ax.transAxes, ha="right")
fig.tight_layout(); fig.savefig(os.path.join(out, "fig_fidelity.pdf")); plt.close(fig)

# ---------------- Fig. alignment: pixel space vs deep feature space
fig, ax = plt.subplots(figsize=(3.5, 2.6))
pix = [np.mean([r["linear_pixel"]["cos_pred_vs_true"] for r in R if r["setting"] == s]) for s in S]
deep = [vals(s, "glyph_imprint_mp", "cos_to_oracle").mean() for s in S]
pixs = [np.std([r["linear_pixel"]["cos_pred_vs_true"] for r in R if r["setting"] == s]) for s in S]
deeps = [vals(s, "glyph_imprint_mp", "cos_to_oracle").std() for s in S]
ax.bar(np.arange(4) - 0.18, pix, 0.36, yerr=pixs, capsize=2, color="#bdbdbd", label="linear model on pixels")
ax.bar(np.arange(4) + 0.18, deep, 0.36, yerr=deeps, capsize=2, color="#3182bd", label="frozen deep features")
ax.set_xticks(range(4)); ax.set_xticklabels(["MNIST", "EMNIST", "QD shapes", "QD animals"], fontsize=8)
ax.set_ylabel("cos(geometry weight, true weight)"); ax.set_ylim(0, 1.05); ax.legend(fontsize=7, frameon=False, loc="upper left"); ax.grid(axis="y", alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(out, "fig_alignment.pdf")); plt.close(fig)

# ---------------- numbers for the text
print("fidelity r =", round(rr, 3), "n =", len(xs))
for k, v in sorted(wins.items()): print("GI-MP beats", k, sum(v), "/", len(v))
for s in S: print(s, "pixel %.3f+-%.3f deep %.3f+-%.3f" % (pix[S.index(s)], pixs[S.index(s)], deep[S.index(s)], deeps[S.index(s)]))
for s in S:
    print(s, "base acc %.4f" % np.mean([r["base_acc"] for r in R if r["setting"] == s]),
          "n_known", len([1 for r in R if r["setting"] == s][:1]) and (len(R[[r["setting"] for r in R].index(s)]["names"]) - len(R[[r["setting"] for r in R].index(s)]["missing"])))
