#!/usr/bin/env python
# Geometry imprinting: training-free addition of unseen classes from rendered geometry
# Author: Nikzad Motamedi, IMT Nord Europe
"""
make_figures_paper.py

Figures of the manuscript at the final size of the two-column layout (column 3.31 in,
page 6.87 in). Everything is read from the result folders, nothing is typed by hand.

  results_paper/runs/...                 the 60 runs of run_paper.py
  results_ext/tables/*.csv               tables written by run_extended.py
  results_ext/runs/embed/<setting>/...   embed.npz of the canonical splits
  results_ext/figures/atlas_<s>_xy.npy   t-SNE coordinates (computed once by make_figures_ext.py)

Usage
  python make_figures_paper.py --paper results_paper --ext results_ext --out paper_figures
"""
import argparse
import collections
import csv
import glob
import json
import os

import numpy as np
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import make_figures_ext as M

FULL, COL = 6.87, 3.31
S = ["mnist", "emnist", "qd_shapes", "qd_animals"]
LAB = {"mnist": "MNIST", "emnist": "EMNIST letters", "qd_shapes": "QuickDraw shapes", "qd_animals": "QuickDraw animals"}
SHORT = {"mnist": "MNIST", "emnist": "EMNIST", "qd_shapes": "Shapes", "qd_animals": "Animals"}
ABBR = {"glyph_imprint": "GI", "glyph_imprint_mp": "GI-MP", "geo_shift": "GS", "geo_shift_mp": "GS-MP", "geo_ridge": "Ridge",
        "geo_meta": "Meta", "geo_mix": "Mix", "real_1shot": "1-shot", "real_5shot": "5-shot", "real_1shot_mp": "1-shot",
        "real_5shot_mp": "5-shot", "oracle_imprint": "Oracle", "oracle_mp": "Oracle"}
INK, INK2, MUTED, GRID, AXIS = (M.LIGHT[k] for k in ("ink", "ink2", "muted", "grid", "axis"))
HUE = dict(M.HUE, geo_mix="#898781")


def style():
    M.style()
    plt.rcParams.update({
        "font.sans-serif": ["TeX Gyre Heros", "Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 7, "lines.linewidth": 1.4, "lines.markersize": 4.6, "axes.linewidth": 0.7,
        "grid.linewidth": 0.5, "axes.titlepad": 5, "xtick.major.pad": 2.5, "ytick.major.pad": 2.5})


def save(fig, out, name, dpi=400):
    fig.savefig(os.path.join(out, name + ".pdf"), dpi=dpi)
    fig.savefig(os.path.join(out, name + ".png"), dpi=300)
    plt.close(fig)
    print("  " + name)


def load_paper_runs(paper):
    runs = collections.defaultdict(list)
    for s in S:
        for f in sorted(glob.glob(os.path.join(paper, "runs", s, "*", "*", "results.json"))):
            with open(f, encoding="utf-8") as fh:
                r = json.load(fh)
            r["_split"] = ",".join(r["missing"])
            runs[s].append(r)
    return runs


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


# ------------------------------------------------------------------------------------------ gain per split


def fig_gain(runs, out):
    fig, ax = plt.subplots(figsize=(COL, 2.25))
    for i, s in enumerate(S):
        sp = collections.defaultdict(list)
        for r in runs[s]:
            sp[r["_split"]].append(r)
        for ref, off, hollow in (("real_1shot", -0.17, True), ("real_5shot", 0.17, False)):
            g = [100 * (np.mean([q["results"]["glyph_imprint_mp"]["H"] for q in rs]) - np.mean([q["results"][ref]["H"] for q in rs]))
                 for rs in sp.values()]
            x = i + off + np.linspace(-0.07, 0.07, len(g))
            ax.plot(x, sorted(g), "o", ms=4.6, markerfacecolor="white" if hollow else INK, markeredgecolor=INK if hollow else "white",
                    markeredgewidth=1.0 if hollow else 0.7, zorder=3)
            ax.plot([i + off - 0.12, i + off + 0.12], [np.mean(g)] * 2, color=INK2, lw=1.2, zorder=2, solid_capstyle="round")
    ax.axhline(0, color=INK2, lw=0.8, zorder=1)
    ax.set_xticks(range(4))
    ax.set_xticklabels([SHORT[s] for s in S])
    ax.set_ylabel("H of GI-MP minus H of real $k$-shot (points)")
    ax.tick_params(axis="x", length=0)
    handles = [Line2D([], [], ls="", marker="o", ms=4.6, markerfacecolor="white", markeredgecolor=INK, label="against 1 real sample"),
               Line2D([], [], ls="", marker="o", ms=4.6, markerfacecolor=INK, markeredgecolor="white", label="against 5 real samples"),
               Line2D([], [], color=INK2, lw=1.2, label="mean")]
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.54, 1.0), handletextpad=0.4, columnspacing=1.2)
    fig.subplots_adjust(left=0.145, right=0.99, top=0.88, bottom=0.10)
    save(fig, out, "fig_gain")


# ------------------------------------------------------------------------------------------ known classes


def fig_known(ext, out):
    rows = read_csv(os.path.join(ext, "tables", "known_classes.csv"))
    ks = sorted({int(r["n_known"]) for r in rows})
    get = lambda m, col: np.array([float(next(r for r in rows if r["method"] == m and int(r["n_known"]) == k)[col]) for k in ks])
    fig, axs = plt.subplots(1, 2, figsize=(FULL, 2.5), gridspec_kw=dict(width_ratios=[1.12, 1]))
    ax, ends = axs[0], []
    for m, dash in (("real_1shot", (0, (5, 3))), ("real_5shot", (0, (5, 3))), ("oracle_imprint", (0, (1, 2)))):
        mu = get(m, "H_mean")
        ax.plot(ks, mu, color=MUTED, lw=1.0, ls=dash, zorder=2)
        ends.append((mu[-1], ABBR[m]))
    for m in ("glyph_imprint", "geo_shift", "geo_ridge", "geo_meta"):
        mu, sd = get(m, "H_mean"), get(m, "H_std")
        M.line(ax, ks, mu, sd, HUE[m], ABBR[m])
        ends.append((mu[-1], ABBR[m]))
    ax.set_ylabel("harmonic mean H (%)")
    ax.set_title("(a) Geometry-only methods and real-data references")
    ax = axs[1]
    ends2 = []
    for m in ("geo_shift", "geo_ridge", "geo_meta"):
        mu, sd = get(m, "gain_over_imprint_mean"), get(m, "gain_over_imprint_std")
        M.line(ax, ks, mu, sd, HUE[m], ABBR[m])
        ends2.append((mu[-1], ABBR[m]))
    ax.axhline(0, color=HUE["glyph_imprint"], lw=1.4, zorder=1)
    ends2.append((0.0, "GI"))
    ax.set_ylabel("difference in H to GI (points)")
    ax.set_title("(b) Paired difference to geometric imprinting")
    for ax, e in zip(axs, (ends, ends2)):
        ax.set_xticks(ks)
        ax.set_xlabel("number of known classes")
        ax.margins(x=0.04)
    handles = [Line2D([], [], color=HUE[m], marker="o", markeredgecolor="white", label=ABBR[m])
               for m in ("glyph_imprint", "geo_shift", "geo_ridge", "geo_meta")]
    handles += [Line2D([], [], color=MUTED, lw=1.0, ls=(0, (5, 3)), label="real 1-shot and 5-shot"),
                Line2D([], [], color=MUTED, lw=1.0, ls=(0, (1, 2)), label="oracle (all real data)")]
    fig.legend(handles=handles, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.0), handlelength=2.0, columnspacing=1.5)
    fig.subplots_adjust(left=0.062, right=0.945, top=0.80, bottom=0.145, wspace=0.42)
    fig.canvas.draw()
    for ax, e in zip(axs, (ends, ends2)):
        M.end_labels(ax, e, ks[-1], gap=0.068)
    save(fig, out, "fig_known_classes")


# ------------------------------------------------------------------------------------------ fonts


def fig_fonts(ext, out):
    rows = read_csv(os.path.join(ext, "tables", "fonts.csv"))
    fig, axs = plt.subplots(1, 2, figsize=(FULL, 2.5))
    for ax, s in zip(axs, ("emnist", "mnist")):
        rs = [r for r in rows if r["setting"] == s]
        counts = sorted({int(r["n_fonts"]) for r in rs if r["n_fonts"] != "reference"})
        get = lambda m, col: np.array([float(next(r for r in rs if r["method"] == m and r["n_fonts"] == str(n))[col]) for n in counts])
        ends = []
        for m, lab, dash in (("real_1shot_mp", "1 real sample", (0, (5, 3))), ("real_5shot_mp", "5 real samples", (0, (5, 3))),
                             ("oracle_mp", "Oracle", (0, (1, 2)))):
            v = float(next(r for r in rs if r["n_fonts"] == "reference" and r["method"] == m)["H_mean"])
            ax.axhline(v, color=MUTED, lw=1.0, ls=dash, zorder=2)
            ends.append((v, lab))
        multi = s == "emnist"
        series = [("glyph_imprint_mp", "GI-MP" if multi else "GI", False), ("geo_shift_mp", "GS-MP" if multi else "GS", False)]
        if multi:
            series.append(("glyph_imprint", "GI", True))
        for m, lab, single in series:
            mu, sd = get(m, "H_mean"), get(m, "H_std_between_font_draws")
            M.line(ax, counts, mu, sd, HUE[m], lab, dashed=single, hollow=single)
            ends.append((mu[-1], lab))
        ax.set_xscale("log")
        ax.set_xticks(counts)
        ax.set_xticklabels([str(c) for c in counts])
        ax.minorticks_off()
        ax.set_xlabel("number of fonts")
        ax.set_ylabel("harmonic mean H (%)")
        ax.set_title(("(a) " if multi else "(b) ") + LAB[s])
        ax._ends = ends
        ax._last = counts[-1]
    handles = [Line2D([], [], color=HUE["glyph_imprint"], marker="o", markeredgecolor="white", label="GI-MP"),
               Line2D([], [], color=HUE["geo_shift"], marker="o", markeredgecolor="white", label="GS-MP"),
               Line2D([], [], color=HUE["glyph_imprint"], marker="o", markerfacecolor="white", ls=(0, (4, 2)), label="GI (one prototype per class)"),
               Line2D([], [], color=MUTED, lw=1.0, ls=(0, (5, 3)), label="real samples"),
               Line2D([], [], color=MUTED, lw=1.0, ls=(0, (1, 2)), label="oracle")]
    fig.legend(handles=handles, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.0), handlelength=2.0, columnspacing=1.5)
    fig.subplots_adjust(left=0.062, right=0.905, top=0.80, bottom=0.145, wspace=0.50)
    fig.canvas.draw()
    for ax in axs:
        M.end_labels(ax, ax._ends, ax._last, gap=0.068)
    save(fig, out, "fig_fonts")


# ------------------------------------------------------------------------------------------ backbones

ARCH_ROWS = ["glyph_imprint_mp", "geo_shift_mp", "geo_meta", "real_5shot_mp", "oracle_mp"]
ARCH_LAB = {"glyph_imprint_mp": "GI-MP", "geo_shift_mp": "GS-MP", "geo_meta": "Meta", "real_5shot_mp": "Real 5-shot MP", "oracle_mp": "Oracle-MP"}


def fig_backbones(ext, out):
    rows = read_csv(os.path.join(ext, "tables", "backbones.csv"))
    fig, axs = plt.subplots(1, 4, figsize=(FULL, 1.95), sharex=True, sharey=True)
    lo = 100.0
    for ax, s in zip(axs, S):
        for j, m in enumerate(ARCH_ROWS):
            r = next(r for r in rows if r["setting"] == s and r["method"] == m)
            c, v = float(r["cnn_H_mean"]), float(r["resnet18_H_mean"])
            y = len(ARCH_ROWS) - 1 - j
            ax.plot([c, v], [y, y], color=AXIS, lw=2.0, zorder=2, solid_capstyle="round")
            ax.plot(c, y, "o", ms=5.6, markerfacecolor="white", markeredgecolor=INK, markeredgewidth=1.1, zorder=3)
            ax.plot(v, y, "o", ms=5.6, markerfacecolor=INK, markeredgecolor="white", markeredgewidth=0.8, zorder=4)
            lo = min(lo, c, v)
        ax.axhline(1.5, color=GRID, lw=0.7, zorder=1)
        ax.set_title(LAB[s])
        ax.grid(axis="x")
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("H (%)")
        ax.spines["left"].set_visible(False)
    axs[0].set_yticks(range(len(ARCH_ROWS)))
    axs[0].set_yticklabels([ARCH_LAB[m] for m in ARCH_ROWS][::-1])
    axs[0].set_ylim(-0.6, len(ARCH_ROWS) - 0.4)
    x0 = 20 * np.floor((lo - 3) / 20)
    axs[0].set_xlim(x0 - 0.03 * (100 - x0), 100 + 0.04 * (100 - x0))
    axs[0].set_xticks(np.arange(x0, 101, 20))
    handles = [Line2D([], [], ls="", marker="o", ms=5.6, markerfacecolor="white", markeredgecolor=INK, markeredgewidth=1.1, label="six-layer CNN"),
               Line2D([], [], ls="", marker="o", ms=5.6, markerfacecolor=INK, markeredgecolor="white", label="ResNet-18")]
    fig.legend(handles=handles, loc="upper center", ncol=2, bbox_to_anchor=(0.55, 1.01), columnspacing=2.0, handletextpad=0.3)
    fig.subplots_adjust(left=0.125, right=0.985, top=0.78, bottom=0.20, wspace=0.14)
    save(fig, out, "fig_backbones")


# ------------------------------------------------------------------------------------------ fidelity

FID = ["glyph_imprint_mp", "geo_shift_mp", "geo_ridge", "geo_meta", "geo_mix"]


def fidelity_points(runs):
    pts = []
    for s in S:
        for r in runs[s]:
            for m in FID:
                pts.append((s, m, r["results"][m]["cos_to_oracle"], 100 * r["results"][m]["acc_missing"]))
    return pts


def fig_fidelity(runs, out):
    pts = fidelity_points(runs)
    fig, axs = plt.subplots(1, 4, figsize=(FULL, 2.0), sharex=True, sharey=True)
    for ax, s in zip(axs, S):
        for m in FID[::-1]:
            x = [p[2] for p in pts if p[0] == s and p[1] == m]
            y = [p[3] for p in pts if p[0] == s and p[1] == m]
            ax.scatter(x, y, s=13, color=HUE[m], edgecolor="white", linewidth=0.4, zorder=3 if m != "geo_mix" else 2)
        xs = [p[2] for p in pts if p[0] == s]
        ys = [p[3] for p in pts if p[0] == s]
        ax.text(0.05, 0.93, f"r = {np.corrcoef(xs, ys)[0, 1]:.2f}", transform=ax.transAxes, va="top", fontsize=7, color=INK2)
        ax.set_title(LAB[s])
        ax.set_xlabel("cosine to oracle prototype")
        ax.grid(axis="x")
    axs[0].set_ylabel("missing-class accuracy (%)")
    axs[0].set_xlim(0.0, 1.03)
    axs[0].set_ylim(-3, 103)
    axs[0].set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    axs[0].set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
    lab = {"glyph_imprint_mp": "GI-MP", "geo_shift_mp": "GS-MP", "geo_ridge": "Ridge", "geo_meta": "Meta", "geo_mix": "Mix"}
    handles = [Line2D([], [], ls="", marker="o", ms=4.6, markerfacecolor=HUE[m], markeredgecolor="white", label=lab[m]) for m in FID]
    fig.legend(handles=handles, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.01), columnspacing=1.6, handletextpad=0.2)
    fig.subplots_adjust(left=0.062, right=0.99, top=0.79, bottom=0.185, wspace=0.10)
    save(fig, out, "fig_fidelity")


def fig_alignment(runs, out):
    fig, ax = plt.subplots(figsize=(COL, 1.85))
    pix = [[r["linear_pixel"]["cos_pred_vs_true"] for r in runs[s]] for s in S]
    deep = [[r["results"]["glyph_imprint_mp"]["cos_to_oracle"] for r in runs[s]] for s in S]
    w = 0.34
    for i in range(4):
        for vals, off, col in ((pix[i], -w / 2 - 0.02, "#b5b4ac"), (deep[i], w / 2 + 0.02, HUE["glyph_imprint"])):
            mu, sd = float(np.mean(vals)), float(np.std(vals))
            ax.bar(i + off, mu, w, color=col, zorder=3)
            ax.plot([i + off, i + off], [mu - sd, mu + sd], color=INK, lw=0.8, zorder=4)
            ax.text(i + off, mu + sd + 0.03, f"{mu:.2f}", ha="center", va="bottom", fontsize=6.5, color=INK2)
    ax.set_xticks(range(4))
    ax.set_xticklabels([SHORT[s] for s in S])
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 1.12)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylabel("cosine similarity")
    handles = [plt.Rectangle((0, 0), 1, 1, color="#b5b4ac", label="linear classifier on pixels"),
               plt.Rectangle((0, 0), 1, 1, color=HUE["glyph_imprint"], label="frozen deep features")]
    fig.legend(handles=handles, loc="upper center", ncol=2, bbox_to_anchor=(0.55, 1.01), columnspacing=1.5, handlelength=1.0, handleheight=0.8)
    fig.subplots_adjust(left=0.135, right=0.99, top=0.86, bottom=0.115)
    save(fig, out, "fig_alignment")


# ------------------------------------------------------------------------------------------ atlas and gallery


def load_embeds(ext):
    emb, xy = {}, {}
    for s in S:
        f = sorted(glob.glob(os.path.join(ext, "runs", "embed", s, "*", "embed.npz")) + glob.glob(os.path.join(ext, "embed", s, "*", "embed.npz")))
        if f:
            emb[s] = M.load_embed(f[-1])
            xy[s] = M.embed_2d(emb[s], os.path.join(ext, "figures", f"atlas_{s}_xy.npy"))
    return emb, xy


def fig_atlas(emb, xy, out):
    fig = plt.figure(figsize=(FULL, FULL * 1.075))
    for i, s in enumerate(S):
        r, c = divmod(i, 2)
        w, h = 0.5, 0.5
        ax = fig.add_axes([c * w + 0.004, 1 - (r + 1) * h + 0.072 * h, w - 0.008, h * 0.875])
        cols = M.draw_atlas(ax, emb[s], xy[s], False, 1500, fs=6.2)
        fig.text(c * w + 0.012, 1 - r * h - 0.027 * h, f"({'abcd'[i]}) {LAB[s]}", fontsize=8, va="center", color=INK)
        M.legend_strip(fig, ax, emb[s], cols, 7)
    save(fig, out, "fig_atlas", dpi=420)


def fig_gallery(emb, out, ncol=8):
    """Two blocks side by side: digits and letters on the left, shapes and animals on the right."""
    blocks = [["mnist", "emnist"], ["qd_shapes", "qd_animals"]]
    cell = 0.305
    n_rows = max(sum(len(emb[s]["row_owner"]) for s in b) + 0.55 * len(b) for b in blocks)
    fig = plt.figure(figsize=(FULL, cell * n_rows * 1.20 + 0.12))
    outer = fig.add_gridspec(1, 2, left=0.004, right=0.996, top=0.985, bottom=0.01, wspace=0.05)
    for bi, block in enumerate(blocks):
        heights, kinds = [], []
        for s in block:
            heights.append(0.55)
            kinds.append(("head", s, None))
            for j in range(len(emb[s]["row_owner"])):
                heights.append(1.0)
                kinds.append(("row", s, j))
        pad = n_rows - sum(heights)
        if pad > 1e-6:
            heights.append(pad)
            kinds.append(("pad", None, None))
        gs = outer[bi].subgridspec(len(heights), ncol + 4, height_ratios=heights, width_ratios=[2.35, 1.0, 0.3] + [1] * ncol + [1.05],
                                   hspace=0.20, wspace=0.08)
        for ri, (kind, s, j) in enumerate(kinds):
            if kind == "pad":
                continue
            E = emb[s]
            if kind == "head":
                ax = fig.add_subplot(gs[ri, :])
                ax.axis("off")
                ax.text(0.0, 0.05, LAB[s], fontsize=8, color=INK, va="bottom")
                continue
            o = int(E["row_owner"][j])
            var = str(E["row_variant"][j])
            ax = fig.add_subplot(gs[ri, 0])
            ax.axis("off")
            ax.text(0.97, 0.5, E["names"][o] if var in ("glyph", "shape", "template") else f"{E['names'][o]} ({var})", ha="right", va="center",
                    fontsize=7, color=INK2)
            ax = fig.add_subplot(gs[ri, 1])
            ax.imshow(1 - E["row_hires"][j], cmap="gray", vmin=0, vmax=1, interpolation="lanczos")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_color(INK)
                sp.set_linewidth(0.8)
            ok = 0
            for q in range(ncol):
                ax = fig.add_subplot(gs[ri, 3 + q])
                ax.imshow(255 - E["top_img"][j, q], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
                ax.set_xticks([])
                ax.set_yticks([])
                good = int(E["top_label"][j, q]) == o
                ok += good
                for sp in ax.spines.values():
                    sp.set_visible(True)
                    sp.set_color(GRID if good else M.CRITICAL)
                    sp.set_linewidth(0.5 if good else 1.3)
            ax = fig.add_subplot(gs[ri, -1])
            ax.axis("off")
            ax.text(0.12, 0.5, f"{ok}/{ncol}", fontsize=7, color=INK, va="center")
    save(fig, out, "fig_gallery", dpi=500)


def overview_tiles(emb, out):
    """Small images used inside the overview diagram (LaTeX/TikZ)."""
    E = emb["emnist"]
    names, lab = E["names"], E["label"]
    rs = np.random.RandomState(3)

    def strip(classes, per, name, scale=3):
        tiles = []
        for c in classes:
            idx = np.where(lab == names.index(c))[0]
            for i in rs.choice(idx, per, replace=False):
                tiles.append(255 - E["img"][i])
        im = np.concatenate(tiles, 1)
        Image.fromarray(im).resize((im.shape[1] * scale, im.shape[0] * scale), Image.NEAREST).save(os.path.join(out, name))

    strip(["B", "C", "E", "F", "G", "H"], 1, "tile_known.png")
    strip(["A", "D", "J", "M"], 2, "tile_test.png")
    for j, (o, v) in enumerate(zip(E["row_owner"], E["row_variant"])):
        g = (255 * (1 - E["row_hires"][j])).astype(np.uint8)
        Image.fromarray(g).save(os.path.join(out, f"tile_geo_{names[int(o)]}_{v}.png"))
    print("  overview tiles")


# ------------------------------------------------------------------------------------------ main


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--paper", default="results_paper")
    p.add_argument("--ext", default="results_ext")
    p.add_argument("--out", default="paper_figures")
    p.add_argument("--only", default="")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    style()
    runs = load_paper_runs(a.paper)
    todo = a.only.split(",") if a.only else ["gain", "known", "fonts", "backbones", "fidelity", "alignment", "gallery", "atlas", "tiles"]
    print("runs:", {s: len(runs[s]) for s in S})
    if "gain" in todo:
        fig_gain(runs, a.out)
    if "known" in todo:
        fig_known(a.ext, a.out)
    if "fonts" in todo:
        fig_fonts(a.ext, a.out)
    if "backbones" in todo:
        fig_backbones(a.ext, a.out)
    if "fidelity" in todo:
        fig_fidelity(runs, a.out)
    if "alignment" in todo:
        fig_alignment(runs, a.out)
    if {"gallery", "atlas", "tiles"} & set(todo):
        emb, xy = load_embeds(a.ext)
        if "gallery" in todo:
            fig_gallery(emb, a.out)
        if "tiles" in todo:
            overview_tiles(emb, a.out)
        if "atlas" in todo:
            fig_atlas(emb, xy, a.out)


if __name__ == "__main__":
    main()
