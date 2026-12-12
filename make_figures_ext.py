#!/usr/bin/env python
# Geometry imprinting: training-free addition of unseen classes from rendered geometry
# Author: Nikzad Motamedi, IMT Nord Europe
"""
make_figures_ext.py

Tables and figures of the extended experiments. Reads results_ext/runs (and results_paper/runs
for the first backbone), writes results_ext/tables/*.csv and results_ext/figures/*.png + *.pdf.

  fig_known_classes   harmonic mean H against the number of known classes
  fig_fonts           H against the number of fonts used for the geometry
  fig_backbones       first backbone against ResNet-18
  fig_atlas           map of the feature space: handwritten test samples (grey = known classes,
                      colour = classes never seen) and the rendered geometry written as weights
  cover_<setting>     dark, text-free version of the atlas (cover image)
  fig_gallery         nearest unseen test samples of every geometry prototype

Usage
  python make_figures_ext.py                  # same as: python run_extended.py --figures
  python make_figures_ext.py --no-tsne        # PCA instead of t-SNE (fast preview)
"""
import argparse
import csv
import glob
import json
import os

import numpy as np
from PIL import Image, ImageFilter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Rectangle

# ------------------------------------------------------------------------------------------ style
# colour-blind-safe palette, fixed colour per method in every figure
LIGHT = dict(surface="#ffffff", ink="#0b0b0b", ink2="#52514e", muted="#898781", grid="#e1e0d9", axis="#c3c2b7")
DARK = dict(surface="#07090d", ink="#f0efec", ink2="#c3c2b7", muted="#898781", grid="#2c2c2a", axis="#383835")
HUE = {"glyph_imprint": "#2a78d6", "geo_shift": "#eb6834", "geo_ridge": "#1baf7a", "geo_meta": "#eda100"}
HUE.update({"glyph_imprint_mp": HUE["glyph_imprint"], "geo_shift_mp": HUE["geo_shift"]})
MISSING_LIGHT = ["#2a78d6", "#eda100", "#e87ba4", "#008300"]  # classes never seen (atlas)
MISSING_DARK = ["#3987e5", "#c98500", "#d55181", "#008300"]
CRITICAL = "#d03b3b"
NICE = {"glyph_imprint": "Geometry imprinting", "geo_shift": "Geometry + shift", "geo_ridge": "Ridge map",
        "geo_meta": "Meta-learned map", "geo_mix": "Mix of known weights",
        "glyph_imprint_mp": "Geometry imprinting (MP)", "geo_shift_mp": "Geometry + shift (MP)",
        "real_1shot": "Real 1-shot", "real_5shot": "Real 5-shot", "real_1shot_mp": "Real 1-shot (MP)",
        "real_5shot_mp": "Real 5-shot (MP)", "oracle_imprint": "Oracle", "oracle_mp": "Oracle (MP)"}
LABEL = {"mnist": "MNIST", "emnist": "EMNIST letters", "qd_shapes": "QuickDraw shapes", "qd_animals": "QuickDraw animals",
         "fake": "Synthetic letters", "fake_shapes": "Synthetic shapes"}
ORDER = ["mnist", "emnist", "qd_shapes", "qd_animals", "fake", "fake_shapes"]


def style():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"],
        "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5, "axes.edgecolor": LIGHT["axis"], "axes.linewidth": 0.8, "axes.labelcolor": LIGHT["ink2"],
        "xtick.color": LIGHT["muted"], "ytick.color": LIGHT["muted"], "xtick.labelcolor": LIGHT["ink2"],
        "ytick.labelcolor": LIGHT["ink2"], "text.color": LIGHT["ink"], "axes.titlecolor": LIGHT["ink"],
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
        "grid.color": LIGHT["grid"], "grid.linewidth": 0.6, "axes.axisbelow": True, "xtick.major.size": 3,
        "ytick.major.size": 0, "lines.linewidth": 1.6, "lines.markersize": 5.5, "figure.facecolor": "white",
        "savefig.facecolor": "white", "pdf.fonttype": 42, "ps.fonttype": 42, "axes.titlelocation": "left",
        "axes.titlepad": 6, "legend.frameon": False})


def save(fig, out, name, dpi=300):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=dpi)
    plt.close(fig)
    print(f"  figure {name}")


def rgb(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], np.float32) / 255.0


def load_runs(pattern):
    out = []
    for f in sorted(glob.glob(pattern)):
        with open(f, encoding="utf-8") as fh:
            r = json.load(fh)
        r["_path"] = f
        out.append(r)
    return out


def run_key(r):
    return (",".join(r["missing"]), int(r["args"]["seed"]))


def ms(v):
    v = np.asarray(v, float)
    return (float(v.mean()), float(v.std())) if len(v) else (np.nan, np.nan)


def line(ax, x, mu, sd, color, label, dashed=False, hollow=False, band=True, z=3):
    mu, sd = np.asarray(mu), np.asarray(sd)
    if band:
        ax.fill_between(x, mu - sd, mu + sd, color=color, alpha=0.13, lw=0, zorder=z - 1)
    ax.plot(x, mu, color=color, ls=(0, (4, 2)) if dashed else "-", marker="o", zorder=z, label=label,
            markerfacecolor="white" if hollow else color, markeredgecolor=color if hollow else "white",
            markeredgewidth=1.2 if hollow else 1.0)


def ref_line(ax, x, mu, label, dotted=False):
    ax.plot(x, mu, color=LIGHT["muted"], lw=1.1, ls=(0, (1, 2)) if dotted else (0, (5, 3)), zorder=2, label=label)


def end_labels(ax, items, x, gap=0.062):
    """Direct labels at the right end of the lines, nudged apart. items = [(y, text)]."""
    lo, hi = ax.get_ylim()
    g = gap * (hi - lo)
    items = sorted(items)
    ys = [y for y, _ in items]
    for _ in range(100):
        moved = False
        for i in range(1, len(ys)):
            if ys[i] - ys[i - 1] < g:
                d = (g - (ys[i] - ys[i - 1])) / 2
                ys[i - 1] -= d
                ys[i] += d
                moved = True
        if not moved:
            break
    for (y0, text), y in zip(items, ys):
        ax.annotate(text, xy=(x, y0), xytext=(7, (y - y0) / (hi - lo) * ax.bbox.height * 72 / ax.figure.dpi),
                    textcoords="offset points", va="center", ha="left", fontsize=7, color=LIGHT["ink2"],
                    annotation_clip=False)


# ------------------------------------------------------------------------------------------ 1. known classes


def table_known(runs, out):
    ks = sorted({r["n_known"] for r in runs})
    methods = [m for m in NICE if any(m in r["results"] for r in runs)]
    stat = {}
    with open(os.path.join(out, "tables", "known_classes.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["n_known", "method", "n_runs", "H_mean", "H_std", "known_mean", "missing_mean", "cos_oracle_mean",
                    "gain_over_imprint_mean", "gain_over_imprint_std", "base_acc_mean"])
        for k in ks:
            rk = [r for r in runs if r["n_known"] == k]
            for m in methods:
                rs = [r for r in rk if m in r["results"]]
                if not rs:
                    continue
                ref = "glyph_imprint_mp" if m.endswith("_mp") else "glyph_imprint"
                h = ms([100 * r["results"][m]["H"] for r in rs])
                g = ms([100 * (r["results"][m]["H"] - r["results"][ref]["H"]) for r in rs])
                stat[(k, m)] = dict(H=h, gain=g)
                w.writerow([k, m, len(rs), f"{h[0]:.2f}", f"{h[1]:.2f}",
                            f"{100 * np.mean([r['results'][m]['acc_known'] for r in rs]):.2f}",
                            f"{100 * np.mean([r['results'][m]['acc_missing'] for r in rs]):.2f}",
                            f"{np.mean([r['results'][m].get('cos_to_oracle', np.nan) for r in rs]):.3f}",
                            f"{g[0]:.2f}", f"{g[1]:.2f}", f"{100 * np.mean([r['base_acc'] for r in rs]):.2f}"])
    return ks, stat


def fig_known(runs, out):
    ks, stat = table_known(runs, out)
    if len(ks) < 2:
        print("  fig_known_classes skipped (fewer than 2 values of K)")
        return
    get = lambda m, key: (np.array([stat[(k, m)][key][0] for k in ks]), np.array([stat[(k, m)][key][1] for k in ks]))
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 3.1))
    panels = [("(a) One prototype per class", ["glyph_imprint", "geo_shift", "geo_ridge", "geo_meta"], "H", ["real_5shot", "oracle_imprint"]),
              ("(b) Gain over geometry imprinting", ["geo_shift", "geo_ridge", "geo_meta"], "gain", []),
              ("(c) Multiple prototypes", ["glyph_imprint_mp", "geo_shift_mp"], "H", ["real_5shot_mp", "oracle_mp"])]
    short = {"glyph_imprint": "Imprinting", "geo_shift": "Shift", "geo_ridge": "Ridge", "geo_meta": "Meta",
             "glyph_imprint_mp": "Imprinting", "geo_shift_mp": "Shift", "real_5shot": "5-shot", "oracle_imprint": "Oracle",
             "real_5shot_mp": "5-shot", "oracle_mp": "Oracle"}
    for ax, (title, methods, key, refs) in zip(axs, panels):
        ends = []
        for i, m in enumerate(refs):
            if (ks[0], m) in stat:
                mu, _ = get(m, "H")
                ref_line(ax, ks, mu, NICE[m], dotted=i == 1)
                ends.append((mu[-1], short[m]))
        for m in methods:
            if (ks[0], m) not in stat:
                continue
            mu, sd = get(m, key)
            line(ax, ks, mu, sd, HUE[m], NICE[m])
            ends.append((mu[-1], short[m]))
        if key == "gain":
            ax.axhline(0, color=LIGHT["ink2"], lw=0.9, zorder=1)
            ax.set_ylabel("difference in H (points)")
        else:
            ax.set_ylabel("harmonic mean H (%)")
        ax.set_title(title)
        ax.set_xticks(ks)
        ax.set_xlabel("number of known classes")
        ax.margins(x=0.04)
        fig.canvas.draw()
        end_labels(ax, ends, ks[-1])
    handles = [Line2D([], [], color=HUE[m], marker="o", markeredgecolor="white", label=NICE[m])
               for m in ("glyph_imprint", "geo_shift", "geo_ridge", "geo_meta")]
    handles += [Line2D([], [], color=LIGHT["muted"], lw=1.1, ls=(0, (5, 3)), label="Real 5-shot"),
                Line2D([], [], color=LIGHT["muted"], lw=1.1, ls=(0, (1, 2)), label="Oracle (all real data)")]
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0), handlelength=2.2, columnspacing=2.0)
    fig.subplots_adjust(left=0.065, right=0.915, top=0.76, bottom=0.145, wspace=0.60)
    save(fig, os.path.join(out, "figures"), "fig_known_classes")


# ------------------------------------------------------------------------------------------ 2. fonts


def font_stats(runs):
    """(n_fonts, method) -> mean H, std between runs, mean std between font draws (all in %)."""
    out = {}
    counts = sorted({e["n_fonts"] for r in runs for e in r["font_sweep"]})
    methods = sorted({e["method"] for r in runs for e in r["font_sweep"]})
    for n in counts:
        for m in methods:
            per = [[100 * e["H"] for e in r["font_sweep"] if e["n_fonts"] == n and e["method"] == m] for r in runs]
            per = [p for p in per if p]
            if per:
                out[(n, m)] = (float(np.mean([np.mean(p) for p in per])), float(np.std([np.mean(p) for p in per])),
                               float(np.mean([np.std(p) for p in per])),
                               float(np.mean([np.mean([100 * e["acc_missing"] for e in r["font_sweep"]
                                                       if e["n_fonts"] == n and e["method"] == m]) for r in runs])))
    return counts, out


def fig_fonts(by_setting, out):
    settings = [s for s in ORDER if s in by_setting]
    rows = []
    width = max(5.0, 3.7 * len(settings))
    fig, axs = plt.subplots(1, len(settings), figsize=(width, 3.1), squeeze=False)
    for ax, s in zip(axs[0], settings):
        runs = by_setting[s]
        counts, st = font_stats(runs)
        multi = any(abs(st[(n, "glyph_imprint_mp")][0] - st[(n, "glyph_imprint")][0]) > 1e-6 for n in counts)
        ends = []
        for i, m in enumerate(["real_1shot_mp", "real_5shot_mp", "oracle_mp"]):
            v = 100 * np.mean([r["results"][m]["H"] for r in runs])
            ax.axhline(v, color=LIGHT["muted"], lw=1.1, ls=[(0, (5, 3)), (0, (5, 3)), (0, (1, 2))][i], zorder=2)
            ends.append((v, ["1 real sample", "5 real samples", "Oracle"][i]))
            rows.append([s, "reference", m, "", f"{v:.2f}", "", "", ""])
        series = [("glyph_imprint_mp", False), ("geo_shift_mp", False)] + ([("glyph_imprint", True)] if multi else [])
        for m, single in series:
            mu = [st[(n, m)][0] for n in counts]
            sd = [st[(n, m)][2] for n in counts]
            lab = {"glyph_imprint_mp": "Geometry imprinting", "geo_shift_mp": "Geometry + shift",
                   "glyph_imprint": "Imprinting, one prototype"}[m]
            line(ax, counts, mu, sd, HUE[m], lab, dashed=single, hollow=single)
            ends.append((mu[-1], {"glyph_imprint_mp": "Imprinting", "geo_shift_mp": "Shift", "glyph_imprint": "One prototype"}[m]))
        for (n, m), v in sorted(st.items()):
            rows.append([s, n, m, len(runs), f"{v[0]:.2f}", f"{v[1]:.2f}", f"{v[2]:.2f}", f"{v[3]:.2f}"])
        ax.set_xscale("log")
        ax.set_xticks(counts)
        ax.set_xticklabels([str(c) for c in counts])
        ax.minorticks_off()
        ax.set_xlabel("number of fonts")
        ax.set_ylabel("harmonic mean H (%)")
        ax.set_title(LABEL.get(s, s))
        fig.canvas.draw()
        end_labels(ax, ends, counts[-1])
    handles = [Line2D([], [], color=HUE["glyph_imprint"], marker="o", markeredgecolor="white", label="Geometry imprinting"),
               Line2D([], [], color=HUE["geo_shift"], marker="o", markeredgecolor="white", label="Geometry + shift"),
               Line2D([], [], color=HUE["glyph_imprint"], marker="o", markerfacecolor="white", ls=(0, (4, 2)),
                      label="Imprinting, one prototype per class"),
               Line2D([], [], color=LIGHT["muted"], lw=1.1, ls=(0, (5, 3)), label="Real samples / oracle")]
    fig.legend(handles=handles, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0), handlelength=2.2, columnspacing=2.0)
    fig.subplots_adjust(left=0.55 / width, right=1 - 0.95 / width, top=0.76, bottom=0.145, wspace=0.62)
    save(fig, os.path.join(out, "figures"), "fig_fonts")
    with open(os.path.join(out, "tables", "fonts.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["setting", "n_fonts", "method", "n_runs", "H_mean", "H_std_between_runs", "H_std_between_font_draws", "missing_mean"])
        w.writerows(rows)


# ------------------------------------------------------------------------------------------ 3. backbones

ARCH_ROWS = ["glyph_imprint_mp", "geo_shift_mp", "geo_meta", "real_5shot_mp", "oracle_mp"]


def fig_arch(pairs, out):
    """pairs: setting -> list of (cnn run, resnet run) with the same split and seed."""
    settings = [s for s in ORDER if s in pairs and pairs[s]]
    rows = []
    fig, axs = plt.subplots(1, len(settings), figsize=(1.48 * len(settings) + 1.5, 2.5), sharex=True, sharey=True, squeeze=False)
    lo = 100.0
    for ax, s in zip(axs[0], settings):
        for j, m in enumerate(ARCH_ROWS):
            pr = [(c, r) for c, r in pairs[s] if m in c["results"] and m in r["results"]]
            if not pr:
                continue
            hc, hr = ms([100 * c["results"][m]["H"] for c, _ in pr]), ms([100 * r["results"][m]["H"] for _, r in pr])
            d = ms([100 * (r["results"][m]["H"] - c["results"][m]["H"]) for c, r in pr])
            rows.append([s, m, len(pr), f"{hc[0]:.2f}", f"{hc[1]:.2f}", f"{hr[0]:.2f}", f"{hr[1]:.2f}", f"{d[0]:.2f}", f"{d[1]:.2f}"])
            y = len(ARCH_ROWS) - 1 - j
            ax.plot([hc[0], hr[0]], [y, y], color=LIGHT["axis"], lw=2.2, zorder=2, solid_capstyle="round")
            ax.plot(hc[0], y, "o", ms=6.5, markerfacecolor="white", markeredgecolor=LIGHT["ink"], markeredgewidth=1.3, zorder=3)
            ax.plot(hr[0], y, "o", ms=6.5, markerfacecolor=LIGHT["ink"], markeredgecolor="white", markeredgewidth=1.0, zorder=4)
            lo = min(lo, hc[0], hr[0])
        base = ms([100 * c["base_acc"] for c, _ in pairs[s]])[0], ms([100 * r["base_acc"] for _, r in pairs[s]])[0]
        rows.append([s, "base_acc_known", len(pairs[s]), f"{base[0]:.2f}", "", f"{base[1]:.2f}", "", f"{base[1] - base[0]:.2f}", ""])
        ax.axhline(1.5, color=LIGHT["grid"], lw=0.8, zorder=1)
        ax.set_title(LABEL.get(s, s))
        ax.grid(axis="x")
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("H (%)")
        ax.spines["left"].set_visible(False)
    axs[0, 0].set_yticks(range(len(ARCH_ROWS)))
    axs[0, 0].set_yticklabels([NICE[m] for m in ARCH_ROWS][::-1])
    axs[0, 0].set_ylim(-0.6, len(ARCH_ROWS) - 0.4)
    x0 = max(0.0, 20 * np.floor((lo - 4) / 20))
    axs[0, 0].set_xlim(x0 - 0.03 * (100 - x0), 100 + 0.03 * (100 - x0))
    axs[0, 0].set_xticks(np.arange(x0, 101, 20 if x0 >= 20 else 25))
    handles = [Line2D([], [], ls="", marker="o", ms=6.5, markerfacecolor="white", markeredgecolor=LIGHT["ink"],
                      markeredgewidth=1.3, label="Six-layer CNN"),
               Line2D([], [], ls="", marker="o", ms=6.5, markerfacecolor=LIGHT["ink"], markeredgecolor="white", label="ResNet-18")]
    fig.legend(handles=handles, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0), columnspacing=2.0, handletextpad=0.3)
    fig.subplots_adjust(left=1.42 / fig.get_figwidth(), right=0.975, top=0.80, bottom=0.19, wspace=0.16)
    save(fig, os.path.join(out, "figures"), "fig_backbones")
    with open(os.path.join(out, "tables", "backbones.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["setting", "method", "n_pairs", "cnn_H_mean", "cnn_H_std", "resnet18_H_mean", "resnet18_H_std",
                    "paired_diff_mean", "paired_diff_std"])
        w.writerows(rows)


# ------------------------------------------------------------------------------------------ 4. atlas


def load_embed(path):
    z = np.load(path, allow_pickle=False)
    E = {k: z[k] for k in z.files}
    E["names"] = [str(n) for n in E["names"]]
    E["feat"] = E["feat"].astype(np.float32)
    E["feat"] /= np.linalg.norm(E["feat"], axis=1, keepdims=True) + 1e-8
    return E


def embed_2d(E, cache, tsne=True):
    if os.path.exists(cache):
        z = np.load(cache)
        if len(z) == len(E["feat"]):
            return z
    x = E["feat"]
    z = None
    if tsne:
        try:
            from sklearn.manifold import TSNE
            print(f"  t-SNE on {len(x)} samples (about a minute) ...")
            z = TSNE(n_components=2, perplexity=float(min(40, max(5, (len(x) - 1) // 4))), init="pca",
                     learning_rate="auto", random_state=0).fit_transform(x)
        except ImportError:
            print("  scikit-learn not installed -> PCA is used for the atlas (pip install scikit-learn for t-SNE)")
    if z is None:
        xc = x - x.mean(0)
        _, _, vt = np.linalg.svd(xc, full_matrices=False)
        z = xc @ vt[:2].T
    lo, hi = np.percentile(z, 0.5, axis=0), np.percentile(z, 99.5, axis=0)
    u = np.clip((z - (lo + hi) / 2) / ((hi - lo) / 2), -1.05, 1.05)  # each axis fills the square
    z = (0.5 + u * 0.40).astype(np.float32)
    np.save(cache, z)
    return z


def medoid(pts):
    if len(pts) > 200:
        pts = pts[np.random.RandomState(0).choice(len(pts), 200, replace=False)]
    d = np.linalg.norm(pts[:, None] - pts[None], axis=-1).sum(1)
    return pts[int(d.argmin())]


def blur(a, radius):
    """Gaussian blur of a float image [H,W,3] in [0,1]."""
    im = Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius))
    return np.asarray(im, np.float32) / 255.0


def compose(E, xy, P, dark, colors):
    """Raster of all thumbnails. Known classes muted, classes never seen in colour."""
    lab, miss = E["label"], list(E["missing"])
    n = len(lab)
    t = int(np.clip(0.72 * P / np.sqrt(n), 0.006 * P, 0.03 * P))
    rs = np.random.RandomState(0)
    is_m = np.isin(lab, miss)
    order = np.concatenate([rs.permutation(np.where(~is_m)[0]), rs.permutation(np.where(is_m)[0])])
    canvas = np.zeros((P, P, 3), np.float32) if dark else np.ones((P, P, 3), np.float32)
    glow = np.zeros((P, P, 3), np.float32)
    known_col = rgb("#7384a0") if dark else rgb("#6f6e6a")
    known_alpha = 0.36 if dark else 0.42
    for i in order:
        th = np.asarray(Image.fromarray(E["img"][i]).resize((t, t), Image.LANCZOS), np.float32) / 255.0
        x0 = int(round(xy[i, 0] * P - t / 2))
        y0 = int(round((1 - xy[i, 1]) * P - t / 2))
        xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + t, P), min(y0 + t, P)
        if xb <= xa or yb <= ya:
            continue
        a = th[ya - y0:yb - y0, xa - x0:xb - x0, None]
        if is_m[i]:
            col, al = colors[miss.index(lab[i]) % len(colors)], 1.0
        else:
            col, al = known_col, known_alpha
        reg = canvas[ya:yb, xa:xb]
        if dark:
            canvas[ya:yb, xa:xb] = 1 - (1 - reg) * (1 - a * al * col)
            if is_m[i]:
                glow[ya:yb, xa:xb] = 1 - (1 - glow[ya:yb, xa:xb]) * (1 - a * col)
        elif is_m[i]:  # colour laid over the paper, so that overlapping strokes keep their hue
            canvas[ya:yb, xa:xb] = reg * (1 - 0.85 * a) + 0.85 * a * col
        else:
            canvas[ya:yb, xa:xb] = reg * (1 - a * al * (1 - col))
    if dark:
        yy, xx = np.mgrid[0:P, 0:P].astype(np.float32) / P - 0.5
        r = np.sqrt(xx ** 2 + yy ** 2)[..., None]
        bg = rgb("#141a26") * np.clip(1 - 1.35 * r, 0, 1) ** 1.5 + rgb(DARK["surface"]) * 0.6
        halo = 0.75 * blur(glow, P / 70) + 0.5 * blur(glow, P / 22)
        canvas = 1 - (1 - bg) * (1 - canvas) * (1 - np.clip(halo, 0, 1) * 0.7)
    return np.clip(canvas, 0, 1)


def badge_layout(p, rb, xy):
    """Badge centres for the anchor points p [M,2]: close to the anchor, on empty parts of the map,
    away from the other badges and anchors."""
    g = 128
    hist, _, _ = np.histogram2d(xy[:, 1], xy[:, 0], bins=g, range=[[0, 1], [0, 1]])
    occ = Image.fromarray((255 * np.clip(hist / max(1.0, np.percentile(hist, 99)), 0, 1)).astype(np.uint8))
    occ = np.asarray(occ.filter(ImageFilter.GaussianBlur(rb * g * 0.55)), np.float32) / 255.0
    lim = rb + 0.012
    placed = []
    for i in range(len(p)):
        best, best_cost = None, 1e9
        for rad in (1.9, 2.4, 3.0, 3.8, 4.8, 6.0, 7.5):
            for ang in np.linspace(0, 2 * np.pi, 36, endpoint=False):
                b = p[i] + rad * rb * np.array([np.cos(ang), np.sin(ang)])
                if b.min() < lim or b.max() > 1 - lim:
                    continue
                if any(np.linalg.norm(b - q) < 2.3 * rb for q in placed):
                    continue
                if any(np.linalg.norm(b - q) < 1.6 * rb for q in p):
                    continue
                cost = 5.0 * occ[min(g - 1, int(b[1] * g)), min(g - 1, int(b[0] * g))] + 0.12 * rad
                if cost < best_cost:
                    best, best_cost = b, cost
        if best is None:  # no free place: straight outwards
            d = p[i] - 0.5
            d = d / max(1e-3, np.linalg.norm(d))
            best = np.clip(p[i] + 2.5 * rb * d, lim, 1 - lim)
        placed.append(best)
    return np.stack(placed)


def draw_atlas(ax, E, xy, dark, P, fs=8.0, class_labels=True):
    th = DARK if dark else LIGHT
    colors = [rgb(c) for c in (MISSING_DARK if dark else MISSING_LIGHT)]
    ax.imshow(compose(E, xy, P, dark, colors), extent=(0, 1, 0, 1), interpolation="lanczos", zorder=0)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.axis("off")
    names, miss, lab = E["names"], list(E["missing"]), E["label"]
    halo_fx = [patheffects.withStroke(linewidth=fs * 0.32, foreground=th["surface"], alpha=0.85)]
    if class_labels:
        for c in E["known"]:
            pts = xy[lab == c]
            if len(pts):
                m = medoid(pts)
                ax.text(m[0], m[1], names[c], fontsize=fs if len(names[c]) <= 2 else fs * 0.72, ha="center", va="center",
                        color=th["ink2"] if dark else th["ink"], alpha=0.9 if dark else 1.0, zorder=5, path_effects=halo_fx)
    # anchor of every prototype: medoid of its nearest handwritten test samples
    rows, owner = E["rows_imprint"], E["row_owner"]
    rows = rows / np.linalg.norm(rows, axis=1, keepdims=True)
    k = max(5, min(15, len(xy) // 100))
    anchors = np.stack([medoid(xy[np.argsort(-(E["feat"] @ r))[:k]]) for r in rows])
    rb = 0.058 if len(rows) <= 4 else 0.047
    centres = badge_layout(anchors, rb, xy)
    for (px, py), (bx, by), o, hi in zip(anchors, centres, owner, E["row_hires"]):
        col = colors[miss.index(o) % len(colors)]
        ax.plot([px, bx], [py, by], color=col, lw=fs * 0.2, zorder=6, solid_capstyle="round")
        ax.add_patch(Circle((px, py), rb * 0.11, facecolor=col, edgecolor=th["surface"], lw=fs * 0.12, zorder=7))
        if dark:
            for q in range(1, 7):
                ax.add_patch(Circle((bx, by), rb * (1 + 0.07 * q), facecolor=col, edgecolor="none", alpha=0.05, zorder=7))
        ax.add_patch(Circle((bx, by), rb, facecolor="#0b0e14" if dark else "#ffffff", edgecolor=col, lw=fs * 0.3, zorder=8))
        g = np.zeros(hi.shape + (4,), np.float32)
        g[..., :3] = rgb(th["ink"])
        g[..., 3] = np.clip(hi, 0, 1)
        e = rb * 0.70
        ax.imshow(g, extent=(bx - e, bx + e, by - e, by + e), interpolation="lanczos", zorder=9)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    return colors


def legend_strip(fig, ax, E, colors, fs, dark=False):
    """One line under the map: colour swatch, class name and zero-shot accuracy of every class never seen."""
    th = DARK if dark else LIGHT
    names, miss = E["names"], list(E["missing"])
    box = ax.get_position()
    n = len(miss)
    for i, c in enumerate(miss):
        x = box.x0 + box.width * (i + 0.5) / n
        y = box.y0 - 0.035 * box.height
        acc = 100 * float(E["acc_missing_class"][i])
        fig.patches.append(Rectangle((x - 0.085 * box.width, y - 0.012 * box.height), 0.022 * box.width, 0.024 * box.height,
                                     transform=fig.transFigure, facecolor=colors[i % len(colors)], edgecolor="none"))
        fig.text(x - 0.055 * box.width, y, f"{names[c]}   {acc:.0f} %", fontsize=fs, color=th["ink"], va="center", ha="left")


def fig_atlas(embeds, out, tsne=True):
    figs = os.path.join(out, "figures")
    settings = [s for s in ORDER if s in embeds]
    xy = {s: embed_2d(embeds[s], os.path.join(figs, f"atlas_{s}_xy.npy"), tsne) for s in settings}
    for s in settings:  # cover: dark, no text
        fig = plt.figure(figsize=(10, 10), facecolor=DARK["surface"])
        ax = fig.add_axes([0, 0, 1, 1])
        draw_atlas(ax, embeds[s], xy[s], True, 3000, fs=15, class_labels=False)
        fig.savefig(os.path.join(figs, f"cover_{s}.png"), dpi=300, facecolor=DARK["surface"])
        plt.close(fig)
        print(f"  figure cover_{s}")
        for dark in (False, True):  # single map with labels
            th = DARK if dark else LIGHT
            fig = plt.figure(figsize=(7, 7.45), facecolor=th["surface"])
            ax = fig.add_axes([0.0, 0.06, 1.0, 0.94])
            cols = draw_atlas(ax, embeds[s], xy[s], dark, 2400, fs=11)
            legend_strip(fig, ax, embeds[s], cols, 10, dark)
            fig.savefig(os.path.join(figs, f"atlas_{s}_{'dark' if dark else 'light'}.png"), dpi=300, facecolor=th["surface"])
            plt.close(fig)
        print(f"  figure atlas_{s}")
    # paper figure: all settings
    n = len(settings)
    ncol = 2 if n > 1 else 1
    nrow = (n + ncol - 1) // ncol
    fig = plt.figure(figsize=(7.4, 7.4 * nrow / ncol * 1.12))
    for i, s in enumerate(settings):
        r, c = divmod(i, ncol)
        w, h = 1.0 / ncol, 1.0 / nrow
        ax = fig.add_axes([c * w + 0.008, 1 - (r + 1) * h + 0.085 * h, w - 0.016, h * 0.855])
        cols = draw_atlas(ax, embeds[s], xy[s], False, 1500, fs=6.5)
        fig.text(c * w + 0.012, 1 - r * h - 0.03 * h, f"({'abcdefgh'[i]}) {LABEL.get(s, s)}", fontsize=8.5, va="center")
        legend_strip(fig, ax, embeds[s], cols, 7)
    save(fig, figs, "fig_atlas", dpi=400)


# ------------------------------------------------------------------------------------------ 5. gallery


def fig_gallery(embeds, out, ncol=12):
    settings = [s for s in ORDER if s in embeds]
    with open(os.path.join(out, "tables", "retrieval.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["setting", "class", "variant", "precision_at_k", "k"])
        for s in settings:
            E = embeds[s]
            for j, o in enumerate(E["row_owner"]):
                w.writerow([s, E["names"][o], str(E["row_variant"][j]), f"{float((E['top_label'][j] == o).mean()):.3f}",
                            E["top_label"].shape[1]])
    for name, group in [(f"gallery_{s}", [s]) for s in settings] + [("fig_gallery", settings)]:
        n_rows = sum(len(embeds[s]["row_owner"]) for s in group)
        heights, kinds = [], []
        for s in group:
            if len(group) > 1:
                heights.append(0.42)
                kinds.append(("head", s, None))
            for j in range(len(embeds[s]["row_owner"])):
                heights.append(1.0)
                kinds.append(("row", s, j))
        cell = 0.44
        fig = plt.figure(figsize=(7.4, cell * sum(heights) * 1.22 + 0.35))
        gs = fig.add_gridspec(len(heights), ncol + 4, height_ratios=heights, width_ratios=[2.3, 1.15, 0.35] + [1] * ncol + [1.3],
                              left=0.01, right=0.995, top=0.94 if len(group) > 1 else 0.90, bottom=0.03, hspace=0.42, wspace=0.10)
        first = True
        for ri, (kind, s, j) in enumerate(kinds):
            E = embeds[s]
            if kind == "head":
                ax = fig.add_subplot(gs[ri, :])
                ax.axis("off")
                ax.text(0.0, 0.1, LABEL.get(s, s), fontsize=8.5, color=LIGHT["ink"], va="bottom")
                continue
            o = int(E["row_owner"][j])
            kk = min(ncol, E["top_label"].shape[1])
            ax = fig.add_subplot(gs[ri, 0])
            ax.axis("off")
            var = str(E["row_variant"][j])
            ax.text(0.98, 0.5, E["names"][o] if var in ("glyph", "shape", "template") else f"{E['names'][o]}  ({var})",
                    ha="right", va="center", fontsize=7.5, color=LIGHT["ink2"])
            ax = fig.add_subplot(gs[ri, 1])
            ax.imshow(1 - E["row_hires"][j], cmap="gray", vmin=0, vmax=1, interpolation="lanczos")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_color(LIGHT["ink"])
                sp.set_linewidth(0.9)
            if first:
                ax.set_title("geometry", fontsize=7, color=LIGHT["ink2"], loc="center", pad=4)
            ok = 0
            for q in range(kk):
                ax = fig.add_subplot(gs[ri, 3 + q])
                ax.imshow(255 - E["top_img"][j, q], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
                ax.set_xticks([])
                ax.set_yticks([])
                good = int(E["top_label"][j, q]) == o
                ok += good
                for sp in ax.spines.values():
                    sp.set_visible(True)
                    sp.set_color(LIGHT["grid"] if good else CRITICAL)
                    sp.set_linewidth(0.6 if good else 1.5)
                if not good:
                    nm = E["names"][int(E["top_label"][j, q])]
                    ax.text(0.5, -0.07, nm if len(nm) <= 8 else nm[:7] + ".", transform=ax.transAxes, ha="center", va="top",
                            fontsize=5.5, color=CRITICAL)
                if first and q == 0:
                    ax.set_title("nearest handwritten test samples (red frame: sample of another class)", fontsize=7,
                                 color=LIGHT["ink2"], loc="left", pad=4)
            ax = fig.add_subplot(gs[ri, -1])
            ax.axis("off")
            ax.text(0.1, 0.5, f"{ok}/{kk}", fontsize=7.5, color=LIGHT["ink"], va="center")
            first = False
        save(fig, os.path.join(out, "figures"), name)


# ------------------------------------------------------------------------------------------ main


def build(root="results_ext", paper="results_paper", tsne=True):
    style()
    os.makedirs(os.path.join(root, "tables"), exist_ok=True)
    os.makedirs(os.path.join(root, "figures"), exist_ok=True)
    print(f"\nbuilding tables and figures in {os.path.abspath(root)}")

    runs = load_runs(os.path.join(root, "runs", "known", "*", "*", "results.json"))
    if runs:
        fig_known(runs, root)
        ks, stat = table_known(runs, root)
        print("\n  H (%) against the number of known classes")
        show = ["glyph_imprint", "geo_shift", "geo_ridge", "geo_meta", "glyph_imprint_mp", "geo_shift_mp", "real_5shot_mp", "oracle_mp"]
        print("  " + f"{'method':<26}" + "".join(f"{'K=' + str(k):>14}" for k in ks))
        for m in show:
            if (ks[0], m) in stat:
                print("  " + f"{NICE[m]:<26}" + "".join(f"{stat[(k, m)]['H'][0]:8.1f} +-{stat[(k, m)]['H'][1]:4.1f}" for k in ks))

    by = {}
    for s in ORDER:
        rs = [r for r in load_runs(os.path.join(root, "runs", "fonts", s, "*", "*", "results.json")) if r.get("font_sweep")]
        if rs:
            by[s] = rs
    if by:
        fig_fonts(by, root)
        for s, rs in by.items():
            counts, st = font_stats(rs)
            print(f"\n  {LABEL.get(s, s)}: H (%) against the number of fonts ({len(rs)} runs)")
            for m in ("glyph_imprint", "glyph_imprint_mp", "geo_shift_mp"):
                print("  " + f"{NICE[m]:<26}" + "".join(f"{str(n) + ':':>5}{st[(n, m)][0]:5.1f}" for n in counts))

    pairs = {}
    for s in ORDER:
        res = {run_key(r): r for r in load_runs(os.path.join(root, "runs", "arch", "resnet18", s, "*", "*", "results.json"))}
        cnn = {run_key(r): r for r in load_runs(os.path.join(paper, "runs", s, "*", "*", "results.json"))}
        cnn.update({run_key(r): r for r in load_runs(os.path.join(root, "runs", "arch", "cnn", s, "*", "*", "results.json"))})
        pr = [(cnn[k], res[k]) for k in sorted(res) if k in cnn]
        if pr:
            pairs[s] = pr
    if pairs:
        fig_arch(pairs, root)
        print("\n  H (%) of the two backbones (same splits and seeds)")
        for s, pr in pairs.items():
            for m in ARCH_ROWS:
                ok = [(c, r) for c, r in pr if m in c["results"] and m in r["results"]]
                if ok:
                    print("  " + f"{LABEL.get(s, s):<20}{NICE[m]:<26} CNN {100 * np.mean([c['results'][m]['H'] for c, _ in ok]):5.1f}"
                          f"   ResNet-18 {100 * np.mean([r['results'][m]['H'] for _, r in ok]):5.1f}   ({len(ok)} pairs)")

    embeds = {}
    for s in ORDER:
        f = glob.glob(os.path.join(root, "runs", "embed", s, "*", "embed.npz"))
        if f:
            embeds[s] = load_embed(sorted(f)[-1])
    if embeds:
        fig_gallery(embeds, root)
        fig_atlas(embeds, root, tsne)
    print(f"\ntables and figures written to {os.path.abspath(root)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default="results_ext")
    p.add_argument("--paper", default="results_paper")
    p.add_argument("--no-tsne", action="store_true")
    a = p.parse_args()
    build(a.root, a.paper, tsne=not a.no_tsne)
