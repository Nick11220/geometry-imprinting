#!/usr/bin/env python
# Geometry imprinting: training-free addition of unseen classes from rendered geometry
# Author: Nikzad Motamedi, IMT Nord Europe
"""
run_paper.py

Runs every experiment needed for the paper, then builds the tables and figures.
  4 settings  : MNIST digits, EMNIST letters, QuickDraw shapes, QuickDraw animals
  5 splits    : the canonical split + 4 random sets of missing classes
  3 seeds     : backbone / rendering seeds
Resumable: finished runs are skipped, so you can stop (Ctrl+C) and start again.

Usage
  python run_paper.py                 # everything (about 3-4 hours on an RTX A4000)
  python run_paper.py --quick         # 1 split x 1 seed per setting (about 15 minutes)
  python run_paper.py --aggregate     # only rebuild tables and figures from finished runs
Output: results_paper/  (tables/*.csv, tables/*.tex, figures/*.png, runs/...)
"""
import argparse
import glob
import json
import os
import random
import shutil
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = "results_paper"
ANIMALS = "cat,dog,cow,horse,pig,sheep,rabbit,elephant,giraffe,lion"
SHAPES = "circle,square,triangle,hexagon,octagon,star,diamond,line,zigzag,moon"
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

SETTINGS = {
    "mnist": dict(args=["--dataset", "mnist"], classes=list("0123456789"), canonical="3,7", k=2),
    "emnist": dict(args=["--dataset", "emnist"], classes=list(LETTERS), canonical="A,J,D,M", k=4),
    "qd_shapes": dict(args=["--dataset", "quickdraw", "--qd-classes", SHAPES], classes=SHAPES.split(","),
                      canonical="triangle,hexagon", k=2),
    "qd_animals": dict(args=["--dataset", "quickdraw", "--qd-classes", ANIMALS, "--templates-dir", "templates"],
                       classes=ANIMALS.split(","), canonical="cow,dog", k=2),
}
LABEL = {"mnist": "MNIST", "emnist": "EMNIST letters", "qd_shapes": "QuickDraw shapes", "qd_animals": "QuickDraw animals"}

# methods shown in the paper (order matters)
MAIN = ["glyph_imprint", "geo_shift", "geo_ridge", "geo_meta", "geo_mix",
        "glyph_imprint_mp", "geo_shift_mp", "geo_shift_mp_cal",
        "real_1shot", "real_1shot_mp", "real_5shot", "real_5shot_mp", "real_5shot_cal", "geo_mp+real_1shot",
        "oracle_imprint", "oracle_mp", "clip_text", "clip_geo_imprint_mp", "clip_oracle"]
NICE = {"glyph_imprint": "Geometry imprint", "geo_shift": "Geometry + shift", "geo_ridge": "Ridge map",
        "geo_meta": "Meta-learned map", "geo_mix": "Mix of known weights",
        "glyph_imprint_mp": "Geometry imprint (MP)", "geo_shift_mp": "Geometry + shift (MP)",
        "geo_shift_mp_cal": "Geometry + shift (MP, calibrated)",
        "real_1shot": "Real 1-shot", "real_1shot_mp": "Real 1-shot (MP)", "real_5shot": "Real 5-shot",
        "real_5shot_mp": "Real 5-shot (MP)", "real_5shot_cal": "Real 5-shot (calibrated)",
        "geo_mp+real_1shot": "Geometry (MP) + real 1-shot", "oracle_imprint": "Oracle (all real data)",
        "oracle_mp": "Oracle (all real data, MP)", "clip_text": "CLIP text zero-shot",
        "clip_geo_imprint_mp": "CLIP + geometry imprint (MP)", "clip_oracle": "CLIP oracle"}


def splits_for(name, n_splits):
    st = SETTINGS[name]
    out = [st["canonical"]]
    rng = random.Random(2026)
    while len(out) < n_splits:
        s = ",".join(sorted(rng.sample(st["classes"], st["k"]), key=st["classes"].index))
        if s not in out:
            out.append(s)
    return out


def run_dir(name, split, seed):
    return os.path.join(ROOT, "runs", name, f"{split.replace(',', '-')}_s{seed}")


def is_done(d):
    return bool(glob.glob(os.path.join(d, "*", "results.json")))


def clip_available():
    try:
        import transformers  # noqa: F401
        return True
    except Exception:
        return False


def run_all(a):
    settings = [s for s in SETTINGS if s in a.settings.split(",")]
    n_splits, seeds = (1, [0]) if a.quick else (a.splits, list(range(a.seeds)))
    use_clip = a.clip and clip_available()
    if a.clip and not use_clip:
        print("NOTE: 'transformers' not installed -> CLIP baselines skipped (pip install transformers)")
    if "qd_animals" in settings and not os.path.isdir("templates"):
        subprocess.run([sys.executable, os.path.join(HERE, "make_templates.py"), "--classes", ANIMALS, "--out", "templates"], check=True)
    jobs = [(s, sp, sd) for s in settings for sp in splits_for(s, n_splits) for sd in seeds]
    t0 = time.time()
    for i, (s, sp, sd) in enumerate(jobs):
        d = run_dir(s, sp, sd)
        if is_done(d):
            print(f"[{i + 1}/{len(jobs)}] {s} {sp} seed {sd}: already done")
            continue
        first = sp == SETTINGS[s]["canonical"] and sd == 0
        cmd = [sys.executable, os.path.join(HERE, "geometry_to_weights.py")] + SETTINGS[s]["args"] + [
            "--missing", sp, "--seed", str(sd), "--out", d, "--episodes", "20", "--meta-steps", "1000",
            "--cv-reps", "15", "--base-cache", os.path.join(ROOT, "cache", f"{s}_{sp.replace(',', '-')}_s{sd}.pt")]
        if not first:
            cmd.append("--no-figures")
        if use_clip and sd == 0:
            cmd.append("--clip")
        el = (time.time() - t0) / 60
        print(f"\n[{i + 1}/{len(jobs)}] {s} missing={sp} seed={sd}   (elapsed {el:.0f} min)", flush=True)
        log = os.path.join(d, "log.txt")
        os.makedirs(d, exist_ok=True)
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
        with open(log, "w", encoding="utf-8") as f:
            r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
        if r.returncode != 0:
            print(f"   FAILED (see {log}); continuing with the next run")
        else:
            with open(log, encoding="utf-8", errors="replace") as f:
                lines = [l.rstrip() for l in f if l.startswith(("geo_shift_mp ", "real_5shot ", "oracle_mp "))]
            print("   " + "\n   ".join(lines))


# ------------------------------------------------------------------------------------------ aggregation


def collect():
    data = {}
    for s in SETTINGS:
        for f in glob.glob(os.path.join(ROOT, "runs", s, "*", "*", "results.json")):
            with open(f) as fh:
                data.setdefault(s, []).append(json.load(fh))
    return data


def stats(runs, method, key):
    v = [r["results"][method][key] for r in runs if method in r["results"]]
    return (float(np.mean(v)), float(np.std(v)), len(v)) if v else (np.nan, np.nan, 0)


def aggregate():
    data = collect()
    if not data:
        sys.exit("no finished runs found in results_paper/runs")
    os.makedirs(os.path.join(ROOT, "tables"), exist_ok=True)
    os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
    settings = [s for s in SETTINGS if s in data]

    # full CSV
    with open(os.path.join(ROOT, "tables", "all_methods.csv"), "w") as f:
        f.write("setting,method,n_runs,known_mean,known_std,missing_mean,missing_std,H_mean,H_std,id_mean,id_std,zero_shot\n")
        for s in settings:
            for m in MAIN:
                k, km, n = stats(data[s], m, "acc_known")
                if n == 0:
                    continue
                mi, ms, _ = stats(data[s], m, "acc_missing")
                h, hs, _ = stats(data[s], m, "H")
                i_, is_, _ = stats(data[s], m, "acc_missing_only")
                zs = next(r["results"][m]["zero_shot"] for r in data[s] if m in r["results"])
                f.write(f"{s},{m},{n},{k:.4f},{km:.4f},{mi:.4f},{ms:.4f},{h:.4f},{hs:.4f},{i_:.4f},{is_:.4f},{zs}\n")

    # LaTeX: H (mean +- std) per method and setting
    def cell(s, m, key="H"):
        mu, sd, n = stats(data[s], m, key)
        return "--" if n == 0 else f"{100 * mu:.1f} $\\pm$ {100 * sd:.1f}"

    for key, fname, cap in (("H", "table_H.tex", "Harmonic mean H (\\%) of known- and missing-class accuracy"),
                            ("acc_missing", "table_missing.tex", "Accuracy on missing classes (\\%)"),
                            ("acc_known", "table_known.tex", "Accuracy on known classes (\\%)")):
        with open(os.path.join(ROOT, "tables", fname), "w") as f:
            f.write("\\begin{table}[t]\n\\centering\n\\small\n")
            f.write(f"\\caption{{{cap}, generalized setting, mean $\\pm$ std over splits and seeds.}}\n")
            f.write("\\begin{tabular}{l c " + "c" * len(settings) + "}\n\\toprule\n")
            f.write("Method & Real samples of missing classes & " + " & ".join(LABEL[s] for s in settings) + " \\\\\n\\midrule\n")
            groups = [("zero", [m for m in MAIN if m.startswith(("glyph", "geo_")) and m != "geo_mp+real_1shot"]),
                      ("real", ["real_1shot", "real_1shot_mp", "geo_mp+real_1shot", "real_5shot", "real_5shot_mp", "real_5shot_cal"]),
                      ("oracle", ["oracle_imprint", "oracle_mp"]),
                      ("clip", ["clip_text", "clip_geo_imprint_mp", "clip_oracle"])]
            shots = {"real_1shot": "1", "real_1shot_mp": "1", "geo_mp+real_1shot": "1", "real_5shot": "5",
                     "real_5shot_mp": "5", "real_5shot_cal": "5", "oracle_imprint": "all", "oracle_mp": "all", "clip_oracle": "all"}
            for gi, (_, ms) in enumerate(groups):
                ms = [m for m in ms if any(stats(data[s], m, key)[2] for s in settings)]
                if not ms:
                    continue
                if gi:
                    f.write("\\midrule\n")
                for m in ms:
                    f.write(f"{NICE[m]} & {shots.get(m, '0')} & " + " & ".join(cell(s, m, key) for s in settings) + " \\\\\n")
            f.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")

    # info on splits and runs
    with open(os.path.join(ROOT, "tables", "runs_info.txt"), "w") as f:
        for s in settings:
            sp = sorted({",".join(r["missing"]) for r in data[s]})
            base = [r["base_acc"] for r in data[s]]
            f.write(f"{s}: {len(data[s])} runs, splits={sp}, base acc on known = {np.mean(base):.4f} +- {np.std(base):.4f}\n")
            hp = [r.get("hyperparams", {}) for r in data[s]]
            for k in ("tau_shift_mp", "gamma_geo", "gamma_real5"):
                vals = [h.get(k) for h in hp if h.get(k) is not None]
                if vals:
                    f.write(f"    {k}: {sorted(set(vals))}\n")
            lin = [r["linear_pixel"]["cos_pred_vs_true"] for r in data[s] if "linear_pixel" in r]
            cos = [r["results"]["geo_shift_mp"]["cos_to_oracle"] for r in data[s] if "geo_shift_mp" in r["results"]]
            if lin:
                f.write(f"    cos(pred,true) pixel space = {np.mean(lin):.3f}, deep feature space = {np.mean(cos):.3f}\n")

    # figures
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # (1) main bar chart
    show = ["glyph_imprint", "geo_shift", "geo_ridge", "geo_meta", "geo_shift_mp", "geo_shift_mp_cal", "real_1shot", "real_5shot", "oracle_mp"]
    show = [m for m in show if any(stats(data[s], m, "H")[2] for s in settings)]
    fig, ax = plt.subplots(figsize=(11, 4.2))
    w = 0.8 / len(show)
    cmap = plt.cm.tab10
    for j, m in enumerate(show):
        mu = [stats(data[s], m, "H")[0] for s in settings]
        sd = [stats(data[s], m, "H")[1] for s in settings]
        hatch = "//" if m.startswith(("real", "oracle")) else None
        ax.bar(np.arange(len(settings)) + (j - len(show) / 2 + 0.5) * w, mu, w, yerr=sd, capsize=2, label=NICE[m],
               color=cmap(j % 10), hatch=hatch, edgecolor="white" if hatch is None else "0.3", linewidth=0.5)
    ax.set_xticks(np.arange(len(settings)))
    ax.set_xticklabels([LABEL[s] for s in settings])
    ax.set_ylabel("harmonic mean H")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(ncol=3, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    ax.set_title("Zero-shot (plain) vs. real few-shot / oracle (hatched)")
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "figures", "fig_main_H.png"), dpi=200)
    plt.close(fig)

    # (2) how many real samples is the geometry worth?
    fig, axs = plt.subplots(1, len(settings), figsize=(3.4 * len(settings), 3.2), sharey=True)
    axs = np.atleast_1d(axs)
    for ax, s in zip(axs, settings):
        xs = [1, 5]
        for key, lab, col in (("acc_missing", "missing", "C0"), ("H", "H", "C1")):
            ys = [stats(data[s], f"real_{k}shot_mp", key) for k in xs]
            ax.errorbar(xs, [y[0] for y in ys], yerr=[y[1] for y in ys], marker="o", color=col, capsize=3, label=f"real k-shot ({lab})")
            g = stats(data[s], "geo_shift_mp", key)
            ax.axhline(g[0], color=col, ls="--", label=f"geometry, 0 real ({lab})")
            o = stats(data[s], "oracle_mp", key)
            ax.axhline(o[0], color=col, ls=":", alpha=0.6)
        ax.set_xscale("log")
        ax.set_xticks(xs)
        ax.set_xticklabels(xs)
        ax.set_xlabel("real samples per missing class")
        ax.set_title(LABEL[s], fontsize=10)
        ax.grid(alpha=0.3)
    axs[0].set_ylabel("accuracy")
    axs[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "figures", "fig_shots.png"), dpi=200)
    plt.close(fig)

    # (3) copy the qualitative figures of the canonical runs
    for s in settings:
        cands = glob.glob(os.path.join(ROOT, "runs", s, SETTINGS[s]["canonical"].replace(",", "-") + "_s0", "*"))
        for d in cands:
            for fn in ("weight_map.png", "missing_classes.png", "pixel_weights.png"):
                if os.path.exists(os.path.join(d, fn)):
                    shutil.copy(os.path.join(d, fn), os.path.join(ROOT, "figures", f"{s}_{fn}"))

    print(open(os.path.join(ROOT, "tables", "runs_info.txt"), encoding="utf-8", errors="replace").read())
    print("\nH (mean over runs):")
    print(f"{'method':<22}" + "".join(f"{LABEL[s]:>20}" for s in settings))
    for m in MAIN:
        if any(stats(data[s], m, "H")[2] for s in settings):
            print(f"{m:<22}" + "".join(f"{stats(data[s], m, 'H')[0]:>14.3f} +-{stats(data[s], m, 'H')[1]:.3f}" for s in settings))
    print(f"\ntables and figures written to {os.path.abspath(ROOT)}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--settings", default=",".join(SETTINGS))
    p.add_argument("--splits", type=int, default=5)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--no-clip", dest="clip", action="store_false")
    p.add_argument("--aggregate", action="store_true", help="only build tables / figures")
    a = p.parse_args()
    if not a.aggregate:
        run_all(a)
    aggregate()


if __name__ == "__main__":
    main()
