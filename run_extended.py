#!/usr/bin/env python
# Geometry imprinting: training-free addition of unseen classes from rendered geometry
# Author: Nikzad Motamedi, IMT Nord Europe
"""
run_extended.py

Extended experiments for the long version of the paper. Four blocks, all resumable
(finished runs are skipped, so the script can be stopped with Ctrl+C and started again).

  known   number of known classes. EMNIST Balanced (47 classes), 4 missing classes,
          backbone trained on K = 8, 16, 24, 32, 43 known classes (nested subsets).
          3 splits x 3 seeds x 5 values of K = 45 runs.
  fonts   number of fonts used to render the geometry: 1, 2, 5, 10, 20, 40 (10 random
          subsets each), EMNIST letters and MNIST, 5 splits x 3 seeds. The backbones of
          run_paper.py are reused when results_paper/cache exists.
  arch    second backbone (ResNet-18) on the four settings, 5 splits.
  embed   features / prototypes of the canonical split of each setting, for the atlas
          and gallery figures.

Usage
  python run_extended.py                    # everything (about 3 hours on an RTX A4000)
  python run_extended.py --quick            # small version of every block (about 15 minutes)
  python run_extended.py --only fonts,embed # some blocks only
  python run_extended.py --figures          # only rebuild tables and figures
  python run_extended.py --selftest         # synthetic data, no download, CPU is enough (checks the installation)
Output: results_ext/  (tables/*.csv, figures/*.png + *.pdf, runs/...)
"""
import argparse
import glob
import os
import random
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = "results_paper"  # output folder of run_paper.py (cached backbones are reused)
ANIMALS = "cat,dog,cow,horse,pig,sheep,rabbit,elephant,giraffe,lion"
SHAPES = "circle,square,triangle,hexagon,octagon,star,diamond,line,zigzag,moon"
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

# same settings and same splits as run_paper.py
SETTINGS = {
    "mnist": dict(args=["--dataset", "mnist"], classes=list("0123456789"), canonical="3,7", k=2),
    "emnist": dict(args=["--dataset", "emnist"], classes=list(LETTERS), canonical="A,J,D,M", k=4),
    "qd_shapes": dict(args=["--dataset", "quickdraw", "--qd-classes", SHAPES], classes=SHAPES.split(","),
                      canonical="triangle,hexagon", k=2),
    "qd_animals": dict(args=["--dataset", "quickdraw", "--qd-classes", ANIMALS, "--templates-dir", "templates"],
                       classes=ANIMALS.split(","), canonical="cow,dog", k=2),
}
# EMNIST Balanced: canonical split + two random draws of 4 classes among the 47 (random.Random(2026))
KNOWN = dict(args=["--dataset", "emnist_balanced"], splits=["A,J,D,M", "7,K,W,g", "6,E,d,e"], ks=[8, 16, 24, 32, 43])
FONT_SETTINGS = ["emnist", "mnist"]
FONT_COUNTS = "1,2,5,10,20,40"
COMMON = ["--episodes", "20", "--cv-reps", "15", "--meta-steps", "1000", "--no-figures", "--no-linear"]

# synthetic stand-ins used by --selftest (no data needed)
SMALL = ["--fake-per-class", "200", "--max-fonts", "8", "--width", "16", "--feat-dim", "64", "--base-epochs", "10",
         "--min-steps", "300"]
SELFTEST = {
    "fake": dict(args=["--dataset", "fake"] + SMALL, classes=list(LETTERS[:12]), canonical="B,E,H", k=3),
    "fake_shapes": dict(args=["--dataset", "fake_shapes"] + SMALL, classes=SHAPES.split(","), canonical="triangle,hexagon", k=2),
}


def splits_for(st, n_splits):
    out = [st["canonical"]]
    rng = random.Random(2026)
    while len(out) < n_splits:
        s = ",".join(sorted(rng.sample(st["classes"], st["k"]), key=st["classes"].index))
        if s not in out:
            out.append(s)
    return out


def tag(split):
    return split.replace(",", "-")


def is_done(d):
    return bool(glob.glob(os.path.join(d, "*", "results.json")))


def g2w(*args):
    return [sys.executable, os.path.join(HERE, "geometry_to_weights.py")] + [str(x) for x in args]


def paper_cache(s, sp, sd):
    return os.path.join(PAPER, "cache", f"{s}_{tag(sp)}_s{sd}.pt")


def build_jobs(a, root):
    """List of (block, description, run directory, command)."""
    jobs = []
    blocks = a.only.split(",")
    settings, known, font_settings = SETTINGS, KNOWN, FONT_SETTINGS
    n_splits, seeds, arch_seeds, font_reps, per_class = 5, [0, 1, 2], list(range(a.arch_seeds)), 10, 400
    if a.selftest:
        settings, font_settings = SELFTEST, ["fake"]
        known = dict(args=["--dataset", "fake_balanced"] + SMALL, splits=["B,J,a"], ks=[6, 13])
        n_splits, seeds, arch_seeds, font_reps, per_class = 2, [0], [0], 3, 150
    elif a.quick:
        known = dict(KNOWN, splits=KNOWN["splits"][:1], ks=[8, 43])
        n_splits, seeds, arch_seeds, font_reps = 1, [0], [0], 4
    cache = os.path.join(root, "cache")
    min_steps = "300" if a.selftest else "3000"
    meta = ["--meta-steps", "150"] if a.selftest else []

    if "known" in blocks:
        for si, sp in enumerate(known["splits"]):
            for k in known["ks"]:
                for sd in seeds:
                    name = f"split{si}_K{k:02d}_s{sd}"
                    d = os.path.join(root, "runs", "known", name)
                    jobs.append(("known", f"missing={sp} K={k} seed={sd}", d, g2w(
                        *known["args"], "--missing", sp, "--known-subset", k, "--known-seed", si, "--min-steps", min_steps,
                        "--seed", sd, "--out", d, "--base-cache", os.path.join(cache, f"known_{name}.pt"), *COMMON, *meta)))
    if "fonts" in blocks:
        for s in font_settings:
            for sp in splits_for(settings[s], n_splits):
                for sd in seeds:
                    d = os.path.join(root, "runs", "fonts", s, f"{tag(sp)}_s{sd}")
                    bc = os.path.join(cache, f"{s}_{tag(sp)}_s{sd}.pt") if a.selftest else paper_cache(s, sp, sd)
                    jobs.append(("fonts", f"{s} missing={sp} seed={sd}", d, g2w(
                        *settings[s]["args"], "--missing", sp, "--seed", sd, "--out", d, "--base-cache", bc,
                        "--font-sweep", FONT_COUNTS, "--font-reps", font_reps, "--font-pool", "80", "--skip-learned", *COMMON)))
    if "arch" in blocks:
        for s in settings:
            if a.quick and s not in ("mnist", "qd_shapes"):
                continue
            for sp in splits_for(settings[s], n_splits):
                for sd in arch_seeds:
                    d = os.path.join(root, "runs", "arch", "resnet18", s, f"{tag(sp)}_s{sd}")
                    jobs.append(("arch", f"resnet18 {s} missing={sp} seed={sd}", d, g2w(
                        *settings[s]["args"], "--missing", sp, "--seed", sd, "--arch", "resnet18", "--out", d,
                        "--base-cache", os.path.join(cache, f"resnet18_{s}_{tag(sp)}_s{sd}.pt"), *COMMON, *meta)))
                    # reference with the first backbone: taken from run_paper.py when it exists
                    if a.selftest or not is_done(os.path.join(PAPER, "runs", s, f"{tag(sp)}_s{sd}")):
                        d = os.path.join(root, "runs", "arch", "cnn", s, f"{tag(sp)}_s{sd}")
                        bc = os.path.join(cache, f"{s}_{tag(sp)}_s{sd}.pt") if a.selftest else paper_cache(s, sp, sd)
                        jobs.append(("arch", f"cnn {s} missing={sp} seed={sd}", d, g2w(
                            *settings[s]["args"], "--missing", sp, "--seed", sd, "--out", d, "--base-cache", bc, *COMMON, *meta)))
    if "embed" in blocks:
        for s in settings:
            sp = settings[s]["canonical"]
            d = os.path.join(root, "runs", "embed", s)
            bc = os.path.join(cache, f"{s}_{tag(sp)}_s0.pt") if a.selftest else paper_cache(s, sp, 0)
            jobs.append(("embed", f"{s} missing={sp}", d, g2w(
                *settings[s]["args"], "--missing", sp, "--seed", 0, "--out", d, "--base-cache", bc, "--save-embed",
                "--embed-per-class", per_class, "--skip-learned", *COMMON)))
    return jobs


def run_all(a, root):
    jobs = build_jobs(a, root)
    if any("--templates-dir" in cmd for _, _, _, cmd in jobs) and not os.path.isdir("templates"):
        subprocess.run([sys.executable, os.path.join(HERE, "make_templates.py"), "--classes", ANIMALS, "--out", "templates"], check=True)
    todo = sum(not is_done(d) for _, _, d, _ in jobs)
    print(f"{len(jobs)} runs in total, {todo} still to do")
    t0, failed = time.time(), 0
    for i, (block, text, d, cmd) in enumerate(jobs):
        if is_done(d):
            print(f"[{i + 1}/{len(jobs)}] {block}: {text}: already done")
            continue
        print(f"\n[{i + 1}/{len(jobs)}] {block}: {text}   (elapsed {(time.time() - t0) / 60:.0f} min)", flush=True)
        os.makedirs(d, exist_ok=True)
        log = os.path.join(d, "log.txt")
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
        with open(log, "w", encoding="utf-8") as f:
            r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
        if r.returncode != 0:
            failed += 1
            print(f"   FAILED (see {log}); continuing with the next run")
            continue
        with open(log, encoding="utf-8", errors="replace") as f:
            keep = ("glyph_imprint_mp ", "geo_shift_mp ", "geo_meta ", "real_5shot_mp ", "oracle_mp ")
            lines = [l.rstrip() for l in f if l.startswith(keep) or "base model accuracy" in l]
        print("   " + "\n   ".join(lines))
    print(f"\nall runs finished in {(time.time() - t0) / 60:.0f} min, {failed} failed")
    if failed:
        print("start the same command again to repeat the failed runs")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", default="known,fonts,arch,embed", help="blocks to run")
    p.add_argument("--arch-seeds", type=int, default=1, help="seeds per split for the ResNet-18 block")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--selftest", action="store_true")
    p.add_argument("--figures", action="store_true", help="only build tables / figures")
    p.add_argument("--no-tsne", action="store_true", help="use PCA instead of t-SNE for the atlas (faster)")
    a = p.parse_args()
    root = "results_selftest" if a.selftest else "results_ext"
    if not a.figures:
        run_all(a, root)
    import make_figures_ext
    make_figures_ext.build(root, PAPER, tsne=not a.no_tsne)


if __name__ == "__main__":
    main()
