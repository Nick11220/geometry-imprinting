#!/usr/bin/env python
# Geometry imprinting: training-free addition of unseen classes from rendered geometry
# Author: Nikzad Motamedi, IMT Nord Europe
"""
text_statistics.py

Statistics quoted in the text of the manuscript that are not part of a table: variation
between splits and seeds, decomposition of every split, paired differences, and the
confusions, nearest rows and retrieval of the fixed splits (from embed.npz).

Usage
  python text_statistics.py --paper results_paper --ext results_ext > text_statistics.txt
"""
import argparse
import collections
import glob
import json
import os

import numpy as np

S = ["mnist", "emnist", "qd_shapes", "qd_animals"]


def load_runs(paper):
    runs = {}
    for s in S:
        runs[s] = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(paper, "runs", s, "*", "*", "results.json")))]
    return runs


def by_split(rs):
    sp = collections.defaultdict(list)
    for r in rs:
        sp[",".join(r["missing"])].append(r)
    return sp


def variation(runs):
    print("\n== variation of H between splits and between seeds (points)")
    for s in S:
        sp = by_split(runs[s])
        for m in ("glyph_imprint_mp", "geo_shift_mp", "real_5shot_mp", "oracle_mp"):
            means = [np.mean([100 * r["results"][m]["H"] for r in rs]) for rs in sp.values()]
            within = [np.std([100 * r["results"][m]["H"] for r in rs]) for rs in sp.values()]
            print(f"{s:11s} {m:17s} sd between split means {np.std(means):5.2f}   mean sd between seeds {np.mean(within):5.2f}")


def splits(runs):
    print("\n== every split, mean over seeds: known (K), missing (M), identification (id), H, fidelity (cos)")
    for s in S:
        for k, rs in by_split(runs[s]).items():
            out = []
            for m in ("glyph_imprint", "glyph_imprint_mp", "geo_shift_mp", "real_1shot", "oracle_mp"):
                g = lambda key: 100 * np.mean([r["results"][m][key] for r in rs])
                c = np.mean([r["results"][m]["cos_to_oracle"] for r in rs])
                out.append(f"{m}: K {g('acc_known'):5.1f} M {g('acc_missing'):5.1f} id {g('acc_missing_only'):5.1f} H {g('H'):5.1f} cos {c:.2f}")
            print(f"{s:10s} {k:18s} base {100 * np.mean([r['base_acc'] for r in rs]):5.1f} | " + " | ".join(out))


def quoted(runs):
    print("\n== values quoted in the text (MNIST, EMNIST letters, shapes, animals)")

    def mean(s, m, key):
        return 100 * np.mean([r["results"][m][key] for r in runs[s] if m in r["results"]])

    def diff(s, a, b, key="H"):
        return 100 * np.mean([r["results"][a][key] - r["results"][b][key] for r in runs[s] if a in r["results"] and b in r["results"]])

    def show(label, f):
        print(f"{label:46s} " + "  ".join(f"{f(s):8.3f}" for s in S))

    for m in ("geo_meta", "geo_ridge", "geo_mix", "glyph_imprint"):
        show(f"known-class accuracy {m}", lambda s: mean(s, m, "acc_known"))
        show(f"missing-class accuracy {m}", lambda s: mean(s, m, "acc_missing"))
    show("Oracle-MP minus GI-MP", lambda s: diff(s, "oracle_mp", "glyph_imprint_mp"))
    show("GS-MP with calibration minus GS-MP", lambda s: diff(s, "geo_shift_mp_cal", "geo_shift_mp"))
    show("real 5-shot with calibration minus real 5-shot", lambda s: diff(s, "real_5shot_cal", "real_5shot"))
    show("GS-MP + 1 real minus real 1-shot", lambda s: diff(s, "geo_mp+real_1shot", "real_1shot"))
    show("GS-MP + 1 real minus real 5-shot MP", lambda s: diff(s, "geo_mp+real_1shot", "real_5shot_mp"))
    show("GI-MP on the runs with CLIP", lambda s: 100 * np.mean([r["results"]["glyph_imprint_mp"]["H"] for r in runs[s] if "clip_text" in r["results"]]))
    show("Oracle-MP on the runs with CLIP", lambda s: 100 * np.mean([r["results"]["oracle_mp"]["H"] for r in runs[s] if "clip_text" in r["results"]]))
    show("known-class loss with GI-MP", lambda s: 100 * np.mean([r["base_acc"] - r["results"]["glyph_imprint_mp"]["acc_known"] for r in runs[s]]))
    show("known-class loss with Oracle-MP", lambda s: 100 * np.mean([r["base_acc"] - r["results"]["oracle_mp"]["acc_known"] for r in runs[s]]))
    show("H of the linear pixel model", lambda s: 100 * np.mean([r["linear_pixel"]["H"] for r in runs[s]]))


def embeddings(ext):
    print("\n== fixed splits, first seed (embed.npz)")
    for s in S:
        f = sorted(glob.glob(os.path.join(ext, "runs", "embed", s, "*", "embed.npz")) + glob.glob(os.path.join(ext, "embed", s, "*", "embed.npz")))
        if not f:
            print(f"{s}: no embed.npz found")
            continue
        E = np.load(f[-1], allow_pickle=True)
        names = [str(n) for n in E["names"]]
        miss, known = list(E["missing"]), list(E["known"])
        lab, pred = E["label"], E["pred"]
        print(f"\n{s}: missing {[names[m] for m in miss]}, {len(lab)} test images")
        print("  accuracy on each missing class (full test set):", {names[m]: round(100 * float(a), 1) for m, a in zip(miss, E["acc_missing_class"])})
        for m in miss:
            idx = lab == m
            vals, cnt = np.unique(pred[idx], return_counts=True)
            o = np.argsort(-cnt)[:4]
            print(f"  images of {names[m]:>9} (n = {int(idx.sum())}) assigned to " + ", ".join(f"{names[v]} {c}" for v, c in zip(vals[o], cnt[o])))
        rate = sorted(((float(np.isin(pred[lab == c], miss).mean()), names[c]) for c in known), reverse=True)
        print("  known classes losing images to a missing class: " + ", ".join(f"{n} {100 * r:.1f}%" for r, n in rate[:5]))
        isk = np.isin(lab, known)
        print(f"  share of all known-class images assigned to a missing class: {100 * float(np.isin(pred[isk], miss).mean()):.1f}%")
        rows = E["rows_imprint"] / np.linalg.norm(E["rows_imprint"], axis=1, keepdims=True)
        wk = E["w_known"] / np.linalg.norm(E["w_known"], axis=1, keepdims=True)
        orc = E["oracle"] / np.linalg.norm(E["oracle"], axis=1, keepdims=True)
        own, var, top = E["row_owner"], [str(v) for v in E["row_variant"]], E["top_label"]
        for i, (r, o, v) in enumerate(zip(rows, own, var)):
            sim = wk @ r
            t = np.argsort(-sim)[:3]
            near = collections.Counter(names[l] for l in top[i][:8])
            print(f"  prototype {names[o]} ({v}): cosine to the class centroid {float(orc[o] @ r):.2f}; nearest known rows " +
                  ", ".join(f"{names[known[j]]} {sim[j]:.2f}" for j in t) + f"; 8 nearest test images {dict(near)}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--paper", default="results_paper")
    p.add_argument("--ext", default="results_ext")
    a = p.parse_args()
    runs = load_runs(a.paper)
    print("runs per setting:", {s: len(runs[s]) for s in S})
    variation(runs)
    splits(runs)
    quoted(runs)
    embeddings(a.ext)


if __name__ == "__main__":
    main()
