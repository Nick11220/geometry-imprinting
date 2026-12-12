#!/usr/bin/env python
# Geometry imprinting: training-free addition of unseen classes from rendered geometry
# Author: Nikzad Motamedi, IMT Nord Europe
"""
gen_tables.py

LaTeX bodies of the tables of the manuscript, written from the result files so that no number is
typed by hand. Also writes numbers.json (every value quoted in the text is checked against it).

Usage
  python gen_tables.py --paper results_paper --ext results_ext --out paper_tables
"""
import argparse
import collections
import csv
import glob
import json
import os

import numpy as np

S = ["mnist", "emnist", "qd_shapes", "qd_animals"]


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


def pm(mu, sd):
    return f"\\pmsd{{{mu:.1f}}}{{{sd:.1f}}}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--paper", default="results_paper")
    p.add_argument("--ext", default="results_ext")
    p.add_argument("--out", default="paper_tables")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    runs = load_paper_runs(a.paper)
    N = {}  # numbers.json

    def stat(s, m, key):
        v = [100 * r["results"][m][key] for r in runs[s] if m in r["results"]]
        return float(np.mean(v)), float(np.std(v)), len(v)

    # ---------------------------------------------------------------- main table (H)
    rows = [("no real sample", [("GI", "0", "glyph_imprint"), ("GI-MP", "0", "glyph_imprint_mp"), ("GS", "0", "geo_shift"),
                               ("GS-MP", "0", "geo_shift_mp"), ("GS-MP + calibration", "0", "geo_shift_mp_cal"),
                               ("Mix", "0", "geo_mix"), ("Ridge", "0", "geo_ridge"), ("Meta", "0", "geo_meta"),
                               ("CLIP text", "0", "clip_text"), ("CLIP + GI-MP", "0", "clip_geo_imprint_mp")]),
            ("real samples", [("Real 1-shot", "1", "real_1shot"), ("GS-MP + real 1-shot", "1", "geo_mp+real_1shot"),
                           ("Real 5-shot", "5", "real_5shot"), ("Real 5-shot MP", "5", "real_5shot_mp"),
                           ("Real 5-shot + calibration", "5", "real_5shot_cal")]),
            ("oracle", [("Oracle", "all", "oracle_imprint"), ("Oracle-MP", "all", "oracle_mp"), ("CLIP oracle", "all", "clip_oracle")])]
    out = []
    for gi, (group, items) in enumerate(rows):
        if gi:
            out.append("\\midrule")
        for i, (lab, k, m) in enumerate(items):
            cells = []
            for s in S:
                mu, sd, n = stat(s, m, "H")
                N[f"H/{s}/{m}"] = [round(mu, 2), round(sd, 2), n]
                cells.append(pm(mu, sd))
            head = f"\\multirow{{{len(items)}}}{{*}}{{\\rotatebox{{90}}{{{group}}}}}" if i == 0 else ""
            out.append(f"{head} & {lab} & {k} & " + " & ".join(cells) + " \\\\")
    open(os.path.join(a.out, "tab_main.tex"), "w").write("\n".join(out) + "\n")

    # ---------------------------------------------------------------- known / missing accuracy
    items = [("GI", "glyph_imprint"), ("GI-MP", "glyph_imprint_mp"), ("GS-MP", "geo_shift_mp"), ("GS-MP + calibration", "geo_shift_mp_cal"),
             ("Real 1-shot", "real_1shot"), ("Real 5-shot MP", "real_5shot_mp"), ("Oracle-MP", "oracle_mp")]
    base = {s: (100 * np.mean([r["base_acc"] for r in runs[s]]), 100 * np.std([r["base_acc"] for r in runs[s]])) for s in S}
    for s in S:
        N[f"base/{s}"] = [round(float(base[s][0]), 2), round(float(base[s][1]), 2)]
    out = ["Before addition & " + " & ".join(f"{base[s][0]:.1f} & -- & --" for s in S) + " \\\\", "\\midrule"]
    for lab, m in items:
        cells = []
        for s in S:
            k, ms_, idn = stat(s, m, "acc_known")[0], stat(s, m, "acc_missing")[0], stat(s, m, "acc_missing_only")[0]
            N[f"known/{s}/{m}"], N[f"missing/{s}/{m}"], N[f"ident/{s}/{m}"] = round(k, 2), round(ms_, 2), round(idn, 2)
            cells.append(f"{k:.1f} & {ms_:.1f} & {idn:.1f}")
        out.append(f"{lab} & " + " & ".join(cells) + " \\\\")
    open(os.path.join(a.out, "tab_known_missing.tex"), "w").write("\n".join(out) + "\n")
    for s in S:
        for m in ("geo_ridge", "geo_meta", "geo_mix", "geo_shift", "real_5shot", "oracle_imprint", "geo_mp+real_1shot", "real_1shot_mp"):
            N[f"known/{s}/{m}"] = round(stat(s, m, "acc_known")[0], 2)
            N[f"missing/{s}/{m}"] = round(stat(s, m, "acc_missing")[0], 2)
            N[f"ident/{s}/{m}"] = round(stat(s, m, "acc_missing_only")[0], 2)
        for m in ("glyph_imprint", "glyph_imprint_mp", "geo_shift", "geo_shift_mp", "geo_ridge", "geo_meta", "geo_mix", "real_1shot", "real_5shot",
                  "real_5shot_mp"):
            v = [r["results"][m]["cos_to_oracle"] for r in runs[s]]
            N[f"cos/{s}/{m}"] = [round(float(np.mean(v)), 3), round(float(np.std(v)), 3)]
        v = [r["linear_pixel"]["cos_pred_vs_true"] for r in runs[s]]
        N[f"cos_pixel/{s}"] = [round(float(np.mean(v)), 3), round(float(np.std(v)), 3)]
        N[f"H_pixel/{s}"] = round(100 * float(np.mean([r["linear_pixel"]["H"] for r in runs[s]])), 2)
        for m in ("geo_ridge", "geo_meta", "geo_mix", "geo_shift"):
            d = [100 * (r["results"][m]["H"] - r["results"]["glyph_imprint"]["H"]) for r in runs[s]]
            N[f"diffGI/{s}/{m}"] = [round(float(np.mean(d)), 2), int(sum(x > 0 for x in d))]

    # ---------------------------------------------------------------- per-split table (appendix)
    lab = {"mnist": "MNIST", "emnist": "EMNIST letters", "qd_shapes": "QuickDraw shapes", "qd_animals": "QuickDraw animals"}
    canon = {"mnist": "3,7", "emnist": "A,J,D,M", "qd_shapes": "triangle,hexagon", "qd_animals": "cow,dog"}
    cols = ["glyph_imprint", "glyph_imprint_mp", "geo_shift_mp", "real_1shot", "real_5shot", "real_5shot_mp", "oracle_mp"]
    out = []
    for si, s in enumerate(S):
        sp = collections.defaultdict(list)
        for r in runs[s]:
            sp[frozenset(r["missing"])].append(r)
        keys = sorted(sp, key=lambda k: (k != frozenset(canon[s].split(",")), sorted(k)))
        if si:
            out.append("\\midrule")
        for i, k in enumerate(keys):
            rs = sp[k]
            names = [n for n in rs[0]["names"] if n in k]
            vals = [100 * np.mean([r["results"][m]["H"] for r in rs]) for m in cols]
            cos = np.mean([r["results"]["glyph_imprint_mp"]["cos_to_oracle"] for r in rs])
            N[f"split/{s}/{','.join(names)}"] = {m: round(float(v), 2) for m, v in zip(cols, vals)} | {"cos": round(float(cos), 3), "n": len(rs)}
            head = f"\\multirow{{{len(keys)}}}{{*}}{{{lab[s]}}}" if i == 0 else ""
            out.append(f"{head} & \\{{{', '.join(names)}\\}} & " + " & ".join(f"{v:.1f}" for v in vals) + f" & {cos:.2f} \\\\")
    open(os.path.join(a.out, "tab_splits.tex"), "w").write("\n".join(out) + "\n")

    # ---------------------------------------------------------------- number of known classes
    kc = read_csv(os.path.join(a.ext, "tables", "known_classes.csv"))
    ks = sorted({int(r["n_known"]) for r in kc})
    g = lambda m, k, c: float(next(r for r in kc if r["method"] == m and int(r["n_known"]) == k)[c])
    out = ["Known-class accuracy before addition & " + " & ".join(f"{g('glyph_imprint', k, 'base_acc_mean'):.1f}" for k in ks) + " \\\\", "\\midrule"]
    blocks = [[("GI", "glyph_imprint"), ("GS", "geo_shift"), ("Mix", "geo_mix"), ("Ridge", "geo_ridge"), ("Meta", "geo_meta")],
              [("GI-MP", "glyph_imprint_mp"), ("GS-MP", "geo_shift_mp")],
              [("Real 1-shot", "real_1shot"), ("Real 5-shot", "real_5shot"), ("Real 5-shot MP", "real_5shot_mp"),
               ("Oracle", "oracle_imprint"), ("Oracle-MP", "oracle_mp")]]
    for bi, block in enumerate(blocks):
        if bi:
            out.append("\\midrule")
        for labm, m in block:
            out.append(f"{labm} & " + " & ".join(pm(g(m, k, "H_mean"), g(m, k, "H_std")) for k in ks) + " \\\\")
    out.append("\\midrule")
    for labm, m in (("Ridge minus GI", "geo_ridge"), ("Meta minus GI", "geo_meta"), ("GS minus GI", "geo_shift")):
        out.append(f"{labm} & " + " & ".join(
            pm(g(m, k, "gain_over_imprint_mean"), g(m, k, "gain_over_imprint_std")).replace("\\pmsd{", "\\pmsd{+").replace("{+-", "{$-$")
            for k in ks) + " \\\\")
    open(os.path.join(a.out, "tab_known_classes.tex"), "w").write("\n".join(out) + "\n")
    for r in kc:
        N[f"K/{r['n_known']}/{r['method']}"] = {c: float(r[c]) for c in r if c not in ("n_known", "method")}

    # ---------------------------------------------------------------- backbones
    bb = read_csv(os.path.join(a.ext, "tables", "backbones.csv"))
    g = lambda s, m, c: next(r for r in bb if r["setting"] == s and r["method"] == m)[c]
    sgn = lambda v: ("$-$" if v < 0 else "+") + f"{abs(v):.1f}"
    out = ["Known-class accuracy before addition & " + " & ".join(
        f"{float(g(s, 'base_acc_known', 'cnn_H_mean')):.1f} & {float(g(s, 'base_acc_known', 'resnet18_H_mean')):.1f} & "
        f"{sgn(float(g(s, 'base_acc_known', 'paired_diff_mean')))}" for s in S) + " \\\\", "\\midrule"]
    for labm, m in (("GI-MP", "glyph_imprint_mp"), ("GS-MP", "geo_shift_mp"), ("Meta", "geo_meta"), ("Real 5-shot MP", "real_5shot_mp"),
                    ("Oracle-MP", "oracle_mp")):
        out.append(f"{labm} & " + " & ".join(
            f"{float(g(s, m, 'cnn_H_mean')):.1f} & {float(g(s, m, 'resnet18_H_mean')):.1f} & "
            f"{sgn(float(g(s, m, 'paired_diff_mean')))}\\,{{\\scriptsize$\\pm${float(g(s, m, 'paired_diff_std')):.1f}}}" for s in S) + " \\\\")
    open(os.path.join(a.out, "tab_backbones.tex"), "w").write("\n".join(out) + "\n")
    for r in bb:
        N[f"arch/{r['setting']}/{r['method']}"] = {c: (float(r[c]) if r[c] not in ("",) else None) for c in r if c not in ("setting", "method")}

    # ---------------------------------------------------------------- fonts, retrieval
    for r in read_csv(os.path.join(a.ext, "tables", "fonts.csv")):
        N[f"fonts/{r['setting']}/{r['n_fonts']}/{r['method']}"] = {c: (float(r[c]) if r[c] != "" else None) for c in r
                                                                    if c not in ("setting", "n_fonts", "method")}
    for r in read_csv(os.path.join(a.ext, "tables", "retrieval.csv")):
        N[f"retrieval/{r['setting']}/{r['class']}/{r['variant']}"] = float(r["precision_at_k"])
    # ---------------------------------------------------------------- number of fonts (appendix)
    fc = read_csv(os.path.join(a.ext, "tables", "fonts.csv"))
    nf = ["1", "2", "5", "10", "20", "40"]
    gf = lambda st, m, n, c: float(next(r for r in fc if r["setting"] == st and r["method"] == m and r["n_fonts"] == n)[c])
    out = []
    for bi, (st, lab, meths) in enumerate((("emnist", "EMNIST letters", [("GI", "glyph_imprint"), ("GI-MP", "glyph_imprint_mp"), ("GS-MP", "geo_shift_mp")]),
                                           ("mnist", "MNIST", [("GI", "glyph_imprint"), ("GS", "geo_shift")]))):
        if bi:
            out.append("\\midrule")
        for i, (labm, m) in enumerate(meths):
            first = f"\\multirow{{{len(meths)}}}{{*}}{{{lab}}}" if i == 0 else ""
            out.append(f"{first} & {labm} & " + " & ".join(pm(gf(st, m, n, "H_mean"), gf(st, m, n, "H_std_between_font_draws")) for n in nf) + " \\\\")
    open(os.path.join(a.out, "tab_fonts.tex"), "w").write("\n".join(out) + "\n")

    # ---------------------------------------------------------------- selected hyperparameters (appendix)
    def fmt(v):
        t = f"{v:g}"
        return t.replace("-", "$-$")
    out = []
    for lab, key in (("$\\tau$ of GS", "tau_shift"), ("$\\tau$ of GS-MP", "tau_shift_mp"), ("$\\tau$ of Mix", "tau_mix"),
                     ("$\\lambda$ of Ridge", "ridge_lambda"), ("$\\gamma$ of GS-MP", "gamma_geo"), ("$\\gamma$ of real 5-shot", "gamma_real5")):
        cells = []
        for st in S:
            c = sorted(collections.Counter(float(r["hyperparams"][key]) for r in runs[st]).items(), key=lambda kv: (-kv[1], kv[0]))[:2]
            cells.append(", ".join(f"{fmt(v)} ({n})" for v, n in c))
        out.append(f"{lab} & " + " & ".join(cells) + " \\\\")
    open(os.path.join(a.out, "tab_hparams.tex"), "w").write("\n".join(out) + "\n")

    # ---------------------------------------------------------------- fidelity (cosine to the oracle prototype)
    out = []
    for item in [("GI", "glyph_imprint"), ("GI-MP", "glyph_imprint_mp"), ("GS-MP", "geo_shift_mp"), ("Mix", "geo_mix"),
                 ("Ridge", "geo_ridge"), ("Meta", "geo_meta"), None, ("Real 1-shot", "real_1shot"), ("Real 5-shot", "real_5shot")]:
        if item is None:
            out.append("\\midrule")
            continue
        labm, m = item
        cells = []
        for st in S:
            v = [r["results"][m]["cos_to_oracle"] for r in runs[st]]
            cells.append(f"\\pmsd{{{np.mean(v):.2f}}}{{{np.std(v):.2f}}}")
            N[f"cos/{st}/{m}"] = round(float(np.mean(v)), 3)
        out.append(f"{labm} & " + " & ".join(cells) + " \\\\")
    open(os.path.join(a.out, "tab_fidelity.tex"), "w").write("\n".join(out) + "\n")

    # ---------------------------------------------------------------- learned constructions against GI (paired differences)
    out = []
    for labm, m in (("GS", "geo_shift"), ("Mix", "geo_mix"), ("Ridge", "geo_ridge"), ("Meta", "geo_meta")):
        cells = []
        for st in S:
            d = [100 * (r["results"][m]["H"] - r["results"]["glyph_imprint"]["H"]) for r in runs[st]]
            mu, sd, wins = float(np.mean(d)), float(np.std(d)), int(sum(x > 0 for x in d))
            N[f"paired/{st}/{m}"] = [round(mu, 2), round(sd, 2), wins, len(d)]
            cells.append(("$-$" if mu < 0 else "+") + f"{abs(mu):.1f}\\,{{\\scriptsize$\\pm${sd:.1f}}} & {wins}")
        out.append(f"{labm} & " + " & ".join(cells) + " \\\\")
    open(os.path.join(a.out, "tab_learned.tex"), "w").write("\n".join(out) + "\n")

    # ---------------------------------------------------------------- two-factor analysis (fidelity and separability)
    allr = [(st, r) for st in S for r in runs[st]]

    def r2(X, y):
        X = np.column_stack([np.ones(len(y))] + [np.asarray(x, float) for x in X])
        y = np.asarray(y, float)
        b = np.linalg.lstsq(X, y, rcond=None)[0]
        return float(1 - (y - X @ b).var() / y.var())

    out = []
    for labm, m in (("GI-MP", "glyph_imprint_mp"), ("GS-MP", "geo_shift_mp")):
        cells = []
        for target in ("acc_missing", "H"):
            c = [r["results"][m]["cos_to_oracle"] for _, r in allr]
            o = [r["results"]["oracle_mp"][target] for _, r in allr]
            y = [r["results"][m][target] for _, r in allr]
            v = [r2([c], y), r2([o], y), r2([c, o], y)]
            N[f"r2/{m}/{target}/runs"] = [round(x, 3) for x in v]
            cells += [f"{x:.2f}" for x in v]
        out.append(f"{labm} & " + " & ".join(cells) + " \\\\")
    open(os.path.join(a.out, "tab_r2.tex"), "w").write("\n".join(out) + "\n")
    corr = lambda x, y: float(np.corrcoef(x, y)[0, 1])
    FID = ["glyph_imprint_mp", "geo_shift_mp", "geo_ridge", "geo_meta", "geo_mix"]
    N["r/pooled5/cos_vs_missing"] = round(corr([r["results"][m]["cos_to_oracle"] for _, r in allr for m in FID],
                                               [r["results"][m]["acc_missing"] for _, r in allr for m in FID]), 3)
    for st in S:
        N[f"r/pooled5/{st}"] = round(corr([r["results"][m]["cos_to_oracle"] for r in runs[st] for m in FID],
                                          [r["results"][m]["acc_missing"] for r in runs[st] for m in FID]), 3)
    cv_of = lambda r: r["cv"]["geo_shift_mp"][str(r["hyperparams"]["tau_shift_mp"])]
    N["r/cv_vs_H/geo_shift_mp"] = round(corr([cv_of(r) for _, r in allr], [r["results"]["geo_shift_mp"]["H"] for _, r in allr]), 3)

    json.dump(N, open(os.path.join(a.out, "numbers.json"), "w"), indent=1)
    print("tables written to", a.out, "-", len(N), "entries in numbers.json")


if __name__ == "__main__":
    main()
