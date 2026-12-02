#!/usr/bin/env python3
"""Write the data figures as standalone pgfplots sources (paper/figures/Fig*.tex).

Every plotted value is read from paper/data (derived by the tools/derive_*.py
scripts from frozen result files). Nothing is typed by hand. Compile with
tools/build_figures.sh.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
DATA = HERE / "data"
FIG = HERE / "figures"
DS = ["cifar100", "cub200", "miniimagenet"]
DSN = {"cifar100": "CIFAR-100", "cub200": "CUB-200", "miniimagenet": "miniImageNet"}
SC = ["clip_zeroshot", "simpleshot", "teen", "fecam", "ranpac", "tip_adapter", "bimc_sgl", "bimc_ens"]
SCN = {"clip_zeroshot": "CLIP zero-shot", "simpleshot": "SimpleShot", "teen": "TEEN", "fecam": "FeCAM",
       "ranpac": "RanPAC", "tip_adapter": "Tip-Adapter", "bimc_sgl": "BiMC", "bimc_ens": "BiMC-Ens"}
SCOL = {"clip_zeroshot": "sZS", "simpleshot": "sSS", "teen": "sTEEN", "fecam": "sFC", "ranpac": "sRP",
        "tip_adapter": "sTIP", "bimc_sgl": "sSGL", "bimc_ens": "sENS"}
SMARK = {"clip_zeroshot": "o", "simpleshot": "square", "teen": "triangle", "fecam": "diamond", "ranpac": "star",
         "tip_adapter": "x", "bimc_sgl": "pentagon", "bimc_ens": "otimes"}
FILLED = {"o": "*", "square": "square*", "triangle": "triangle*", "diamond": "diamond*", "star": "star",
          "x": "x", "pentagon": "pentagon*", "otimes": "otimes*"}
DMARK = {"cifar100": "*", "cub200": "triangle*", "miniimagenet": "square*"}

HEAD = r"""\documentclass[border=2pt]{standalone}
\input{figstyle}
\begin{document}
"""
TAIL = "\\end{document}\n"


def load(name):
    return json.loads((DATA / name).read_text())


def panel_frame(x0, y0, x1, y1, color, title):
    return (f"\\draw[rounded corners=6pt, dashed, line width=0.7pt, dash pattern=on 3.5pt off 2pt, "
            f"draw={color}!60, fill={color}!4] ({x0},{y0}) rectangle ({x1},{y1});\n"
            f"\\node[anchor=north west, font=\\small\\bfseries, text={color}!70!black, inner sep=0pt] "
            f"at ({x0 + 0.18},{y1 - 0.14}) {{{title}}};\n")


# --------------------------------------------------------------------- Fig 1 and Fig 2 (introduction)
# These two figures use their own quiet style (figures/figstyle_clean.tex), not the house style above.
CLEAN = r"""\documentclass[border=4pt]{standalone}
\input{figstyle_clean}
\begin{document}
"""
FAMILY_TEXT = {"clip_zeroshot", "tip_adapter", "bimc_sgl", "bimc_ens"}   # score classes with class-name text


def _mean_sd(v):
    m = sum(v) / len(v)
    return m, math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1))


def _dprime(a, b):
    ma, sa = _mean_sd(a)
    mb, sb = _mean_sd(b)
    return (ma - mb) / math.sqrt(0.5 * (sa * sa + sb * sb))


def _kde(vals, grid):
    n = len(vals)
    h = 1.06 * _mean_sd(vals)[1] * n ** -0.2
    c = 1.0 / (n * h * math.sqrt(2 * math.pi))
    return [c * sum(math.exp(-0.5 * ((g - v) / h) ** 2) for v in vals) for g in grid]


def _spearman(a, b):
    def ranks(v):
        order = sorted(range(len(v)), key=lambda k: v[k])
        r = [0.0] * len(v)
        k = 0
        while k < len(v):
            l = k
            while l + 1 < len(v) and v[order[l + 1]] == v[order[k]]:
                l += 1
            for q in range(k, l + 1):
                r[order[q]] = (k + l) / 2 + 1
            k = l + 1
        return r
    ra, rb = ranks(a), ranks(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    return num / math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb))


def _pts(rows):
    return " ".join(f"({r['xy'][0]:.5f},{r['xy'][1]:.5f})" for r in rows)


def fig_geometry():
    """Fig 3: two real CUB-200 pairs in the exact (prototype difference, comparative axis) plane,
    with each class's density along both axes in the margins. Panels are stacked so that all text is 8 pt."""
    cases = {(p["truth"], p["rival"]): p for p in load("probe/case_cub200.json")["pairs"]}
    sc = "simpleshot"
    panels = [
        (cases[(142, 144)], "A", "both new", ["caspian_tern_usfws.jpg", "elegant_tern_usfws.jpg"],
         ["Caspian Tern", "Elegant Tern"], ["new, 5 images", "new, 5 images"], ["Caspian", "Elegant"],
         "\\ldots{} a massive, thick bright red bill tipped with black \\ldots"),
        (cases[(106, 28)], "B", "new against base", ["common_raven_usfws.jpg", "american_crow_usfws.jpg"],
         ["Common Raven", "American Crow"], ["new, 5 images", "base, 30 images"], ["Raven", "Crow"],
         "\\ldots{} a very thick, heavy black bill \\ldots{} shaggy throat feathers \\ldots"),
    ]
    SW, SH, MG, GAP = 10.0, 3.5, 0.85, 0.08          # scatter size, marginal depth, gap (cm)
    PH = SH + GAP + MG + 1.35                        # panel pitch (vertical)
    stats = {}
    t = [CLEAN, "\\begin{tikzpicture}\n"]
    for k, (p, letter, kind, photos, names, roles, short, quote) in enumerate(panels):
        sx, sy = 0.55, (1 - k) * PH + 0.85           # scatter origin; panel A on top
        i, j = p["truth"], p["rival"]
        T = p["test"]
        A = [r for r in T if r["label"] == i]
        B = [r for r in T if r["label"] == j]
        conf = [r for r in T if (r["label"] == i and r[sc]["scorer"] == j) or (r["label"] == j and r[sc]["scorer"] == i)]
        rep = [r for r in conf if r[sc]["ours"] == r["label"]]
        brk = [r for r in T if r[sc]["scorer"] == r["label"] and r[sc]["ours"] in (i, j) and r[sc]["ours"] != r["label"]]
        d_vis = _dprime([r["xy"][0] for r in A], [r["xy"][0] for r in B])
        d_txt = _dprime([r["xy"][1] for r in A], [r["xy"][1] for r in B])
        stats[f"{i}:{j}"] = {"n": len(T), "confused": len(conf), "repaired": len(rep), "broken": len(brk),
                             "dprime_axis": d_txt, "dprime_visual": d_vis, "cos_axis_prototype": p["cos_axis_prototype"],
                             "names": [p["truth_name"], p["rival_name"]]}
        xs = [r["xy"][0] for r in T] + [p["proto_truth"][0], p["proto_rival"][0]]
        ys = [r["xy"][1] for r in T] + [p["proto_truth"][1], p["proto_rival"][1]]
        xp, yp = 0.05 * (max(xs) - min(xs)), 0.08 * (max(ys) - min(ys))
        xmin, xmax, ymin, ymax = min(xs) - xp, max(xs) + xp, min(ys) - yp, max(ys) + yp
        top = sy + SH + GAP + MG
        # header (the description excerpts are quoted in the caption, the measured values in the text)
        t.append(f"\\node[anchor=base west, inner sep=0pt] at (0,{top + 0.45}) "
                 f"{{\\panel{{({letter})}}\\hspace{{0.5em}}\\ptitle{{{names[0]} vs.\\ {names[1]} ({kind})}}}};\n")
        # scatter
        t.append(f"""\\begin{{axis}}[clean, at={{({sx}cm,{sy}cm)}}, width={SW}cm, height={SH}cm, scale only axis,
  axis lines=box, axis line style={{hair, line width=0.6pt}}, xtick=\\empty, ytick=\\empty,
  xmin={xmin:.5f}, xmax={xmax:.5f}, ymin={ymin:.5f}, ymax={ymax:.5f}, clip=false]
""")
        for rows, col in ((A, "clsA"), (B, "clsB")):
            plain = [r for r in rows if r not in conf]
            miss = [r for r in rows if r in conf and r not in rep]
            fixed = [r for r in rows if r in rep]
            if plain:
                t.append(f"\\addplot[only marks, mark=*, mark size=1.5pt, mark options={{draw=none, fill={col}, fill opacity=0.55}}] coordinates {{{_pts(plain)}}};\n")
            if miss:
                t.append(f"\\addplot[only marks, mark=o, mark size=1.8pt, mark options={{draw={col}, line width=0.75pt}}] coordinates {{{_pts(miss)}}};\n")
            if fixed:
                t.append(f"\\addplot[only marks, mark=*, mark size=2.0pt, mark options={{draw=ink, line width=0.8pt, fill={col}}}] coordinates {{{_pts(fixed)}}};\n")
        if brk:
            t.append(f"\\addplot[only marks, mark=x, mark size=2.4pt, mark options={{draw=ink, line width=0.9pt}}] coordinates {{{_pts(brk)}}};\n")
        for proto, col in ((p["proto_truth"], "clsA"), (p["proto_rival"], "clsB")):
            t.append(f"\\addplot[only marks, mark=diamond*, mark size=3.4pt, mark options={{fill={col}, draw=white, line width=0.6pt}}] "
                     f"coordinates {{({proto[0]:.5f},{proto[1]:.5f})}};\n")
        t.append("\\end{axis}\n")
        t.append(f"\\node[anchor=north, font=\\footnotesize, text=ink] at ({sx + SW / 2},{sy - 0.06}) {{visual prototype difference}};\n")
        t.append(f"\\node[anchor=north west, font=\\footnotesize, text=clsB] at ({sx},{sy - 0.06}) {{\\sleft{{}} {short[1]}}};\n")
        t.append(f"\\node[anchor=north east, font=\\footnotesize, text=clsA] at ({sx + SW},{sy - 0.06}) {{{short[0]} \\sright}};\n")
        t.append(f"\\node[anchor=south, rotate=90, font=\\footnotesize, text=ink] at ({sx - 0.06},{sy + SH / 2}) {{comparative text axis}};\n")
        # marginal densities
        gx = [xmin + (xmax - xmin) * q / 160 for q in range(161)]
        gy = [ymin + (ymax - ymin) * q / 160 for q in range(161)]
        dA, dB = _kde([r["xy"][0] for r in A], gx), _kde([r["xy"][0] for r in B], gx)
        eA, eB = _kde([r["xy"][1] for r in A], gy), _kde([r["xy"][1] for r in B], gy)
        top_d = max(dA + dB) * 1.05
        t.append(f"\\begin{{axis}}[bare, at={{({sx}cm,{sy + SH + GAP}cm)}}, width={SW}cm, height={MG}cm, xmin={xmin:.5f}, xmax={xmax:.5f}, ymin=0, ymax={top_d:.5f}]\n")
        for d, col in ((dA, "clsA"), (dB, "clsB")):
            c = " ".join(f"({g:.5f},{v:.5f})" for g, v in zip(gx, d))
            t.append(f"\\addplot[draw={col}, line width=0.75pt, fill={col}, fill opacity=0.16] coordinates {{{c}}} \\closedcycle;\n")
        t.append(f"\\addplot[draw=faint, line width=0.4pt] coordinates {{({xmin:.5f},0) ({xmax:.5f},0)}};\n")
        t.append("\\end{axis}\n")
        right = max(eA + eB) * 1.05
        t.append(f"\\begin{{axis}}[bare, at={{({sx + SW + GAP}cm,{sy}cm)}}, width={MG}cm, height={SH}cm, xmin=0, xmax={right:.5f}, ymin={ymin:.5f}, ymax={ymax:.5f}]\n")
        for d, col in ((eA, "clsA"), (eB, "clsB")):
            c = " ".join(f"({v:.5f},{g:.5f})" for g, v in zip(gy, d))
            t.append(f"\\addplot[draw={col}, line width=0.75pt, fill={col}, fill opacity=0.16] coordinates {{(0,{gy[0]:.5f}) {c} (0,{gy[-1]:.5f})}} -- cycle;\n")
        t.append(f"\\addplot[draw=faint, line width=0.4pt] coordinates {{(0,{ymin:.5f}) (0,{ymax:.5f})}};\n")
        t.append("\\end{axis}\n")
        # photographs with names beside them; the upper bird is the class the text axis points to
        px = sx + SW + GAP + MG + 0.45
        PS = 1.55
        for m, (ph, col) in enumerate(((photos[0], "clsA"), (photos[1], "clsB"))):
            py = sy + SH - PS if m == 0 else sy
            t.append(f"\\begin{{scope}}\\clip ({px},{py}) rectangle ++({PS},{PS});"
                     f"\\node[anchor=south west, inner sep=0pt] at ({px},{py}) {{\\includegraphics[width={PS}cm]{{assets/{ph}}}}};\\end{{scope}}\n")
            t.append(f"\\draw[{col}, line width=1.4pt] ({px - 0.1},{py + 0.05}) -- ++(0,{PS - 0.1});\n")
            t.append(f"\\node[anchor=west, font=\\footnotesize, text=ink, align=left, inner sep=0pt] at ({px + PS + 0.2},{py + PS / 2}) "
                     f"{{\\textcolor{{{col}}}{{{names[m]}}}\\\\[1pt]\\textcolor{{soft}}{{{roles[m]}}}}};\n")
    # one legend for both panels
    t.append(f"""\\node[anchor=north west, font=\\footnotesize, text=ink, inner sep=0pt] at (0.55,0.02) {{%
\\tikz[baseline=-0.6ex]{{\\fill[clsA, opacity=0.6] (0,0) circle (1.5pt); \\fill[clsB, opacity=0.6] (0.16,0) circle (1.5pt);}}~test image\\quad
\\tikz[baseline=-0.6ex]\\draw[soft, line width=0.75pt] (0,0) circle (1.8pt);~confused by SimpleShot\\quad
\\tikz[baseline=-0.6ex]\\filldraw[fill=faint, draw=ink, line width=0.8pt] (0,0) circle (2pt);~repaired by \\method{{}}\\quad
\\tikz[baseline=-0.6ex]\\draw[ink, line width=0.9pt] (-1.8pt,-1.8pt) -- (1.8pt,1.8pt) (-1.8pt,1.8pt) -- (1.8pt,-1.8pt);~broken by \\method{{}}\\quad
\\tikz[baseline=-0.6ex]\\fill[faint] (0,-2.4pt) -- (1.8pt,0) -- (0,2.4pt) -- (-1.8pt,0) -- cycle;~prototype\\quad
\\tikz[baseline=-0.6ex]\\fill[faint, opacity=0.5] (0,-0.09) rectangle (0.32,0.09);~class density}};
""")
    t.append("\\end{tikzpicture}\n" + TAIL)
    (FIG / "Fig3.tex").write_text("".join(t))
    stats["typical"] = {ds: load("probe_summary.json")["datasets"][ds]["typical"] for ds in DS}
    (DATA / "fig1_summary.json").write_text(json.dumps(stats, indent=1))


def fig_motivation():
    """Fig 2: (A) where the true class ranks when a scorer errs; (B) for decisions the bounded correction
    can reach, how often the pair evidence would repair or break the scorer; (C) net repairs against the gain."""
    probes = load("probe_summary.json")["datasets"]
    prim = load("eight.json")["primary"]
    SCP = [sc for sc in SC if all(sc in probes[ds]["error_locality"] for ds in DS)]
    RK = ["2", "3", "4-5", "6-10", ">10"]
    rank_share, novel_share, top5 = {}, {}, {}
    for ds in DS:
        L = probes[ds]["error_locality"]
        rank_share[ds] = [sum(100.0 * L[sc]["rank"].get(r, 0) / L[sc]["errors"] for sc in SCP) / len(SCP) for r in RK]
        top5[ds] = sum(rank_share[ds][:3])
        novel_share[ds] = sum(100.0 * (1 - L[sc]["by_type"].get("BB", 0) / L[sc]["errors"]) for sc in SCP) / len(SCP)
    # decisions within reach of the correction: |margin| < 2 eta (bins 0-3)
    cell = {}
    for ds in DS:
        for sc in SCP:
            E = probes[ds]["evidence_final_session"][sc]
            W, R = E["scorer_wrong"], E["scorer_right"]
            wn = sum(W[f"bin{b}_n"] for b in range(4)); wf = sum(W[f"bin{b}_fused_for_truth"] for b in range(4))
            rn = sum(R[f"bin{b}_n"] for b in range(4)); rf = sum(R[f"bin{b}_fused_for_truth"] for b in range(4))
            cell[(ds, sc)] = {"repair": 100.0 * wf / wn, "break": 100.0 * (rn - rf) / rn,
                              "net": 100.0 * (wf - (rn - rf)) / (wn + rn), "n_wrong": wn, "n_right": rn,
                              "gain": prim[ds][sc]["paired"]["avg"]["mean"]}
    keys = list(cell)
    rho = _spearman([cell[k]["net"] for k in keys], [cell[k]["gain"] for k in keys])
    Ks = [prim[ds][sc]["operating"]["K"] for ds in DS for sc in SCP]
    n_k25 = sum(k in (2, 5) for k in Ks)
    summary = {"top5_share": top5, "top2_share": {ds: rank_share[ds][0] for ds in DS}, "rank_share": rank_share,
               "novel_touching_share": novel_share, "scorers": SCP, "within_reach": "abs(margin) < 2 eta, final session, 20 draws",
               "cells": {f"{ds}/{sc}": v for (ds, sc), v in cell.items()}, "spearman_net_gain": rho,
               "repair_visual": [min(cell[(ds, sc)]["repair"] for ds in DS for sc in SCP if sc not in FAMILY_TEXT),
                                 max(cell[(ds, sc)]["repair"] for ds in DS for sc in SCP if sc not in FAMILY_TEXT)],
               "repair_text": [min(cell[(ds, sc)]["repair"] for ds in DS for sc in SCP if sc in FAMILY_TEXT),
                               max(cell[(ds, sc)]["repair"] for ds in DS for sc in SCP if sc in FAMILY_TEXT)],
               "break": [min(v["break"] for v in cell.values()), max(v["break"] for v in cell.values())],
               "selected_K_2_or_5": [n_k25, len(Ks)]}
    (DATA / "fig2_summary.json").write_text(json.dumps(summary, indent=1))

    cum = {ds: [sum(rank_share[ds][:q + 1]) for q in range(4)] for ds in DS}      # top 2, 3, 5, 10
    MKS = {"cifar100": "*", "cub200": "triangle*", "miniimagenet": "square*"}
    MSZ = {"cifar100": 1.9, "cub200": 2.3, "miniimagenet": 1.75}
    W, H, HS = 3.95, 4.1, 1.62                     # axis width, height, horizontal gap (cm)
    X = [0.0, W + HS, 2 * (W + HS)]
    ax = ("clean, scale only axis, width={w}cm, height={h}cm, at={{({x}cm,0cm)}}, ymajorgrids, "
          "xlabel style={{yshift=2pt}}, ylabel style={{yshift=-2pt}}, tick align=outside")
    t = [CLEAN, "\\begin{tikzpicture}\n"]

    def letter(k, title):
        t.append(f"\\node[anchor=base west, inner sep=0pt] at ({X[k] - 1.05},{H + 0.45}) "
                 f"{{\\panel{{{chr(65 + k)}}}\\hspace{{0.6em}}\\ptitle{{{title}}}}};\n")

    # (A) cumulative share of errors whose true class is within the top k
    letter(0, "True-class rank")
    t.append(f"\\begin{{axis}}[{ax.format(w=W, h=H, x=X[0])}, xmode=log, xmin=1.8, xmax=11.5, ymin=30, ymax=100, "
             "xtick={2,3,5,10}, xticklabels={2,3,5,10}, ytick={40,60,80,100}, "
             "xlabel={Shortlist size \\textit{k}}, ylabel={Errors with truth in top \\textit{k} (\\%)}]\n")
    t.append("\\fill[hair!60] (axis cs:2,30) rectangle (axis cs:5,100);\n")
    t.append(f"\\node[anchor=north, font=\\footnotesize, text=soft, align=center] at (axis cs:3.16,98.5) {{selected \\textit{{K}}\\\\({n_k25} of {len(Ks)})}};\n")
    shades = {"cifar100": "ink", "cub200": "ink!60", "miniimagenet": "ink!40"}
    for ds in DS:
        c = " ".join(f"({k},{v:.3f})" for k, v in zip((2, 3, 5, 10), cum[ds]))
        t.append(f"\\addplot[{shades[ds]}, line width=0.85pt, mark={MKS[ds]}, mark size={MSZ[ds]}pt, "
                 f"mark options={{draw=white, line width=0.3pt}}] coordinates {{{c}}};\n")
    for q, ds in enumerate(DS):       # small legend in the empty lower right
        y = 50 - q * 6.5
        t.append(f"\\addplot[only marks, {shades[ds]}, mark={MKS[ds]}, mark size={MSZ[ds]}pt, mark options={{draw=white, line width=0.3pt}}, forget plot] "
                 f"coordinates {{(4.15,{y})}};\n")
        t.append(f"\\node[anchor=west, font=\\footnotesize, text=ink, inner sep=1pt] at (axis cs:4.45,{y}) {{{DSN[ds]}}};\n")
    t.append("\\end{axis}\n")

    def scatter(key_x, key_y):
        for fam_text in (False, True):
            col = "txtF" if fam_text else "visF"
            for ds in DS:
                c = " ".join(f"({cell[(ds, sc)][key_x]:.3f},{cell[(ds, sc)][key_y]:.3f})"
                             for sc in SCP if (sc in FAMILY_TEXT) == fam_text)
                t.append(f"\\addplot[only marks, mark={MKS[ds]}, mark size={MSZ[ds]}pt, "
                         f"mark options={{fill={col}, fill opacity=0.88, draw=white, line width=0.35pt}}] coordinates {{{c}}};\n")

    def fecam_tag(key_x, key_y, where, pad):
        pts = [cell[(ds, "fecam")] for ds in DS]
        if where == "above":
            x, y, anchor = sum(p[key_x] for p in pts) / 3, max(p[key_y] for p in pts) + pad, "south"
        else:
            x, y, anchor = min(p[key_x] for p in pts) - pad, sum(p[key_y] for p in pts) / 3, "east"
        t.append(f"\\node[anchor={anchor}, font=\\footnotesize, text=soft, inner sep=1pt] at (axis cs:{x:.3f},{y:.3f}) {{FeCAM}};\n")

    # (B) repair versus break, within reach of the correction
    letter(1, "Repairs and breaks")
    t.append(f"\\begin{{axis}}[{ax.format(w=W, h=H, x=X[1])}, xmin=0, xmax=16, ymin=15, ymax=105, "
             "xtick={0,5,10,15}, ytick={20,40,60,80,100}, "
             "xlabel={Break rate (\\%)}, ylabel={Repair rate (\\%)}]\n")
    t.append("\\addplot[faint, dash pattern=on 1.6pt off 1.6pt, line width=0.5pt] coordinates {(0,50) (16,50)};\n")
    t.append("\\node[anchor=south west, font=\\footnotesize, text=soft, inner sep=1.5pt] at (axis cs:0.2,50) {coin flip};\n")
    scatter("break", "repair")
    fecam_tag("break", "repair", "above", 1.0)
    t.append("\\end{axis}\n")

    # (C) net repair rate versus realised gain
    letter(2, "Net repairs and gain")
    t.append(f"\\begin{{axis}}[{ax.format(w=W, h=H, x=X[2])}, xmin=0, xmax=92, ymin=0, ymax=10.5, "
             "xtick={0,20,40,60,80}, ytick={0,2,4,6,8,10}, "
             "xlabel={Net repair rate (\\%)}, ylabel={Gain in Avg (points)}]\n")
    scatter("net", "gain")
    fecam_tag("net", "gain", "left", 2.0)
    t.append(f"\\node[anchor=north west, font=\\footnotesize, text=ink, inner sep=2pt] at (axis cs:2,10.4) {{Spearman \\srho{{}} = {rho:.2f}}};\n")
    t.append("\\end{axis}\n")

    # one legend line
    sw = lambda ds: ("\\tikz[baseline=-0.6ex]\\fill[soft] (0,0) circle (1.9pt);" if ds == "cifar100" else
                     "\\tikz[baseline=-0.6ex]\\fill[soft] (-2.3pt,-1.7pt) -- (2.3pt,-1.7pt) -- (0,2.3pt) -- cycle;" if ds == "cub200" else
                     "\\tikz[baseline=-0.6ex]\\fill[soft] (-1.7pt,-1.7pt) rectangle (1.7pt,1.7pt);")
    t.append(f"\\node[anchor=north, font=\\footnotesize, text=ink] at ({X[1] + W / 2},-1.15) {{%\n"
             f"\\tikz[baseline=-0.6ex]\\fill[visF] (0,0) circle (2.2pt);~scorers comparing visual prototypes\\quad "
             f"\\tikz[baseline=-0.6ex]\\fill[txtF] (0,0) circle (2.2pt);~scorers using class-name text\\qquad "
             + "\\quad ".join(f"{sw(ds)}~{DSN[ds]}" for ds in DS) + "};\n")
    t.append("\\end{tikzpicture}\n" + TAIL)
    # Fig2.tex itself is drawn by tools/make_fig2.py from data/fig2_summary.json (house style).


# --------------------------------------------------------------------- Fig 4: session curves
CURVE_SC = ["clip_zeroshot", "ranpac", "bimc_ens"]
YR = {"cifar100": (40, 90), "cub200": (40, 90), "miniimagenet": (55, 98)}


def fig_sessions(curve_sc=None, out="Fig4.tex"):
    curve_sc = curve_sc or CURVE_SC
    prim = load("eight.json")["primary"]
    t = [HEAD, "\\begin{tikzpicture}\n\\begin{groupplot}[group style={group size=3 by 1, horizontal sep=1.25cm},\n"
         "  plos, width=5.1cm, height=4.0cm, scale only axis=false, xlabel={Session}, ylabel={Accuracy (\\%)}]\n"]
    for d_i, ds in enumerate(DS):
        T = len(prim[ds]["bimc_ens"]["scorer"]["acc"])
        lo, hi = YR[ds]
        t.append(f"\\nextgroupplot[title={{({chr(65 + d_i)}) {DSN[ds]}}}, xmin=-0.3, xmax={T - 0.7}, xtick={{0,...,{T - 1}}}, ymin={lo}, ymax={hi}]\n")
        for sc in curve_sc:
            a = prim[ds][sc]
            col, mk = SCOL[sc], SMARK[sc]
            s_c = " ".join(f"({k},{v:.3f})" for k, v in enumerate(a["scorer"]["acc"]))
            o_c = " ".join(f"({k},{v:.3f})" for k, v in enumerate(a["ours"]["acc"]))
            t.append(f"\\addplot[{col}, densely dashed, line width=0.8pt, mark={mk}, mark size=1.5pt, mark options={{solid}}] coordinates {{{s_c}}};\n")
            fm = FILLED[mk]
            t.append(f"\\addplot[{col}, line width=1.5pt, mark={fm}, mark size=1.7pt] coordinates {{{o_c}}};\n")
    t.append("\\end{groupplot}\n")
    leg = []
    for sc in curve_sc:
        col, mk = SCOL[sc], SMARK[sc]
        leg.append(f"\\mbox{{\\tikz[baseline=-0.6ex]\\draw[{col}, densely dashed, line width=0.8pt] plot[mark={mk}, mark size=1.5pt, mark options={{solid}}] coordinates {{(0,0) (0.25,0) (0.5,0)}}; {SCN[sc]}\\quad "
                   f"\\tikz[baseline=-0.6ex]\\draw[{col}, line width=1.5pt] plot[mark={FILLED[mk]}, mark size=1.7pt] coordinates {{(0,0) (0.25,0) (0.5,0)}}; {SCN[sc]} + \\method{{}}}}\\qquad")
    t.append("\\node[anchor=north, font=\\footnotesize, text width=16cm, align=center] at ($(group c2r1.south)+(0,-0.85cm)$) {" + " ".join(leg) + "};\n")
    t.append("\\end{tikzpicture}\n" + TAIL)
    (FIG / out).write_text("".join(t))


# --------------------------------------------------------------------- Fig 5: support budget
def fig_shots():
    shots = load("eight.json")["shots"]
    t = [HEAD, "\\begin{tikzpicture}\n\\begin{groupplot}[group style={group size=3 by 1, horizontal sep=1.2cm},\n"
         "  plos, width=5.1cm, height=3.7cm, xmode=log, xtick={1,3,5,10,20}, xticklabels={1,3,5,10,20}, xmin=0.85, xmax=23,\n"
         "  xlabel={Images per new class}, ylabel={Gain in Avg (points)}]\n"]
    summary = {}
    for d_i, ds in enumerate(DS):
        t.append(f"\\nextgroupplot[title={{({chr(65 + d_i)}) {DSN[ds]}}}]\n"
                 "\\addplot[black!45, line width=0.5pt, forget plot] coordinates {(0.85,0) (23,0)};\n")
        for sc in SC:
            pts = sorted((int(k), v) for k, v in shots[ds][sc].items())
            summary.setdefault(ds, {})[sc] = {k: v for k, v in pts}
            if not pts:
                continue
            c = " ".join(f"({k:g},{v['mean']:.3f})" for k, v in pts)
            pending = len(pts) < (5 if sc == "fecam" else 6)
            style = "only marks, " if pending else ""
            t.append(f"\\addplot[{style}{SCOL[sc]}, line width=1.0pt, mark={SMARK[sc]}, mark size=1.6pt] coordinates {{{c}}};\n")
    t.append("\\end{groupplot}\n")
    leg = " ".join(f"\\mbox{{\\tikz[baseline=-0.6ex]\\draw[{SCOL[sc]}, line width=1.0pt] plot[mark={SMARK[sc]}, mark size=1.6pt] coordinates {{(0,0) (0.25,0) (0.5,0)}}; {SCN[sc]}}}\\quad" for sc in SC)
    t.append("\\node[anchor=north, font=\\footnotesize, text width=16cm, align=center] at ($(group c2r1.south)+(0,-0.85cm)$) {" + leg + "};\n")
    t.append("\\end{tikzpicture}\n" + TAIL)
    (FIG / "Fig5.tex").write_text("".join(t))
    (DATA / "fig6_summary.json").write_text(json.dumps(summary, indent=1))


# --------------------------------------------------------------------- Fig 6: sensitivity
def fig_sensitivity():
    sens = load("eight.json")["sensitivity"]
    ks = [("k002", 2), ("k005", 5), ("k010", 10), ("k015", 15), ("k020", 20), ("k030", 30), ("k040", 40)]
    es = [("e000", 0), ("e025", 0.25), ("e050", 0.5), ("e075", 0.75), ("e100", 1.0), ("e125", 1.25), ("e150", 1.5), ("e200", 2.0)]
    prim = load("eight.json")["primary"]
    t = [HEAD, "\\begin{tikzpicture}\n\\begin{groupplot}[group style={group size=3 by 2, horizontal sep=1.2cm, vertical sep=1.45cm},\n"
         "  plos, width=5.1cm, height=3.3cm, ylabel={Gain in Avg (points)}]\n"]
    for row in range(2):
        for d_i, ds in enumerate(DS):
            if row == 0:
                t.append(f"\\nextgroupplot[title={{({chr(65 + d_i)}) {DSN[ds]}: shortlist size}}, xmode=log, xtick={{2,5,10,20,40}}, xticklabels={{2,5,10,20,40}}, xlabel={{$K$ (strength fixed)}}]\n")
                grid = ks
            else:
                t.append(f"\\nextgroupplot[title={{({chr(68 + d_i)}) {DSN[ds]}: strength}}, xtick={{0,0.5,1,1.5,2}}, xlabel={{$\\eta$ / selected $\\eta$ ($K$ fixed)}}]\n")
                grid = es
            t.append("\\addplot[black!45, line width=0.5pt, forget plot] coordinates {(0,0) (45,0)};\n" if row == 0 else
                     "\\addplot[black!45, line width=0.5pt, forget plot] coordinates {(0,0) (2,0)};\n")
            for sc in SC:
                pts = [(xv, sens[ds][sc][key]["mean"]) for key, xv in grid if key in sens[ds][sc]]
                if not pts:
                    continue
                c = " ".join(f"({x:g},{v:.3f})" for x, v in pts)
                style = "only marks, " if len(pts) < len(grid) else ""
                t.append(f"\\addplot[{style}{SCOL[sc]}, line width=0.9pt, mark={SMARK[sc]}, mark size=1.4pt] coordinates {{{c}}};\n")
                # base-only selected operating point
                if row == 0:
                    K = prim[ds][sc]["operating"]["K"]
                    sel = [v for x, v in pts if x == K]
                    if sel:
                        t.append(f"\\addplot[only marks, mark=*, mark size=2.4pt, oursC, forget plot] coordinates {{({K},{sel[0]:.3f})}};\n")
                else:
                    sel = [v for x, v in pts if x == 1.0]
                    if sel:
                        t.append(f"\\addplot[only marks, mark=*, mark size=2.4pt, oursC, forget plot] coordinates {{(1,{sel[0]:.3f})}};\n")
    t.append("\\end{groupplot}\n")
    leg = " ".join(f"\\mbox{{\\tikz[baseline=-0.6ex]\\draw[{SCOL[sc]}, line width=0.9pt] plot[mark={SMARK[sc]}, mark size=1.4pt] coordinates {{(0,0) (0.25,0) (0.5,0)}}; {SCN[sc]}}}\\quad" for sc in SC)
    leg += " \\mbox{\\tikz[baseline=-0.6ex]\\node[circle, fill=oursC, inner sep=1.7pt]{}; selected on base classes}"
    t.append("\\node[anchor=north, font=\\footnotesize, text width=16cm, align=center] at ($(group c2r2.south)+(0,-0.85cm)$) {" + leg + "};\n")
    t.append("\\end{tikzpicture}\n" + TAIL)
    (FIG / "Fig6.tex").write_text("".join(t))


if __name__ == "__main__":
    fig_geometry()
    fig_motivation()
    fig_sessions()
    fig_sessions(["simpleshot", "teen", "fecam", "tip_adapter", "bimc_sgl"], "S1_Fig.tex")
    # Fig 5 and the support-budget material are written by tools/make_shots.py.
    fig_sensitivity()
