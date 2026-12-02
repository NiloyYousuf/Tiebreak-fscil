#!/usr/bin/env python3
"""Fig 2 (motivation) in the house style of Figs 3-6: Times, boxed axes, light grid, one shared legend.

(A) where the true class ranks when a scorer errs; (B) for decisions within reach of the bounded correction,
how often the pair evidence repairs an error or breaks a correct decision, per scorer; (C) net repair rate
against the realised gain. Reads data/fig2_summary.json (written by make_figures.fig_motivation).
"""
from __future__ import annotations
import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
S = json.loads((HERE / "data/fig2_summary.json").read_text())
DS = ["cifar100", "cub200", "miniimagenet"]
DSN = {"cifar100": "CIFAR-100", "cub200": "CUB-200", "miniimagenet": "miniImageNet"}
SC = ["simpleshot", "teen", "fecam", "ranpac", "clip_zeroshot", "tip_adapter", "bimc_sgl", "bimc_ens"]
SCN = {"clip_zeroshot": "CLIP zero-shot", "simpleshot": "SimpleShot", "teen": "TEEN", "fecam": "FeCAM",
       "ranpac": "RanPAC", "tip_adapter": "Tip-Adapter", "bimc_sgl": "BiMC", "bimc_ens": "BiMC-Ens"}
TEXT = {"clip_zeroshot", "tip_adapter", "bimc_sgl", "bimc_ens"}
DCOL = {"cifar100": "dA", "cub200": "dB", "miniimagenet": "dC"}
MK = {"cifar100": "*", "cub200": "triangle*", "miniimagenet": "square*"}
MS = {"cifar100": 1.7, "cub200": 2.1, "miniimagenet": 1.55}

cells = {tuple(k.split("/")): v for k, v in S["cells"].items()}
W, H, GAP = 4.1, 3.6, 1.55
X = [0.0, W + GAP + 0.55, 2 * (W + GAP) + 0.55]
t = [r"""\documentclass[border=3pt]{standalone}
\input{figstyle}
\colorlet{dA}{black!80}
\colorlet{dB}{black!58}
\colorlet{dC}{black!36}
\colorlet{famV}{baseC}
\colorlet{famT}{textC!85}
\begin{document}
\begin{tikzpicture}[font=\footnotesize]
"""]
ax = ("plos, scale only axis, width={w}cm, height={h}cm, at={{({x}cm,0cm)}}, axis background/.style={{fill=white}}, "
      "title={{{title}}}, title style={{at={{(0.5,1)}}, anchor=south, yshift=1pt}}")

# (A) cumulative share of errors whose true class is among the scorer's top k
cum = {ds: [sum(S["rank_share"][ds][:q + 1]) for q in range(4)] for ds in DS}
t.append(r"\begin{axis}[" + ax.format(w=W, h=H, x=X[0], title="(A) Rank of the true class") +
         r", xmode=log, xmin=1.8, xmax=11.5, ymin=30, ymax=100, xtick={2,3,5,10}, xticklabels={2,3,5,10},"
         r" ytick={40,60,80,100}, xmajorgrids, xlabel={Shortlist size $k$}, ylabel={Errors with true class in top $k$ (\%)}]" + "\n")
for ds in DS:
    c = " ".join(f"({k},{v:.3f})" for k, v in zip((2, 3, 5, 10), cum[ds]))
    t.append(f"\\addplot[{DCOL[ds]}, line width=0.9pt, mark={MK[ds]}, mark size={MS[ds]}pt, "
             f"mark options={{draw=white, line width=0.3pt}}] coordinates {{{c}}};\n")
t.append("\\end{axis}\n")

# (B) dot plot per scorer: repair and break rate, mean over datasets with the dataset range
yl = {sc: 8 - i - (0.5 if sc in TEXT else 0) for i, sc in enumerate(SC)}
t.append(r"\begin{axis}[" + ax.format(w=W, h=H, x=X[1], title="(B) Repair and break rates") +
         r", xmin=0, xmax=100, xtick={0,25,50,75,100}, ymin=0.1, ymax=9.45, ytick={" +
         ",".join(f"{yl[s]}" for s in SC) + "}, yticklabels={" + ",".join(SCN[s] for s in SC) + "},"
         r" ymajorgrids=false, xmajorgrids, ytick style={draw=none}, xlabel={Rate within reach of the correction (\%)}]" + "\n")

for sc in SC:
    y = yl[sc]
    for key, col, mk in (("break", "black!45", "square*"), ("repair", "oursC", "*")):
        vals = [cells[(ds, sc)][key] for ds in DS]
        m = sum(vals) / 3
        t.append(f"\\draw[{col}, line width=0.6pt] (axis cs:{min(vals):.2f},{y}) -- (axis cs:{max(vals):.2f},{y});\n")
        t.append(f"\\addplot[only marks, mark={mk}, mark size={1.9 if mk == '*' else 1.6}pt, {col}, "
                 f"mark options={{draw=white, line width=0.3pt}}] coordinates {{({m:.2f},{y})}};\n")
t.append(r"\node[anchor=west, font=\footnotesize\itshape, inner sep=1pt] at (axis cs:1.5,8.85) {Image-based scorers};" + "\n")
t.append(r"\node[anchor=west, font=\footnotesize\itshape, inner sep=1pt] at (axis cs:1.5,4.3) {Text-based scorers};" + "\n")
t.append("\\end{axis}\n")

# (C) net repair rate against the gain in average accuracy
t.append(r"\begin{axis}[" + ax.format(w=W, h=H, x=X[2], title="(C) Net repair rate and gain") +
         r", xmin=0, xmax=90, ymin=0, ymax=10.5, xtick={0,20,40,60,80}, ytick={0,2,4,6,8,10},"
         r" xmajorgrids, xlabel={Net repair rate (\%)}, ylabel={Gain in Avg (points)}]" + "\n")
for fam, col in ((False, "famV"), (True, "famT")):
    for ds in DS:
        c = " ".join(f"({cells[(ds, sc)]['net']:.2f},{cells[(ds, sc)]['gain']:.3f})" for sc in SC if (sc in TEXT) == fam)
        t.append(f"\\addplot[only marks, mark={MK[ds]}, mark size={MS[ds]}pt, mark options={{fill={col}, draw=white, "
                 f"line width=0.3pt}}] coordinates {{{c}}};\n")
t.append("\\end{axis}\n")

# shared legend below the panels
dot = lambda c, m: {"*": f"\\tikz[baseline=-0.6ex]\\fill[{c}] (0,0) circle (2pt);",
                     "s": f"\\tikz[baseline=-0.6ex]\\fill[{c}] (-1.7pt,-1.7pt) rectangle (1.7pt,1.7pt);",
                     "t": f"\\tikz[baseline=-0.6ex]\\fill[{c}] (-2.2pt,-1.6pt) -- (2.2pt,-1.6pt) -- (0,2.2pt) -- cycle;",
                     "b": f"\\tikz[baseline=-0.6ex]\\fill[{c}] (-3pt,-2pt) rectangle (3pt,2pt);"}[m]
items = ([f"{dot(DCOL[ds], m)}~{DSN[ds]}" for ds, m in zip(DS, "*ts")] +
         [f"{dot('oursC', '*')}~repair rate", f"{dot('black!45', 's')}~break rate",
          f"{dot('famV', '*')}~image-based scorers", f"{dot('famT', '*')}~text-based scorers"])
t.append(f"\\node[anchor=north, align=center] at ({(X[2] + W) / 2:.2f},-1.25) {{"
         + "\\quad ".join(items[:3]) + "\\qquad " + "\\quad ".join(items[3:]) + "};\n")
t.append("\\end{tikzpicture}\n\\end{document}\n")
(HERE / "figures/Fig2.tex").write_text("".join(t))
print("wrote figures/Fig2.tex")
