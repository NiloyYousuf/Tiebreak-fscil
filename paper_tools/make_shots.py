#!/usr/bin/env python3
"""Support-budget study: snapshot, Fig 5, S1 session curves, S1 tables and number macros.

Inputs (when present): the reduced per-file summaries collected from the GPU hosts,
experiments/provider-transfer-20261121/collected/v6/summary_*.json. Budgets 1, 3, 10, 15 and 20 come from
v6/shots/k*/results; Tip-Adapter at those budgets comes from v6/tipk/k*/results, which caches the same number
of images for every class (experiments/shots-tipcache-20261129). Budget 5 is the primary study
(collected/v6/primary_summary.json). The snapshot data/shots.json is tracked, so the build also works when
the host summaries are not present.

Writes data/shots.json, figures/Fig5.tex, figures/S1_Shots.tex, generated/tab_shots_<dataset>.tex and the
Shot* macros of generated/numbers_extra.tex (together with the Cmp* macros of the comparison table).
"""
from __future__ import annotations
import glob
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
COL = HERE.parent / "experiments/provider-transfer-20261121/collected/v6"
SNAP = HERE / "data/shots.json"
DS = ["cifar100", "cub200", "miniimagenet"]
DSN = {"cifar100": "CIFAR-100", "cub200": "CUB-200", "miniimagenet": "miniImageNet"}
SC = ["clip_zeroshot", "simpleshot", "teen", "fecam", "ranpac", "tip_adapter", "bimc_sgl", "bimc_ens"]
SCN = {"clip_zeroshot": "CLIP zero-shot", "simpleshot": "SimpleShot", "teen": "TEEN", "fecam": "FeCAM",
       "ranpac": "RanPAC", "tip_adapter": "Tip-Adapter", "bimc_sgl": "BiMC", "bimc_ens": "BiMC-Ens"}
SCOL = {"clip_zeroshot": "sZS", "simpleshot": "sSS", "teen": "sTEEN", "fecam": "sFC", "ranpac": "sRP",
        "tip_adapter": "sTIP", "bimc_sgl": "sSGL", "bimc_ens": "sENS"}
SMARK = {"clip_zeroshot": "o", "simpleshot": "square", "teen": "triangle", "fecam": "diamond", "ranpac": "star",
         "tip_adapter": "x", "bimc_sgl": "pentagon", "bimc_ens": "otimes"}
FEW = {"ranpac", "tip_adapter"}
SHOTS = [1, 3, 5, 10, 15, 20]
HEAD = "\\documentclass[border=2pt]{standalone}\n\\input{figstyle}\n\\begin{document}\n"


def cell(x):
    p = x["paired"]["avg"]
    return dict(scorer_avg=x["scorer"]["avg"], ours_avg=x["method"]["avg"], scorer_final=x["scorer"]["final"],
                ours_final=x["method"]["final"], gain=p["mean"], lo=p["lo"], hi=p["hi"],
                scorer_sessions=x["scorer_sessions"], ours_sessions=x["method_sessions"], K=x["K"], eta=x["eta"])


def derive():
    files, inputs = {}, {}
    for p in sorted(glob.glob(str(COL / "summary_*.json"))):
        inputs[Path(p).name] = hashlib.sha256(Path(p).read_bytes()).hexdigest()
        files.update(json.loads(Path(p).read_text())["files"])
    if not any("/tipk/" in k for k in files):
        return None
    prim_p = COL / "primary_summary.json"
    inputs[prim_p.name] = hashlib.sha256(prim_p.read_bytes()).hexdigest()
    prim = json.loads(prim_p.read_text())["files"]
    out = {ds: {sc: {} for sc in SC} for ds in DS}
    for ds in DS:
        for sc in SC:
            out[ds][sc]["5"] = cell(prim[ds]["scorers"][sc])
            for k in SHOTS:
                if k == 5:
                    continue
                rel = f"v6/{'tipk' if sc == 'tip_adapter' else 'shots'}/k{k}/results/{ds}.json"
                r = files.get(rel)
                if r and sc in r["scorers"]:
                    out[ds][sc][str(k)] = cell(r["scorers"][sc])
    return dict(schema="arbiter-shots-v1", inputs=inputs,
                note="Tip-Adapter at budgets other than 5 caches k images of every class (k = budget).", cells=out)


def main():
    d = derive()
    if d is not None:
        SNAP.write_text(json.dumps(d, indent=1))
    d = json.loads(SNAP.read_text())
    C = d["cells"]
    missing = [(ds, sc, k) for ds in DS for sc in SC for k in SHOTS
               if str(k) not in C[ds][sc] and not (sc == "fecam" and k == 1)]

    # ---------------- Fig 5: gain against the support budget
    t = [HEAD, "\\begin{tikzpicture}\n\\begin{groupplot}[group style={group size=3 by 1, horizontal sep=1.2cm},\n"
         "  plos, width=5.1cm, height=3.7cm, xmode=log, xtick={1,3,5,10,20}, xticklabels={1,3,5,10,20}, xmin=0.85, xmax=23,\n"
         "  xlabel={Images per new class}, ylabel={Gain in Avg (points)}]\n"]
    for i, ds in enumerate(DS):
        t.append(f"\\nextgroupplot[title={{({chr(65 + i)}) {DSN[ds]}}}]\n"
                 "\\addplot[black!45, line width=0.5pt, forget plot] coordinates {(0.85,0) (23,0)};\n")
        for sc in SC:
            pts = sorted((int(k), v) for k, v in C[ds][sc].items())
            c = " ".join(f"({k},{v['gain']:.3f})" for k, v in pts)
            t.append(f"\\addplot[{SCOL[sc]}, line width=1.0pt, mark={SMARK[sc]}, mark size=1.6pt] coordinates {{{c}}};\n")
    t.append("\\end{groupplot}\n")
    leg = " ".join(f"\\mbox{{\\tikz[baseline=-0.6ex]\\draw[{SCOL[sc]}, line width=1.0pt] plot[mark={SMARK[sc]}, mark size=1.6pt] "
                   f"coordinates {{(0,0) (0.25,0) (0.5,0)}}; {SCN[sc]}}}\\quad" for sc in SC)
    t.append("\\node[anchor=north, font=\\footnotesize, text width=16cm, align=center] at ($(group c2r1.south)+(0,-0.85cm)$) {" + leg + "};\n")
    t.append("\\end{tikzpicture}\n\\end{document}\n")
    (HERE / "figures/Fig5.tex").write_text("".join(t))

    # ---------------- S1: accuracy in each session for three budgets (BiMC supplementary Fig 3 style)
    CURVE = ["ranpac", "bimc_ens"]
    BUD = [("1", "black!70"), ("5", "baseC"), ("20", "oursC")]
    YR = {"cifar100": (40, 90), "cub200": (50, 90), "miniimagenet": (60, 100)}
    t = [HEAD, "\\begin{tikzpicture}\n\\begin{groupplot}[group style={group size=3 by 2, horizontal sep=1.25cm, vertical sep=1.55cm},\n"
         "  plos, width=5.1cm, height=3.5cm, xlabel={Session}, ylabel={Accuracy (\\%)}]\n"]
    for r, sc in enumerate(CURVE):
        for i, ds in enumerate(DS):
            T = len(C[ds][sc]["5"]["scorer_sessions"])
            lo, hi = YR[ds]
            t.append(f"\\nextgroupplot[title={{({chr(65 + 3 * r + i)}) {SCN[sc]}, {DSN[ds]}}}, xmin=-0.3, xmax={T - 0.7}, "
                     f"xtick={{0,2,...,{T - 1}}}, ymin={lo}, ymax={hi}]\n")
            for k, col in BUD:
                x = C[ds][sc].get(k)
                if not x:
                    continue
                s = " ".join(f"({j},{v:.3f})" for j, v in enumerate(x["scorer_sessions"]))
                o = " ".join(f"({j},{v:.3f})" for j, v in enumerate(x["ours_sessions"]))
                t.append(f"\\addplot[{col}, densely dashed, line width=0.8pt, mark=o, mark size=1.3pt, mark options={{solid}}] coordinates {{{s}}};\n")
                t.append(f"\\addplot[{col}, line width=1.4pt, mark=*, mark size=1.5pt] coordinates {{{o}}};\n")
    t.append("\\end{groupplot}\n")
    leg = []
    for k, col in BUD:
        leg.append(f"\\mbox{{\\tikz[baseline=-0.6ex]\\draw[{col}, densely dashed, line width=0.8pt] plot[mark=o, mark size=1.3pt, mark options={{solid}}] coordinates {{(0,0) (0.25,0) (0.5,0)}}; "
                   f"scorer, {k}-shot\\quad \\tikz[baseline=-0.6ex]\\draw[{col}, line width=1.4pt] plot[mark=*, mark size=1.5pt] coordinates {{(0,0) (0.25,0) (0.5,0)}}; "
                   f"+ \\method{{}}, {k}-shot}}\\qquad")
    t.append("\\node[anchor=north, font=\\footnotesize, text width=16cm, align=center] at ($(group c2r2.south)+(0,-0.85cm)$) {" + " ".join(leg) + "};\n")
    t.append("\\end{tikzpicture}\n\\end{document}\n")
    (HERE / "figures/S1_Shots.tex").write_text("".join(t))

    # ---------------- S1 tables: average accuracy for every budget
    for ds in DS:
        rows = []
        for sc in SC:
            name = SCN[sc] + ("$^{\\dagger}$" if sc in FEW else "")
            a, b = [], []
            for k in SHOTS:
                x = C[ds][sc].get(str(k))
                if not x:
                    a.append("--"); b.append("--"); continue
                a.append(f"{x['scorer_avg']:.2f}")
                mark = "" if x["lo"] > 0 else ("$^{\\ast}$" if x["hi"] < 0 else "$^{\\circ}$")
                b.append(f"{x['ours_avg']:.2f}\\,{{\\scriptsize({x['gain']:+.2f})}}{mark}")
            rows.append(f"{name} & " + " & ".join(a) + " \\\\")
            rows.append("\\rowcolor{oursrow} \\quad + \\method{} & " + " & ".join(b) + " \\\\")
        tab = ("% Generated by tools/make_shots.py; do not edit.\n\\begin{tabular}{l" + "c" * len(SHOTS) + "}\n\\toprule\n"
               "Scorer & " + " & ".join(f"{k}-shot" for k in SHOTS) + " \\\\\n\\midrule\n" + "\n".join(rows) +
               "\n\\bottomrule\n\\end{tabular}\n")
        (HERE / f"generated/tab_shots_{ds}.tex").write_text(tab.replace("+-", "$-$").replace("(-", "($-$"))

    # ---------------- macros
    cells = [(ds, sc, k) for ds in DS for sc in SC for k in SHOTS if k != 5 and str(k) in C[ds][sc]]
    pos = [c for c in cells if C[c[0]][c[1]][str(c[2])]["lo"] > 0]
    neg = [c for c in cells if C[c[0]][c[1]][str(c[2])]["hi"] < 0]
    one = [C[ds][sc]["1"]["gain"] for ds in DS for sc in SC if "1" in C[ds][sc]]
    twenty = [C[ds][sc]["20"]["gain"] for ds in DS for sc in SC if "20" in C[ds][sc]]
    words = {0: "none", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}

    def neglist(cs):
        if not cs:
            return "none"
        by = {}
        for ds, sc, k in cs:
            by.setdefault((sc, ds), []).append(k)
        parts = []
        for (sc, ds), ks in by.items():
            ks = sorted(ks)
            kk = ", ".join(map(str, ks[:-1])) + (" and " if len(ks) > 1 else "") + str(ks[-1])
            parts.append(f"{SCN[sc]} on {DSN[ds]} with {kk} images")
        return ", ".join(parts[:-1]) + (" and " if len(parts) > 1 else "") + parts[-1]

    prim = json.loads((COL / "primary_summary.json").read_text())["files"]
    m = {
        "ShotCells": str(len(cells)), "ShotPos": str(len(pos)), "ShotNeg": words.get(len(neg), str(len(neg))),
        "ShotNegList": neglist(neg), "ShotOneMean": f"{sum(one) / len(one):.2f}", "ShotOneMax": f"{max(one):.2f}",
        "ShotTwentyMean": f"{sum(twenty) / len(twenty):.2f}", "ShotMissing": str(len(missing)),
        "CmpRanpacCifar": f"{prim['cifar100']['scorers']['ranpac']['method']['avg']:.2f}",
        "CmpRanpacCub": f"{prim['cub200']['scorers']['ranpac']['method']['avg']:.2f}",
        "CmpRanpacMini": f"{prim['miniimagenet']['scorers']['ranpac']['method']['avg']:.2f}",
    }
    (HERE / "generated/numbers_extra.tex").write_text("% Generated by tools/make_shots.py; do not edit.\n" +
                                                      "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in m.items()))
    print("shots: cells", len(cells), "positive", len(pos), "negative", len(neg), "missing", missing)


if __name__ == "__main__":
    main()
