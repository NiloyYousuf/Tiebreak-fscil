#!/usr/bin/env python3
"""Tables and in-text numbers for the PLOS manuscript (paper/generated/).

Reads only paper/data/*.json (data/eight.json from derive_eight.py for every study of the eight scorers;
the probe, provider, extra-scorer and study files for the remaining items). Writes generated/numbers.tex
(one macro per reported value) and generated/tab_*.tex. No value is typed by hand. A study cell that has
not been collected renders as \\pend.
"""
from __future__ import annotations

import json
import re
import statistics as st
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
DATA = HERE / "data"
GEN = HERE / "generated"
GEN.mkdir(exist_ok=True)
DS = ["cifar100", "cub200", "miniimagenet"]
DSN = {"cifar100": "CIFAR-100", "cub200": "CUB-200", "miniimagenet": "miniImageNet"}
DK = {"cifar100": "Cifar", "cub200": "Cub", "miniimagenet": "Mini"}
SC = ["clip_zeroshot", "simpleshot", "teen", "fecam", "ranpac", "tip_adapter", "bimc_sgl", "bimc_ens"]
SCN = {"clip_zeroshot": "CLIP zero-shot", "simpleshot": "SimpleShot", "teen": "TEEN", "fecam": "FeCAM",
       "ranpac": "RanPAC$^{\\dagger}$", "tip_adapter": "Tip-Adapter$^{\\dagger}$", "bimc_sgl": "BiMC", "bimc_ens": "BiMC-Ens"}
SCT = {"clip_zeroshot": "CLIP zero-shot", "simpleshot": "SimpleShot", "teen": "TEEN", "fecam": "FeCAM",
       "ranpac": "RanPAC", "tip_adapter": "Tip-Adapter", "bimc_sgl": "BiMC", "bimc_ens": "BiMC-Ens"}
SK = {"clip_zeroshot": "Clip", "simpleshot": "Simple", "teen": "Teen", "fecam": "Fecam", "ranpac": "Ranpac",
      "tip_adapter": "Tip", "bimc_sgl": "Bimc", "bimc_ens": "Ens"}
TEXT_USING = {"tip_adapter", "bimc_sgl", "bimc_ens"}          # scorers that already use language
VISUAL = [s for s in SC if s not in ("bimc_sgl", "bimc_ens")]  # all but the description-calibrated scorers
PEND = "\\pend"
macros: dict[str, str] = {}


def load(n):
    p = DATA / n
    return json.loads(p.read_text()) if p.exists() else None


def m(name, value, fmt="{:.2f}"):
    macros[name] = fmt.format(value) if not isinstance(value, str) else value


def sgn(v, fmt="{:+.2f}"):
    return fmt.format(v).replace("-", "$-$")


def scorer_mean_sd(values):
    """Descriptive sample SD across fixed scorers' 20-draw means."""
    values = list(values)
    assert len(values) == len(SC)
    return f"{sgn(st.mean(values))}\\,$\\pm$\\,{st.stdev(values):.2f}"


def word(n):
    return {0: "no", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight"}.get(n, str(n))


def join(xs):
    xs = list(xs)
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


E = load("eight.json")
P = E["primary"]
complete8 = all(sc in P[ds] for ds in DS for sc in SC)
m("StudyRefreshStatus", "" if E["refresh_status"]["complete"] else
  "Secondary studies are being refreshed for the current method; pending cells and missing curve points await matching results.")
CP = E["companions"]
m("CompanionRefreshStatus", "" if all(sc in CP[ds] for ds in DS for sc in ("ula_ncm", "hycal", "fdr")) else
  "The supplementary composition and reconstruction results are being refreshed for the current method.")
selection_failures = []
for record in E.get("selector_rejected", []):
    match = re.fullmatch(r"SELECTOR_REJECTED_shots_(cifar100|cub200|miniimagenet)_(\d+)_(.+)", record)
    if match:
        ds, shots, sc = match.groups()
        selection_failures.append(f"{SCT[sc]} on {DSN[ds]} with {shots} supports")
m("SelectorRejectedList", join(selection_failures) if selection_failures else "none")

# ------------------------------------------------------------------ primary five-shot study
cells = [(ds, sc) for ds in DS for sc in SC if sc in P[ds]]
m("NCells", str(len(cells)), "{}")
m("NPosCI", str(sum(P[ds][sc]["paired"]["avg"]["lo"] > 0 for ds, sc in cells)), "{}")
m("GainMin", min(P[ds][sc]["paired"]["avg"]["mean"] for ds, sc in cells))
m("GainMax", max(P[ds][sc]["paired"]["avg"]["mean"] for ds, sc in cells))
m("NAllSeeds", str(sum(P[ds][sc]["paired"]["avg"]["wins"] == 20 for ds, sc in cells)), "{}")
m("HolmMaxP", max(P[ds][sc]["holm_p"] for ds, sc in cells), "{:.3f}")
m("HolmAll", "all" if all(P[ds][sc]["holm_p"] < 0.05 for ds, sc in cells) else "not all", "{}")
m("NPosFinal", str(sum(P[ds][sc]["paired"]["final"]["mean"] > 0 for ds, sc in cells)), "{}")
for ds, sc in cells:
    m(f"G{SK[sc]}{DK[ds]}", P[ds][sc]["paired"]["avg"]["mean"])
for ds in DS:
    gs = [P[ds][sc]["paired"]["avg"]["mean"] for sc in SC if sc in P[ds]]
    m(f"MeanGain{DK[ds]}", st.mean(gs))
for sc in SC:
    gs = [P[ds][sc]["paired"]["avg"]["mean"] for ds in DS if sc in P[ds]]
    m(f"GainMin{SK[sc]}", min(gs)); m(f"GainMax{SK[sc]}", max(gs))
nov = [(P[ds][sc]["ours"]["novel_final"] - P[ds][sc]["scorer"]["novel_final"], ds, sc) for ds, sc in cells]
bas = [(P[ds][sc]["ours"]["base_final"] - P[ds][sc]["scorer"]["base_final"], ds, sc) for ds, sc in cells]
hm = [P[ds][sc]["paired"]["harm_avg"]["mean"] for ds, sc in cells]
m("NNovelPos", str(sum(v > 0 for v, _, _ in nov)), "{}"); m("NBasePos", str(sum(v > 0 for v, _, _ in bas)), "{}")
m("NHmPos", str(sum(v > 0 for v in hm)), "{}")
m("NovelGainMin", min(v for v, _, _ in nov), "{:.1f}"); m("MaxNovelGain", max(nov)[0], "{:.1f}")
m("MaxNovelWhere", f"{SCT[max(nov)[2]]}, {DSN[max(nov)[1]]}", "{}")
m("MaxBaseDrop", -min(bas)[0], "{:.1f}"); m("MaxBaseDropWhere", f"{SCT[min(bas)[2]]}, {DSN[min(bas)[1]]}", "{}")
beh = [P[ds][sc]["behavior"] for ds, sc in cells]
q, ch = sum(b["queries"] for b in beh), sum(b["changed"] for b in beh)
res, har = sum(b["rescued"] for b in beh), sum(b["harmed"] for b in beh)
m("ChangedPct", 100 * ch / q, "{:.1f}"); m("QueriesM", q / 1e6, "{:.1f}")
m("RescuedM", res / 1e6, "{:.2f}"); m("HarmedM", har / 1e6, "{:.2f}"); m("RepairRatio", res / har, "{:.1f}")


# ------------------------------------------------------------------ Table 1 (CIFAR-100) and S1 session tables
def tab_sessions(ds):
    T = len(P[ds]["bimc_ens"]["scorer"]["acc"])
    out = ["\\begin{tabular}{l" + "c" * T + "cc}", "\\toprule",
           "& \\multicolumn{" + str(T) + "}{c}{Accuracy in each session (\\%) $\\uparrow$} & & \\\\",
           "\\cmidrule(lr){2-" + str(T + 1) + "}",
           "Method & " + " & ".join(str(t) for t in range(T)) + " & Avg $\\uparrow$ & PD $\\downarrow$ \\\\", "\\midrule"]
    present = [sc for sc in SC if sc in P[ds]]
    for k, sc in enumerate(present):
        a = P[ds][sc]
        out.append(" & ".join([SCN[sc]] + [f"{v:.2f}" for v in a["scorer"]["acc"]]
                              + [f"{a['scorer']['avg']:.2f}", f"{a['scorer']['pd']:.2f}"]) + " \\\\")
        out.append("\\rowcolor{oursrow} " + " & ".join(["\\quad + \\method{}"] + [f"{v:.2f}" for v in a["ours"]["acc"]]
                   + [f"\\textbf{{{a['ours']['avg']:.2f}}}", f"{a['ours']['pd']:.2f}"]) + " \\\\")
        if k < len(present) - 1:
            out.append("\\addlinespace[2pt]")
    out += ["\\bottomrule", "\\end{tabular}"]
    (GEN / f"tab_sessions_{ds}.tex").write_text("\n".join(out) + "\n")


for ds in DS:
    tab_sessions(ds)

# ------------------------------------------------------------------ Table 2: average and final accuracy
out = ["\\begin{tabular}{l" + "cc" * 3 + "}", "\\toprule",
       " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{DSN[d]}}}" for d in DS) + " \\\\",
       "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}",
       "Scorer & " + " & ".join(["Avg & Final"] * 3) + " \\\\", "\\midrule"]
for sc in SC:
    r1, r2 = [SCN[sc]], ["\\quad + \\method{}"]
    for ds in DS:
        if sc not in P[ds]:
            r1 += [PEND, PEND]; r2 += [PEND, PEND]; continue
        a = P[ds][sc]
        r1 += [f"{a['scorer']['avg']:.2f}", f"{a['scorer']['final']:.2f}"]
        r2 += [f"\\textbf{{{a['ours']['avg']:.2f}}}\\,{{\\scriptsize({sgn(a['paired']['avg']['mean'])})}}",
               f"\\textbf{{{a['ours']['final']:.2f}}}\\,{{\\scriptsize({sgn(a['paired']['final']['mean'])})}}"]
    out.append(" & ".join(r1) + " \\\\")
    out.append("\\rowcolor{oursrow} " + " & ".join(r2) + " \\\\")
out += ["\\bottomrule", "\\end{tabular}"]
(GEN / "tab_summary.tex").write_text("\n".join(out) + "\n")

# ------------------------------------------------------------------ Table 3: base / new / H changes
out = ["\\begin{tabular}{l" + "ccc" * 3 + "}", "\\toprule",
       " & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{DSN[d]}}}" for d in DS) + " \\\\",
       "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}",
       "Scorer & " + " & ".join(["Base & New & H"] * 3) + " \\\\", "\\midrule"]


def colored(v):
    # PLOS tables allow black text only; the sign carries the direction
    return sgn(v, '{:+.1f}')


for sc in SC:
    row = [SCN[sc]]
    for ds in DS:
        if sc not in P[ds]:
            row += [PEND] * 3; continue
        a = P[ds][sc]
        row += [colored(a["ours"]["base_final"] - a["scorer"]["base_final"]),
                colored(a["ours"]["novel_final"] - a["scorer"]["novel_final"]), colored(a["paired"]["harm_avg"]["mean"])]
    out.append(" & ".join(row) + " \\\\")
out += ["\\bottomrule", "\\end{tabular}"]
(GEN / "tab_basenovel.tex").write_text("\n".join(out) + "\n")

# ------------------------------------------------------------------ Table 4: what drives the gain (claim-driven controls)
A = E["ablations"]
CONTROLS = [("final_comparative_only", "comparative axis only"),
            ("class_name_only", "class-name axis only"),
            ("final_mismatched_comparative", "descriptions of the wrong pairs"),
            ("scalar_offset", "one offset for all new classes")]
GROUPS = {"final_comparative_only": "Text axes",
          "scalar_offset": "Form of the correction"}
out = ["\\begin{tabular}{>{\\raggedright\\arraybackslash}p{3.1cm}rrrc}", "\\toprule",
       "Variant & " + " & ".join(DSN[d] for d in DS) + " & \\method{} better \\\\", "\\midrule",
       "\\rowcolor{oursrow} \\method{} & " + " & ".join(
           scorer_mean_sd(P[ds][sc]["paired"]["avg"]["mean"] for sc in SC) for ds in DS) + " & -- \\\\"]
for key, label in CONTROLS:
    if key in GROUPS:
        out.append(f"\\addlinespace[3pt]\\multicolumn{{5}}{{l}}{{\\textit{{{GROUPS[key]}}}}} \\\\")
    per = A[key]
    full = all(sc in per[ds] for ds in DS for sc in SC)
    if not full:
        out.append(f"\\quad {label} & " + " & ".join([PEND] * 4) + " \\\\")
        for tag in ("Mean", "Better", "Sig"):
            m(f"Abl{tag}{key.replace('final_', '').replace('_', ' ').title().replace(' ', '')}", PEND)
        continue
    means = [st.mean(per[ds][sc]["control_gain"]["mean"] for sc in SC) for ds in DS]
    better = sum(per[ds][sc]["full_minus_control"]["mean"] > 0 for ds in DS for sc in SC)
    sig = sum(per[ds][sc]["full_minus_control"]["lo"] > 0 for ds in DS for sc in SC)
    worse_sig = sum(per[ds][sc]["full_minus_control"]["hi"] < 0 for ds in DS for sc in SC)
    out.append(f"{label} & " + " & ".join(scorer_mean_sd(per[ds][sc]["control_gain"]["mean"] for sc in SC) for ds in DS) + f" & {better}/24 ({sig}) \\\\")
    tag = key.replace("final_", "").replace("_", " ").title().replace(" ", "")
    m(f"AblMean{tag}", st.mean(means)); m(f"AblBetter{tag}", str(better), "{}"); m(f"AblSig{tag}", str(sig), "{}")
    m(f"AblWorseSig{tag}", str(worse_sig), "{}")
    m(f"AblMaxAbs{tag}", max(abs(per[ds][sc]["full_minus_control"]["mean"]) for ds in DS for sc in SC))
    m(f"AblLoss{tag}", st.mean(P[ds][sc]["paired"]["avg"]["mean"] for ds in DS for sc in SC) - st.mean(means))
out += ["\\bottomrule", "\\end{tabular}"]
(GEN / "tab_ablation.tex").write_text("\n".join(out) + "\n")
m("FullMeanGain", st.mean(P[ds][sc]["paired"]["avg"]["mean"] for ds, sc in cells))

# ------------------------------------------------------------------ Table 5: class names alone vs both axes, per scorer
# Scorers that compare images only, and scorers whose class scores already use text (as in Fig 2).
IMG_SC = ["simpleshot", "teen", "fecam", "ranpac"]
TXT_SC = ["clip_zeroshot", "tip_adapter", "bimc_sgl", "bimc_ens"]
NO = A["class_name_only"]
out = ["\\begin{tabular}{lrrrrrr}", "\\toprule",
       " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{DSN[d]}}}" for d in DS) + " \\\\",
       "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}",
       "Scorer & " + " & ".join(["names", "both"] * 3) + " \\\\", "\\midrule"]
for title, group in (("Scorers that compare images", IMG_SC), ("Scorers that also use text", TXT_SC)):
    out.append(f"\\multicolumn{{7}}{{l}}{{\\textit{{{title}}}}} \\\\")
    for sc in group:
        row = [SCN[sc]]
        for ds in DS:
            g = NO[ds][sc]["control_gain"]
            mark = "" if g["lo"] > 0 else ("$^{\\ast}$" if g["hi"] < 0 else "$^{\\circ}$")
            row += [sgn(g["mean"]) + mark, sgn(P[ds][sc]["paired"]["avg"]["mean"])]
        out.append(" & ".join(row) + " \\\\")
out += ["\\bottomrule", "\\end{tabular}"]
(GEN / "tab_names.tex").write_text("\n".join(out) + "\n")


def _names(group):
    return [NO[ds][sc]["control_gain"]["mean"] for ds in DS for sc in group]


def _both(group):
    return [P[ds][sc]["paired"]["avg"]["mean"] for ds in DS for sc in group]


def _add(group):
    return [NO[ds][sc]["full_minus_control"] for ds in DS for sc in group]


m("NamesImgMean", st.mean(_names(IMG_SC))); m("BothImgMean", st.mean(_both(IMG_SC)))
m("NamesTxtMean", st.mean(_names(TXT_SC))); m("BothTxtMean", st.mean(_both(TXT_SC)))
m("NamesAllMean", st.mean(_names(SC))); m("NamesSharePct", 100 * st.mean(_names(SC)) / st.mean(_both(SC)), "{:.0f}")
m("NamesPosCells", str(sum(NO[ds][sc]["control_gain"]["lo"] > 0 for ds in DS for sc in SC)), "{}")
m("DescAddImgMin", sgn(min(x["mean"] for x in _add(IMG_SC))), "{}")
m("DescAddImgMax", sgn(max(x["mean"] for x in _add(IMG_SC))), "{}")
m("DescAddTxtPos", str(sum(x["lo"] > 0 for x in _add(TXT_SC))), "{}")
txt_pos = [x["mean"] for x in _add(TXT_SC) if x["lo"] > 0]
m("DescAddTxtMin", min(txt_pos)); m("DescAddTxtMax", max(txt_pos))
m("NamesBimcMax", max(NO[ds]["bimc_sgl"]["control_gain"]["mean"] for ds in DS))
m("NamesEnsCub", sgn(NO["cub200"]["bimc_ens"]["control_gain"]["mean"]), "{}")
m("NamesFecamMini", NO["miniimagenet"]["fecam"]["control_gain"]["mean"])
m("BothFecamMini", P["miniimagenet"]["fecam"]["paired"]["avg"]["mean"])

# ------------------------------------------------------------------ motivation and mechanism figures (probes)
f2 = load("fig2_summary.json")
m("TopFiveMin", min(f2["top5_share"].values()), "{:.0f}"); m("TopFiveMax", max(f2["top5_share"].values()), "{:.0f}")
m("NovelTouchMin", min(f2["novel_touching_share"].values()), "{:.0f}")
m("NovelTouchMax", max(f2["novel_touching_share"].values()), "{:.0f}")
m("TopTwoMin", min(f2["top2_share"].values()), "{:.0f}"); m("TopTwoMax", max(f2["top2_share"].values()), "{:.0f}")
m("RepairVisMin", f2["repair_visual"][0], "{:.0f}"); m("RepairVisMax", f2["repair_visual"][1], "{:.0f}")
m("RepairTxtMin", f2["repair_text"][0], "{:.0f}"); m("RepairTxtMax", f2["repair_text"][1], "{:.0f}")
m("BreakMin", f2["break"][0], "{:.0f}"); m("BreakMax", f2["break"][1], "{:.0f}")
m("NetGainRho", f2["spearman_net_gain"], "{:.2f}")
m("ProbeScorers", word(len(f2.get("scorers", SC))), "{}")
f3 = load("fig1_summary.json")
typ = f3["typical"]
m("PerpMedMin", min(v["median_dprime_perp"] for v in typ.values()), "{:.1f}")
m("PerpMedMax", max(v["median_dprime_perp"] for v in typ.values()), "{:.1f}")
m("PerpPosMin", 100 * min(v["share_positive"] for v in typ.values()), "{:.0f}")
m("NConfPairs", f"{sum(v['n_pairs'] for v in typ.values()):,}", "{}")
for key, tag in (("142:144", "Tern"), ("106:28", "Raven")):
    r = f3[key]
    m(f"Case{tag}Conf", str(r["confused"]), "{}"); m(f"Case{tag}Rep", str(r["repaired"]), "{}")
    m(f"Case{tag}Brk", str(r["broken"]), "{}"); m(f"Case{tag}N", str(r["n"]), "{}")
    m(f"Case{tag}D", r["dprime_axis"], "{:.1f}"); m(f"Case{tag}Cos", r["cos_axis_prototype"], "{:.2f}")
    m(f"Case{tag}DVis", abs(r["dprime_visual"]), "{:.1f}")
probes = load("probe_summary.json")["datasets"]


def pooled(scs, group, key):
    scs = [s for s in scs if all(s in probes[ds]["evidence_final_session"] for ds in DS)]
    n = sum(probes[ds]["evidence_final_session"][s][group]["n"] for ds in DS for s in scs)
    k = sum(probes[ds]["evidence_final_session"][s][group][key] for ds in DS for s in scs)
    return 100 * k / n


m("EvWrongVisual", pooled([s for s in SC if s not in TEXT_USING], "scorer_wrong", "fused_for_truth"), "{:.0f}")
m("EvWrongText", pooled(sorted(TEXT_USING), "scorer_wrong", "fused_for_truth"), "{:.0f}")
m("EvRightAll", pooled(SC, "scorer_right", "fused_for_truth"), "{:.0f}")
# ------------------------------------------------------------------ support budget (Fig 7)
S = E["shots"]
SH = ["1", "3", "5", "10", "15", "20"]
shot_cells = [(ds, sc, k) for ds in DS for sc in SC for k in SH if k in S[ds][sc]]
m("NShotCells", str(len(shot_cells)), "{}")
m("NShotPositive", str(sum(S[ds][sc][k]["lo"] > 0 for ds, sc, k in shot_cells)), "{}")
neg = [(ds, sc, k) for ds, sc, k in shot_cells if S[ds][sc][k]["hi"] < 0]
m("NShotNegative", word(len(neg)), "{}")
by = {}
for ds, sc, k in neg:
    by.setdefault((ds, sc), []).append(k)
m("ShotNegativeList", join([f"{SCT[sc]} on {DSN[ds]} with {join(ks)} images" for (ds, sc), ks in by.items()]) if by else "none", "{}")
endpoints = [(ds, sc) for ds in DS for sc in SC if "1" in S[ds][sc] and "20" in S[ds][sc]]
m("NShotEndpoints", str(len(endpoints)), "{}")
m("OneShotMean", st.mean(S[ds][sc]["1"]["mean"] for ds, sc in endpoints) if endpoints else PEND)
m("OneShotMax", max(S[ds][sc]["1"]["mean"] for ds, sc in endpoints) if endpoints else PEND)
m("TwentyShotMean", st.mean(S[ds][sc]["20"]["mean"] for ds, sc in endpoints) if endpoints else PEND)

# ------------------------------------------------------------------ backbones (Table 6)
B = E["backbones"]
BBS = ["ResNet-101", "ViT-B/32", "ViT-B/16", "ViT-L/14"]
out = ["\\begin{tabular}{l" + "c" * len(SC) + "}", "\\toprule", "Backbone & " + " & ".join(SCN[s] for s in SC) + " \\\\", "\\midrule"]
for b in BBS:
    row = [b]
    for s in SC:
        c = B[b].get(s)
        row.append(PEND if c is None else (f"\\textbf{{{sgn(c['mean'])}}}" if c["lo"] > 0 else sgn(c["mean"])))
    out.append(" & ".join(row) + " \\\\")
out += ["\\bottomrule", "\\end{tabular}"]
(GEN / "tab_backbones.tex").write_text("\n".join(out) + "\n")
bcells = [B[b][s] for b in BBS for s in SC if s in B[b]]
m("NBackboneCells", str(len(bcells)), "{}"); m("NBackbonePos", str(sum(c["lo"] > 0 for c in bcells)), "{}")

# ------------------------------------------------------------------ class orders and support corruption (S1)
O = E["orders"]
ocells = [O[ds][sc][o] for ds in DS for sc in SC for o in O[ds][sc]]
m("NOrderCells", str(len(ocells)) if ocells else PEND, "{}"); m("NOrderPos", str(sum(c["lo"] > 0 for c in ocells)) if ocells else PEND, "{}")
out = ["\\begin{tabular}{l" + "c" * len(SC) + "}", "\\toprule", "Dataset & " + " & ".join(SCN[s] for s in SC) + " \\\\", "\\midrule"]
for ds in DS:
    row = [DSN[ds]]
    for sc in SC:
        rr = list(O[ds][sc].values())
        row.append(PEND if len(rr) < 11 else f"{sgn(st.mean(r['mean'] for r in rr))} ({sum(r['lo'] > 0 for r in rr)}/{len(rr)})")
    out.append(" & ".join(row) + " \\\\")
out += ["\\bottomrule", "\\end{tabular}"]
(GEN / "tab_orders.tex").write_text("\n".join(out) + "\n")
C = E["corruption"]
CN = {"drop_one": "one support dropped", "duplicate_one": "one support duplicated",
      "cross_class_one": "one support from another new class", "base_mismatch_one": "one support from a base class",
      "antipodal_outlier_one": "one support replaced by its antipode"}
out = ["\\begin{tabular}{lccc}", "\\toprule", "Corrupted support & " + " & ".join(DSN[d] for d in DS) + " \\\\", "\\midrule",
       "none & " + " & ".join(scorer_mean_sd(P[ds][sc]["paired"]["avg"]["mean"] for sc in SC) for ds in DS) + " \\\\"]
ccells = []
for key, label in CN.items():
    row = []
    for ds in DS:
        rr = [C[key][ds][sc]["gain"] for sc in SC if sc in C[key][ds]]
        ccells += rr
        row.append(PEND if len(rr) < len(SC) else f"{scorer_mean_sd(r['mean'] for r in rr)} ({sum(r['lo'] > 0 for r in rr)}/{len(rr)})")
    out.append(label + " & " + " & ".join(row) + " \\\\")
out += ["\\bottomrule", "\\end{tabular}"]
(GEN / "tab_corruption.tex").write_text("\n".join(out) + "\n")
m("NCorrCells", str(len(ccells)) if ccells else PEND, "{}"); m("NCorrPos", str(sum(c["lo"] > 0 for c in ccells)) if ccells else PEND, "{}")

# ------------------------------------------------------------------ runtime and ULA (frozen studies)
studies = {k.stem: json.loads(k.read_text()) for k in (DATA / "studies").glob("*.json") if k.stem != "INPUTS"}
rt = studies["runtime"][0]["rows"]
m("RuntimeMaxMs", max(r["Median session ms"] for r in rt), "{:.1f}")
m("RuntimeMinQps", min(r["Median queries/s"] for r in rt) / 1e3, "{:.0f}")
ula = [r for r in studies["ula_transfer"][0]["rows"] if r["Shots"] == 5.0]
MD_DS = {"cifar100": "cifar100", "cub200": "cub200", "miniimagenet": "miniimagenet"}
for ds in DS:
    g = lambda c: [r for r in ula if MD_DS[r["Dataset"]] == ds and r["Contrast"] == c][0]["Delta Avg [95% CI]"]["mean"]
    m(f"UlaGain{DK[ds]}", g("ULA(T=4) - NCM"))
    m(f"UlaPlus{DK[ds]}", CP[ds]["ula_ncm"]["paired"]["avg"]["mean"] if "ula_ncm" in CP[ds] else PEND)

# ------------------------------------------------------------------ S1: intervals and Holm-corrected sign tests
out = ["\\begin{tabular}{llcccccc}", "\\toprule",
       "Dataset & Scorer & $K$ & $\\eta$ & $\\Delta$Avg [95\\% CI] & W/L & $\\Delta$Final [95\\% CI] & Holm $p$ \\\\", "\\midrule"]
for ds in DS:
    for k, sc in enumerate([s for s in SC if s in P[ds]]):
        a = P[ds][sc]; pa, pf = a["paired"]["avg"], a["paired"]["final"]
        out.append(f"{DSN[ds] if k == 0 else ''} & {SCN[sc]} & {a['operating']['K']} & {a['operating']['eta']:.3g} & "
                   f"{sgn(pa['mean'])} [{sgn(pa['lo'])}, {sgn(pa['hi'])}] & {pa['wins']}/{pa['losses']} & "
                   f"{sgn(pf['mean'])} [{sgn(pf['lo'])}, {sgn(pf['hi'])}] & {a['holm_p']:.1e} \\\\")
    if ds != DS[-1]:
        out.append("\\midrule")
out += ["\\bottomrule", "\\end{tabular}"]
(GEN / "tab_intervals.tex").write_text("\n".join(out) + "\n")

# ------------------------------------------------------------------ prompt providers (Table 5 and S1)
PR = E["providers"]
pt = load("provider_transfer.json")
ARMS = [("gemini-reencode", "Gemini 3.5 Flash (re-encoded)"), ("qwen3-8b", "Qwen3-8B"), ("ministral-8b", "Ministral-8B"),
        ("qwen3-30b-a3b", "Qwen3-30B-A3B (4-bit)"), ("mistral-small-24b", "Mistral-Small-24B (4-bit)")]
OPEN = [a for a, _ in ARMS[1:]]


def prov_complete(arm):
    return all(sc in PR[arm][ds] for ds in DS for sc in SC)


out = ["\\begin{tabular}{>{\\raggedright\\arraybackslash}p{3.1cm}rrrc}", "\\toprule",
       "Prompt provider & " + " & ".join(DSN[d] for d in DS) + " & Positive intervals \\\\", "\\midrule",
       "Gemini 3.5 Flash (primary study) & " + " & ".join(scorer_mean_sd(P[ds][sc]["paired"]["avg"]["mean"] for sc in SC) for ds in DS)
       + f" & {sum(P[ds][sc]['paired']['avg']['lo'] > 0 for ds in DS for sc in SC)}/24 \\\\"]
for arm, label in ARMS:
    if not prov_complete(arm):
        out.append(label + " & " + " & ".join([PEND] * 4) + " \\\\"); continue
    c = PR[arm]
    out.append(label + " & " + " & ".join(scorer_mean_sd(c[ds][sc]["mean"] for sc in SC) for ds in DS)
               + f" & {sum(c[ds][sc]['lo'] > 0 for ds in DS for sc in SC)}/24 \\\\")
out += ["\\bottomrule", "\\end{tabular}"]
(GEN / "tab_provider.tex").write_text("\n".join(out) + "\n")
prov_all = all(prov_complete(a) for a, _ in ARMS)
PROV_MACROS = ["ProvOpenPos", "ProvOpenCells", "ProvEnsCubOpenMin", "ProvEnsCubOpenMax", "ProvEnsCubNeg", "ProvEnsCubGemini",
               "ProvSglCubGemini", "ProvSglCubOpenMin", "ProvSglCubOpenMax", "ProvVisMaxDiff", "ProvReencodeMaxDiff"]
if prov_all:
    m("ProvOpenPos", str(sum(PR[a][ds][sc]["lo"] > 0 for a in OPEN for ds in DS for sc in SC)), "{}")
    m("ProvOpenCells", str(len(OPEN) * len(DS) * len(SC)), "{}")
    ens = [PR[a]["cub200"]["bimc_ens"]["mean"] for a in OPEN]
    m("ProvEnsCubOpenMin", sgn(min(ens)), "{}"); m("ProvEnsCubOpenMax", sgn(max(ens)), "{}")
    m("ProvEnsCubNeg", str(sum(PR[a]["cub200"]["bimc_ens"]["hi"] < 0 for a in OPEN)), "{}")
    m("ProvEnsCubGemini", sgn(PR["gemini-reencode"]["cub200"]["bimc_ens"]["mean"]), "{}")
    m("ProvSglCubGemini", sgn(PR["gemini-reencode"]["cub200"]["bimc_sgl"]["mean"]), "{}")
    sg = [PR[a]["cub200"]["bimc_sgl"]["mean"] for a in OPEN]
    m("ProvSglCubOpenMin", sgn(min(sg)), "{}"); m("ProvSglCubOpenMax", sgn(max(sg)), "{}")
    m("ProvVisMaxDiff", max(abs(PR[a][ds][sc]["mean"] - PR["gemini-reencode"][ds][sc]["mean"]) for a in OPEN for ds in DS for sc in VISUAL))
    m("ProvReencodeMaxDiff", max(abs(PR["gemini-reencode"][ds][sc]["mean"] - P[ds][sc]["paired"]["avg"]["mean"]) for ds in DS for sc in SC))
    neg_cells = [(a, ds, sc) for a in OPEN for ds in DS for sc in SC if PR[a][ds][sc]["hi"] < 0]
    m("ProvNegList", join(sorted({f"{SCT[sc]} on {DSN[ds]}" for _, ds, sc in neg_cells})) if neg_cells else "none", "{}")
    m("ProvNegCount", str(len(neg_cells)), "{}")
    out = ["\\begin{tabular}{ll" + "c" * (1 + len(ARMS)) + "}", "\\toprule",
           "Dataset & Scorer & Gemini (primary) & Gemini (re-enc.) & Qwen3-8B & Ministral-8B & Qwen3-30B & Mistral-24B \\\\", "\\midrule"]
    pc = lambda c: sgn(c["mean"]) + ("" if c["lo"] > 0 else ("$^{\\circ}$" if c["hi"] >= 0 else "$^{\\ast}$"))
    for ds in DS:
        for k, sc in enumerate(SC):
            out.append(" & ".join([DSN[ds] if k == 0 else "", SCN[sc], pc(P[ds][sc]["paired"]["avg"])]
                                  + [pc(PR[a][ds][sc]) for a, _ in ARMS]) + " \\\\")
        if ds != DS[-1]:
            out.append("\\addlinespace[2pt]")
    out += ["\\bottomrule", "\\end{tabular}"]
    (GEN / "tab_provider_pairs.tex").write_text("\n".join(out) + "\n")
else:
    for k in PROV_MACROS + ["ProvNegList", "ProvNegCount"]:
        m(k, PEND)
    (GEN / "tab_provider_pairs.tex").write_text("\\begin{tabular}{l}\\toprule \\pend \\\\ \\bottomrule\\end{tabular}\n")
# audit of the banks (text only, unchanged by the scorer set)
if pt is not None:
    AUD = [("gemini-3.5-flash", "Gemini 3.5 Flash")] + [(a, n.split(" (")[0]) for a, n in ARMS[1:]]
    out = ["\\begin{tabular}{l" + "ccc" * 3 + "}", "\\toprule",
           " & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{DSN[d]}}}" for d in DS) + " \\\\",
           "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}",
           "Provider & " + " & ".join(["Target & Rival & Failed"] * 3) + " \\\\", "\\midrule"]
    for a, n in AUD:
        row = [n]
        for ds in DS:
            au = pt["audit"][a][ds]
            failed = "--" if a not in pt["generation"] else str(sum(v for k2, v in pt["generation"][a][ds]["contract_outcome"].items() if k2 != "ok"))
            row += [f"{au['target_named_pct']:.0f}", f"{au['rival_named_pct']:.2f}", failed]
        out.append(" & ".join(row) + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}"]
    (GEN / "tab_audit.tex").write_text("\n".join(out) + "\n")
    m("NamedOpenMin", min(pt["audit"][a][ds]["target_named_pct"] for a, _ in AUD[1:] for ds in DS), "{:.0f}")
    m("NamedGeminiMin", min(pt["audit"]["gemini-3.5-flash"][ds]["target_named_pct"] for ds in DS), "{:.0f}")
    m("NamedGeminiMax", max(pt["audit"]["gemini-3.5-flash"][ds]["target_named_pct"] for ds in DS), "{:.0f}")

# ------------------------------------------------------------------ S1: few-shot forms of RanPAC and Tip-Adapter, reconstructions
xs = load("extra_scorers.json")
dg = xs["diagnostics"]
get = lambda lab, sc, t, key: next(r[key] for r in dg[lab] if r["scorer"] == sc and r["session"] == t)
sess = sorted({r["session"] for r in dg["adapted"] if r["session"] > 0})
out = ["\\begin{tabular}{c" + "cc" * 4 + "}", "\\toprule",
       " & \\multicolumn{4}{c}{RanPAC} & \\multicolumn{4}{c}{Tip-Adapter} \\\\", "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}",
       " & \\multicolumn{2}{c}{as released} & \\multicolumn{2}{c}{few-shot form} & \\multicolumn{2}{c}{as released} & \\multicolumn{2}{c}{few-shot form} \\\\",
       "Session & Base & New & Base & New & Base & New & Base & New \\\\", "\\midrule"]
for t in sess:
    row = [str(t)]
    for sc in ("ranpac", "tip_adapter"):
        for lab in ("verbatim", "adapted"):
            row += [f"{100 * get(lab, sc, t, 'base'):.1f}", f"{100 * get(lab, sc, t, 'new'):.1f}"]
    out.append(" & ".join(row) + " \\\\")
out += ["\\bottomrule", "\\end{tabular}"]
(GEN / "tab_diag.tex").write_text("\n".join(out) + "\n")
verb = [r for r in dg["verbatim"] if r["session"] > 0]
adapt = [r for r in dg["adapted"] if r["session"] > 0]
last = max(sess)
m("DiagTipVerbNewMax", 100 * max(r["new"] for r in verb if r["scorer"] == "tip_adapter"), "{:.1f}")
m("DiagRanVerbBaseMin", 100 * min(r["base"] for r in verb if r["scorer"] == "ranpac"), "{:.0f}")
m("DiagRanVerbNewMax", 100 * max(r["new"] for r in verb if r["scorer"] == "ranpac"), "{:.0f}")
m("DiagRanAdaptNew", 100 * get("adapted", "ranpac", last, "new"), "{:.0f}")
m("DiagTipAdaptNew", 100 * get("adapted", "tip_adapter", last, "new"), "{:.0f}")
RC = xs["reconstructions"]
RN = {"fdr": "FDR", "hycal": "HyCal"}
out = ["\\begin{tabular}{l" + "cc" * 3 + "}", "\\toprule",
       " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{DSN[d]}}}" for d in DS) + " \\\\",
       "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}", "Scorer & " + " & ".join(["Avg & Final"] * 3) + " \\\\", "\\midrule"]
for sc in ("fdr", "hycal"):
    r1, r2 = [RN[sc]], ["\\quad + \\method{}"]
    for ds in DS:
        a = RC[ds][sc]
        r1 += [f"{a['anchor']['mean_avg']:.2f}", f"{a['anchor']['mean_final']:.2f}"]
        current = CP[ds].get(sc)
        if current is None:
            r2 += [PEND, PEND]
        else:
            r1[-2:] = [f"{current['scorer']['avg']:.2f}", f"{current['scorer']['final']:.2f}"]
            r2 += [f"\\textbf{{{current['method']['avg']:.2f}}}\\,{{\\scriptsize({sgn(current['paired']['avg']['mean'])})}}",
                   f"\\textbf{{{current['method']['final']:.2f}}}\\,{{\\scriptsize({sgn(current['paired']['final']['mean'])})}}"]
    out.append(" & ".join(r1) + " \\\\"); out.append("\\rowcolor{oursrow} " + " & ".join(r2) + " \\\\")
out += ["\\bottomrule", "\\end{tabular}"]
(GEN / "tab_reconstructions.tex").write_text("\n".join(out) + "\n")
for sc, k in (("fdr", "Fdr"), ("hycal", "Hycal")):
    gains = [CP[ds][sc]["paired"]["avg"]["mean"] for ds in DS if sc in CP[ds]]
    m(f"Rec{k}Min", min(gains) if len(gains) == 3 else PEND)
    m(f"Rec{k}Max", max(gains) if len(gains) == 3 else PEND)
m("RecHycalNovelCifar", RC["cifar100"]["hycal"]["anchor"]["mean_novel_final"], "{:.1f}")
m("RecHycalNovelMini", RC["miniimagenet"]["hycal"]["anchor"]["mean_novel_final"], "{:.1f}")

from usage_tables import generate as generate_usage
generate_usage(load("usage.json"), GEN, m)
from forecast_tables import generate as generate_forecast
_forecast = load("forecast.json")
if _forecast is not None:
    generate_forecast(_forecast, GEN, m)
else:
    # The forecast archive and its snapshot are not in this working tree (the archive includes WORKERA's share).
    # Keep the generated forecast tables and carry the Forecast* macros over from the previous numbers.tex.
    import re as _re
    for _k, _v in _re.findall(r"\\newcommand\{\\(Forecast[A-Za-z]*)\}\{(.*)\}", (GEN / "numbers.tex").read_text()):
        m(_k, _v)

# ------------------------------------------------------------------ trained scorer: Goswami et al. calibrated FeCAM
CAL = load("calib.json")
CDS = ["cifar100", "cub200"]
cal_ok = bool(CAL) and all(v in CAL["cells"].get(ds, {}) for ds in CDS for v in ("repaired", "class_name_only"))
m("CalibAvailable", "1" if cal_ok else "0", "{}")
if cal_ok:
    def ci(p):
        star = "" if p["lo"] > 0 else ("$^{\\ast}$" if p["hi"] < 0 else "$^{\\circ}$")
        return sgn(p["mean"]) + star
    out = ["\\begin{tabular}{lrrrrrr}", "\\toprule",
           "Dataset & Scorer Avg & \\multicolumn{1}{c}{+\\,\\method{}} & \\multicolumn{1}{c}{+\\,names only} & New final & Base final & Final \\\\",
           "\\midrule"]
    for ds in CDS:
        full, names = CAL["cells"][ds]["repaired"], CAL["cells"][ds]["class_name_only"]
        pf = full["paired"]
        out.append(" & ".join([DSN[ds], f"{full['scorer']['avg']:.2f}", ci(pf["avg"]), ci(names["paired"]["avg"]),
                               sgn(pf["novel_final"]["mean"]), sgn(pf["base_final"]["mean"]), sgn(pf["final"]["mean"])]) + " \\\\")
        k = DK[ds]
        m(f"CalAvg{k}", full["scorer"]["avg"]); m(f"CalGain{k}", pf["avg"]["mean"]); m(f"CalNamesGain{k}", names["paired"]["avg"]["mean"])
        m(f"CalWins{k}", str(pf["avg"]["wins"]), "{}"); m(f"CalLo{k}", pf["avg"]["lo"]); m(f"CalHi{k}", pf["avg"]["hi"])
        m(f"CalNovel{k}", sgn(pf["novel_final"]["mean"]), "{}"); m(f"CalBase{k}", sgn(pf["base_final"]["mean"]), "{}")
        m(f"CalK{k}", str(full.get("K")), "{}")
    out += ["\\bottomrule", "\\end{tabular}"]
    (GEN / "tab_trained.tex").write_text("\n".join(out) + "\n")
    m("CalAllPos", "1" if all(CAL["cells"][ds]["repaired"]["paired"]["avg"]["lo"] > 0 for ds in CDS) else "0", "{}")
    wins = [CAL["cells"][ds][v]["paired"]["avg"]["wins"] for ds in CDS for v in ("repaired", "class_name_only")]
    m("CalDrawsText", "on all 20 support draws of both datasets" if min(wins) == 20 else
      "on %d to %d of the 20 support draws" % (min(wins), max(wins)), "{}")
    for ds in CDS:
        m(f"BestTF{DK[ds]}", max(P[ds][sc]["scorer"]["avg"] for sc in SC))
    m("CalStrongest", "1" if all(CAL["cells"][ds]["repaired"]["scorer"]["avg"] > max(P[ds][sc]["scorer"]["avg"] for sc in SC) for ds in CDS) else "0", "{}")

lines = ["% Generated by tools/build_tables.py from paper/data; do not edit."]
lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(macros.items())]
(GEN / "numbers.tex").write_text("\n".join(lines) + "\n")
for stale in ("tab_design.tex", "tab_scorers.tex", "tab_scorers_detail.tex"):
    (GEN / stale).unlink(missing_ok=True)
print(f"{len(macros)} macros; tables:", sorted(p.name for p in GEN.glob('tab_*.tex')), "| eight scorers complete:", complete8)
