#!/usr/bin/env python3
"""One data file for every study and the eight scorers of the manuscript (paper/data/eight.json).

Scorers: CLIP zero-shot, SimpleShot, TEEN, FeCAM, RanPAC, Tip-Adapter, BiMC, BiMC-Ens.
* CLIP zero-shot, TEEN, BiMC and BiMC-Ens come from the frozen stable-ties-v2 campaign (data/primary_sessions.json,
  data/studies/*.json, data/provider_transfer.json), exactly as computed there.
* SimpleShot, FeCAM, RanPAC and Tip-Adapter come from the code_v5 runs of the same studies with the same
  settings, reduced on the workers by code/v5/reduce_v5.py and collected into
  experiments/provider-transfer-20261121/collected/ (scorers/ for the five-shot study, v5/ for the others).
A study cell that has not been collected is left out; build_tables.py then prints a pending marker.
"""
from __future__ import annotations

import hashlib
import json
import statistics as st
from math import comb
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[2]
COL = HERE.parent / "experiments/provider-transfer-20261121/collected"
DS = ["cifar100", "cub200", "miniimagenet"]
OLD = ["clip_zeroshot", "teen", "bimc_sgl", "bimc_ens"]
NEW = ["simpleshot", "fecam", "ranpac", "tip_adapter"]
SC8 = ["clip_zeroshot", "simpleshot", "teen", "fecam", "ranpac", "tip_adapter", "bimc_sgl", "bimc_ens"]
MD_SC = {"CLIP zero-shot": "clip_zeroshot", "TEEN": "teen", "BiMC-Sgl": "bimc_sgl", "BiMC-Ens": "bimc_ens"}
MD_DS = {"cifar100": "cifar100", "cub200": "cub200", "miniimagenet": "miniimagenet",
         "CIFAR-100": "cifar100", "CUB-200": "cub200", "miniImageNet": "miniimagenet"}
T975 = 2.093
inputs: dict[str, str] = {}


def load(path: Path):
    if not path.exists():
        return None
    inputs[str(path.relative_to(REPO))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return json.loads(path.read_text())


def interval(xs):
    m = st.mean(xs); h = T975 * st.stdev(xs) / len(xs) ** 0.5
    return {"mean": m, "lo": m - h, "hi": m + h, "wins": sum(x > 1e-12 for x in xs), "losses": sum(x < -1e-12 for x in xs)}


def sign_p(values):
    w = sum(v > 0 for v in values); l = sum(v < 0 for v in values); n = w + l
    return min(1.0, 2.0 * sum(comb(n, i) for i in range(min(w, l) + 1)) / 2.0 ** n) if n else 1.0


def study(name):
    return load(HERE / "data/studies" / f"{name}.json")


# ------------------------------------------------------------------ collected v5 summaries (all workers merged)
V5 = {}
SELECTOR_REJECTED = set()
for p in sorted((COL / "v5").glob("summary_*.json")) if (COL / "v5").exists() else []:
    summary = load(p)
    SELECTOR_REJECTED.update(summary.get("selector_rejected", []))
    for rel, rec in summary["files"].items():
        if (rec.get("completed_seeds") != list(range(1, 21)) or rec.get("all_pass") is not True
                or any(r.get("n_seeds") != 20 or len(r["avg_values"]) != 20
                       for r in rec["scorers"].values())):
            print("ignoring incomplete v5 result:", p.name, rel)
            continue
        if rel in V5:
            for sc, record in rec["scorers"].items():
                previous = V5[rel]["scorers"].get(sc)
                if previous:
                    assert max(abs(x - y) for x, y in zip(previous["avg_values"], record["avg_values"])) < 1e-9, (rel, sc)
                else:
                    V5[rel]["scorers"][sc] = record
        else:
            V5[rel] = rec


def v5(rel):
    return V5.get(rel)


def cell(rec):  # paired Avg interval from a reduced v5 scorer record
    p = rec["paired"]["avg"]
    return {"mean": p["mean"], "lo": p["lo"], "hi": p["hi"], "wins": p["wins"], "losses": p["losses"]}


# ------------------------------------------------------------------ primary five-shot study
prim_old = load(HERE / "data/primary_sessions.json")
extra = load(HERE / "data/extra_scorers.json")
primary = {ds: {} for ds in DS}
for ds in DS:
    for sc in OLD:
        a = prim_old["datasets"][ds][sc]
        primary[ds][sc] = {"scorer": {k: a["scorer"][k] for k in ("acc", "avg", "final", "pd", "base_final", "novel_final", "hm_inc")},
                           "ours": {k: a["ours"][k] for k in ("acc", "avg", "final", "pd", "base_final", "novel_final", "hm_inc")},
                           "paired": {k: {"mean": a["paired"][k]["mean"], "lo": a["paired"][k]["ci95"][0], "hi": a["paired"][k]["ci95"][1],
                                          "wins": a["paired"][k]["wins"], "losses": a["paired"][k]["losses"]}
                                      for k in ("avg", "final", "base_final", "novel_final", "harm_avg")},
                           "avg_values": a["paired"]["avg"]["values"], "operating": a["operating"],
                           "behavior": {k: a["behavior"][k] for k in ("queries", "changed", "rescued", "harmed")}}
    if extra:
        for sc in NEW:
            x = extra["extra"][ds][sc]; ss = x["sessions"]
            primary[ds][sc] = {"scorer": {"acc": ss["anchor"], "avg": x["anchor"]["mean_avg"], "final": x["anchor"]["mean_final"],
                                          "pd": ss["anchor_pd"], "base_final": x["anchor"]["mean_base_final"],
                                          "novel_final": x["anchor"]["mean_novel_final"]},
                               "ours": {"acc": ss["ours"], "avg": x["ours"]["mean_avg"], "final": x["ours"]["mean_final"],
                                        "pd": ss["ours_pd"], "base_final": x["ours"]["mean_base_final"],
                                        "novel_final": x["ours"]["mean_novel_final"]},
                               "paired": {"avg": dict(x["avg"]), "final": {"mean": x["final"], "lo": x["final_lo"], "hi": x["final_hi"]},
                                          "base_final": {"mean": x["base_final"]}, "novel_final": {"mean": x["novel_final"]},
                                          "harm_avg": {"mean": x["harm_avg"]}},
                               "avg_values": x["values"], "operating": x["operating"], "behavior": x["behavior"]}
# Holm over every collected scorer--dataset Avg sign test
cells = [(ds, sc) for ds in DS for sc in SC8 if sc in primary[ds]]
pvals = {c: sign_p(primary[c[0]][c[1]]["avg_values"]) for c in cells}
order = sorted(cells, key=lambda c: pvals[c]); run = 0.0; holm = {}
for rank, c in enumerate(order):
    run = max(run, min(1.0, (len(order) - rank) * pvals[c])); holm[c] = run
for (ds, sc), a in holm.items():
    primary[ds][sc]["sign_p"] = pvals[(ds, sc)]; primary[ds][sc]["holm_p"] = a

# ------------------------------------------------------------------ support budget (re-derived at each shot count)
shots = {ds: {sc: {} for sc in SC8} for ds in DS}
for r in study("multishot")[0]["rows"]:
    if r["Protocol"] == "rederived" and r["Scorer"] in MD_SC:
        shots[MD_DS[r["Dataset"]]][MD_SC[r["Scorer"]]][str(int(r["Shots"]))] = r["Delta Avg (95% CI)"]
for ds in DS:
    for sc in NEW:
        if sc in primary[ds]:
            shots[ds][sc]["5"] = {k: primary[ds][sc]["paired"]["avg"][k] for k in ("mean", "lo", "hi")}
        for k in (1, 3, 10, 15, 20):
            rec = v5(f"v5/shots/k{k}/results/{ds}.json")
            if rec and sc in rec["scorers"]:
                shots[ds][sc][str(k)] = cell(rec["scorers"][sc])

# ------------------------------------------------------------------ backbones (miniImageNet)
BB = {"ResNet-101": "rn101", "ViT-B/32": "vitb32", "ViT-B/16": "vitb16", "ViT-L/14": "vitl14"}
backbones = {b: {} for b in BB}
for r in study("backbones")[0]["rows"]:
    if r["Scorer"] in MD_SC:
        backbones[r["Backbone"]][MD_SC[r["Scorer"]]] = r["Delta (95% paired CI)"]
for b, tag in BB.items():
    rec = v5(f"v5/backbones/{tag}/results/miniimagenet.json")
    for sc in NEW:
        if rec and sc in rec["scorers"]:
            backbones[b][sc] = cell(rec["scorers"][sc])

# ------------------------------------------------------------------ class orders (10 alternatives + canonical 0)
orders = {ds: {sc: {} for sc in SC8} for ds in DS}
for r in study("novel_orders")[0]["rows"]:
    if r["Scorer"] in MD_SC:
        orders[MD_DS[r["Dataset"]]][MD_SC[r["Scorer"]]][str(int(r["Order"]))] = r["Delta Avg (95% seed CI)"]
for ds in DS:
    for o in range(11):
        rec = v5(f"v5/orders/results/{ds}_order{o:02d}.json")
        for sc in NEW:
            if rec and sc in rec["scorers"]:
                orders[ds][sc][str(o)] = cell(rec["scorers"][sc])

# ------------------------------------------------------------------ support corruption (frozen five-shot (K, eta))
MODES = ["drop_one", "duplicate_one", "cross_class_one", "base_mismatch_one", "antipodal_outlier_one"]
corruption = {m: {ds: {} for ds in DS} for m in MODES}
for r in study("support_corruption")[0]["rows"]:
    if r["Scorer"] in MD_SC:
        corruption[r["Corruption"]][MD_DS[r["Dataset"]]][MD_SC[r["Scorer"]]] = {
            "gain": r["TIEBREAK gain under corruption (95% CI)"], "scorer_drop": r["Anchor drop"], "ours_drop": r["+TIEBREAK drop"]}
for m in MODES:
    for ds in DS:
        rec = v5(f"v5/corruption/{m}/{ds}.json")
        for sc in NEW:
            if rec and sc in rec["scorers"] and sc in primary[ds]:
                x = rec["scorers"][sc]; clean = primary[ds][sc]
                corruption[m][ds][sc] = {"gain": cell(x), "scorer_drop": clean["scorer"]["avg"] - x["scorer"]["avg"],
                                         "ours_drop": clean["ours"]["avg"] - x["method"]["avg"]}

# ------------------------------------------------------------------ operating sensitivity (one variable at a time)
SETTINGS = ["k002", "k005", "k010", "k015", "k020", "k030", "k040", "kall",
            "e000", "e025", "e050", "e075", "e100", "e125", "e150", "e200"]
sensitivity = {ds: {sc: {} for sc in SC8} for ds in DS}
for r in study("operating_sensitivity")[0]["rows"]:
    if r["Scorer"] in MD_SC:
        sensitivity[MD_DS[r["Dataset"]]][MD_SC[r["Scorer"]]][r["Setting"]] = r["Delta Avg (95% CI)"]
for s in SETTINGS:
    for ds in DS:
        rec = v5(f"v5/sensitivity/results/{s}/{ds}.json")
        for sc in NEW:
            if rec and sc in rec["scorers"]:
                sensitivity[ds][sc][s] = cell(rec["scorers"][sc])

# ------------------------------------------------------------------ prompt providers
pt = load(HERE / "data/provider_transfer.json")
ARMS = ["gemini-reencode", "qwen3-8b", "ministral-8b", "qwen3-30b-a3b", "mistral-small-24b"]
providers = {a: {ds: {} for ds in DS} for a in ARMS}
if pt:
    for a in ARMS:
        for ds in DS:
            for sc in OLD:
                c = pt["providers"][a][ds][sc]
                providers[a][ds][sc] = {k: c[k] for k in ("mean", "lo", "hi", "wins", "losses")}
for a in ARMS:
    for ds in DS:
        rec = v5(f"v5/providers/{a}/results/{ds}.json")
        for sc in NEW:
            if rec and sc in rec["scorers"]:
                providers[a][ds][sc] = cell(rec["scorers"][sc])

# ------------------------------------------------------------------ claim-driven ablations
# For each control: the control's own gain over the scorer and the paired full-minus-control difference.
CONTROL_NAMES = {"final_comparative_only": "Comparative-only", "class_name_only": "Class-name-only",
                 "final_mismatched_comparative": "Cyclic mismatch"}
ablations = {v: {ds: {} for ds in DS} for v in list(CONTROL_NAMES) + ["final_no_support_check", "scalar_offset"]}
for r in study("semantic_controls")[1]["rows"]:
    if r["Scorer"] in MD_SC:
        v = next(k for k, n in CONTROL_NAMES.items() if n == r["Control"])
        ablations[v][MD_DS[r["Dataset"]]][MD_SC[r["Scorer"]]] = {"control_gain": r["Control-anchor Avg (95% CI)"],
                                                                "full_minus_control": r["Full-control Avg (95% CI)"]}
for r in study("matched_bias")[0]["rows"]:
    if r["Scorer"] in MD_SC:
        ablations["scalar_offset"][MD_DS[r["Dataset"]]][MD_SC[r["Scorer"]]] = {
            "control_gain": r["Bias - scorer Delta Avg"], "full_minus_control": r["TIEBREAK - bias Delta Avg"]}


def from_v5(variant, rel_tmpl, scorers):
    for ds in DS:
        rec = v5(rel_tmpl.format(ds=ds))
        for sc in scorers:
            if rec and sc in rec["scorers"] and sc in primary[ds]:
                ctrl = rec["scorers"][sc]["avg_values"]; full = primary[ds][sc]["avg_values"]
                ablations[variant][ds][sc] = {"control_gain": cell(rec["scorers"][sc]),
                                              "full_minus_control": interval([f - c for f, c in zip(full, ctrl)])}


for v in CONTROL_NAMES:
    from_v5(v, "v5/ablations/" + v + "/results/{ds}.json", NEW)
from_v5("final_no_support_check", "v5/ablations/final_no_support_check/results/{ds}.json", SC8)
from_v5("scalar_offset", "v5/bias/results/{ds}.json", NEW)

out = {"schema": "plos-eight-scorers-v1", "scorers": SC8, "inputs": inputs, "primary": primary, "shots": shots,
       "backbones": backbones, "orders": orders, "corruption": corruption, "sensitivity": sensitivity,
       "providers": providers, "ablations": ablations, "selector_rejected": sorted(SELECTOR_REJECTED),
       "holm_family": f"{len(cells)} scorer--dataset Avg sign tests"}
(HERE / "data/eight.json").write_text(json.dumps(out, indent=1))
missing = {k: sum(1 for ds in DS for sc in SC8 if sc not in out[k][ds]) for k in ("primary",)}
print("wrote data/eight.json; primary cells:", len(cells), "| v5 files:", len(V5))
