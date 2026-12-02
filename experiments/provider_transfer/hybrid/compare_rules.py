#!/usr/bin/env python3
"""Compare three aggregation rules of Arbiter on every scorer and dataset.

frozen  : fixed denominator K-1 and equal base shift (the method as frozen; primary study + further scorers)
rowmean : mean over each candidate's active edges, no equal base shift (ablation of the frozen campaign)
hybrid  : mean over active edges, then equal base shift (code_v4, this test)

For each cell it reports the test gain over the scorer (Avg), the paired hybrid-minus-frozen difference
over the 20 support draws, and the base-only pseudo-session accuracy recorded by each rule's (K, eta)
selection -- the quantity a base-only choice between rules would use. Writes hybrid_comparison.json.
"""
import json
import statistics as st
from pathlib import Path

HERE = Path(__file__).resolve().parents[2]            # experiments/provider-transfer-20261121
PAPER = HERE.parents[1] / "paper"
VENUE = HERE.parents[1] / "paper/experiments/results/TIEBREAK_FINAL-REPAIRED-STABLE-TIES-V2-20260825"
DS = ["cifar100", "cub200", "miniimagenet"]
PRIM = ["clip_zeroshot", "cosine_ncm", "teen", "shared_lda", "bimc_sgl", "bimc_ens"]
EXTRA = ["simpleshot", "fecam", "ranpac", "tip_adapter"]
T975 = 2.093  # Student t, 19 degrees of freedom


def ci(xs):
    m = st.mean(xs); h = T975 * st.stdev(xs) / len(xs) ** 0.5
    return m, m - h, m + h


hyb = json.loads((HERE / "collected/hybrid/analysis/analysis.json").read_text())["datasets"]
prim_an = json.loads((VENUE / "analysis/primary_multiscore_k5/analysis.json").read_text())["datasets"] \
    if (VENUE / "analysis/primary_multiscore_k5/analysis.json").exists() else None
extra_an = json.loads((HERE / "collected/scorers/analysis/analysis.json").read_text())["datasets"]
rowmean = {}
for tab in json.loads((PAPER / "data/studies/repair_ablation.json").read_text()):
    for r in tab["rows"]:
        if str(r.get("Removed repair", "")).startswith("unequal-degree row-mean"):
            rowmean[(r["Dataset"], r["Scorer"])] = r


def frozen_cell(ds, sc):
    if sc in EXTRA:
        return extra_an[ds][sc]
    prim = json.loads((PAPER / "data/primary_sessions.json").read_text())["datasets"][ds][sc]
    return {"paired_tiebreak_minus_anchor": prim["paired"]}


def sel_acc(path):
    return json.loads(Path(path).read_text())["best"]["acc_selector"]["accuracy"]


DISPLAY = {"clip_zeroshot": "CLIP zero-shot", "cosine_ncm": "cosine NCM", "teen": "TEEN", "shared_lda": "shared LDA",
           "bimc_sgl": "BiMC-Sgl", "bimc_ens": "BiMC-Ens"}
rows = []
for ds in DS:
    for sc in PRIM + EXTRA:
        h = hyb[ds][sc]["paired_tiebreak_minus_anchor"]
        f = frozen_cell(ds, sc)["paired_tiebreak_minus_anchor"]
        diff = [a - b for a, b in zip(h["avg"]["values"], f["avg"]["values"])]
        dm, dlo, dhi = ci(diff)
        rec = {"dataset": ds, "scorer": sc, "family": "primary" if sc in PRIM else "further",
               "frozen_gain": f["avg"]["mean"], "hybrid_gain": h["avg"]["mean"],
               "hybrid_gain_ci": h["avg"]["ci95"], "hybrid_wins_vs_scorer": h["avg"]["wins"],
               "hybrid_minus_frozen": dm, "hybrid_minus_frozen_ci": [dlo, dhi],
               "hybrid_beats_frozen_draws": sum(d > 0 for d in diff),
               "hybrid_base_final": h["base_final"]["mean"], "frozen_base_final": f["base_final"]["mean"],
               "hybrid_novel_final": h["novel_final"]["mean"], "frozen_novel_final": f["novel_final"]["mean"],
               "hybrid_K": hyb[ds][sc]["public_config"]["K"]}
        if sc in PRIM:
            rm = rowmean.get((ds, DISPLAY[sc]))
            if rm:
                rec["rowmean_gain"] = rm["Ablated vs anchor Avg"]
            rec["sel_frozen"] = sel_acc(VENUE / f"derived/primary/k5/{ds}_{sc}.json")
            rec["sel_rowmean"] = sel_acc(VENUE / f"repair_ablation/derived/final_row_mean/{ds}_{sc}.json")
        else:
            rec["sel_frozen"] = sel_acc(HERE / f"collected/scorers/derived/{ds}_{sc}.json")
        rec["sel_hybrid"] = sel_acc(HERE / f"collected/hybrid/derived/{ds}_{sc}.json")
        rows.append(rec)

(HERE / "collected/hybrid/hybrid_comparison.json").write_text(json.dumps(rows, indent=1))
print(f"{'dataset':12s} {'scorer':13s} {'frozen':>7s} {'rowmean':>8s} {'hybrid':>7s}  {'hyb-froz [95% CI]':>22s} {'draws':>5s} | base-only sel acc: frozen rowmean hybrid")
for r in rows:
    rm = r.get("rowmean_gain"); srm = r.get("sel_rowmean")
    print(f"{r['dataset']:12s} {r['scorer']:13s} {r['frozen_gain']:+7.2f} {('%+8.2f' % rm) if rm is not None else '       -'} {r['hybrid_gain']:+7.2f}  "
          f"{r['hybrid_minus_frozen']:+6.2f} [{r['hybrid_minus_frozen_ci'][0]:+.2f},{r['hybrid_minus_frozen_ci'][1]:+.2f}] {r['hybrid_beats_frozen_draws']:5d} | "
          f"{100*r['sel_frozen']:.2f} {('%.2f' % (100*srm)) if srm else '  -  '} {100*r['sel_hybrid']:.2f}")
for fam in ("primary", "further"):
    R = [r for r in rows if r["family"] == fam]
    print(f"\n[{fam}] cells={len(R)}  hybrid>frozen (CI>0): {sum(r['hybrid_minus_frozen_ci'][0] > 0 for r in R)}  "
          f"hybrid<frozen (CI<0): {sum(r['hybrid_minus_frozen_ci'][1] < 0 for r in R)}  "
          f"mean gain frozen {st.mean(r['frozen_gain'] for r in R):+.2f}  hybrid {st.mean(r['hybrid_gain'] for r in R):+.2f}"
          + (f"  rowmean {st.mean(r['rowmean_gain'] for r in R if 'rowmean_gain' in r):+.2f}" if fam == 'primary' else "")
          + f"  | base-only: hybrid>frozen {sum(r['sel_hybrid'] > r['sel_frozen'] for r in R)}/{len(R)}"
          + (f", rowmean>hybrid {sum(r['sel_rowmean'] > r['sel_hybrid'] for r in R)}/{len(R)}" if fam == 'primary' else "")
          + f"  | scorer-gain CI>0: hybrid {sum(r['hybrid_gain_ci'][0] > 0 for r in R)}/{len(R)}")
    print(f"   base final: frozen {st.mean(r['frozen_base_final'] for r in R):+.2f} hybrid {st.mean(r['hybrid_base_final'] for r in R):+.2f}"
          f" | new final: frozen {st.mean(r['frozen_novel_final'] for r in R):+.2f} hybrid {st.mean(r['hybrid_novel_final'] for r in R):+.2f}")
