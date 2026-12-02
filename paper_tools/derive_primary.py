#!/usr/bin/env python3
"""Session-wise results of the frozen five-shot primary study.

Reads the per-seed primary result files of the VENUE-TIEBREAK stable-ties-v2
campaign from the externalized archive (read-only) and the paired analysis
kept in the repository. Writes paper/data/primary_sessions.json with the mean
over the 20 support manifests of overall, base and novel accuracy in every
session, for each scorer with and without the correction, plus the paired
summaries (mean difference, 95% interval, wins/ties/losses).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[2]
CAMPAIGN = "TIEBREAK_FINAL-REPAIRED-STABLE-TIES-V2-20260825"
ARCHIVE = (REPO.parent / "repo/selfcalib-disc-prompt/paper/experiments/results" / CAMPAIGN
           / "results/primary/k5")
ANALYSIS = (HERE.parent / "paper/experiments/results" / CAMPAIGN / "analysis/primary/analysis.json")
SCORERS = ["clip_zeroshot", "cosine_ncm", "teen", "shared_lda", "bimc_sgl", "bimc_ens"]
DATASETS = ["cifar100", "cub200", "miniimagenet"]


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def main():
    dst = HERE / "data/primary_sessions.json"
    missing = [ARCHIVE / f"{ds}.json" for ds in DATASETS if not (ARCHIVE / f"{ds}.json").is_file()]
    if missing:
        # A clean checkout retains the reduced results but externalizes the
        # large per-draw files. Verify the retained analysis before using it.
        retained = json.loads(dst.read_text())
        analysis_key = str(ANALYSIS.relative_to(REPO))
        assert retained["inputs"][analysis_key] == sha(ANALYSIS), "retained primary analysis changed"
        for ds in DATASETS:
            for sc in SCORERS:
                assert len(retained["datasets"][ds][sc]["paired"]["avg"]["values"]) == 20
        print("primary per-draw archive absent: using verified data/primary_sessions.json")
        return
    analysis = json.loads(ANALYSIS.read_text())
    out = {"schema": "plos-primary-sessions-v1", "inputs": {}, "datasets": {}}
    out["inputs"][str(ANALYSIS.relative_to(REPO))] = sha(ANALYSIS)
    for ds in DATASETS:
        path = ARCHIVE / f"{ds}.json"
        out["inputs"][f"repo/.../{CAMPAIGN}/results/primary/k5/{ds}.json"] = sha(path)
        d = json.loads(path.read_text())
        assert d["completed_seeds"] == list(range(1, 21)) and d["integrity"]["all_pass"]
        rec = {}
        for sc in SCORERS:
            arms = {}
            for arm, key in (("scorer", f"anchor_{sc}"), ("ours", f"tiebreak_{sc}")):
                a = d["arms"][key]
                seeds = a["per_seed"]
                T = len(seeds[0]["sessions"])
                acc = [mean([s["sessions"][t] for s in seeds]) for t in range(T)]
                base = [mean([s["session_metrics"][t]["base"] for s in seeds]) for t in range(T)]
                novel = [mean([s["session_metrics"][t]["novel"] for s in seeds]) for t in range(T)]
                arms[arm] = {
                    "acc": acc, "base": base, "novel": novel,
                    "avg": a["mean_avg"], "final": a["mean_final"], "pd": a["mean_pd"],
                    "base_final": a["mean_base_final"], "novel_final": a["mean_novel_final"],
                    "hm_inc": a["mean_harm_avg"],
                    "final_per_seed": [s["sessions"][-1] for s in seeds],
                }
            an = analysis["datasets"][ds][sc]
            arms["paired"] = an["paired_tiebreak_minus_anchor"]
            arms["operating"] = an["public_config"]
            arms["behavior"] = an["behavior"]
            arms["display_name"] = an["display_name"]
            rec[sc] = arms
        out["datasets"][ds] = rec
    # Holm step-down over the 18 direct scorer--dataset Avg sign tests of this paper
    mult = ANALYSIS.parent / "multiplicity.json"
    out["inputs"][str(mult.relative_to(REPO))] = sha(mult)
    comps = [c for c in json.loads(mult.read_text())["comparisons"] if c["scorer"] in SCORERS and c["dataset"] in DATASETS]
    assert len(comps) == 18
    order = sorted(range(18), key=lambda k: comps[k]["sign_p"])
    adj, run = [0.0] * 18, 0.0
    for rank, k in enumerate(order):
        run = max(run, min(1.0, (18 - rank) * comps[k]["sign_p"]))
        adj[k] = run
    out["holm18"] = {"max_adjusted_p": max(adj), "all_reject": all(a < 0.05 for a in adj),
                     "cells": [{"dataset": c["dataset"], "scorer": c["scorer"], "sign_p": c["sign_p"], "holm_p": a}
                               for c, a in zip(comps, adj)]}
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, indent=1))
    print("wrote", dst)


if __name__ == "__main__":
    main()
