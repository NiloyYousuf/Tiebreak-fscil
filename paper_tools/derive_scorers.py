#!/usr/bin/env python3
"""Further training-free scorers (paper/data/extra_scorers.json).

Sources, all copied back from WORKERA by experiments/provider-transfer-20261121/code/collect.sh:
* collected/scorers/analysis/analysis.json: SimpleShot, FeCAM, RanPAC (class-balanced), Tip-Adapter
  (5-shot cache) with Arbiter, run with code_v3 on the primary protocol;
* collected/scorers/diagnostics/cifar100_{verbatim,adapted}.json: per-session base/new accuracy on one
  base-only pseudo-episode, the evidence for the two FSCIL adaptations;
and, read-only from the frozen VENUE campaign, the HyCal and FDR reconstructions
(paper/.../reconstructions/analysis/k5/analysis.json). Writes nothing if the scorer run is absent.
"""
from __future__ import annotations

import hashlib
import json
from math import comb
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[2]
COL = HERE.parent / "experiments/provider-transfer-20261121/collected/scorers"
REC = (HERE.parent / "paper/experiments/results/TIEBREAK_FINAL-REPAIRED-STABLE-TIES-V2-20260825"
       / "reconstructions/analysis/k5/analysis.json")
DS = ["cifar100", "cub200", "miniimagenet"]
EXTRA = ["simpleshot", "fecam", "ranpac", "tip_adapter"]
RECON = ["hycal", "fdr"]


def summarize(path: Path, names: list[str]) -> dict:
    a = json.loads(path.read_text())
    out = {}
    for ds in DS:
        out[ds] = {}
        for sc in names:
            x = a["datasets"][ds][sc]
            p = x["paired_tiebreak_minus_anchor"]
            out[ds][sc] = {
                "anchor": {k: x["anchor"][k] for k in ("mean_avg", "mean_final", "mean_base_final", "mean_novel_final")},
                "ours": {k: x["tiebreak"][k] for k in ("mean_avg", "mean_final", "mean_base_final", "mean_novel_final")},
                "avg": {"mean": p["avg"]["mean"], "lo": p["avg"]["ci95"][0], "hi": p["avg"]["ci95"][1],
                        "wins": p["avg"]["wins"], "losses": p["avg"]["losses"]},
                "final": p["final"]["mean"], "final_lo": p["final"]["ci95"][0], "final_hi": p["final"]["ci95"][1],
                "base_final": p["base_final"]["mean"], "novel_final": p["novel_final"]["mean"],
                "harm_avg": p["harm_avg"]["mean"], "ties": p["avg"]["ties"], "values": p["avg"]["values"],
                "sign_p": sign_p(p["avg"]["values"]), "operating": x["public_config"],
                "behavior": {k: x["behavior"][k] for k in ("queries", "changed", "rescued", "harmed")}}
    return out


def sign_p(values):
    """Exact two-sided sign test over support draws (ties dropped), as in the primary study."""
    w = sum(v > 0 for v in values); l = sum(v < 0 for v in values); n = w + l
    k = min(w, l)
    return min(1.0, 2.0 * sum(comb(n, i) for i in range(k + 1)) / 2.0 ** n) if n else 1.0


def holm(cells):
    keys = sorted(cells, key=lambda c: cells[c])
    adj, run = {}, 0.0
    for rank, c in enumerate(keys):
        run = max(run, min(1.0, (len(keys) - rank) * cells[c]))
        adj[c] = run
    return adj


def main():
    src = COL / "analysis/analysis.json"
    if not src.exists():
        print("further-scorer run not collected; nothing written")
        return
    inputs = {}
    for p in (src, REC, *sorted((COL / "diagnostics").glob("*.json"))):
        inputs[str(p.relative_to(REPO))] = hashlib.sha256(p.read_bytes()).hexdigest()
    diag = {}
    for p in sorted((COL / "diagnostics").glob("cifar100_*.json")):
        d = json.loads(p.read_text())
        diag[d["label"]] = d["rows"]
    extra = summarize(src, EXTRA)
    adj = holm({(ds, sc): extra[ds][sc]["sign_p"] for ds in DS for sc in EXTRA})
    for (ds, sc), a in adj.items():
        extra[ds][sc]["holm_p"] = a
    sess_path = COL / "analysis/sessions.json"
    inputs[str(sess_path.relative_to(REPO))] = hashlib.sha256(sess_path.read_bytes()).hexdigest()
    sessions = json.loads(sess_path.read_text())["datasets"]
    for ds in DS:
        for sc in EXTRA:
            extra[ds][sc]["sessions"] = {"anchor": sessions[ds]["anchor_" + sc]["sessions"],
                                         "ours": sessions[ds]["tiebreak_" + sc]["sessions"],
                                         "anchor_pd": sessions[ds]["anchor_" + sc]["pd"],
                                         "ours_pd": sessions[ds]["tiebreak_" + sc]["pd"]}
    out = {"schema": "plos-extra-scorers-v2", "inputs": inputs, "holm_family": "12 further-scorer Avg sign tests",
           "extra": extra, "reconstructions": summarize(REC, RECON), "diagnostics": diag}
    dst = HERE / "data/extra_scorers.json"
    dst.write_text(json.dumps(out, indent=1))
    print("wrote", dst)


if __name__ == "__main__":
    main()
