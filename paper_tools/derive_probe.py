#!/usr/bin/env python3
"""Reduce the raw geometry probes to the aggregates used by Figs 2 and 3.

The raw probes (data/probe/geometry_*.json, 3-7 MB each) exceed the repository's
size policy for result files. They stay on WORKERA and in the local working copy,
and their SHA-256 hashes are recorded in data/probe/MANIFEST.json. This script
writes data/probe_summary.json, which is small and tracked. Every figure and
number is built from that summary.
"""
from __future__ import annotations

import hashlib
import json
import statistics as st
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
PROBE = HERE / "data/probe"
DS = ["cifar100", "cub200", "miniimagenet"]
COL = HERE.parent / 'experiments/provider-transfer-20261121/collected/v6'
ROOTS = json.loads((COL.parent.parent / 'code/v5/rerun_plan_20261125.json').read_text())['hosts']


def main():
    manifest, summary = {}, {"schema": "plos-probe-summary-v2", "method_revision": "arbiter-predictive-pairwise-v1", "datasets": {}}
    for ds in DS:
        path = PROBE / f"geometry_{ds}.json"
        raw = path.read_bytes()
        host = (COL / ('probe_collected_' + path.name)).read_text().strip()
        manifest[path.name] = {'sha256': hashlib.sha256(raw).hexdigest(), 'bytes': len(raw), 'remote': host + ':' + ROOTS[host] + '/v6/probe/' + path.name, 'method_revision': 'arbiter-predictive-pairwise-v1'}
        d = json.loads(raw)
        rec = {"seeds": d["seeds"], "pair_seeds": d["pair_seeds"], "operating": d["operating"],
               "pair_scorer": "simpleshot" if any(p["scorer"] == "simpleshot" for p in d["pairs"]) else "cosine_ncm",
               "error_locality": d["error_locality"], "evidence_final_session": d["evidence_final_session"]}
        # confused pairs of the nearest-prototype scorer: SimpleShot in the eight-scorer probe, cosine NCM in the old one
        pair_scorer = "simpleshot" if any(p["scorer"] == "simpleshot" for p in d["pairs"]) else "cosine_ncm"
        pairs = [p for p in d["pairs"] if p["scorer"] == pair_scorer]
        perp = [p["test_sep_comparative_perp"] for p in pairs]
        rec["typical"] = {"median_dprime_perp": st.median(perp), "n_pairs": len(perp),
                          "share_positive": sum(v > 0 for v in perp) / len(perp)}
        summary["datasets"][ds] = rec
    case = PROBE / 'case_cub200.json'
    if case.exists():
        raw = case.read_bytes()
        host = (COL / ('probe_collected_' + case.name)).read_text().strip()
        manifest[case.name] = {'sha256': hashlib.sha256(raw).hexdigest(), 'bytes': len(raw),
                               'remote': host + ':' + ROOTS[host] + '/v6/probe/' + case.name,
                               'method_revision': 'arbiter-predictive-pairwise-v1'}
    (PROBE / "MANIFEST.json").write_text(json.dumps(manifest, indent=1))
    (HERE / "data/probe_summary.json").write_text(json.dumps(summary, indent=1))
    print("wrote data/probe_summary.json and data/probe/MANIFEST.json")


if __name__ == "__main__":
    main()
