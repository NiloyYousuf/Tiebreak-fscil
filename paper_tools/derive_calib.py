#!/usr/bin/env python3
"""Snapshot the trained-scorer study (Goswami et al. covariance-calibrated FeCAM) into data/calib.json.

Reads ../experiments/calib-scorer-20261127/collected/summary.json (reduce_results.py output, collected from the GPU
host) and keeps only complete 20-draw results with passing integrity checks. Without the summary, an existing
snapshot is kept; without either, the study is absent and the paper omits it."""
import hashlib, json
from pathlib import Path
HERE = Path(__file__).resolve().parents[1]
SRC = HERE.parent / "experiments/calib-scorer-20261127/collected/summary.json"
DST = HERE / "data/calib.json"
if not SRC.exists():
    print("calib: no collected summary; %s" % ("keeping snapshot" if DST.exists() else "study absent"))
    raise SystemExit(0)
s = json.loads(SRC.read_text())
out = {"source": str(SRC.relative_to(HERE.parent)), "source_sha256": hashlib.sha256(SRC.read_bytes()).hexdigest(), "cells": {}}
for rel, r in s["files"].items():
    if r.get("completed_seeds") != list(range(1, 21)) or r.get("all_pass") is not True:
        continue
    name = Path(rel).stem                       # <dataset>_<variant>
    ds, variant = name.split("_", 1)
    rec = r["scorers"]["calib_fecam"]
    assert rec["n_seeds"] == 20 and len(rec["avg_values"]) == 20
    out["cells"].setdefault(ds, {})[variant] = rec
DST.write_text(json.dumps(out, indent=1))
print("calib:", {ds: sorted(v) for ds, v in out["cells"].items()})
