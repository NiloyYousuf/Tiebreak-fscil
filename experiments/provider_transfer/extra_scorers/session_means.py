#!/usr/bin/env python3
"""Reduce the further-scorer result files (per seed, ~1 MB each) to per-session means over the 20 support
draws for each scorer with and without Arbiter: scorers/analysis/sessions.json (small, collected)."""
import json
import sys
from pathlib import Path

run = Path(sys.argv[1])
out = {"schema": "further-scorer-session-means-v1", "datasets": {}}
for ds in ("cifar100", "cub200", "miniimagenet"):
    d = json.loads((run / "scorers/results" / f"{ds}.json").read_text())
    out["datasets"][ds] = {}
    for arm, rec in d["arms"].items():
        rows = [r["sessions"] for r in rec["per_seed"]]
        n = len(rows)
        out["datasets"][ds][arm] = {"n_seeds": n,
                                    "sessions": [sum(r[t] for r in rows) / n for t in range(len(rows[0]))],
                                    "pd": sum(r["pd"] for r in rec["per_seed"]) / n}
(run / "scorers/analysis/sessions.json").write_text(json.dumps(out, indent=1))
print("wrote", run / "scorers/analysis/sessions.json")
