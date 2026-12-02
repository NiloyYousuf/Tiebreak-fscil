#!/usr/bin/env python3
"""Reduce code_v6 result files to small per-scorer summaries for the manuscript.

usage: reduce_v5.py <run_dir> <out.json> <result-glob>...
Every matching result file (run_exact_multiscore or run_global_novel_bias output) contributes, per scorer:
the scorer's and the method's means over the 20 support draws (Avg, Final, final base and new accuracy, H, PD),
paired method-minus-scorer differences with Student-t 95% intervals and win/tie/loss counts, the per-draw
paired Avg values, per-session means, and the operating (K, eta) where recorded. Keys are paths relative to
<run_dir>. Nothing is selected here.
"""
import json
import statistics as st
import sys
from pathlib import Path

T975 = 2.093  # Student t, 19 degrees of freedom
METRICS = ("avg", "final", "base_final", "novel_final", "harm_avg", "pd")


def interval(xs):
    m = st.mean(xs)
    h = T975 * st.stdev(xs) / len(xs) ** 0.5 if len(xs) > 1 else 0.0
    return {"mean": m, "lo": m - h, "hi": m + h, "wins": sum(x > 1e-12 for x in xs),
            "ties": sum(abs(x) <= 1e-12 for x in xs), "losses": sum(x < -1e-12 for x in xs)}


def reduce_file(path: Path) -> dict:
    d = json.loads(path.read_text())
    arms = d["arms"]
    out = {"dataset": d.get("dataset"), "completed_seeds": d.get("completed_seeds"),
           "all_pass": d.get("integrity", {}).get("all_pass"), "scorers": {}}
    for key, arm in arms.items():
        if not key.startswith("anchor_"):
            continue
        name = key[len("anchor_"):]
        method_key = next((p + name for p in ("tiebreak_", "bias_") if p + name in arms), None)
        if method_key is None:
            continue
        a_rows, m_rows = arm["per_seed"], arms[method_key]["per_seed"]
        assert [r["seed"] for r in a_rows] == [r["seed"] for r in m_rows], path
        rec = {"scorer": {k: st.mean(r[k] for r in a_rows) for k in METRICS if k in a_rows[0]},
               "method": {k: st.mean(r[k] for r in m_rows) for k in METRICS if k in m_rows[0]},
               "paired": {k: interval([m[k] - a[k] for a, m in zip(a_rows, m_rows)]) for k in METRICS if k in a_rows[0]},
               "avg_values": [m["avg"] - a["avg"] for a, m in zip(a_rows, m_rows)],
               "behavior": {k: sum(r.get("behavior", {}).get(k, 0) for r in m_rows) for k in ("queries", "changed", "rescued", "harmed")},
               "n_seeds": len(a_rows)}
        if "sessions" in a_rows[0]:
            T = len(a_rows[0]["sessions"])
            rec["scorer_sessions"] = [st.mean(r["sessions"][t] for r in a_rows) for t in range(T)]
            rec["method_sessions"] = [st.mean(r["sessions"][t] for r in m_rows) for t in range(T)]
        cfg = arms[method_key].get("config", {})
        if "K" in cfg:
            rec["K"], rec["eta"] = cfg["K"], cfg.get("eta")
        if "novel_bias" in cfg:
            rec["novel_bias"] = cfg["novel_bias"]
        out["scorers"][name] = rec
    return out


def main():
    run, dst = Path(sys.argv[1]), Path(sys.argv[2])
    summary = {"schema": "tiebreak-v5-summary-v1", "files": {}}
    for pattern in sys.argv[3:]:
        for path in sorted(run.glob(pattern)):
            if path.suffix == ".json" and not path.name.endswith(".tmp"):
                summary["files"][str(path.relative_to(run))] = reduce_file(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(summary, indent=1))
    print("reduced", len(summary["files"]), "files ->", dst)


if __name__ == "__main__":
    main()
