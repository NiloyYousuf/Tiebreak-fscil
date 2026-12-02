#!/usr/bin/env python3
"""Apply the frozen base-only rho simplification decision without target data."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics


def interval(values):
    mean = statistics.mean(values)
    half = 2.093024054408263 * statistics.stdev(values) / math.sqrt(len(values))
    return {"mean": mean, "lo": mean - half, "hi": mean + half, "values": values}


def sign_noninferiority(values, margin):
    shifted = [v + margin for v in values]
    count = sum(v != 0 for v in shifted)
    wins = sum(v > 0 for v in shifted)
    return sum(math.comb(count, k) for k in range(wins, count + 1)) / (2 ** count) if count else 1.0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--campaign", type=Path, required=True)
    args = p.parse_args()
    protocol_path = args.campaign / "code/simplify/PROTOCOL_20261125.json"
    protocol = json.loads(protocol_path.read_text())
    col = args.campaign / "collected/simplify"
    status = json.loads((col / "AUDIT_STATUS.json").read_text())
    weighted, unweighted = protocol["incumbent"], protocol["candidate"]
    cells = {}
    for path in sorted((col / "results").glob("*.json")):
        if ".partial." in path.name:
            continue
        data = json.loads(path.read_text())
        assert data["complete"] and data["protocol_sha256"] == hashlib.sha256(protocol_path.read_bytes()).hexdigest()
        for condition, record in data["conditions"].items():
            assert record["episodes"] == protocol["validation_episodes"]
            metrics = {}
            for metric in ["avg", "novel_final", "harm_avg", "base_final"]:
                values = [b[metric] - a[metric] for a, b in
                          zip(record["per_episode"][weighted], record["per_episode"][unweighted])]
                assert len(values) == 20 and all(math.isfinite(v) for v in values)
                metrics[metric] = interval(values)
            key = (condition, data["dataset"], data["anchor"])
            assert key not in cells
            cells[key] = {"dataset": data["dataset"], "anchor": data["anchor"], "metrics": metrics,
                          "avg_noninferiority_p": sign_noninferiority(metrics["avg"]["values"], protocol["gate"]["avg_practical_margin_pp"])}
    families = {}
    for condition in protocol["conditions"]:
        records = [value for (c, ds, sc), value in cells.items() if c == condition]
        expected = 21 if condition == "clean1" else 24
        ordered = sorted(records, key=lambda r: r["avg_noninferiority_p"])
        running = 0.0
        for rank, record in enumerate(ordered):
            # Missing tests receive p=1 for a conservative bound; the
            # preregistered family size never shrinks after early stopping.
            running = max(running, min(1.0, (expected - rank) * record["avg_noninferiority_p"]))
            record["avg_noninferiority_holm_p"] = running
        if records:
            mean = statistics.mean(r["metrics"]["avg"]["mean"] for r in records)
            worst = min(r["metrics"]["avg"]["mean"] for r in records)
            worst_novel = min(r["metrics"]["novel_final"]["mean"] for r in records)
            worst_harm = min(r["metrics"]["harm_avg"]["mean"] for r in records)
            ni = sum(r["avg_noninferiority_holm_p"] <= 0.05 for r in records)
            passed = (len(records) == expected and mean >= protocol["gate"]["avg_minimum_macro_mean_pp"]
                      and worst >= protocol["gate"]["avg_minimum_cell_mean_pp"] and ni == expected
                      and worst_novel >= protocol["gate"]["novel_final_minimum_cell_mean_pp"]
                      and worst_harm >= protocol["gate"]["harm_avg_minimum_cell_mean_pp"])
        else:
            mean = worst = worst_novel = worst_harm = None
            ni = 0
            passed = False
        families[condition] = {"contexts": len(records), "required_contexts": expected,
                               "macro_avg_difference_pp": mean, "worst_avg_difference_pp": worst,
                               "worst_novel_final_difference_pp": worst_novel,
                               "worst_harm_avg_difference_pp": worst_harm,
                               "holm_noninferior_contexts": ni, "passed": passed, "cells": records}
    promote = all(f["passed"] for f in families.values()) and not status["selection_rejected"] and not status["failures"]
    decision = {"schema": "arbiter-rho-simplification-decision-v1",
                "decided_utc": datetime.now(timezone.utc).isoformat(),
                "protocol_sha256": hashlib.sha256(protocol_path.read_bytes()).hexdigest(),
                "promote_unweighted": promote, "main_variant": unweighted if promote else weighted,
                "families": families, "selection_rejected": status["selection_rejected"],
                "stopped_early": status.get("stopped_early", False),
                "necessary_failures": status.get("necessary_failures", []),
                "execution_failures": status["failures"],
                "next_step": "Rerun every paper-facing study under the unweighted rule before changing the main paper's numbers."
                if promote else "Retain the weighted main method and report this base-only simplification audit."}
    (col / "DECISION.json").write_text(json.dumps(decision, indent=1) + "\n")
    print("PROMOTE UNWEIGHTED" if promote else "RETAIN WEIGHTED")
    for condition, record in families.items():
        print(condition, "passed", record["passed"], "macro delta", record["macro_avg_difference_pp"],
              "noninferior", record["holm_noninferior_contexts"], "/", record["required_contexts"])


if __name__ == "__main__":
    main()
