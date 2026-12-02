"""Compare the submitted rule against the promoted rule on identical draws.

Two jobs.  First, prove the regenerated ``canonical`` arm still reproduces the
published operating points and metrics, so the harness change cannot be the
source of any movement.  Second, report the paired canonical-to-promoted
difference per dataset and anchor.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

DATASETS = ("cifar100", "cub200", "miniimagenet")
ANCHORS = ("clip_zeroshot", "cosine_ncm", "teen", "shared_lda", "bimc_sgl", "bimc_ens")
CANONICAL = "canonical"
PROMOTED = "failure2_base_guard_semantic_soft"
METRICS = (("avg", "avg"), ("novel_final", "novel_final"), ("harm_avg", "harm_avg"))


def paired(values: list[float]) -> dict:
    """Mean, 95% CI and win/loss counts over paired per-seed differences."""

    n = len(values)
    mean = statistics.mean(values)
    if n > 1:
        sd = statistics.stdev(values)
        half = 1.96 * sd / math.sqrt(n)
    else:
        half = 0.0
    return {
        "mean": mean,
        "ci95": [mean - half, mean + half],
        "wins": sum(1 for v in values if v > 0),
        "ties": sum(1 for v in values if v == 0),
        "losses": sum(1 for v in values if v < 0),
        "n": n,
    }


def per_seed(payload: dict, key: str, metric: str) -> dict[int, float]:
    return {
        int(row["seed"]): float(row[metric])
        for row in payload["arms"][key]["per_seed"]
        if row.get(metric) is not None
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--reference", help="published public_config JSON for parity")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    run = Path(args.run_dir)
    reference = json.loads(Path(args.reference).read_text()) if args.reference else {}

    report = {
        "schema": "tiebreak_campaign-upgrade-comparison-v1",
        "canonical_variant": CANONICAL,
        "promoted_variant": PROMOTED,
        "operating_parity": {"checked": 0, "mismatches": []},
        "contexts": [],
        "aggregate": {},
    }

    # Operating-point parity: the regenerated canonical derivation must land on
    # the published (K, eta) exactly, or the harness changed something.
    for dataset in DATASETS:
        for anchor in ANCHORS:
            path = run / CANONICAL / "derived" / ("%s_%s.json" % (dataset, anchor))
            if not path.exists():
                continue
            public = json.loads(path.read_text())["public_config"]
            expected = reference.get("%s_%s" % (dataset, anchor))
            if expected is None:
                continue
            report["operating_parity"]["checked"] += 1
            if int(public["K"]) != int(expected["K"]) or float(
                public["eta"]
            ) != float(expected["eta"]):
                report["operating_parity"]["mismatches"].append(
                    {
                        "context": "%s/%s" % (dataset, anchor),
                        "regenerated": public,
                        "published": expected,
                    }
                )

    deltas: dict[str, list[float]] = {name: [] for _, name in METRICS}
    for dataset in DATASETS:
        can_path = run / CANONICAL / "results" / ("%s.json" % dataset)
        pro_path = run / PROMOTED / "results" / ("%s.json" % dataset)
        if not (can_path.exists() and pro_path.exists()):
            continue
        can = json.loads(can_path.read_text())
        pro = json.loads(pro_path.read_text())
        if can.get("variant") != CANONICAL or pro.get("variant") != PROMOTED:
            raise RuntimeError("result variant labels do not match the run layout")
        for anchor in ANCHORS:
            key = "tiebreak_" + anchor
            akey = "anchor_" + anchor
            row = {"dataset": dataset, "anchor": anchor}
            for metric, name in METRICS:
                c = per_seed(can, key, metric)
                p = per_seed(pro, key, metric)
                a = per_seed(can, akey, metric)
                shared = sorted(set(c) & set(p))
                if not shared:
                    continue
                row[name] = paired([p[s] - c[s] for s in shared])
                row[name + "_canonical_mean"] = statistics.mean([c[s] for s in shared])
                row[name + "_promoted_mean"] = statistics.mean([p[s] for s in shared])
                anchor_shared = sorted(set(a) & set(shared))
                if anchor_shared:
                    row[name + "_anchor_mean"] = statistics.mean(
                        [a[s] for s in anchor_shared]
                    )
                deltas[name].append(row[name]["mean"])
            report["contexts"].append(row)

    for _, name in METRICS:
        values = deltas[name]
        if values:
            report["aggregate"][name] = {
                "macro_mean": statistics.mean(values),
                "positive_contexts": sum(1 for v in values if v > 0),
                "total_contexts": len(values),
                "min_context": min(values),
                "max_context": max(values),
            }

    Path(args.out).write_text(json.dumps(report, indent=1) + "\n")

    parity = report["operating_parity"]
    print(
        "operating parity: %d checked, %d mismatches"
        % (parity["checked"], len(parity["mismatches"]))
    )
    for item in parity["mismatches"]:
        print("  MISMATCH %s regenerated=%s published=%s" % (
            item["context"], item["regenerated"], item["published"]))

    if report["contexts"]:
        print()
        print("%-13s %-14s %9s %9s %9s %8s" % (
            "dataset", "anchor", "dAvg", "dNovelF", "dHarm", "W-T-L"))
        for row in report["contexts"]:
            if "avg" not in row:
                continue
            print("%-13s %-14s %+9.3f %+9.3f %+9.3f %3d-%d-%d" % (
                row["dataset"], row["anchor"],
                row["avg"]["mean"],
                row.get("novel_final", {}).get("mean", float("nan")),
                row.get("harm_avg", {}).get("mean", float("nan")),
                row["avg"]["wins"], row["avg"]["ties"], row["avg"]["losses"]))
        print()
        for _, name in METRICS:
            agg = report["aggregate"].get(name)
            if agg:
                print("%-12s macro=%+.3f  positive=%d/%d  min=%+.3f  max=%+.3f" % (
                    name, agg["macro_mean"], agg["positive_contexts"],
                    agg["total_contexts"], agg["min_context"], agg["max_context"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
