"""Analyze ten hash-frozen arrival orders for all six scorers."""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from analyze_exact_multiscore import METRICS, paired
from multiscore_anchors import ANCHORS, DISPLAY_NAMES


DATASETS = ("cifar100", "cub200", "miniimagenet")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--clean-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--markdown", required=True)
    args = parser.parse_args()
    run = Path(args.run_dir)
    clean_dir = Path(args.clean_dir)
    campaign = json.loads((run / "orders" / "summary.json").read_text())
    report = {
        "schema": "tiebreak_novel-order-multiscore-analysis-v2",
        "orders": 11,
        "datasets": {},
        "integrity": {
            "canonical_order_is_identity": True,
            "canonical_and_primary_variants_match": True,
            "all_inputs_complete": True,
        },
        "canonical_replay_vs_primary_diagnostic": {},
    }
    lines = [
        "# Novel-class arrival-order robustness",
        "",
        "Order 0 is canonical; orders 1--10 were hash-frozen before evaluation. The base split and base-only selector are unchanged, while novel identities are relabeled into the same session widths.",
        "",
        "| Dataset | Order | Scorer | Delta Avg (95% seed CI) | W/T/L | Delta Final | Delta Hinc |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    for dataset in DATASETS:
        clean = json.loads((clean_dir / (dataset + ".json")).read_text())
        dataset_record = {name: {"orders": []} for name in ANCHORS}
        replay_diagnostic = {"arms": {}, "max_abs_accuracy_drift_pp": 0.0}
        entries = [
            row for row in campaign["campaign"] if row["dataset"] == dataset
        ]
        for entry in entries:
            order_id = int(entry["order_id"])
            path = run / "results" / ("%s_order%02d.json" % (dataset, order_id))
            payload = json.loads(path.read_text())
            if (
                payload.get("completed_seeds") != list(range(1, 21))
                or not payload.get("integrity", {}).get("all_pass")
                or not payload.get("class_order_sensitivity")
            ):
                report["integrity"]["all_inputs_complete"] = False
                raise RuntimeError("invalid order result %s" % path)
            for name in ANCHORS:
                anchor = payload["arms"]["anchor_" + name]
                method = payload["arms"]["tiebreak_" + name]
                contrasts = {
                    metric: paired(method["per_seed"], anchor["per_seed"], metric)
                    for metric in METRICS
                }
                record = {
                    "order_id": order_id,
                    "canonical": bool(entry["canonical"]),
                    "order_sha256": entry["order_sha256"],
                    "paired_tiebreak_minus_anchor": contrasts,
                }
                dataset_record[name]["orders"].append(record)
                avg = contrasts["avg"]
                lines.append(
                    "| %s | %d | %s | %+.3f [%+.3f,%+.3f] | %d/%d/%d | %+.3f | %+.3f |"
                    % (
                        dataset,
                        order_id,
                        DISPLAY_NAMES[name],
                        avg["mean"],
                        avg["ci95"][0],
                        avg["ci95"][1],
                        avg["wins"],
                        avg["ties"],
                        avg["losses"],
                        contrasts["final"]["mean"],
                        contrasts["harm_avg"]["mean"],
                    )
                )
                if order_id == 0:
                    manifest = json.loads(
                        (run / "orders" / ("%s_order00.json" % dataset)).read_text()
                    )
                    identity = list(map(int, manifest["novel_order_original_class_ids"]))
                    if not manifest.get("canonical") or identity != sorted(identity):
                        report["integrity"]["canonical_order_is_identity"] = False
                        raise RuntimeError("order 0 is not the identity arrival order")
                    if payload.get("variant") != clean.get("variant"):
                        report["integrity"]["canonical_and_primary_variants_match"] = False
                        raise RuntimeError("canonical replay and primary variants differ")
                    for arm_key in ("anchor_" + name, "tiebreak_" + name):
                        actual = payload["arms"][arm_key]["per_seed"]
                        expected = clean["arms"][arm_key]["per_seed"]
                        if [row["seed"] for row in actual] != [
                            row["seed"] for row in expected
                        ]:
                            raise RuntimeError("canonical replay seed mismatch")
                        drift = max(
                            abs(float(left[metric]) - float(right[metric]))
                            for left, right in zip(actual, expected)
                            for metric in ("avg", "final")
                        )
                        replay_diagnostic["arms"][arm_key] = {
                            "max_abs_avg_or_final_accuracy_drift_pp": drift
                        }
                        replay_diagnostic["max_abs_accuracy_drift_pp"] = max(
                            replay_diagnostic["max_abs_accuracy_drift_pp"], drift
                        )
        for name in ANCHORS:
            effects = [
                row["paired_tiebreak_minus_anchor"]["avg"]["mean"]
                for row in dataset_record[name]["orders"]
            ]
            dataset_record[name]["summary"] = {
                "mean": statistics.fmean(effects),
                "sd_across_orders": statistics.stdev(effects),
                "minimum": min(effects),
                "maximum": max(effects),
                "positive_orders": sum(value > 0 for value in effects),
                "negative_orders": sum(value < 0 for value in effects),
            }
        report["datasets"][dataset] = dataset_record
        report["canonical_replay_vs_primary_diagnostic"][dataset] = replay_diagnostic
    lines.extend(
        [
            "",
            "Order 0 is the identity replay through the same manifest-reconstructed support path used by every alternative order. Its difference from the primary DatasetManager support path is reported as a diagnostic rather than used as an equality gate; all robustness contrasts above remain internally matched.",
            "",
            "| Dataset | Maximum identity-replay drift vs. primary (pp) |",
            "|---|---:|",
        ]
    )
    for dataset in DATASETS:
        lines.append(
            "| %s | %.6f |"
            % (
                dataset,
                report["canonical_replay_vs_primary_diagnostic"][dataset][
                    "max_abs_accuracy_drift_pp"
                ],
            )
        )
    report["all_pass"] = all(report["integrity"].values())
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=1) + "\n")
    markdown = Path(args.markdown)
    markdown.parent.mkdir(parents=True, exist_ok=True)
    markdown.write_text("\n".join(lines) + "\n")
    print("wrote %s and %s" % (output, markdown))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
