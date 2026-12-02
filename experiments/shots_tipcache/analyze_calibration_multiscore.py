"""Analyze base-temperature-calibrated decision confidence for all scorers."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from multiscore_anchors import ANCHORS, DISPLAY_NAMES


DATASETS = ("cifar100", "cub200", "miniimagenet")
FIELDS = (
    "ece_15",
    "adaptive_ece_15",
    "mce_15",
    "correctness_brier",
    "conditional_nll",
    "conditional_multiclass_brier",
    "mean_entropy",
    "accuracy_confidence_gap",
)
T19 = 2.093024054408263


def paired(method_rows: list[dict], anchor_rows: list[dict], field: str) -> dict:
    values = [float(method[field]) - float(anchor[field]) for method, anchor in zip(method_rows, anchor_rows)]
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    standard_error = math.sqrt(variance / len(values))
    return {
        "mean": mean,
        "ci95": [mean - T19 * standard_error, mean + T19 * standard_error],
        "wins_lower": sum(value < 0 for value in values),
        "ties": sum(value == 0 for value in values),
        "losses_higher": sum(value > 0 for value in values),
        "values": values,
    }


def aggregate_reliability(rows: list[dict], stratum: str) -> list[dict]:
    output = []
    for bin_index in range(15):
        bins = [row["calibration"][stratum]["fixed_width_bins"][bin_index] for row in rows]
        count = sum(int(record["count"]) for record in bins)
        output.append(
            {
                "lower": bins[0]["lower"],
                "upper": bins[0]["upper"],
                "count": count,
                "accuracy": (
                    sum(record["count"] * record["accuracy"] for record in bins if record["count"]) / count
                    if count else None
                ),
                "confidence": (
                    sum(record["count"] * record["confidence"] for record in bins if record["count"]) / count
                    if count else None
                ),
            }
        )
    return output


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--markdown", required=True)
    args = parser.parse_args()
    source = Path(args.input_dir)
    report = {
        "schema": "tiebreak_calibration-multiscore-analysis-v1",
        "probability_scope": "base-temperature-calibrated exact decision shortlist",
        "datasets": {},
        "all_pass": True,
    }
    lines = [
        "# Decision-set calibration",
        "",
        "Temperatures are fitted only on labelled-base pseudo-sessions. NLL and multiclass Brier are conditional on the truth being in the shortlist; coverage is reported separately.",
        "",
        "| Dataset | Scorer | Stratum | Anchor ECE | +TIEBREAK ECE | Delta ECE (95% CI) | Anchor Brier | +TIEBREAK Brier | Delta NLL | Coverage |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for dataset in DATASETS:
        path = source / (dataset + ".json")
        payload = json.loads(path.read_text())
        if (
            payload.get("completed_seeds") != list(range(1, 21))
            or not payload.get("integrity", {}).get("all_pass")
            or not payload.get("base_only_calibrated_probabilities")
        ):
            raise RuntimeError("invalid calibration result %s" % path)
        dataset_record = {}
        for name in ANCHORS:
            anchor_rows = payload["arms"]["anchor_" + name]["per_seed"]
            method_rows = payload["arms"]["tiebreak_" + name]["per_seed"]
            scorer_record = {"strata": {}}
            for stratum in ("all", "base", "novel"):
                anchor_metrics = [row["calibration"][stratum] for row in anchor_rows]
                method_metrics = [row["calibration"][stratum] for row in method_rows]
                contrasts = {
                    field: paired(method_metrics, anchor_metrics, field)
                    for field in FIELDS
                    if anchor_metrics[0].get(field) is not None
                    and method_metrics[0].get(field) is not None
                }
                record = {
                    "anchor_mean": {
                        field: sum(float(row[field]) for row in anchor_metrics) / len(anchor_metrics)
                        for field in FIELDS
                        if row_value_present(anchor_metrics, field)
                    },
                    "tiebreak_mean": {
                        field: sum(float(row[field]) for row in method_metrics) / len(method_metrics)
                        for field in FIELDS
                        if row_value_present(method_metrics, field)
                    },
                    "paired_tiebreak_minus_anchor": contrasts,
                    "anchor_reliability": aggregate_reliability(anchor_rows, stratum),
                    "tiebreak_reliability": aggregate_reliability(method_rows, stratum),
                    "anchor_coverage": sum(row["shortlist_truth_coverage"] for row in anchor_metrics) / len(anchor_metrics),
                    "tiebreak_coverage": sum(row["shortlist_truth_coverage"] for row in method_metrics) / len(method_metrics),
                }
                scorer_record["strata"][stratum] = record
                ece = contrasts["ece_15"]
                lines.append(
                    "| %s | %s | %s | %.4f | %.4f | %+.4f [%+.4f,%+.4f] | %.4f | %.4f | %+.4f | %.4f |"
                    % (
                        dataset,
                        DISPLAY_NAMES[name],
                        stratum,
                        record["anchor_mean"]["ece_15"],
                        record["tiebreak_mean"]["ece_15"],
                        ece["mean"],
                        ece["ci95"][0],
                        ece["ci95"][1],
                        record["anchor_mean"]["correctness_brier"],
                        record["tiebreak_mean"]["correctness_brier"],
                        contrasts.get("conditional_nll", {"mean": float("nan")})["mean"],
                        record["tiebreak_coverage"],
                    )
                )
            dataset_record[name] = scorer_record
        report["datasets"][dataset] = dataset_record
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=1) + "\n")
    markdown = Path(args.markdown)
    markdown.parent.mkdir(parents=True, exist_ok=True)
    markdown.write_text("\n".join(lines) + "\n")
    print("wrote %s and %s" % (output, markdown))
    return 0


def row_value_present(rows: list[dict], field: str) -> bool:
    return all(row.get(field) is not None for row in rows)


if __name__ == "__main__":
    raise SystemExit(main())
