"""Paired analysis of the four final-repair leave-one-out controls."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from multiscore_anchors import ANCHORS, DISPLAY_NAMES
from final_tiebreak import (
    ABLATION_NO_VARIANCE_PRIOR,
    ABLATION_QUERY_ZSCORE,
    ABLATION_RELATIVE_FUSION,
    ABLATION_ROW_MEAN,
    REPAIRED,
)


DATASETS = ("cifar100", "cub200", "miniimagenet")
ABLATIONS = (
    ABLATION_QUERY_ZSCORE,
    ABLATION_NO_VARIANCE_PRIOR,
    ABLATION_RELATIVE_FUSION,
    ABLATION_ROW_MEAN,
)
LABELS = {
    ABLATION_QUERY_ZSCORE: "query-wise z-score instead of raw margins",
    ABLATION_NO_VARIANCE_PRIOR: "no base-derived variance prior",
    ABLATION_RELATIVE_FUSION: "relative-only semantic fusion",
    ABLATION_ROW_MEAN: "unequal-degree row-mean aggregation",
}
METRICS = ("avg", "final", "base_final", "novel_final", "harm_avg")
T19 = 2.093024054408263


def paired(left: list[dict], right: list[dict], metric: str) -> dict:
    values = [float(a[metric]) - float(b[metric]) for a, b in zip(left, right)]
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    half = T19 * math.sqrt(variance / len(values))
    return {
        "mean": mean,
        "ci95": [mean - half, mean + half],
        "wins": sum(value > 0 for value in values),
        "ties": sum(value == 0 for value in values),
        "losses": sum(value < 0 for value in values),
        "values": values,
    }


def load(path: Path, dataset: str, variant: str) -> dict:
    payload = json.loads(path.read_text())
    integrity = payload.get("integrity", {})
    if (
        payload.get("schema") != "tiebreak_compact-multiscore-exact-eval-v1"
        or payload.get("dataset") != dataset
        or payload.get("variant") != variant
        or payload.get("completed_seeds") != list(range(1, 21))
        or integrity.get("all_pass") is not True
        or integrity.get("final_method_revision")
        != "final-repaired-isotropic-prior-stable-ties-v2"
    ):
        raise RuntimeError("invalid or incomplete result: %s" % path)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--primary-dir", required=True)
    parser.add_argument("--ablation-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--markdown", required=True)
    args = parser.parse_args()
    primary_dir = Path(args.primary_dir)
    ablation_dir = Path(args.ablation_dir)
    report = {
        "schema": "tiebreak_final-repair-ablation-v1",
        "full_variant": REPAIRED,
        "paired_unit": "support seed",
        "independent_base_only_operating_derivation": True,
        "datasets": {},
        "integrity": {"anchor_rows_exact_across_all_arms": True},
    }
    lines = [
        "# Final-repair leave-one-out ablations",
        "",
        "Positive values mean the complete repaired rule is better than the independently derived ablation.",
        "",
        "| Dataset | Scorer | Removed repair | Full K/eta | Ablated K/eta | Delta Avg (95% CI) | W/T/L | Delta BaseF | Delta NovelF | Delta Hinc | Ablated vs anchor Avg |",
        "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for dataset in DATASETS:
        full = load(primary_dir / (dataset + ".json"), dataset, REPAIRED)
        report["datasets"][dataset] = {}
        for anchor in ANCHORS:
            full_anchor = full["arms"]["anchor_" + anchor]
            full_method = full["arms"]["tiebreak_" + anchor]
            report["datasets"][dataset][anchor] = {}
            for variant in ABLATIONS:
                ablated = load(
                    ablation_dir / variant / (dataset + ".json"), dataset, variant
                )
                ablated_anchor = ablated["arms"]["anchor_" + anchor]
                ablated_method = ablated["arms"]["tiebreak_" + anchor]
                if full_anchor["per_seed"] != ablated_anchor["per_seed"]:
                    report["integrity"]["anchor_rows_exact_across_all_arms"] = False
                    raise RuntimeError(
                        "anchor mismatch for %s %s %s" % (dataset, anchor, variant)
                    )
                full_minus_ablation = {
                    metric: paired(
                        full_method["per_seed"], ablated_method["per_seed"], metric
                    )
                    for metric in METRICS
                }
                ablation_minus_anchor = {
                    metric: paired(
                        ablated_method["per_seed"], ablated_anchor["per_seed"], metric
                    )
                    for metric in METRICS
                }
                row = {
                    "removed_repair": LABELS[variant],
                    "full_config": full_method["config"],
                    "ablated_config": ablated_method["config"],
                    "full_minus_ablation": full_minus_ablation,
                    "ablation_minus_anchor": ablation_minus_anchor,
                }
                report["datasets"][dataset][anchor][variant] = row
                avg = full_minus_ablation["avg"]
                lines.append(
                    "| %s | %s | %s | %d/%.6g | %d/%.6g | %+.3f [%+.3f,%+.3f] | %d/%d/%d | %+.3f | %+.3f | %+.3f | %+.3f |"
                    % (
                        dataset,
                        DISPLAY_NAMES[anchor],
                        LABELS[variant],
                        int(full_method["config"]["K"]),
                        float(full_method["config"]["eta"]),
                        int(ablated_method["config"]["K"]),
                        float(ablated_method["config"]["eta"]),
                        avg["mean"],
                        avg["ci95"][0],
                        avg["ci95"][1],
                        avg["wins"],
                        avg["ties"],
                        avg["losses"],
                        full_minus_ablation["base_final"]["mean"],
                        full_minus_ablation["novel_final"]["mean"],
                        full_minus_ablation["harm_avg"]["mean"],
                        ablation_minus_anchor["avg"]["mean"],
                    )
                )
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=1) + "\n")
    markdown = Path(args.markdown)
    markdown.parent.mkdir(parents=True, exist_ok=True)
    markdown.write_text("\n".join(lines) + "\n")
    print("wrote %s and %s" % (output, markdown), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
