"""Paired analysis of final-rule semantic branch and mismatch controls."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from multiscore_anchors import ANCHORS, DISPLAY_NAMES
from final_tiebreak import (
    ABLATION_CLASS_NAME_ONLY,
    ABLATION_COMPARATIVE_ONLY,
    ABLATION_MISMATCHED_COMPARATIVE,
    METHOD_REVISION,
    REPAIRED,
)


DATASETS = ("cifar100", "cub200", "miniimagenet")
CONTROLS = (
    ABLATION_COMPARATIVE_ONLY,
    ABLATION_CLASS_NAME_ONLY,
    ABLATION_MISMATCHED_COMPARATIVE,
)
LABELS = {
    ABLATION_COMPARATIVE_ONLY: "comparative branch only",
    ABLATION_CLASS_NAME_ONLY: "class-name branch only",
    ABLATION_MISMATCHED_COMPARATIVE: "cyclically mismatched comparative bank",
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


def exact_sign_p(values: list[float]) -> float:
    nonzero = [value for value in values if value != 0.0]
    wins = sum(value > 0.0 for value in nonzero)
    tail = min(wins, len(nonzero) - wins)
    return min(
        1.0,
        2.0
        * sum(math.comb(len(nonzero), index) for index in range(tail + 1))
        / (2 ** len(nonzero)),
    )


def holm(rows: list[dict]) -> None:
    running = 0.0
    for rank, row in enumerate(sorted(rows, key=lambda value: value["sign_p"])):
        running = max(running, min(1.0, row["sign_p"] * (len(rows) - rank)))
        row["holm_adjusted_p"] = running


def load(path: Path, dataset: str, variant: str) -> dict:
    payload = json.loads(path.read_text())
    if (
        payload.get("schema") != "tiebreak_compact-multiscore-exact-eval-v1"
        or payload.get("dataset") != dataset
        or payload.get("variant") != variant
        or payload.get("completed_seeds") != list(range(1, 21))
        or payload.get("integrity", {}).get("all_pass") is not True
        or payload.get("integrity", {}).get("final_method_revision")
        != METHOD_REVISION
    ):
        raise RuntimeError("invalid or incomplete result: %s" % path)
    return payload


def direction(effect: dict) -> str:
    low, high = effect["ci95"]
    return "positive" if low > 0 else "negative" if high < 0 else "overlap"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--primary-dir", required=True)
    parser.add_argument("--control-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--markdown", required=True)
    args = parser.parse_args()
    primary_dir = Path(args.primary_dir)
    control_dir = Path(args.control_dir)
    rows = []
    anchor_identity = True
    for dataset in DATASETS:
        full = load(primary_dir / (dataset + ".json"), dataset, REPAIRED)
        for anchor in ANCHORS:
            full_anchor = full["arms"]["anchor_" + anchor]
            full_method = full["arms"]["tiebreak_" + anchor]
            for control in CONTROLS:
                payload = load(
                    control_dir / control / (dataset + ".json"), dataset, control
                )
                control_anchor = payload["arms"]["anchor_" + anchor]
                control_method = payload["arms"]["tiebreak_" + anchor]
                if full_anchor["per_seed"] != control_anchor["per_seed"]:
                    anchor_identity = False
                    raise RuntimeError(
                        "anchor mismatch for %s %s %s" % (dataset, anchor, control)
                    )
                full_minus_control = {
                    metric: paired(
                        full_method["per_seed"], control_method["per_seed"], metric
                    )
                    for metric in METRICS
                }
                control_minus_anchor = {
                    metric: paired(
                        control_method["per_seed"], control_anchor["per_seed"], metric
                    )
                    for metric in METRICS
                }
                row = {
                    "dataset": dataset,
                    "scorer": anchor,
                    "scorer_display": DISPLAY_NAMES[anchor],
                    "control": control,
                    "control_label": LABELS[control],
                    "full_config": full_method["config"],
                    "control_config": control_method["config"],
                    "full_minus_control": full_minus_control,
                    "control_minus_anchor": control_minus_anchor,
                }
                row["sign_p"] = exact_sign_p(full_minus_control["avg"]["values"])
                rows.append(row)
    for control in CONTROLS:
        holm([row for row in rows if row["control"] == control])
    summaries = {}
    for control in CONTROLS:
        selected = [row for row in rows if row["control"] == control]
        full_effects = [row["full_minus_control"]["avg"] for row in selected]
        anchor_effects = [row["control_minus_anchor"]["avg"] for row in selected]
        summaries[control] = {
            "cells": len(selected),
            "control_positive_means_vs_anchor": sum(x["mean"] > 0 for x in anchor_effects),
            "control_positive_intervals_vs_anchor": sum(
                direction(x) == "positive" for x in anchor_effects
            ),
            "full_higher_means": sum(x["mean"] > 0 for x in full_effects),
            "full_positive_intervals": sum(
                direction(x) == "positive" for x in full_effects
            ),
            "full_holm_significant": sum(row["holm_adjusted_p"] < 0.05 for row in selected),
        }
    report = {
        "schema": "tiebreak_final-semantic-controls-v1",
        "method_revision": METHOD_REVISION,
        "full_variant": REPAIRED,
        "controls": list(CONTROLS),
        "paired_unit": "support seed",
        "base_only_operating_rederived_per_control": True,
        "anchor_rows_exact_across_controls": anchor_identity,
        "summaries": summaries,
        "rows": rows,
    }
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=1) + "\n")
    lines = [
        "# Final-method semantic controls",
        "",
        "Every control independently rederives K and eta from labeled-base pseudo-sessions.",
        "",
        "| Control | Positive vs anchor | Positive CI vs anchor | Full higher | Full positive CI | Full Holm-significant |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for control in CONTROLS:
        summary = summaries[control]
        lines.append(
            "| %s | %d/18 | %d/18 | %d/18 | %d/18 | %d/18 |"
            % (
                LABELS[control],
                summary["control_positive_means_vs_anchor"],
                summary["control_positive_intervals_vs_anchor"],
                summary["full_higher_means"],
                summary["full_positive_intervals"],
                summary["full_holm_significant"],
            )
        )
    lines.extend(
        [
            "",
            "| Dataset | Scorer | Control | Control-anchor Avg (95% CI) | Full-control Avg (95% CI) | Holm p |",
            "|---|---|---|---:|---:|---:|",
        ]
    )
    for row in rows:
        anchor = row["control_minus_anchor"]["avg"]
        full = row["full_minus_control"]["avg"]
        lines.append(
            "| %s | %s | %s | %+.3f [%+.3f,%+.3f] | %+.3f [%+.3f,%+.3f] | %.4g |"
            % (
                row["dataset"],
                row["scorer_display"],
                row["control_label"],
                anchor["mean"],
                anchor["ci95"][0],
                anchor["ci95"][1],
                full["mean"],
                full["ci95"][0],
                full["ci95"][1],
                row["holm_adjusted_p"],
            )
        )
    markdown = Path(args.markdown)
    markdown.parent.mkdir(parents=True, exist_ok=True)
    markdown.write_text("\n".join(lines) + "\n")
    print("wrote %s and %s" % (output, markdown), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
