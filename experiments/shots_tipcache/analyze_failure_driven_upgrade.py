#!/usr/bin/env python3
"""Apply the frozen seeds-61--80 failure-driven TIEBREAK promotion gate."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from analyze_adaptive_upgrade import (
    ANCHORS,
    DATASETS,
    INCUMBENT,
    SEEDS,
    digest,
    holm,
    paired,
    summarize,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--selection", required=True)
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--markdown", required=True)
    args = parser.parse_args()
    protocol_path = Path(args.protocol)
    selection_path = Path(args.selection)
    protocol = json.loads(protocol_path.read_text())
    selection = json.loads(selection_path.read_text())
    if not (
        protocol.get("schema") == "tiebreak_failure-driven-protocol-v1"
        and protocol.get("protocol_frozen_before_any_failure_candidate_dataset_run")
        is True
        and protocol.get("fresh_base_validation_opened") is False
        and protocol.get("prospective_seed61_80_supports_or_results_opened")
        is False
        and protocol.get("prospective_confirmation", {}).get("support_seeds")
        == SEEDS
        and selection.get("schema")
        == "tiebreak_failure-driven-base-selection-v1"
        and selection.get("protocol_frozen_before_any_failure_candidate_dataset_run")
        is True
        and selection.get("prospective_seed61_80_supports_or_results_opened")
        is False
        and selection.get("incumbent_variant") == INCUMBENT
        and selection.get("replacement_eligible") is True
    ):
        raise RuntimeError("invalid frozen protocol or fresh-base selection")
    selected = selection["selected_variant"]
    if selected == INCUMBENT:
        raise RuntimeError("target evaluation is forbidden without a challenger")

    contexts = []
    expected_variants = ["canonical", INCUMBENT, selected]
    for dataset in DATASETS:
        path = Path(args.input_dir) / f"{dataset}.json"
        payload = json.loads(path.read_text())
        if not (
            payload.get("schema") == "tiebreak_design-multiscore-exact-eval-v1"
            and payload.get("completed_seeds") == SEEDS
            and payload.get("selected_anchors") == list(ANCHORS)
            and payload.get("selected_variants") == expected_variants
            and payload.get("integrity", {}).get("all_pass") is True
            and len(payload.get("integrity", {}).get("support_manifests", []))
            == len(SEEDS)
        ):
            raise RuntimeError(f"invalid failure-driven prospective result: {path}")
        for anchor in ANCHORS:
            contexts.append(
                {
                    "dataset": dataset,
                    "anchor": anchor,
                    "avg": summarize(paired(payload, anchor, selected, "avg")),
                    "novel_avg": summarize(
                        paired(payload, anchor, selected, "novel_avg")
                    ),
                    "harm_avg": summarize(
                        paired(payload, anchor, selected, "harm_avg")
                    ),
                }
            )
    for metric in ("avg", "novel_avg", "harm_avg"):
        holm([row[metric] for row in contexts])

    avg = [row["avg"]["mean"] for row in contexts]
    novel = [row["novel_avg"]["mean"] for row in contexts]
    harm = [row["harm_avg"]["mean"] for row in contexts]
    frozen = protocol["prospective_confirmation"]
    criteria = {
        "macro_avg_gain": sum(avg) / len(avg)
        >= float(frozen["minimum_macro_mean_avg_gain_points"]),
        "positive_avg_contexts": sum(value > 0.0 for value in avg)
        >= int(frozen["minimum_positive_avg_contexts_out_of_9"]),
        "macro_novel_gain": sum(novel) / len(novel)
        >= float(frozen["minimum_macro_mean_novel_gain_points"]),
        "macro_hinc_gain": sum(harm) / len(harm)
        >= float(frozen["minimum_macro_mean_hinc_gain_points"]),
        "minimum_context_novel_gain": min(novel)
        >= float(frozen["minimum_context_mean_novel_gain_points"]),
        "minimum_context_hinc_gain": min(harm)
        >= float(frozen["minimum_context_mean_hinc_gain_points"]),
        "no_holm_significant_negative_avg": not any(
            row["avg"]["holm_significant_negative"] for row in contexts
        ),
        "no_holm_significant_negative_novel": not any(
            row["novel_avg"]["holm_significant_negative"] for row in contexts
        ),
        "no_holm_significant_negative_hinc": not any(
            row["harm_avg"]["holm_significant_negative"] for row in contexts
        ),
    }
    promoted = all(criteria.values())
    report = {
        "schema": "tiebreak_failure-driven-prospective-decision-v1",
        "protocol_sha256": digest(protocol_path),
        "selection_sha256": digest(selection_path),
        "support_seeds": SEEDS,
        "selected_variant": selected,
        "incumbent_variant": INCUMBENT,
        "criteria": criteria,
        "promoted": promoted,
        "final_variant": selected if promoted else INCUMBENT,
        "aggregate": {
            "mean_context_delta_avg": sum(avg) / len(avg),
            "positive_avg_contexts": sum(value > 0.0 for value in avg),
            "mean_context_delta_novel": sum(novel) / len(novel),
            "minimum_context_delta_novel": min(novel),
            "mean_context_delta_hinc": sum(harm) / len(harm),
            "minimum_context_delta_hinc": min(harm),
        },
        "contexts": contexts,
    }
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=1) + "\n")
    lines = [
        "# Prospective failure-driven TIEBREAK validation",
        "",
        f"Selected challenger: `{selected}`. Promoted: **{promoted}**.",
        "",
        "| Dataset | Scorer | Delta Avg [95% CI] | Delta Novel [95% CI] | Delta H-inc [95% CI] |",
        "|---|---|---:|---:|---:|",
    ]
    for row in contexts:
        average, novel_row, harmonic = row["avg"], row["novel_avg"], row["harm_avg"]
        lines.append(
            "| %s | %s | %+.3f [%+.3f,%+.3f] | %+.3f [%+.3f,%+.3f] | %+.3f [%+.3f,%+.3f] |"
            % (
                row["dataset"],
                row["anchor"],
                average["mean"],
                average["ci95"][0],
                average["ci95"][1],
                novel_row["mean"],
                novel_row["ci95"][0],
                novel_row["ci95"][1],
                harmonic["mean"],
                harmonic["ci95"][0],
                harmonic["ci95"][1],
            )
        )
    Path(args.markdown).write_text("\n".join(lines) + "\n")
    print(f"promoted={promoted} final_variant={report['final_variant']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
