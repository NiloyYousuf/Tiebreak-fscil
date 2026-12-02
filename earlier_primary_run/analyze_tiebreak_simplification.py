#!/usr/bin/env python3
"""Apply the frozen seeds-41--60 TIEBREAK simplification gate."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path


DATASETS = ("cifar100", "cub200", "miniimagenet")
ANCHORS = ("clip_zeroshot", "cosine_ncm", "bimc_ens")
SEEDS = list(range(41, 61))
VARIANTS = (
    "canonical",
    "support_selected_semantic",
    "support_selected_semantic_predictive_t",
)
METRICS = ("avg", "novel_avg", "harm_avg")
T19 = 2.093024054408263


def summarize(values: list[float]) -> dict:
    if len(values) != 20:
        raise ValueError("exactly 20 paired values are required")
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    half = T19 * math.sqrt(variance / len(values))
    nonzero = [value for value in values if value != 0.0]
    losses = sum(value < 0.0 for value in nonzero)
    harm_p = (
        sum(math.comb(len(nonzero), k) for k in range(losses, len(nonzero) + 1))
        / (2 ** len(nonzero))
        if nonzero and mean < 0.0
        else 1.0
    )
    return {
        "mean": mean,
        "ci95": [mean - half, mean + half],
        "wins": sum(value > 0.0 for value in values),
        "ties": sum(value == 0.0 for value in values),
        "losses": sum(value < 0.0 for value in values),
        "one_sided_negative_p": harm_p,
        "values": values,
    }


def noninferiority(values: list[float], margin: float) -> dict:
    record = summarize(values)
    shifted = [value + margin for value in values]
    nonzero = [value for value in shifted if value != 0.0]
    wins = sum(value > 0.0 for value in nonzero)
    p_value = (
        sum(math.comb(len(nonzero), k) for k in range(wins, len(nonzero) + 1))
        / (2 ** len(nonzero))
        if nonzero
        else 1.0
    )
    record.update(
        {
            "practical_margin": margin,
            "margin_shifted_wins": wins,
            "margin_shifted_ties": len(shifted) - len(nonzero),
            "margin_shifted_losses": sum(value < 0.0 for value in nonzero),
            "one_sided_noninferiority_p": p_value,
        }
    )
    return record


def holm(records: list[dict], p_key: str, result_key: str, alpha: float = 0.05) -> None:
    ordered = sorted(records, key=lambda row: row[p_key])
    still_rejecting = True
    running_adjusted = 0.0
    total = len(ordered)
    for rank, record in enumerate(ordered):
        raw = record[p_key]
        running_adjusted = max(running_adjusted, min(1.0, raw * (total - rank)))
        record["holm_adjusted_" + p_key] = running_adjusted
        reject = bool(still_rejecting and raw <= alpha / (total - rank))
        record[result_key] = reject
        if not reject:
            still_rejecting = False


def paired(payload: dict, anchor: str, left: str, right: str, metric: str) -> list[float]:
    left_rows = payload["arms"][f"tiebreak_{anchor}_{left}"]["per_seed"]
    right_rows = payload["arms"][f"tiebreak_{anchor}_{right}"]["per_seed"]
    if [row["seed"] for row in left_rows] != SEEDS:
        raise RuntimeError("left-arm seed identity mismatch")
    if [row["seed"] for row in right_rows] != SEEDS:
        raise RuntimeError("right-arm seed identity mismatch")
    return [float(a[metric]) - float(b[metric]) for a, b in zip(left_rows, right_rows)]


def validate_protocol(path: Path) -> dict:
    record = json.loads(path.read_text())
    valid = (
        record.get("schema") == "tiebreak_simplification-protocol-v1"
        and record.get("protocol_frozen_before_seed41_60_materialization") is True
        and record.get("prospective_seed41_60_supports_or_results_opened") is False
        and record.get("candidate_variant") == VARIANTS[1]
        and record.get("incumbent_variant") == VARIANTS[2]
        and record.get("canonical_reference_variant") == VARIANTS[0]
        and record.get("datasets") == list(DATASETS)
        and record.get("anchors") == list(ANCHORS)
        and record.get("support_seeds") == SEEDS
        and int(record.get("shots", -1)) == 5
    )
    if not valid:
        raise RuntimeError("invalid or changed simplification protocol")
    return record


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--markdown", required=True)
    args = parser.parse_args()
    protocol_path = Path(args.protocol)
    protocol = validate_protocol(protocol_path)
    efficacy = protocol["candidate_efficacy_vs_canonical"]
    ni = protocol["candidate_noninferiority_vs_incumbent"]
    margins = ni["practical_margins"]

    contexts = []
    for dataset in DATASETS:
        path = Path(args.input_dir) / f"{dataset}.json"
        payload = json.loads(path.read_text())
        valid = (
            payload.get("schema") == "tiebreak_design-multiscore-exact-eval-v1"
            and payload.get("completed_seeds") == SEEDS
            and payload.get("selected_anchors") == list(ANCHORS)
            and payload.get("selected_variants") == list(VARIANTS)
            and payload.get("integrity", {}).get("all_pass") is True
            and len(payload.get("integrity", {}).get("support_manifests", [])) == 20
        )
        if not valid:
            raise RuntimeError(f"invalid confirmatory result: {path}")
        for anchor in ANCHORS:
            vs_canonical = {}
            vs_incumbent = {}
            for metric in METRICS:
                vs_canonical[metric] = summarize(
                    paired(payload, anchor, VARIANTS[1], VARIANTS[0], metric)
                )
                vs_incumbent[metric] = noninferiority(
                    paired(payload, anchor, VARIANTS[1], VARIANTS[2], metric),
                    float(margins[metric]),
                )
            contexts.append(
                {
                    "dataset": dataset,
                    "anchor": anchor,
                    "candidate_vs_canonical": vs_canonical,
                    "candidate_vs_incumbent": vs_incumbent,
                }
            )

    for metric in METRICS:
        holm(
            [row["candidate_vs_canonical"][metric] for row in contexts],
            "one_sided_negative_p",
            "holm_significant_negative",
        )
        holm(
            [row["candidate_vs_incumbent"][metric] for row in contexts],
            "one_sided_noninferiority_p",
            "holm_significant_noninferior",
        )

    efficacy_means = {
        metric: [row["candidate_vs_canonical"][metric]["mean"] for row in contexts]
        for metric in METRICS
    }
    ni_means = {
        metric: [row["candidate_vs_incumbent"][metric]["mean"] for row in contexts]
        for metric in METRICS
    }
    efficacy_criteria = {
        "macro_avg_gain": sum(efficacy_means["avg"]) / 9
        >= float(efficacy["minimum_macro_mean_avg_gain"]),
        "positive_avg_contexts": sum(value > 0 for value in efficacy_means["avg"])
        >= int(efficacy["minimum_positive_avg_contexts_out_of_9"]),
        "macro_novel_gain": sum(efficacy_means["novel_avg"]) / 9
        >= float(efficacy["minimum_macro_mean_novel_gain"]),
        "macro_hinc_gain": sum(efficacy_means["harm_avg"]) / 9
        >= float(efficacy["minimum_macro_mean_hinc_gain"]),
        "minimum_context_novel_gain": min(efficacy_means["novel_avg"])
        >= float(efficacy["minimum_context_mean_novel_gain"]),
        "minimum_context_hinc_gain": min(efficacy_means["harm_avg"])
        >= float(efficacy["minimum_context_mean_hinc_gain"]),
        "no_holm_significant_negative_avg": not any(
            row["candidate_vs_canonical"]["avg"]["holm_significant_negative"]
            for row in contexts
        ),
        "no_holm_significant_negative_novel": not any(
            row["candidate_vs_canonical"]["novel_avg"]["holm_significant_negative"]
            for row in contexts
        ),
        "no_holm_significant_negative_hinc": not any(
            row["candidate_vs_canonical"]["harm_avg"]["holm_significant_negative"]
            for row in contexts
        ),
    }
    macro_minimum = ni["minimum_macro_candidate_minus_incumbent"]
    context_minimum = ni["minimum_context_candidate_minus_incumbent"]
    ni_criteria = {}
    for metric in METRICS:
        ni_criteria[f"macro_{metric}"] = sum(ni_means[metric]) / 9 >= float(
            macro_minimum[metric]
        )
        ni_criteria[f"minimum_context_{metric}"] = min(ni_means[metric]) >= float(
            context_minimum[metric]
        )
        ni_criteria[f"all_contexts_holm_noninferior_{metric}"] = all(
            row["candidate_vs_incumbent"][metric]["holm_significant_noninferior"]
            for row in contexts
        )
    simplified = all(efficacy_criteria.values()) and all(ni_criteria.values())
    final_variant = VARIANTS[1] if simplified else VARIANTS[2]
    report = {
        "schema": "tiebreak_prospective-simplification-decision-v1",
        "protocol_sha256": hashlib.sha256(protocol_path.read_bytes()).hexdigest(),
        "support_seeds": SEEDS,
        "candidate_variant": VARIANTS[1],
        "incumbent_variant": VARIANTS[2],
        "efficacy_criteria": efficacy_criteria,
        "noninferiority_criteria": ni_criteria,
        "all_efficacy_criteria_pass": all(efficacy_criteria.values()),
        "all_noninferiority_criteria_pass": all(ni_criteria.values()),
        "simplified": simplified,
        "final_variant": final_variant,
        "aggregate": {
            "candidate_vs_canonical": {
                metric: sum(efficacy_means[metric]) / 9 for metric in METRICS
            },
            "candidate_vs_incumbent": {
                metric: sum(ni_means[metric]) / 9 for metric in METRICS
            },
            "positive_avg_contexts_vs_canonical": sum(
                value > 0 for value in efficacy_means["avg"]
            ),
        },
        "contexts": contexts,
    }
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=1) + "\n")
    lines = [
        "# Prospective TIEBREAK simplification decision",
        "",
        f"Simplified: **{simplified}**. Final variant: `{final_variant}`.",
        "",
        "| Dataset | Scorer | Candidate-canonical Avg | Novel | H-inc | Candidate-incumbent Avg | Novel | H-inc |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in contexts:
        ec = row["candidate_vs_canonical"]
        nc = row["candidate_vs_incumbent"]
        lines.append(
            "| %s | %s | %+.3f | %+.3f | %+.3f | %+.3f | %+.3f | %+.3f |"
            % (
                row["dataset"], row["anchor"],
                ec["avg"]["mean"], ec["novel_avg"]["mean"], ec["harm_avg"]["mean"],
                nc["avg"]["mean"], nc["novel_avg"]["mean"], nc["harm_avg"]["mean"],
            )
        )
    lines.extend(
        [
            "",
            "## Gate",
            "",
            f"- Efficacy criteria: `{all(efficacy_criteria.values())}`",
            f"- Non-inferiority criteria: `{all(ni_criteria.values())}`",
            f"- Final variant: `{final_variant}`",
        ]
    )
    Path(args.markdown).write_text("\n".join(lines) + "\n")
    print(f"simplified={simplified} final_variant={final_variant}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
