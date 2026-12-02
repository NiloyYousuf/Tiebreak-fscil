#!/usr/bin/env python3
"""Apply the frozen prospective promotion gate to seeds 21--40."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


DATASETS = ("cifar100", "cub200", "miniimagenet")
ANCHORS = ("clip_zeroshot", "cosine_ncm", "bimc_ens")
SEEDS = list(range(21, 41))
T19 = 2.093024054408263
MIN_MEAN_AVG_GAIN = 0.05  # Percentage-point metric scale.
MAX_CONTEXT_HARM = -0.25  # Percentage-point metric scale.


def paired_delta(payload: dict, anchor: str, variant: str, metric: str) -> list[float]:
    left = payload["arms"][f"tiebreak_{anchor}_{variant}"]["per_seed"]
    right = payload["arms"][f"tiebreak_{anchor}_canonical"]["per_seed"]
    if [row["seed"] for row in left] != SEEDS or [row["seed"] for row in right] != SEEDS:
        raise RuntimeError("prospective seed identity mismatch")
    return [float(a[metric]) - float(b[metric]) for a, b in zip(left, right)]


def summarize(values: list[float]) -> dict:
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    standard_error = math.sqrt(variance / len(values))
    half = T19 * standard_error
    nonzero = [value for value in values if value != 0.0]
    losses = sum(value < 0.0 for value in nonzero)
    # Exact one-sided sign test: the prospective harm test asks whether
    # negative seed differences occur more often than chance.  It needs no
    # distributional package and complements the paired mean/interval.
    negative_p = (
        sum(
            math.comb(len(nonzero), index)
            for index in range(losses, len(nonzero) + 1)
        )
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
        "one_sided_negative_p": negative_p,
        "values": values,
    }


def holm(records: list[dict], alpha: float = 0.05) -> None:
    ordered = sorted(records, key=lambda row: row["one_sided_negative_p"])
    running_adjusted = 0.0
    still_rejecting = True
    total = len(ordered)
    for rank, record in enumerate(ordered):
        raw = record["one_sided_negative_p"]
        running_adjusted = max(running_adjusted, min(1.0, raw * (total - rank)))
        record["holm_adjusted_negative_p"] = running_adjusted
        threshold = alpha / (total - rank)
        reject = bool(still_rejecting and raw <= threshold)
        record["holm_significant_negative"] = reject
        if not reject:
            still_rejecting = False


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", required=True)
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--markdown", required=True)
    args = parser.parse_args()
    selection = json.loads(Path(args.selection).read_text())
    if (
        selection.get("schema") != "tiebreak_base-only-upgrade-selection-v2"
        or selection.get("protocol_frozen_before_prospective_seed21_40_run")
        is not True
        or selection.get("prospective_seed21_40_results_opened") is not False
        or selection.get(
            "prior_seed1_20_design_diagnostics_exist_and_are_disclosed"
        )
        is not True
        or selection.get("replacement_eligible") is not True
    ):
        raise RuntimeError("invalid base-only selection artifact")
    variant = selection["selected_variant"]
    if variant == "canonical":
        raise RuntimeError("prospective target evaluation is forbidden when no upgrade was selected")

    contexts = []
    for dataset in DATASETS:
        path = Path(args.input_dir) / f"{dataset}.json"
        payload = json.loads(path.read_text())
        if (
            payload.get("schema") != "tiebreak_design-multiscore-exact-eval-v1"
            or payload.get("completed_seeds") != SEEDS
            or payload.get("selected_anchors") != list(ANCHORS)
            or payload.get("selected_variants") != ["canonical", variant]
            or payload.get("integrity", {}).get("all_pass") is not True
        ):
            raise RuntimeError(f"invalid prospective result: {path}")
        for anchor in ANCHORS:
            contexts.append(
                {
                    "dataset": dataset,
                    "anchor": anchor,
                    "avg": summarize(paired_delta(payload, anchor, variant, "avg")),
                    "novel_avg": summarize(
                        paired_delta(payload, anchor, variant, "novel_avg")
                    ),
                    "harm_avg": summarize(
                        paired_delta(payload, anchor, variant, "harm_avg")
                    ),
                }
            )

    for metric in ("avg", "novel_avg", "harm_avg"):
        holm([row[metric] for row in contexts])
    avg_means = [row["avg"]["mean"] for row in contexts]
    novel_means = [row["novel_avg"]["mean"] for row in contexts]
    harm_means = [row["harm_avg"]["mean"] for row in contexts]
    criteria = {
        "mean_delta_avg_at_least_0_05_point": (
            sum(avg_means) / len(avg_means) >= MIN_MEAN_AVG_GAIN
        ),
        "positive_avg_in_at_least_6_of_9_contexts": sum(value > 0 for value in avg_means) >= 6,
        "mean_delta_novel_nonnegative": sum(novel_means) / len(novel_means) >= 0.0,
        "mean_delta_hinc_nonnegative": sum(harm_means) / len(harm_means) >= 0.0,
        "no_context_delta_novel_below_minus_0_25_point": (
            min(novel_means) >= MAX_CONTEXT_HARM
        ),
        "no_context_delta_hinc_below_minus_0_25_point": (
            min(harm_means) >= MAX_CONTEXT_HARM
        ),
        "no_holm_significant_negative_avg_context": not any(
            row["avg"]["holm_significant_negative"] for row in contexts
        ),
        "no_holm_significant_negative_novel_context": not any(
            row["novel_avg"]["holm_significant_negative"] for row in contexts
        ),
        "no_holm_significant_negative_hinc_context": not any(
            row["harm_avg"]["holm_significant_negative"] for row in contexts
        ),
    }
    promoted = all(criteria.values())
    report = {
        "schema": "tiebreak_prospective-upgrade-validation-v1",
        "selected_variant": variant,
        "prospective_support_seeds": SEEDS,
        "paired_unit": "reconstruction-verified support seed",
        "familywise_method": (
            "Holm, separately over nine one-sided negative sign tests for "
            "Avg, Novel, and H-inc; harm requires a negative paired mean"
        ),
        "criteria": criteria,
        "promoted": promoted,
        "aggregate": {
            "mean_context_delta_avg": sum(avg_means) / len(avg_means),
            "positive_avg_contexts": sum(value > 0 for value in avg_means),
            "mean_context_delta_novel": sum(novel_means) / len(novel_means),
            "minimum_context_delta_novel": min(novel_means),
            "mean_context_delta_hinc": sum(harm_means) / len(harm_means),
            "minimum_context_delta_hinc": min(harm_means),
        },
        "contexts": contexts,
    }
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=1) + "\n")
    temporary.replace(output)
    lines = [
        "# Prospective TIEBREAK upgrade validation",
        "",
        f"Selected from base-only evidence: `{variant}`. Promotion: **{promoted}**.",
        "",
        "| Dataset | Scorer | Delta Avg [95% CI] | Delta Novel [95% CI] | Delta H-inc [95% CI] |",
        "|---|---|---:|---:|---:|",
    ]
    for row in contexts:
        avg, novel, harm = row["avg"], row["novel_avg"], row["harm_avg"]
        lines.append(
            "| %s | %s | %+.3f [%+.3f,%+.3f] | %+.3f [%+.3f,%+.3f] | %+.3f [%+.3f,%+.3f] |"
            % (
                row["dataset"],
                row["anchor"],
                avg["mean"], avg["ci95"][0], avg["ci95"][1],
                novel["mean"], novel["ci95"][0], novel["ci95"][1],
                harm["mean"], harm["ci95"][0], harm["ci95"][1],
            )
        )
    markdown = Path(args.markdown)
    markdown.parent.mkdir(parents=True, exist_ok=True)
    temporary_markdown = markdown.with_suffix(markdown.suffix + ".tmp")
    temporary_markdown.write_text("\n".join(lines) + "\n")
    temporary_markdown.replace(markdown)
    print("promoted=%s variant=%s" % (promoted, variant), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
