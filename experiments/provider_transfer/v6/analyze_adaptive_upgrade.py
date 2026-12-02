#!/usr/bin/env python3
"""Apply the frozen seeds-61--80 adaptive-TIEBREAK promotion gate."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path


DATASETS = ("cifar100", "cub200", "miniimagenet")
ANCHORS = ("clip_zeroshot", "cosine_ncm", "bimc_ens")
SEEDS = list(range(61, 81))
INCUMBENT = "support_selected_semantic_predictive_t"
T19 = 2.093024054408263


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(values: list[float]) -> dict:
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    half = T19 * math.sqrt(variance / len(values))
    nonzero = [value for value in values if value != 0.0]
    losses = sum(value < 0.0 for value in nonzero)
    negative_p = (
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
        reject = bool(still_rejecting and raw <= alpha / (total - rank))
        record["holm_significant_negative"] = reject
        if not reject:
            still_rejecting = False


def paired(payload: dict, anchor: str, selected: str, metric: str) -> list[float]:
    left = payload["arms"][f"tiebreak_{anchor}_{selected}"]["per_seed"]
    right = payload["arms"][f"tiebreak_{anchor}_{INCUMBENT}"]["per_seed"]
    if [row["seed"] for row in left] != SEEDS:
        raise RuntimeError("challenger seed identity mismatch")
    if [row["seed"] for row in right] != SEEDS:
        raise RuntimeError("incumbent seed identity mismatch")
    return [float(a[metric]) - float(b[metric]) for a, b in zip(left, right)]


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
        protocol.get("schema") == "tiebreak_adaptive-extension-protocol-v1"
        and protocol.get(
            "protocol_frozen_before_any_adaptive_candidate_or_seed61_80_run"
        )
        is True
        and protocol.get("prospective_seed61_80_supports_or_results_opened") is False
        and protocol.get("prospective_confirmation", {}).get("support_seeds") == SEEDS
        and selection.get("schema") == "tiebreak_adaptive-base-only-selection-v1"
        and selection.get(
            "protocol_frozen_before_any_adaptive_candidate_or_seed61_80_run"
        )
        is True
        and selection.get("prospective_seed61_80_supports_or_results_opened") is False
        and selection.get("incumbent_variant") == INCUMBENT
        and selection.get("replacement_eligible") is True
    ):
        raise RuntimeError("invalid frozen protocol or base-only selection")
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
            and len(payload.get("integrity", {}).get("support_manifests", [])) == 20
        ):
            raise RuntimeError(f"invalid adaptive prospective result: {path}")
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
        "macro_avg_gain": sum(avg) / 9
        >= float(frozen["minimum_macro_mean_avg_gain_points"]),
        "positive_avg_contexts": sum(value > 0.0 for value in avg)
        >= int(frozen["minimum_positive_avg_contexts_out_of_9"]),
        "macro_novel_gain": sum(novel) / 9
        >= float(frozen["minimum_macro_mean_novel_gain_points"]),
        "macro_hinc_gain": sum(harm) / 9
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
        "schema": "tiebreak_adaptive-prospective-decision-v1",
        "protocol_sha256": digest(protocol_path),
        "selection_sha256": digest(selection_path),
        "support_seeds": SEEDS,
        "selected_variant": selected,
        "incumbent_variant": INCUMBENT,
        "criteria": criteria,
        "promoted": promoted,
        "final_variant": selected if promoted else INCUMBENT,
        "aggregate": {
            "mean_context_delta_avg": sum(avg) / 9,
            "positive_avg_contexts": sum(value > 0.0 for value in avg),
            "mean_context_delta_novel": sum(novel) / 9,
            "minimum_context_delta_novel": min(novel),
            "mean_context_delta_hinc": sum(harm) / 9,
            "minimum_context_delta_hinc": min(harm),
        },
        "contexts": contexts,
    }
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=1) + "\n")
    lines = [
        "# Prospective adaptive-TIEBREAK validation",
        "",
        f"Selected challenger: `{selected}`. Promoted: **{promoted}**.",
        "",
        "| Dataset | Scorer | Delta Avg [95% CI] | Delta Novel [95% CI] | Delta H-inc [95% CI] |",
        "|---|---|---:|---:|---:|",
    ]
    for row in contexts:
        a, n, h = row["avg"], row["novel_avg"], row["harm_avg"]
        lines.append(
            "| %s | %s | %+.3f [%+.3f,%+.3f] | %+.3f [%+.3f,%+.3f] | %+.3f [%+.3f,%+.3f] |"
            % (
                row["dataset"], row["anchor"],
                a["mean"], a["ci95"][0], a["ci95"][1],
                n["mean"], n["ci95"][0], n["ci95"][1],
                h["mean"], h["ci95"][0], h["ci95"][1],
            )
        )
    Path(args.markdown).write_text("\n".join(lines) + "\n")
    print(f"promoted={promoted} final_variant={report['final_variant']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
