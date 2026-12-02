"""Paired analysis for exact compact-TIEBREAK scorer subsets."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from multiscore_anchors import ANCHORS, ALL_ANCHORS, DISPLAY_NAMES
from final_tiebreak import METHOD_REVISION, VARIANTS as FINAL_VARIANTS
from variant_bridge import validate_variant


T19 = 2.093024054408263
METRICS = ("avg", "final", "base_final", "novel_final", "harm_avg", "pd")


def paired(method_rows: list[dict], anchor_rows: list[dict], metric: str) -> dict:
    differences = [
        float(method[metric]) - float(anchor[metric])
        for method, anchor in zip(method_rows, anchor_rows)
    ]
    mean = sum(differences) / len(differences)
    variance = sum((value - mean) ** 2 for value in differences) / (
        len(differences) - 1
    )
    standard_error = math.sqrt(variance / len(differences))
    return {
        "mean": mean,
        "ci95": [mean - T19 * standard_error, mean + T19 * standard_error],
        "wins": sum(value > 0 for value in differences),
        "ties": sum(value == 0 for value in differences),
        "losses": sum(value < 0 for value in differences),
        "values": differences,
    }


def aggregate_behavior(rows: list[dict]) -> dict:
    fields = (
        "queries", "changed", "rescued", "harmed", "right_unchanged",
        "wrong_unchanged", "truth_in_shortlist", "truth_outside_shortlist",
    )
    totals = {
        field: sum(int(row["behavior"][field]) for row in rows) for field in fields
    }
    totals["net_repairs"] = totals["rescued"] - totals["harmed"]
    totals["changed_fraction"] = totals["changed"] / totals["queries"]
    totals["shortlist_truth_coverage"] = (
        totals["truth_in_shortlist"] / totals["queries"]
    )
    return totals


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--markdown", required=True)
    parser.add_argument(
        "--anchors",
        default=",".join(ANCHORS),
        help="comma-separated scorer subset; defaults to the canonical six",
    )
    args = parser.parse_args()
    anchor_names = tuple(part.strip() for part in args.anchors.split(",") if part.strip())
    if (
        not anchor_names
        or len(anchor_names) != len(set(anchor_names))
        or any(name not in ALL_ANCHORS for name in anchor_names)
    ):
        parser.error("--anchors must be unique members of %s" % (ALL_ANCHORS,))
    datasets = ("cifar100", "cub200", "miniimagenet")
    result = {
        "schema": "tiebreak_compact-multiscore-analysis-v1",
        "paired_unit": "support seed",
        "datasets": {},
        "all_pass": True,
    }
    observed_variant = None
    lines = [
        "# Exact multi-scorer compact-TIEBREAK results",
        "",
        "Every TIEBREAK row uses an independently labelled-base-derived `(K, eta)` and the unchanged anchor on matched target rows.",
        "",
        "| Dataset | Anchor | K | eta | Anchor avg | +TIEBREAK avg | Delta (95% paired CI) | W/T/L | Final delta | BaseF delta | NovelF delta | Hinc delta |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for dataset in datasets:
        path = Path(args.input_dir) / (dataset + ".json")
        payload = json.loads(path.read_text())
        if payload.get("schema") != "tiebreak_compact-multiscore-exact-eval-v1":
            raise RuntimeError("invalid input schema: %s" % path)
        if payload.get("completed_seeds") != list(range(1, 21)):
            raise RuntimeError("incomplete seeds: %s" % path)
        if not payload.get("integrity", {}).get("all_pass"):
            raise RuntimeError("integrity failure: %s" % path)
        payload_variant = validate_variant(payload.get("variant", ""))
        if observed_variant is None:
            observed_variant = payload_variant
        elif payload_variant != observed_variant:
            raise RuntimeError("mixed method variants in %s" % args.input_dir)
        if (
            payload_variant in FINAL_VARIANTS
            and payload.get("integrity", {}).get("final_method_revision")
            != METHOD_REVISION
        ):
            raise RuntimeError("final method revision mismatch: %s" % path)
        dataset_result = {}
        for name in anchor_names:
            anchor = payload["arms"]["anchor_" + name]
            method = payload["arms"]["tiebreak_" + name]
            contrasts = {
                metric: paired(method["per_seed"], anchor["per_seed"], metric)
                for metric in METRICS
            }
            record = {
                "display_name": DISPLAY_NAMES[name],
                "public_config": {
                    "K": method["config"]["K"], "eta": method["config"]["eta"]
                },
                "anchor": {
                    key: anchor[key]
                    for key in (
                        "mean_avg", "mean_final", "mean_base_final",
                        "mean_novel_final", "mean_harm_avg", "mean_pd",
                    )
                },
                "tiebreak": {
                    key: method[key]
                    for key in (
                        "mean_avg", "mean_final", "mean_base_final",
                        "mean_novel_final", "mean_harm_avg", "mean_pd",
                    )
                },
                "paired_tiebreak_minus_anchor": contrasts,
                "behavior": aggregate_behavior(method["per_seed"]),
            }
            dataset_result[name] = record
            avg = contrasts["avg"]
            lines.append(
                "| %s | %s | %d | %.6f | %.3f | %.3f | %+.3f [%+.3f,%+.3f] | %d/%d/%d | %+.3f | %+.3f | %+.3f | %+.3f |"
                % (
                    dataset,
                    DISPLAY_NAMES[name],
                    record["public_config"]["K"],
                    record["public_config"]["eta"],
                    anchor["mean_avg"],
                    method["mean_avg"],
                    avg["mean"],
                    avg["ci95"][0],
                    avg["ci95"][1],
                    avg["wins"],
                    avg["ties"],
                    avg["losses"],
                    contrasts["final"]["mean"],
                    contrasts["base_final"]["mean"],
                    contrasts["novel_final"]["mean"],
                    contrasts["harm_avg"]["mean"],
                )
            )
        result["datasets"][dataset] = dataset_result
    result["variant"] = observed_variant
    result["method_revision"] = (
        METHOD_REVISION if observed_variant in FINAL_VARIANTS else None
    )
    lines.extend(
        [
            "",
            "`PD` is retained in the JSON analysis; lower is better, so its signed TIEBREAK-minus-anchor contrast must be interpreted accordingly.",
            "",
        ]
    )
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=1) + "\n")
    markdown = Path(args.markdown)
    markdown.parent.mkdir(parents=True, exist_ok=True)
    markdown.write_text("\n".join(lines))
    print("wrote %s and %s" % (output, markdown))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
