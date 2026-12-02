"""Paired support-corruption analysis for every canonical frozen scorer."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from analyze_exact_multiscore import METRICS, paired
from multiscore_anchors import ANCHORS, DISPLAY_NAMES


DATASETS = ("cifar100", "cub200", "miniimagenet")
MODES = (
    "drop_one",
    "duplicate_one",
    "cross_class_one",
    "base_mismatch_one",
    "antipodal_outlier_one",
)


def paired_difference(left: list[dict], right: list[dict], metric: str) -> dict:
    return paired(left, right, metric)


def interaction(
    corrupt_method: list[dict],
    clean_method: list[dict],
    corrupt_anchor: list[dict],
    clean_anchor: list[dict],
    metric: str,
) -> dict:
    synthetic_left = []
    synthetic_right = []
    for cm, xm, ca, xa in zip(
        corrupt_method, clean_method, corrupt_anchor, clean_anchor
    ):
        synthetic_left.append({metric: float(cm[metric]) - float(xm[metric])})
        synthetic_right.append({metric: float(ca[metric]) - float(xa[metric])})
    return paired(synthetic_left, synthetic_right, metric)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--clean-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--markdown", required=True)
    args = parser.parse_args()
    run = Path(args.run_dir)
    clean_dir = Path(args.clean_dir)
    report = {
        "schema": "tiebreak_support-corruption-analysis-v1",
        "paired_unit": "original clean support seed",
        "modes": {},
        "all_pass": True,
    }
    lines = [
        "# Deterministic support-corruption stress tests",
        "",
        "Every corrupted support set is derived deterministically from its verified clean five-shot manifest. The scorer and TIEBREAK see the identical corrupted support.",
        "",
        "| Corruption | Dataset | Scorer | Anchor drop | +TIEBREAK drop | Resilience interaction | TIEBREAK gain under corruption (95% CI) | W/T/L | NovelF gain | Hinc gain |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mode in MODES:
        mode_record = {}
        for dataset in DATASETS:
            clean = json.loads((clean_dir / (dataset + ".json")).read_text())
            corrupt_path = run / "results" / mode / (dataset + ".json")
            corrupt = json.loads(corrupt_path.read_text())
            if (
                corrupt.get("support_corruption") != mode
                or corrupt.get("completed_seeds") != list(range(1, 21))
                or not corrupt.get("integrity", {}).get("all_pass")
                or clean.get("completed_seeds") != list(range(1, 21))
                or not clean.get("integrity", {}).get("all_pass")
            ):
                raise RuntimeError("invalid support-stress input %s" % corrupt_path)
            dataset_record = {}
            for name in ANCHORS:
                clean_anchor = clean["arms"]["anchor_" + name]["per_seed"]
                clean_method = clean["arms"]["tiebreak_" + name]["per_seed"]
                corrupt_anchor = corrupt["arms"]["anchor_" + name]["per_seed"]
                corrupt_method = corrupt["arms"]["tiebreak_" + name]["per_seed"]
                record = {
                    "anchor_corrupt_minus_clean": {
                        metric: paired_difference(corrupt_anchor, clean_anchor, metric)
                        for metric in METRICS
                    },
                    "tiebreak_corrupt_minus_clean": {
                        metric: paired_difference(corrupt_method, clean_method, metric)
                        for metric in METRICS
                    },
                    "tiebreak_minus_anchor_under_corruption": {
                        metric: paired_difference(corrupt_method, corrupt_anchor, metric)
                        for metric in METRICS
                    },
                    "resilience_interaction": {
                        metric: interaction(
                            corrupt_method,
                            clean_method,
                            corrupt_anchor,
                            clean_anchor,
                            metric,
                        )
                        for metric in METRICS
                    },
                }
                dataset_record[name] = record
                gain = record["tiebreak_minus_anchor_under_corruption"]["avg"]
                lines.append(
                    "| %s | %s | %s | %+.3f | %+.3f | %+.3f | %+.3f [%+.3f,%+.3f] | %d/%d/%d | %+.3f | %+.3f |"
                    % (
                        mode,
                        dataset,
                        DISPLAY_NAMES[name],
                        record["anchor_corrupt_minus_clean"]["avg"]["mean"],
                        record["tiebreak_corrupt_minus_clean"]["avg"]["mean"],
                        record["resilience_interaction"]["avg"]["mean"],
                        gain["mean"],
                        gain["ci95"][0],
                        gain["ci95"][1],
                        gain["wins"],
                        gain["ties"],
                        gain["losses"],
                        record["tiebreak_minus_anchor_under_corruption"]["novel_final"]["mean"],
                        record["tiebreak_minus_anchor_under_corruption"]["harm_avg"]["mean"],
                    )
                )
            mode_record[dataset] = dataset_record
        report["modes"][mode] = mode_record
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
