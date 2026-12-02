#!/usr/bin/env python3
"""Analyze the canonical three-dataset BiMC-Ens prompt-member campaign."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from analyze_exact_multiscore import METRICS, paired


DATASETS = ("cifar100", "cub200", "miniimagenet")
DISPLAY = {
    "cifar100": "CIFAR-100",
    "cub200": "CUB-200",
    "miniimagenet": "miniImageNet",
}
SUBSETS = ("m1", "m2", "m3", "m12", "m13", "m23", "m123")
EXPECTED_SEEDS = list(range(1, 21))
REFERENCE_TOLERANCE = 1e-5


def seed_ids(rows: list[dict]) -> list[int]:
    return [int(row["seed"]) for row in rows]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--canonical-analysis", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--markdown", type=Path, required=True)
    args = parser.parse_args()

    canonical = json.loads(args.canonical_analysis.read_text())
    if canonical.get("schema") != "tiebreak_compact-multiscore-analysis-v1":
        raise RuntimeError("invalid canonical reference analysis")
    report = {
        "schema": "tiebreak_pair-member-bimc-ens-three-dataset-analysis-v1",
        "paired_unit": "support seed",
        "representation": "canonical legacy source-host OpenAI CLIP ViT-B/16 prompt-member cache",
        "datasets": {},
        "primary_reference_tolerance": REFERENCE_TOLERANCE,
        "primary_reference_max_abs_difference": 0.0,
        "primary_reference_is_integrity_gate": False,
        "all_pass": True,
    }
    lines = [
        "# Comparative-prompt members: BiMC-Ens on three datasets",
        "",
        "All seven subsets are retained. Each subset receives its own labelled-base derivation; no target result selects a subset.",
        "",
        "| Dataset | Subset | K | eta | BiMC-Ens Avg | +TIEBREAK Avg | Delta Avg (95% CI) | W/T/L | Delta Final | Delta Hinc |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    total_positive = 0
    reference_differences = []
    for dataset in DATASETS:
        pair_manifest_path = args.run_dir / "pairs" / dataset / "manifest.json"
        pair_manifest = json.loads(pair_manifest_path.read_text())
        if (
            pair_manifest.get("schema")
            != "tiebreak_canonical-pair-member-subset-manifest-v1"
            or pair_manifest.get("dataset") != dataset
            or pair_manifest.get("full_three_member_reconstruction_exact") is not True
            or pair_manifest.get("subsets", {}).get("m123", {}).get(
                "full_pair_reconstruction_exact"
            )
            is not True
        ):
            raise RuntimeError("invalid canonical member-subset manifest: %s" % pair_manifest_path)
        subset_records = {}
        reference_anchor_rows = None
        for subset in SUBSETS:
            path = args.run_dir / "results" / dataset / (subset + ".json")
            payload = json.loads(path.read_text())
            expected_pair = (args.run_dir / "pairs" / dataset / (subset + ".pt")).resolve()
            if (
                payload.get("schema")
                != "tiebreak_compact-multiscore-exact-eval-v1"
                or payload.get("dataset") != dataset
                or payload.get("shots") != 5
                or payload.get("operating_shots") != 5
                or payload.get("completed_seeds") != EXPECTED_SEEDS
                or not payload.get("integrity", {}).get("all_pass")
                or payload.get("prompt_member_sensitivity") is not True
                or payload.get("backbone_bundle") is not None
                or payload.get("support_corruption") != "clean"
                or Path(payload.get("pair_cache", "")).resolve() != expected_pair
                or set(payload.get("arms", {}))
                != {"anchor_bimc_ens", "tiebreak_bimc_ens"}
            ):
                raise RuntimeError("invalid prompt-member result: %s" % path)
            anchor = payload["arms"]["anchor_bimc_ens"]
            method = payload["arms"]["tiebreak_bimc_ens"]
            if seed_ids(anchor["per_seed"]) != EXPECTED_SEEDS or seed_ids(
                method["per_seed"]
            ) != EXPECTED_SEEDS:
                raise RuntimeError("unpaired seed rows: %s" % path)
            if reference_anchor_rows is None:
                reference_anchor_rows = anchor["per_seed"]
            else:
                for current, reference in zip(
                    anchor["per_seed"], reference_anchor_rows
                ):
                    for metric in METRICS:
                        if abs(float(current[metric]) - float(reference[metric])) > 1e-10:
                            raise RuntimeError(
                                "%s anchor changed with prompt subset" % dataset
                            )
            contrasts = {
                metric: paired(method["per_seed"], anchor["per_seed"], metric)
                for metric in METRICS
            }
            record = {
                "K": int(method["config"]["K"]),
                "eta": float(method["config"]["eta"]),
                "anchor_mean_avg": float(anchor["mean_avg"]),
                "tiebreak_mean_avg": float(method["mean_avg"]),
                "paired_tiebreak_minus_anchor": contrasts,
                "result": str(path.resolve()),
                "pair_cache": str(expected_pair),
            }
            subset_records[subset] = record
            avg = contrasts["avg"]
            total_positive += int(float(avg["ci95"][0]) > 0.0)
            lines.append(
                "| %s | %s | %d | %.6f | %.3f | %.3f | %+.3f [%+.3f,%+.3f] | %d/%d/%d | %+.3f | %+.3f |"
                % (
                    DISPLAY[dataset],
                    subset,
                    record["K"],
                    record["eta"],
                    record["anchor_mean_avg"],
                    record["tiebreak_mean_avg"],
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

        full = subset_records["m123"]
        canonical_cell = canonical["datasets"][dataset]["bimc_ens"]
        reference_pairs = {
            "K": (full["K"], canonical_cell["public_config"]["K"]),
            "eta": (full["eta"], canonical_cell["public_config"]["eta"]),
            "anchor_mean_avg": (
                full["anchor_mean_avg"],
                canonical_cell["anchor"]["mean_avg"],
            ),
            "tiebreak_mean_avg": (full["tiebreak_mean_avg"], canonical_cell["tiebreak"]["mean_avg"]),
            "paired_avg_gain": (
                full["paired_tiebreak_minus_anchor"]["avg"]["mean"],
                canonical_cell["paired_tiebreak_minus_anchor"]["avg"]["mean"],
            ),
        }
        signed_reference_gaps = {
            name: float(source) - float(primary)
            for name, (source, primary) in reference_pairs.items()
        }
        reference_differences.extend(abs(value) for value in signed_reference_gaps.values())
        report["datasets"][dataset] = {
            "subsets": subset_records,
            "positive_avg_intervals": sum(
                float(record["paired_tiebreak_minus_anchor"]["avg"]["ci95"][0]) > 0.0
                for record in subset_records.values()
            ),
            "source_full_bank_reconstruction_exact": True,
            "primary_reference_signed_differences": signed_reference_gaps,
            "source_full_bank_matches_primary_reference": all(
                abs(value) <= REFERENCE_TOLERANCE
                for value in signed_reference_gaps.values()
            ),
        }

    report["positive_avg_intervals"] = total_positive
    report["primary_reference_max_abs_difference"] = max(reference_differences)
    report["all_pass"] = bool(
        all(
            row["source_full_bank_reconstruction_exact"]
            for row in report["datasets"].values()
        )
    )
    lines.extend(
        [
            "",
            "Positive Avg intervals: %d/21." % total_positive,
            "",
            "The three-member mean reconstructs the frozen source-host bank exactly. The paper's primary bank is a separately encoded cache; the following source-minus-primary differences are reported as a bridge diagnostic and are not an integrity gate.",
            "",
            "| Dataset | Delta K | Delta eta | Delta anchor Avg | Delta TIEBREAK Avg | Delta gain |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for dataset in DATASETS:
        gap = report["datasets"][dataset]["primary_reference_signed_differences"]
        lines.append(
            "| %s | %+.0f | %+.9f | %+.9f | %+.9f | %+.9f |"
            % (
                DISPLAY[dataset],
                gap["K"],
                gap["eta"],
                gap["anchor_mean_avg"],
                gap["tiebreak_mean_avg"],
                gap["paired_avg_gain"],
            )
        )
    lines.extend(
        [
            "",
            "Maximum absolute source-versus-primary diagnostic difference across these quantities: %.9g."
            % report["primary_reference_max_abs_difference"],
            "",
        ]
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    args.markdown.parent.mkdir(parents=True, exist_ok=True)
    args.markdown.write_text("\n".join(lines))
    print("wrote %s and %s" % (args.out, args.markdown))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
