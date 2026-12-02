#!/usr/bin/env python3
"""Select at most one failure-driven TIEBREAK challenger on fresh base evidence."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from design_tiebreak import FAILURE_VARIANTS, SPECS
from validate_failure_driven_base import structural_config


DATASETS = ("cifar100", "cub200", "miniimagenet")
ANCHORS = ("clip_zeroshot", "cosine_ncm", "bimc_ens")
INCUMBENT = "support_selected_semantic_predictive_t"
CANDIDATES = (INCUMBENT,) + FAILURE_VARIANTS
FIT_EPISODES = list(range(0, 6))
VALIDATION_EPISODES = list(range(2401, 2413))
MIN_MEAN_GAIN = 0.0005
MIN_CONTEXT_WINS = 6
TIE_TOLERANCE = 0.0001


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_context(
    fit_directory: Path,
    validation_directory: Path,
    dataset: str,
    anchor: str,
    variant: str,
) -> dict:
    fit_path = fit_directory / f"{dataset}_{anchor}_{variant}.json"
    validation_path = validation_directory / f"{dataset}_{anchor}_{variant}.json"
    fit = json.loads(fit_path.read_text())
    validation = json.loads(validation_path.read_text())
    valid = (
        fit.get("schema") == "tiebreak_design-multiscore-derivation-v1"
        and fit.get("dataset") == dataset
        and fit.get("anchor") == anchor
        and fit.get("variant") == variant
        and int(fit.get("shots", -1)) == 5
        and fit.get("isolation_audit", {}).get("source_episode_indices")
        == FIT_EPISODES
        and validation.get("schema")
        == "tiebreak_failure-driven-base-validation-v1"
        and validation.get("dataset") == dataset
        and validation.get("anchor") == anchor
        and validation.get("variant") == variant
        and int(validation.get("shots", -1)) == 5
        and validation.get("structure") == structural_config(variant)
        and validation.get("public_config") == fit.get("public_config")
        and validation.get("fit_artifact_sha256") == sha256_file(fit_path)
        and validation.get("fit_episode_indices") == FIT_EPISODES
        and validation.get("validation_episode_indices") == VALIDATION_EPISODES
        and validation.get("episodes_disjoint") is True
        and validation.get("isolation_audit", {}).get(
            "target_rows_deleted_before_derivation", 0
        )
        > 0
        and validation.get("isolation_audit", {}).get(
            "all_pseudo_sessions_included"
        )
        is True
    )
    if not valid:
        raise RuntimeError(f"invalid fresh base evidence: {validation_path}")
    accuracy = float(validation["validation"]["class_balanced_session_accuracy"])
    if not 0.0 <= accuracy <= 1.0:
        raise RuntimeError(f"invalid validation accuracy: {validation_path}")
    return {
        "fit_path": str(fit_path.resolve()),
        "fit_sha256": sha256_file(fit_path),
        "validation_path": str(validation_path.resolve()),
        "validation_sha256": sha256_file(validation_path),
        "accuracy": accuracy,
        "K": int(fit["public_config"]["K"]),
        "eta": float(fit["public_config"]["eta"]),
        "structure": structural_config(variant),
    }


def choose_best(records: list[dict]) -> dict:
    best = records[0]
    for record in records[1:]:
        if record["mean_accuracy"] > best["mean_accuracy"] + TIE_TOLERANCE:
            best = record
        elif (
            abs(record["mean_accuracy"] - best["mean_accuracy"])
            <= TIE_TOLERANCE
            and record["priority"] < best["priority"]
        ):
            best = record
    return best


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fit-dir", required=True)
    parser.add_argument("--validation-dir", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    fit_directory = Path(args.fit_dir)
    validation_directory = Path(args.validation_dir)

    contexts = []
    for dataset in DATASETS:
        for anchor in ANCHORS:
            arms = {
                variant: load_context(
                    fit_directory, validation_directory, dataset, anchor, variant
                )
                for variant in CANDIDATES
            }
            contexts.append({"dataset": dataset, "anchor": anchor, "arms": arms})

    reference = [row["arms"][INCUMBENT]["accuracy"] for row in contexts]
    records = []
    for priority, variant in enumerate(CANDIDATES):
        values = [row["arms"][variant]["accuracy"] for row in contexts]
        deltas = [value - base for value, base in zip(values, reference)]
        dataset_gains = {
            dataset: sum(
                delta
                for delta, context in zip(deltas, contexts)
                if context["dataset"] == dataset
            )
            / len(ANCHORS)
            for dataset in DATASETS
        }
        dataset_wins = {
            dataset: sum(
                delta > 0.0
                for delta, context in zip(deltas, contexts)
                if context["dataset"] == dataset
            )
            for dataset in DATASETS
        }
        mean_gain = sum(deltas) / len(deltas)
        wins = sum(delta > 0.0 for delta in deltas)
        eligible = bool(
            variant != INCUMBENT
            and mean_gain >= MIN_MEAN_GAIN
            and wins >= MIN_CONTEXT_WINS
            and all(value > 0.0 for value in dataset_gains.values())
            and all(value >= 2 for value in dataset_wins.values())
        )
        spec = SPECS[variant]
        records.append(
            {
                "variant": variant,
                "priority": priority,
                "mean_accuracy": sum(values) / len(values),
                "mean_gain_vs_incumbent": mean_gain,
                "context_wins_vs_incumbent": wins,
                "context_ties_vs_incumbent": sum(delta == 0.0 for delta in deltas),
                "context_losses_vs_incumbent": sum(delta < 0.0 for delta in deltas),
                "mean_gain_by_dataset": dataset_gains,
                "context_wins_by_dataset": dataset_wins,
                "deltas_vs_incumbent": deltas,
                "structure": structural_config(variant),
                "new_global_quantities": sum(
                    value is not None
                    for value in (spec.rival_temperature, spec.confidence_scale)
                ),
                "eligible": eligible,
            }
        )

    best_overall = choose_best(records)
    eligible = [record for record in records if record["eligible"]]
    selected = choose_best(eligible) if eligible else records[0]
    payload = {
        "schema": "tiebreak_failure-driven-base-selection-v1",
        "protocol_frozen_before_any_failure_candidate_dataset_run": True,
        "fresh_base_validation_opened": True,
        "prospective_seed61_80_supports_or_results_opened": False,
        "prior_seed1_60_and_consumed_base_diagnostics_disclosed": True,
        "selection_evidence": (
            "same episode-0--5 K/eta fit scope for every structure; one global "
            "structure selected on previously unused episodes 2401--2412 across "
            "all nine dataset-scorer contexts"
        ),
        "datasets": list(DATASETS),
        "anchors": list(ANCHORS),
        "incumbent_variant": INCUMBENT,
        "candidates_in_simplicity_order": list(CANDIDATES),
        "thresholds": {
            "minimum_mean_gain_accuracy_fraction": MIN_MEAN_GAIN,
            "minimum_context_wins": MIN_CONTEXT_WINS,
            "minimum_context_wins_per_dataset": 2,
            "positive_mean_gain_required_in_every_dataset": True,
            "tie_tolerance_accuracy_fraction": TIE_TOLERANCE,
        },
        "selected_variant": selected["variant"],
        "replacement_eligible": selected["variant"] != INCUMBENT,
        "best_overall_candidate": best_overall["variant"],
        "best_overall_passed_replacement_gate": best_overall["eligible"],
        "candidate_summary": records,
        "contexts": contexts,
    }
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=1) + "\n")
    print(selected["variant"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
