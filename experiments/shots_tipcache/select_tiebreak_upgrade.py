#!/usr/bin/env python3
"""Select a frozen TIEBREAK revision from base-only pseudo-session evidence."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


DATASETS = ("cifar100", "cub200", "miniimagenet")
ANCHORS = ("clip_zeroshot", "cosine_ncm", "bimc_ens")
CANDIDATES = (
    "canonical",
    "pooled_predictive_t",
    "class_name_axis",
    "class_name_predictive_t",
    "dual_semantic",
    "dual_semantic_predictive_t",
    "support_selected_semantic",
    "support_selected_semantic_predictive_t",
)
MIN_MEAN_GAIN = 0.0005  # 0.05 percentage point on a [0,1] accuracy scale.
MIN_CONTEXT_WINS = 6
TIE_TOLERANCE = 0.0001  # 0.01 percentage point; order above prefers simplicity.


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
    path = validation_directory / f"{dataset}_{anchor}_{variant}.json"
    fit = json.loads(fit_path.read_text())
    payload = json.loads(path.read_text())
    if (
        fit.get("schema") != "tiebreak_design-multiscore-derivation-v1"
        or fit.get("dataset") != dataset
        or fit.get("anchor") != anchor
        or fit.get("variant") != variant
        or int(fit.get("shots", -1)) != 5
        or int(fit.get("episode_offset", -1)) != 0
        or fit.get("isolation_audit", {}).get("source_episode_indices")
        != list(range(int(fit.get("episodes", -1))))
        or payload.get("schema") != "tiebreak_base-holdout-validation-v1"
        or payload.get("dataset") != dataset
        or payload.get("anchor") != anchor
        or payload.get("variant") != variant
        or int(payload.get("shots", -1)) != 5
        or set(payload.get("public_config", {})) != {"K", "eta"}
        or payload.get("public_config") != fit.get("public_config")
        or payload.get("fit_artifact_sha256") != sha256_file(fit_path)
        or payload.get("episodes_disjoint") is not True
        or set(payload.get("fit_episode_indices", []))
        & set(payload.get("validation_episode_indices", []))
        or payload.get("fit_episode_indices") != list(range(6))
        or payload.get("validation_episode_indices") != list(range(401, 407))
        or payload.get("isolation_audit", {}).get(
            "target_rows_deleted_before_derivation", 0
        )
        <= 0
        or payload.get("isolation_audit", {}).get(
            "all_pseudo_sessions_included"
        )
        is not True
    ):
        raise RuntimeError(f"invalid base-only derivation: {path}")
    accuracy = float(payload["validation"]["class_balanced_session_accuracy"])
    if not 0.0 <= accuracy <= 1.0:
        raise RuntimeError(f"invalid selector accuracy in {path}")
    return {
        "path": str(path.resolve()),
        "sha256": sha256_file(path),
        "fit_path": str(fit_path.resolve()),
        "fit_sha256": sha256_file(fit_path),
        "accuracy": accuracy,
        "K": int(payload["public_config"]["K"]),
        "eta": float(payload["public_config"]["eta"]),
    }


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

    canonical = [row["arms"]["canonical"]["accuracy"] for row in contexts]
    records = []
    for priority, variant in enumerate(CANDIDATES):
        values = [row["arms"][variant]["accuracy"] for row in contexts]
        deltas = [value - base for value, base in zip(values, canonical)]
        mean_accuracy = sum(values) / len(values)
        mean_gain = sum(deltas) / len(deltas)
        wins = sum(delta > 0.0 for delta in deltas)
        dataset_gains = {
            dataset: sum(
                delta
                for delta, context in zip(deltas, contexts)
                if context["dataset"] == dataset
            )
            / sum(context["dataset"] == dataset for context in contexts)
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
        eligible = bool(
            variant != "canonical"
            and mean_gain >= MIN_MEAN_GAIN
            and wins >= MIN_CONTEXT_WINS
            and all(value > 0.0 for value in dataset_gains.values())
            and all(value >= 2 for value in dataset_wins.values())
        )
        records.append(
            {
                "variant": variant,
                "priority": priority,
                "mean_accuracy": mean_accuracy,
                "mean_gain_vs_canonical": mean_gain,
                "context_wins_vs_canonical": wins,
                "context_ties_vs_canonical": sum(delta == 0.0 for delta in deltas),
                "context_losses_vs_canonical": sum(delta < 0.0 for delta in deltas),
                "mean_gain_by_dataset": dataset_gains,
                "context_wins_by_dataset": dataset_wins,
                "deltas_vs_canonical": deltas,
                "eligible": eligible,
            }
        )

    best_overall = records[0]
    for record in records[1:]:
        if record["mean_accuracy"] > best_overall["mean_accuracy"] + TIE_TOLERANCE:
            best_overall = record
        elif (
            abs(record["mean_accuracy"] - best_overall["mean_accuracy"])
            <= TIE_TOLERANCE
            and record["priority"] < best_overall["priority"]
        ):
            best_overall = record
    selected = best_overall if best_overall["eligible"] else records[0]

    payload = {
        "schema": "tiebreak_base-only-upgrade-selection-v2",
        "protocol_frozen_before_prospective_seed21_40_run": True,
        "prospective_seed21_40_results_opened": False,
        "prior_seed1_20_design_diagnostics_exist_and_are_disclosed": True,
        "selection_evidence": (
            "disjoint labelled-base pseudo-episodes; episodes 0--5 fit K/eta "
            "and previously unused episodes 401--406 select the global structural variant"
        ),
        "datasets": list(DATASETS),
        "anchors": list(ANCHORS),
        "candidates_in_simplicity_order": list(CANDIDATES),
        "thresholds": {
            "minimum_mean_gain_accuracy_fraction": MIN_MEAN_GAIN,
            "minimum_context_wins": MIN_CONTEXT_WINS,
            "minimum_context_wins_per_dataset": 2,
            "positive_mean_gain_required_in_every_dataset": True,
            "tie_tolerance_accuracy_fraction": TIE_TOLERANCE,
        },
        "selected_variant": selected["variant"],
        "replacement_eligible": selected["variant"] != "canonical",
        "best_overall_candidate": best_overall["variant"],
        "best_overall_passed_replacement_gate": best_overall["eligible"],
        "candidate_summary": records,
        "contexts": contexts,
    }
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=1) + "\n")
    temporary.replace(output)
    print(selected["variant"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
