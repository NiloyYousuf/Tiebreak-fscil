#!/usr/bin/env python3
"""Validate one failure-driven TIEBREAK arm on fresh base pseudo-episodes."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

from derive_compact_exact import class_balanced_session_weights, shortlist_accuracy
from derive_design_multiscore import DESIGN_ANCHORS, collect_all_k
from design_tiebreak import SPECS


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def structural_config(variant: str) -> dict:
    spec = SPECS[variant]
    return {
        "statistic": spec.statistic,
        "axis": spec.axis,
        "pair_roles": spec.pair_roles,
        "secondary_axis": spec.secondary_axis,
        "secondary_statistic": spec.secondary_statistic,
        "fusion": spec.fusion,
        "predictive_weight": spec.predictive_weight,
        "selection_margin": spec.selection_margin,
        "axis_selector": spec.axis_selector,
        "aggregation": spec.aggregation,
        "rival_temperature": spec.rival_temperature,
        "confidence_scale": spec.confidence_scale,
        "confidence_scope": spec.confidence_scope,
        "rival_mix": spec.rival_mix,
        "support_reliability": spec.support_reliability,
        "semantic_temperature": spec.semantic_temperature,
    }


def normalized_fit_structure(fit: dict) -> dict:
    structure = fit.get("structure", {})
    return {
        "statistic": structure.get("statistic"),
        "axis": structure.get("axis"),
        "pair_roles": structure.get("pair_roles"),
        "secondary_axis": structure.get("secondary_axis"),
        "secondary_statistic": structure.get("secondary_statistic"),
        "fusion": structure.get("fusion"),
        "predictive_weight": structure.get("predictive_weight"),
        "selection_margin": float(structure.get("selection_margin", 0.0)),
        "axis_selector": structure.get("axis_selector", "effect_size"),
        "aggregation": structure.get("aggregation", "row_mean"),
        "rival_temperature": structure.get("rival_temperature"),
        "confidence_scale": structure.get("confidence_scale"),
        "confidence_scope": structure.get("confidence_scope", "all"),
        "rival_mix": structure.get("rival_mix"),
        "support_reliability": structure.get("support_reliability", False),
        "semantic_temperature": structure.get("semantic_temperature"),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=("cifar100", "cub200", "miniimagenet"))
    parser.add_argument("anchor", choices=DESIGN_ANCHORS)
    parser.add_argument("variant", choices=tuple(SPECS))
    parser.add_argument("--fit", required=True)
    parser.add_argument("--episodes", type=int, default=12)
    parser.add_argument("--episode-offset", type=int, default=2401)
    parser.add_argument(
        "--output-schema",
        choices=(
            "tiebreak_failure-driven-base-validation-v1",
            "tiebreak_final-failure-base-validation-v1",
        ),
        default="tiebreak_failure-driven-base-validation-v1",
    )
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.episodes < 1 or args.episode_offset < 1:
        parser.error("validation episodes and offset must be positive")

    fit_path = Path(args.fit)
    fit = json.loads(fit_path.read_text())
    fit_offset = int(fit.get("episode_offset", -1))
    fit_episodes = int(fit.get("episodes", -1))
    expected_fit_indices = list(range(fit_offset, fit_offset + fit_episodes))
    valid = (
        fit.get("schema") == "tiebreak_design-multiscore-derivation-v1"
        and fit.get("dataset") == args.dataset
        and fit.get("anchor") == args.anchor
        and fit.get("variant") == args.variant
        and int(fit.get("shots", -1)) == 5
        and fit_offset == 0
        and fit_episodes == 6
        and fit.get("isolation_audit", {}).get("source_episode_indices")
        == list(range(6))
        and fit.get("anchor_parameters_selected") is False
        and set(fit.get("public_config", {})) == {"K", "eta"}
        and normalized_fit_structure(fit) == structural_config(args.variant)
        and fit.get("isolation_audit", {}).get("all_pseudo_sessions_included")
        is True
        and fit.get("isolation_audit", {}).get(
            "target_rows_deleted_before_derivation", 0
        )
        > 0
    )
    if not valid:
        raise RuntimeError(f"invalid failure-driven fit artifact: {fit_path}")

    K = int(fit["public_config"]["K"])
    eta = float(fit["public_config"]["eta"])
    started = time.time()
    records, audit = collect_all_k(
        args.dataset,
        args.anchor,
        args.variant,
        args.episodes,
        5,
        episode_offset=args.episode_offset,
        K_values=(K,),
    )
    fit_indices = set(expected_fit_indices)
    validation_indices = set(audit["source_episode_indices"])
    if fit_indices & validation_indices:
        raise RuntimeError("fit and validation pseudo-episodes overlap")
    record = records[K]
    weights = class_balanced_session_weights(record["labels"], record["groups"])
    accuracy = shortlist_accuracy(
        record["standardized"],
        record["correction"],
        record["shortlist"],
        record["target_columns"],
        weights,
        eta,
    )
    anchor_accuracy = shortlist_accuracy(
        record["standardized"],
        record["correction"],
        record["shortlist"],
        record["target_columns"],
        weights,
        0.0,
    )
    payload = {
        "schema": args.output_schema,
        "dataset": args.dataset,
        "anchor": args.anchor,
        "variant": args.variant,
        "shots": 5,
        "fit_artifact": str(fit_path.resolve()),
        "fit_artifact_sha256": sha256_file(fit_path),
        "fit_episode_indices": sorted(fit_indices),
        "validation_episode_indices": sorted(validation_indices),
        "episodes_disjoint": True,
        "public_config": {"K": K, "eta": eta},
        "structure": structural_config(args.variant),
        "validation": {
            "class_balanced_session_accuracy": accuracy,
            "anchor_accuracy": anchor_accuracy,
            "improvement": accuracy - anchor_accuracy,
            "rows": int(record["labels"].numel()),
        },
        "information_boundary": (
            "fresh labelled-base pseudo-FSCIL episodes only; target tensors "
            "deleted before construction; structure, K, and eta fixed from fit"
        ),
        "isolation_audit": audit,
        "runtime_seconds": time.time() - started,
    }
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=1) + "\n")
    temporary.replace(output)
    print(
        "dataset=%s anchor=%s variant=%s validation=%.9f delta=%+.9f"
        % (args.dataset, args.anchor, args.variant, accuracy, accuracy - anchor_accuracy),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
