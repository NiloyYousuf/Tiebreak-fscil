#!/usr/bin/env python3
"""Validate one fitted adaptive-TIEBREAK arm on disjoint base pseudo-episodes."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

from derive_compact_exact import class_balanced_session_weights, shortlist_accuracy
from derive_design_multiscore import DESIGN_ANCHORS, collect_all_k
from design_tiebreak import SPECS as DESIGN_SPECS


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=("cifar100", "cub200", "miniimagenet"))
    parser.add_argument("anchor", choices=DESIGN_ANCHORS)
    parser.add_argument("variant", choices=tuple(DESIGN_SPECS))
    parser.add_argument("--fit", required=True)
    parser.add_argument("--episodes", type=int, default=6)
    parser.add_argument("--episode-offset", type=int, default=1201)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.episodes < 1 or args.episode_offset < 1:
        parser.error("validation episodes and offset must be positive")

    fit_path = Path(args.fit)
    fit = json.loads(fit_path.read_text())
    fit_offset = int(fit.get("episode_offset", -1))
    fit_episodes = int(fit.get("episodes", -1))
    expected_fit_indices = list(range(fit_offset, fit_offset + fit_episodes))
    spec = DESIGN_SPECS[args.variant]
    valid = (
        fit.get("schema") == "tiebreak_design-multiscore-derivation-v1"
        and fit.get("dataset") == args.dataset
        and fit.get("anchor") == args.anchor
        and fit.get("variant") == args.variant
        and int(fit.get("shots", -1)) == 5
        and fit_offset >= 0
        and fit_episodes >= 1
        and fit.get("isolation_audit", {}).get("source_episode_indices")
        == expected_fit_indices
        and fit.get("anchor_parameters_selected") is False
        and set(fit.get("public_config", {})) == {"K", "eta"}
        and fit.get("structure", {}).get("predictive_weight")
        == spec.predictive_weight
        and float(fit.get("structure", {}).get("selection_margin", 0.0))
        == float(spec.selection_margin)
        and fit.get("isolation_audit", {}).get("all_pseudo_sessions_included")
        is True
        and fit.get("isolation_audit", {}).get(
            "target_rows_deleted_before_derivation", 0
        )
        > 0
    )
    if not valid:
        raise RuntimeError(f"invalid adaptive fit artifact: {fit_path}")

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
        "schema": "tiebreak_adaptive-base-holdout-validation-v1",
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
        "adaptive_config": {
            "predictive_weight": spec.predictive_weight,
            "selection_margin": spec.selection_margin,
        },
        "validation": {
            "class_balanced_session_accuracy": accuracy,
            "anchor_accuracy": anchor_accuracy,
            "improvement": accuracy - anchor_accuracy,
            "rows": int(record["labels"].numel()),
        },
        "information_boundary": (
            "disjoint labelled-base pseudo-FSCIL episodes only; target tensors "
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
