#!/usr/bin/env python3
"""Diagnose when a fitted TIEBREAK correction repairs or harms base-only queries.

This script is deliberately diagnostic: it reuses an already consumed
pseudo-episode split and never emits a deployable configuration.  In
particular, the threshold sweeps below are labelled as diagnostic ceilings;
any mechanism inspired by them must be frozen and selected again on a fresh
disjoint split.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from derive_compact_exact import (
    class_balanced_session_weights,
    select_accuracy_strength,
    shortlist_accuracy,
)
from derive_design_multiscore import DESIGN_ANCHORS, collect_all_k
from design_tiebreak import SPECS


HARD_THRESHOLDS = (0.10, 0.20, 0.30, 0.50, 0.75, 1.00, 1.50, 2.00, 3.00)
SOFT_SCALES = (0.25, 0.50, 1.00, 2.00, 4.00)
QUANTILES = (0.10, 0.25, 0.50, 0.75, 0.90)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def weighted_quantiles(
    values: torch.Tensor, weights: torch.Tensor, probabilities=QUANTILES
) -> dict[str, float | None]:
    if values.numel() == 0:
        return {str(value): None for value in probabilities}
    order = values.argsort()
    ordered_values = values[order]
    ordered_weights = weights[order]
    cumulative = ordered_weights.cumsum(0)
    total = cumulative[-1]
    result = {}
    for probability in probabilities:
        target = float(probability) * total
        index = int(torch.searchsorted(cumulative, target).clamp_max(values.numel() - 1))
        result[str(probability)] = float(ordered_values[index])
    return result


def event_summary(
    mask: torch.Tensor, margin: torch.Tensor, weights: torch.Tensor
) -> dict:
    event_weights = weights[mask]
    return {
        "rows": int(mask.sum()),
        "balanced_mass": float(event_weights.sum()),
        "anchor_margin_quantiles": weighted_quantiles(
            margin[mask], event_weights
        ),
    }


def accuracy_for_correction(record: dict, correction: torch.Tensor, eta: float) -> float:
    weights = class_balanced_session_weights(record["labels"], record["groups"])
    return shortlist_accuracy(
        record["standardized"],
        correction,
        record["shortlist"],
        record["target_columns"],
        weights,
        eta,
    )


def refit_summary(record: dict, correction: torch.Tensor) -> dict:
    selected = select_accuracy_strength(
        standardized=record["standardized"],
        correction=correction,
        shortlist=record["shortlist"],
        target_columns=record["target_columns"],
        labels=record["labels"],
        groups=record["groups"],
        active=record["active"],
    )
    return {
        "eta": float(selected["eta"]),
        "accuracy": float(selected["accuracy"]),
        "gain_vs_anchor": float(selected["accuracy_improvement"]),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=("cifar100", "cub200", "miniimagenet"))
    parser.add_argument("anchor", choices=DESIGN_ANCHORS)
    parser.add_argument("--fit", required=True)
    parser.add_argument("--episodes", type=int, default=6)
    parser.add_argument("--episode-offset", type=int, default=1201)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    fit_path = Path(args.fit)
    fit = json.loads(fit_path.read_text())
    variant = str(fit.get("variant"))
    if variant not in SPECS:
        raise RuntimeError("fit artifact refers to an unknown variant")
    if (
        fit.get("dataset") != args.dataset
        or fit.get("anchor") != args.anchor
        or int(fit.get("shots", -1)) != 5
        or set(fit.get("public_config", {})) != {"K", "eta"}
    ):
        raise RuntimeError("fit artifact identity mismatch")
    fit_indices = set(fit.get("isolation_audit", {}).get("source_episode_indices", []))
    diagnostic_indices = set(
        range(int(args.episode_offset), int(args.episode_offset) + int(args.episodes))
    )
    if fit_indices & diagnostic_indices:
        raise RuntimeError("fit and diagnostic pseudo-episodes overlap")

    K = int(fit["public_config"]["K"])
    eta = float(fit["public_config"]["eta"])
    records, audit = collect_all_k(
        args.dataset,
        args.anchor,
        variant,
        args.episodes,
        5,
        episode_offset=args.episode_offset,
        K_values=(K,),
    )
    record = records[K]
    standardized = record["standardized"]
    correction = record["correction"]
    weights = class_balanced_session_weights(record["labels"], record["groups"])
    anchor_columns = record["shortlist"].gather(
        1, standardized.argmax(1, keepdim=True)
    ).squeeze(1)
    corrected_scores = standardized + eta * correction
    corrected_columns = record["shortlist"].gather(
        1, corrected_scores.argmax(1, keepdim=True)
    ).squeeze(1)
    target = record["target_columns"]
    anchor_correct = anchor_columns == target
    corrected_correct = corrected_columns == target
    changed = anchor_columns != corrected_columns
    rescued = ~anchor_correct & corrected_correct
    harmed = anchor_correct & ~corrected_correct
    top_two = standardized.topk(min(2, standardized.shape[1]), dim=1).values
    margin = (
        top_two[:, 0] - top_two[:, 1]
        if top_two.shape[1] == 2
        else torch.full_like(top_two[:, 0], float("inf"))
    )

    fixed_sweeps = []
    diagnostic_refits = []
    for threshold in HARD_THRESHOLDS:
        gate = (margin <= float(threshold)).to(correction.dtype).unsqueeze(1)
        gated = correction * gate
        fixed_sweeps.append(
            {
                "kind": "hard_ambiguous_only",
                "value": float(threshold),
                "accuracy_at_incumbent_eta": accuracy_for_correction(record, gated, eta),
                "active_balanced_mass": float((weights * gate.squeeze(1)).sum()),
            }
        )
        diagnostic_refits.append(
            {
                "kind": "hard_ambiguous_only",
                "value": float(threshold),
                **refit_summary(record, gated),
            }
        )
    for scale in SOFT_SCALES:
        gate = (float(scale) / (float(scale) + margin)).unsqueeze(1)
        gated = correction * gate
        fixed_sweeps.append(
            {
                "kind": "soft_inverse_margin",
                "value": float(scale),
                "accuracy_at_incumbent_eta": accuracy_for_correction(record, gated, eta),
                "mean_gate": float((weights * gate.squeeze(1)).sum()),
            }
        )
        diagnostic_refits.append(
            {
                "kind": "soft_inverse_margin",
                "value": float(scale),
                **refit_summary(record, gated),
            }
        )

    anchor_accuracy = float((weights * anchor_correct.float()).sum())
    incumbent_accuracy = float((weights * corrected_correct.float()).sum())
    payload = {
        "schema": "tiebreak_consumed-split-failure-diagnostic-v1",
        "dataset": args.dataset,
        "anchor": args.anchor,
        "variant": variant,
        "shots": 5,
        "fit_artifact": str(fit_path.resolve()),
        "fit_artifact_sha256": sha256_file(fit_path),
        "fit_episode_indices": sorted(fit_indices),
        "diagnostic_episode_indices": sorted(diagnostic_indices),
        "fit_diagnostic_disjoint": True,
        "public_config": {"K": K, "eta": eta},
        "accuracy": {
            "anchor": anchor_accuracy,
            "incumbent": incumbent_accuracy,
            "gain": incumbent_accuracy - anchor_accuracy,
        },
        "events": {
            "changed": event_summary(changed, margin, weights),
            "rescued": event_summary(rescued, margin, weights),
            "harmed": event_summary(harmed, margin, weights),
            "correct_unchanged": event_summary(
                anchor_correct & corrected_correct & ~changed, margin, weights
            ),
            "wrong_unchanged": event_summary(
                ~anchor_correct & ~corrected_correct & ~changed, margin, weights
            ),
        },
        "fixed_incumbent_eta_gate_sweep": fixed_sweeps,
        "same_split_refit_diagnostic_ceiling": diagnostic_refits,
        "warning": (
            "The gate sweep consumes the diagnostic episodes and cannot select "
            "a final mechanism. Any inspired candidate requires a precommitted "
            "fresh-split gate."
        ),
        "isolation_audit": audit,
    }
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=1) + "\n")
    temporary.replace(output)
    best = max(diagnostic_refits, key=lambda row: row["accuracy"])
    print(
        "dataset=%s anchor=%s incumbent=%+.6f best_diagnostic=%s:%g gain=%+.6f"
        % (
            args.dataset,
            args.anchor,
            incumbent_accuracy - anchor_accuracy,
            best["kind"],
            best["value"],
            best["accuracy"] - incumbent_accuracy,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
