#!/usr/bin/env python3
"""Derive a matched scalar pseudo-novel score bias from labeled base rows."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

import derive as episodes
from core import Bundle
from derive_compact_exact import class_balanced_session_weights
from multiscore_anchors import (
    ANCHORS,
    episode_anchor_config,
    pseudo_anchor_scores,
    pseudo_episode_lda_metric,
)


TOLERANCE = 1e-12


def choose_group(
    threshold: torch.Tensor,
    bias: float,
    base_column: torch.Tensor,
    novel_column: torch.Tensor,
) -> torch.Tensor:
    """Return True for the novel group under an explicit stable tie rule."""

    value = torch.full_like(threshold, float(bias), dtype=torch.float64)
    return (value > threshold) | (
        (value == threshold) & (novel_column < base_column)
    )


def exact_bias_selector(
    threshold: torch.Tensor,
    base_correct: torch.Tensor,
    novel_correct: torch.Tensor,
    tie_correct: torch.Tensor,
    weights: torch.Tensor,
    invariant_accuracy: float,
) -> dict:
    """Sweep every affine breakpoint; never use target rows or a bias grid."""

    threshold = threshold.double().cpu()
    weights = weights.double().cpu()
    base_correct = base_correct.double().cpu()
    novel_correct = novel_correct.double().cpu()
    tie_correct = tie_correct.double().cpu()
    order = torch.argsort(threshold, stable=True)
    threshold = threshold[order]
    weights = weights[order]
    base_correct = base_correct[order]
    novel_correct = novel_correct[order]
    tie_correct = tie_correct[order]
    unique, counts = torch.unique_consecutive(threshold, return_counts=True)

    left_accuracy = float(invariant_accuracy + (weights * base_correct).sum())
    candidates: list[tuple[float, float, str]] = []
    if unique.numel():
        candidates.append(
            (float(np.nextafter(float(unique[0]), -np.inf)), left_accuracy, "left_tail")
        )
    offset = 0
    for index, (point, count) in enumerate(zip(unique.tolist(), counts.tolist())):
        sl = slice(offset, offset + int(count))
        endpoint = left_accuracy + float(
            (weights[sl] * (tie_correct[sl] - base_correct[sl])).sum()
        )
        right = left_accuracy + float(
            (weights[sl] * (novel_correct[sl] - base_correct[sl])).sum()
        )
        candidates.append((float(point), endpoint, "breakpoint"))
        next_point = float(unique[index + 1]) if index + 1 < unique.numel() else math.inf
        representable = float(np.nextafter(float(point), np.inf))
        if representable < next_point:
            candidates.append((representable, right, "open_interval"))
        left_accuracy = right
        offset += int(count)

    def accuracy_at(value: float) -> float:
        novel = threshold < float(value)
        ties = threshold == float(value)
        correct = torch.where(novel, novel_correct, base_correct)
        correct = torch.where(ties, tie_correct, correct)
        return float(invariant_accuracy + (weights * correct).sum())

    candidates.append((0.0, accuracy_at(0.0), "zero"))
    best_accuracy = max(value[1] for value in candidates)
    eligible = [
        value for value in candidates if value[1] >= best_accuracy - TOLERANCE
    ]
    selected = min(eligible, key=lambda value: (abs(value[0]), value[0]))
    verified = accuracy_at(selected[0])
    if abs(verified - selected[1]) > 1e-10:
        raise RuntimeError("bias sweep verification failed")
    leaders = sorted(candidates, key=lambda value: (-value[1], abs(value[0]), value[0]))[:25]
    return {
        "bias": float(selected[0]),
        "accuracy": float(verified),
        "accuracy_at_zero": float(accuracy_at(0.0)),
        "accuracy_improvement": float(verified - accuracy_at(0.0)),
        "breakpoints": int(unique.numel()),
        "candidate_points": len(candidates),
        "algorithm": "exact scalar group-boundary breakpoint sweep",
        "tie_break": "maximum accuracy, then smallest absolute bias, then smaller signed bias",
        "top_candidates": [
            {"bias": float(bias), "accuracy": float(accuracy), "kind": kind}
            for bias, accuracy, kind in leaders
        ],
    }


@torch.no_grad()
def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=("cifar100", "cub200", "miniimagenet"))
    parser.add_argument("anchor", choices=ANCHORS)
    parser.add_argument("--episodes", type=int, default=6)
    parser.add_argument("--shots", type=int, default=5)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.episodes < 1 or args.shots < 1:
        parser.error("episodes and shots must be positive")

    started = time.time()
    bundle = Bundle(args.dataset, need_maps=False, fill_missing_pair=True)
    target_rows_deleted = int(bundle.test_f.shape[0])
    del bundle.test_f
    del bundle.test_y
    anchor_config = episode_anchor_config(args.dataset, args.anchor)
    labels_all, groups_all = [], []
    threshold_all, base_ok_all, novel_ok_all, tie_ok_all = [], [], [], []
    invariant_indices = []
    sessions_per_episode = []
    episodes._EPI_CACHE.clear()
    for episode_index in range(args.episodes):
        stream = episodes.build_episode(
            bundle, episode_index, anchor_config, shots=args.shots
        )
        sessions_per_episode.append(len(stream))
        lda_metric = (
            pseudo_episode_lda_metric(stream[0])[0]
            if args.anchor == "shared_lda"
            else None
        )
        for session in stream:
            query = bundle.train_f[session["qrows"]]
            scores = pseudo_anchor_scores(
                args.anchor, bundle, query, session, lda_metric=lda_metric
            ).double()
            ids = session["ids"]
            target = (
                ids.unsqueeze(0) == session["qy"].unsqueeze(1)
            ).float().argmax(1).long()
            group = torch.full_like(
                target, episode_index * 1000 + int(session["t"])
            )
            start = sum(value.numel() for value in labels_all)
            labels_all.append(session["qy"])
            groups_all.append(group)
            is_base = session["isb"]
            if not bool((~is_base).any()):
                prediction = scores.argmax(1)
                invariant_indices.extend(range(start, start + target.numel()))
                threshold_all.append(torch.empty(0, dtype=torch.float64))
                base_ok_all.append((prediction == target).new_empty(0))
                novel_ok_all.append((prediction == target).new_empty(0))
                tie_ok_all.append((prediction == target).new_empty(0))
                continue
            base_positions = is_base.nonzero(as_tuple=True)[0]
            novel_positions = (~is_base).nonzero(as_tuple=True)[0]
            base_value, base_local = scores[:, is_base].max(1)
            novel_value, novel_local = scores[:, ~is_base].max(1)
            base_column = base_positions[base_local]
            novel_column = novel_positions[novel_local]
            threshold_all.append((base_value - novel_value).cpu())
            base_ok_all.append((base_column == target).cpu())
            novel_ok_all.append((novel_column == target).cpu())
            tie_choice = torch.where(
                base_column < novel_column, base_column, novel_column
            )
            tie_ok_all.append((tie_choice == target).cpu())

    labels = torch.cat(labels_all)
    groups = torch.cat(groups_all)
    weights = class_balanced_session_weights(labels, groups).double().cpu()
    changing_mask = torch.ones(labels.numel(), dtype=torch.bool)
    if invariant_indices:
        changing_mask[torch.tensor(invariant_indices).long()] = False
    invariant_accuracy = 0.0
    # Recompute the invariant session-0 correctness from zero-bias anchor rows.
    cursor = 0
    for episode_index in range(args.episodes):
        stream = episodes.build_episode(
            bundle, episode_index, anchor_config, shots=args.shots
        )
        lda_metric = (
            pseudo_episode_lda_metric(stream[0])[0]
            if args.anchor == "shared_lda"
            else None
        )
        for session in stream:
            size = int(session["qy"].numel())
            if not bool((~session["isb"]).any()):
                query = bundle.train_f[session["qrows"]]
                scores = pseudo_anchor_scores(
                    args.anchor, bundle, query, session, lda_metric=lda_metric
                )
                target = (
                    session["ids"].unsqueeze(0) == session["qy"].unsqueeze(1)
                ).float().argmax(1).long()
                invariant_accuracy += float(
                    (weights[cursor : cursor + size] * (scores.argmax(1).cpu() == target.cpu()).double()).sum()
                )
            cursor += size
    selection = exact_bias_selector(
        torch.cat([value for value in threshold_all if value.numel()]),
        torch.cat([value for value in base_ok_all if value.numel()]),
        torch.cat([value for value in novel_ok_all if value.numel()]),
        torch.cat([value for value in tie_ok_all if value.numel()]),
        weights[changing_mask],
        invariant_accuracy,
    )
    payload = {
        "schema": "tiebreak_global-novel-bias-derivation-v1",
        "dataset": args.dataset,
        "anchor": args.anchor,
        "shots": args.shots,
        "episodes": args.episodes,
        "public_config": {"novel_bias": selection["bias"]},
        "selection": selection,
        "target_rows_deleted_before_derivation": target_rows_deleted,
        "target_accuracy_opened": False,
        "sessions_per_episode": sessions_per_episode,
        "rows": int(labels.numel()),
        "information": "labeled base features and base-scorer outputs only",
        "runtime_seconds": time.time() - started,
        "all_pass": True,
    }
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=1) + "\n")
    temporary.replace(output)
    print(json.dumps({"dataset": args.dataset, "anchor": args.anchor, **selection}, sort_keys=True))
    return 0


import os as _tiebreak_os
if _tiebreak_os.environ.get("TIEBREAK_ANCHORS"):  # code_v5: scorer list override
    ANCHORS = tuple(_tiebreak_os.environ["TIEBREAK_ANCHORS"].split(","))


if __name__ == "__main__":
    raise SystemExit(main())
