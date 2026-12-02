"""Base-only derivation for one predeclared TIEBREAK design arm and frozen scorer."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

import derive as episodes
from core import Bundle
from derive_compact_exact import (
    ACCURACY_TOLERANCE,
    K_GRID,
    conditional_nll_diagnostic,
    select_accuracy_strength,
)
from design_tiebreak import (
    DesignConfig,
    SPECS as DESIGN_SPECS,
    apply_design_tiebreak,
    design_axes,
    design_pair_moments,
)
from multiscore_anchors import (
    ANCHORS,
    DISPLAY_NAMES,
    episode_anchor_config,
    pseudo_anchor_scores,
    pseudo_episode_lda_metric,
)


DESIGN_ANCHORS = ("clip_zeroshot", "cosine_ncm", "bimc_ens")
ANTISYMMETRIC_AXES = {
    "antisymmetric",
    "antisymmetric_unit",
    "directed_mean",
    "class_name",
}


def _empty_chunks(K_values=K_GRID) -> dict:
    return {
        K: {
            "standardized": [],
            "correction": [],
            "shortlist": [],
            "target_columns": [],
            "labels": [],
            "groups": [],
            "active": [],
        }
        for K in K_values
    }


def _append_padded(record: dict, output, target, labels, group, width: int) -> None:
    actual = int(output.shortlist.shape[1])
    pad = int(width) - actual
    if pad:
        standardized = torch.cat(
            [
                output.standardized_anchor,
                torch.full(
                    (labels.shape[0], pad),
                    float("-inf"),
                    device=labels.device,
                    dtype=output.standardized_anchor.dtype,
                ),
            ],
            1,
        )
        correction = torch.cat(
            [
                output.correction,
                torch.zeros(
                    labels.shape[0],
                    pad,
                    device=labels.device,
                    dtype=output.correction.dtype,
                ),
            ],
            1,
        )
        shortlist = torch.cat(
            [
                output.shortlist,
                torch.full(
                    (labels.shape[0], pad),
                    -1,
                    device=labels.device,
                    dtype=output.shortlist.dtype,
                ),
            ],
            1,
        )
        active = torch.cat(
            [
                torch.ones(
                    labels.shape[0], actual, device=labels.device, dtype=torch.bool
                ),
                torch.zeros(
                    labels.shape[0], pad, device=labels.device, dtype=torch.bool
                ),
            ],
            1,
        )
    else:
        standardized = output.standardized_anchor
        correction = output.correction
        shortlist = output.shortlist
        active = torch.ones_like(shortlist, dtype=torch.bool)
    record["standardized"].append(standardized)
    record["correction"].append(correction)
    record["shortlist"].append(shortlist)
    record["target_columns"].append(target)
    record["labels"].append(labels)
    record["groups"].append(group)
    record["active"].append(active)


@torch.no_grad()
def collect_all_k(
    dataset: str,
    anchor_name: str,
    variant: str,
    episodes_count: int,
    shots: int,
    *,
    episode_offset: int = 0,
    K_values=K_GRID,
) -> tuple[dict, dict]:
    bundle = Bundle(dataset, need_maps=False, fill_missing_pair=True)
    target_rows_deleted = int(bundle.test_f.shape[0])
    del bundle.test_f
    del bundle.test_y
    anchor_config = episode_anchor_config(dataset, anchor_name)
    spec = DESIGN_SPECS[variant]
    if episode_offset < 0:
        raise ValueError("episode_offset must be nonnegative")
    K_values = tuple(int(value) for value in K_values)
    if not K_values or len(set(K_values)) != len(K_values):
        raise ValueError("K_values must be non-empty and unique")
    unknown_K = [value for value in K_values if value not in K_GRID]
    if unknown_K:
        raise ValueError("K_values must be drawn from the frozen grid")
    chunks = _empty_chunks(K_values)
    sessions_per_episode = []
    floor_activations = 0
    episodes._EPI_CACHE.clear()
    source_episode_indices = [
        int(episode_offset) + index for index in range(episodes_count)
    ]
    for episode_index, source_episode_index in enumerate(source_episode_indices):
        stream = episodes.build_episode(
            bundle, source_episode_index, anchor_config, shots=shots
        )
        sessions_per_episode.append(len(stream))
        lda_metric = None
        if anchor_name == "shared_lda":
            lda_metric, _ = pseudo_episode_lda_metric(stream[0])
        for session in stream:
            ids = session["ids"]
            query = bundle.train_f[session["qrows"]]
            scores = pseudo_anchor_scores(
                anchor_name, bundle, query, session, lda_metric=lda_metric
            )
            pair = bundle.H_all[ids][:, ids]
            names = bundle.text_names[ids]
            axes = design_axes(pair, names, spec.axis)
            moments = design_pair_moments(
                axes,
                session["lab"],
                antisymmetric=spec.axis in ANTISYMMETRIC_AXES,
            )
            secondary_axes = None
            secondary_moments = None
            if spec.secondary_axis is not None:
                secondary_axes = design_axes(pair, names, spec.secondary_axis)
                secondary_moments = design_pair_moments(
                    secondary_axes,
                    session["lab"],
                    antisymmetric=spec.secondary_axis in ANTISYMMETRIC_AXES,
                )
                floor_activations += secondary_moments.variance_floor_activations
            floor_activations += moments.variance_floor_activations
            target = (
                ids.unsqueeze(0) == session["qy"].unsqueeze(1)
            ).float().argmax(1).long()
            group = torch.full_like(
                target, episode_index * 1000 + int(session["t"])
            )
            for K in K_values:
                output = apply_design_tiebreak(
                    scores,
                    query,
                    ids,
                    axes,
                    moments,
                    session["isb"],
                    DesignConfig(K=K, eta=0.0, variant=variant),
                    secondary_axes=secondary_axes,
                    secondary_moments=secondary_moments,
                )
                _append_padded(chunks[K], output, target, session["qy"], group, K)
    packed = {
        K: {name: torch.cat(values) for name, values in record.items()}
        for K, record in chunks.items()
    }
    return packed, {
        "target_rows_deleted_before_derivation": target_rows_deleted,
        "episodes": int(episodes_count),
        "episode_offset": int(episode_offset),
        "source_episode_indices": source_episode_indices,
        "sessions_per_episode": sessions_per_episode,
        "all_pseudo_sessions_included": bool(
            sessions_per_episode
            and all(value == sessions_per_episode[0] for value in sessions_per_episode)
        ),
        "rows_by_K": {
            str(K): int(record["labels"].numel()) for K, record in packed.items()
        },
        "variance_floor_activations": int(floor_activations),
    }


@torch.no_grad()
def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=("cifar100", "cub200", "miniimagenet"))
    parser.add_argument("anchor", choices=DESIGN_ANCHORS)
    parser.add_argument("variant", choices=tuple(DESIGN_SPECS))
    parser.add_argument("--episodes", type=int, default=6)
    parser.add_argument("--episode-offset", type=int, default=0)
    parser.add_argument("--shots", type=int, default=5)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.episodes < 1 or args.shots < 1:
        parser.error("design derivation requires positive episodes and shots")
    if args.episode_offset < 0:
        parser.error("--episode-offset must be nonnegative")
    if args.shots < 2 and args.variant == "student_t":
        parser.error("separate-endpoint Student-t control requires at least two shots")
    started = time.time()
    records, audit = collect_all_k(
        args.dataset,
        args.anchor,
        args.variant,
        args.episodes,
        args.shots,
        episode_offset=args.episode_offset,
    )
    trace = []
    for K in K_GRID:
        record = records[K]
        accuracy = select_accuracy_strength(**record)
        coverage = float(
            (record["shortlist"] == record["target_columns"].unsqueeze(1))
            .any(1)
            .float()
            .mean()
        )
        nll = conditional_nll_diagnostic(
            record["standardized"],
            record["correction"],
            record["shortlist"],
            record["target_columns"],
            record["labels"],
            record["groups"],
            accuracy["factor_scale"],
            accuracy["searched_normalized_max"],
        )
        trace.append(
            {
                "K": int(K),
                "eta": float(accuracy["eta"]),
                "acc_selector": accuracy,
                "conditional_nll_diagnostic": nll,
                "shortlist_truth_coverage": coverage,
                "rows": int(record["labels"].numel()),
                "pseudo_sessions": int(torch.unique(record["groups"]).numel()),
            }
        )
        print(
            "dataset=%s anchor=%s variant=%s K=%d eta=%.9f acc=%.9f delta=%+.9f"
            % (
                args.dataset,
                args.anchor,
                args.variant,
                K,
                accuracy["eta"],
                accuracy["accuracy"],
                accuracy["accuracy_improvement"],
            ),
            flush=True,
        )
    best = trace[0]
    for row in trace[1:]:
        gain = row["acc_selector"]["accuracy"] - best["acc_selector"]["accuracy"]
        if gain > ACCURACY_TOLERANCE or (
            abs(gain) <= ACCURACY_TOLERANCE and row["K"] < best["K"]
        ):
            best = row
    spec = DESIGN_SPECS[args.variant]
    payload = {
        "schema": "tiebreak_design-multiscore-derivation-v1",
        "dataset": args.dataset,
        "anchor": args.anchor,
        "anchor_display_name": DISPLAY_NAMES[args.anchor],
        "anchor_parameters_selected": False,
        "variant": args.variant,
        "question": spec.question,
        "structure": {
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
            "gate": (
                "always open"
                if spec.confidence_scale is None
                else "inverse standardized anchor margin"
            ),
            "weights": spec.aggregation,
        },
        "public_config": {"K": int(best["K"]), "eta": float(best["eta"])},
        "information_boundary": (
            "labelled base rows and base-only pseudo-FSCIL episodes only; "
            "target tensors deleted before episode construction"
        ),
        "decision_rule": "argmax over the corrected top-K anchor shortlist only",
        "selection": (
            "class-balanced pseudo-session accuracy; equal pseudo-session mass; "
            "ties within 1e-6 prefer smaller K then smaller eta"
        ),
        "candidate_K": list(K_GRID),
        "episodes": int(args.episodes),
        "episode_offset": int(args.episode_offset),
        "shots": int(args.shots),
        "isolation_audit": audit,
        "best": best,
        "trace": trace,
        "runtime_seconds": time.time() - started,
    }
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=1) + "\n")
    temporary.replace(output)
    print("wrote %s" % output, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
