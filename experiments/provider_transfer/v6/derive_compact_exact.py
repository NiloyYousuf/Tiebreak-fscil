"""Derive compact TIEBREAK's ``K`` and ``eta`` with its exact decision rule.

This is the canonical selector.  It deliberately does not call the historical
multi-mechanism solver: every pseudo-session is included, the shortlist width
is clipped exactly as it is at deployment, and prediction is restricted to
the corrected shortlist.  Target query/support tensors are deleted before the
first pseudo-episode is constructed.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
from scipy.optimize import minimize_scalar

import arms as ARMS
import derive as episodes
from compact_tiebreak import (
    CompactTIEBREAKConfig,
    antisymmetric_axes,
    apply_compact_tiebreak,
    pair_moments,
)
from core import Bundle, anchor_scores


K_GRID = (2, 5, 10, 15, 20, 30, 40)
ACCURACY_TOLERANCE = 1e-6
MAX_NORMALIZED_STRENGTH = 96.0
MAX_DEPLOYMENT_ULP_STEPS = 256
SELECTOR_ALGORITHM = "exact deployment-stable affine interval sweep"
SELECTION_DOMAIN = "eta=0 plus deployment-representable open affine regions"


def class_balanced_session_weights(
    labels: torch.Tensor, groups: torch.Tensor
) -> torch.Tensor:
    """Give every pseudo-session equal mass and every class equal mass within it."""

    if labels.ndim != 1 or groups.shape != labels.shape or labels.numel() == 0:
        raise ValueError("labels/groups must be non-empty aligned vectors")
    unique_groups, group_index = torch.unique(groups, sorted=True, return_inverse=True)
    label_span = int(labels.max()) + 1
    key = group_index * label_span + labels
    counts = torch.bincount(key).float().clamp_min(1.0)
    weights = 1.0 / counts[key]
    group_mass = torch.zeros(
        unique_groups.numel(), device=weights.device, dtype=weights.dtype
    ).index_add_(0, group_index, weights)
    return weights / group_mass[group_index] / unique_groups.numel()


def shortlist_correctness(
    standardized: torch.Tensor,
    correction: torch.Tensor,
    shortlist: torch.Tensor,
    target_columns: torch.Tensor,
    eta: float,
) -> torch.Tensor:
    """Return per-row correctness under the deployed score dtype and rule."""

    scores = standardized + float(eta) * correction
    winner = shortlist.gather(1, scores.argmax(1, keepdim=True)).squeeze(1)
    return winner == target_columns


def shortlist_accuracy(
    standardized: torch.Tensor,
    correction: torch.Tensor,
    shortlist: torch.Tensor,
    target_columns: torch.Tensor,
    weights: torch.Tensor,
    eta: float,
) -> float:
    """Accuracy under the deployed rule: only a shortlist column may win."""

    # Prediction follows the deployed score dtype, but the class-balanced
    # metric is a reduction over up to hundreds of thousands of rows.  Sum
    # those already-discrete decisions in float64 so selector validation and
    # K tie-breaking are not driven by float32 reduction order.
    correct = shortlist_correctness(
        standardized, correction, shortlist, target_columns, eta
    )
    return float((weights.double() * correct.double()).sum(dtype=torch.float64))


def _batched_accuracy(
    normalized_strengths: list[float],
    standardized: torch.Tensor,
    correction: torch.Tensor,
    shortlist: torch.Tensor,
    target_columns: torch.Tensor,
    weights: torch.Tensor,
    scale: float,
) -> list[float]:
    values: list[float] = []
    for start in range(0, len(normalized_strengths), 8):
        chunk = normalized_strengths[start : start + 8]
        eta = torch.tensor(
            chunk, device=standardized.device, dtype=standardized.dtype
        ).view(-1, 1, 1) / float(scale)
        scores = standardized.unsqueeze(0) + eta * correction.unsqueeze(0)
        argmax = scores.argmax(2)
        candidates = shortlist.unsqueeze(0).expand(len(chunk), -1, -1)
        winner = candidates.gather(2, argmax.unsqueeze(2)).squeeze(2)
        correct = winner == target_columns.unsqueeze(0)
        values.extend((correct.float() * weights.unsqueeze(0)).sum(1).tolist())
    return [float(value) for value in values]


def select_accuracy_strength(
    standardized: torch.Tensor,
    correction: torch.Tensor,
    shortlist: torch.Tensor,
    target_columns: torch.Tensor,
    labels: torch.Tensor,
    groups: torch.Tensor,
    active: torch.Tensor,
) -> dict:
    """Deterministically maximize exact shortlist accuracy over ``eta >= 0``."""

    weights = class_balanced_session_weights(labels, groups)
    active_values = correction[active]
    scale = float(active_values.std(unbiased=False)) if active_values.numel() else 1.0
    if not math.isfinite(scale) or scale <= 1e-12:
        scale = 1.0

    evaluated: dict[float, float] = {}

    def evaluate(grid: list[float]) -> None:
        unseen = [float(value) for value in grid if float(value) not in evaluated]
        scores = _batched_accuracy(
            unseen,
            standardized,
            correction,
            shortlist,
            target_columns,
            weights,
            scale,
        )
        evaluated.update(zip(unseen, scores))

    span = 3.0
    coarse_step = span / 30.0
    boundary_expansions = 0
    while True:
        grid = torch.linspace(0.0, span, 31).tolist()
        evaluate(grid)
        best_value = max(evaluated.values())
        best_norm = min(
            value
            for value, accuracy in evaluated.items()
            if accuracy >= best_value - ACCURACY_TOLERANCE
        )
        coarse_step = span / 30.0
        if best_norm < span - 0.5 * coarse_step:
            break
        if span >= MAX_NORMALIZED_STRENGTH:
            break
        span *= 2.0
        boundary_expansions += 1

    local_step = coarse_step
    for _ in range(3):
        lo = max(0.0, best_norm - local_step)
        hi = best_norm + local_step
        grid = torch.linspace(lo, hi, 41).tolist()
        evaluate(grid)
        best_value = max(evaluated.values())
        best_norm = min(
            value
            for value, accuracy in evaluated.items()
            if accuracy >= best_value - ACCURACY_TOLERANCE
        )
        local_step = (hi - lo) / 40.0

    base_accuracy = evaluated.get(0.0)
    if base_accuracy is None:
        evaluate([0.0])
        base_accuracy = evaluated[0.0]
    return {
        "eta": float(best_norm / scale),
        "accuracy": float(best_value),
        "accuracy_at_zero": float(base_accuracy),
        "accuracy_improvement": float(best_value - base_accuracy),
        "factor_scale": float(scale),
        "normalized_strength": float(best_norm),
        "searched_normalized_max": float(span),
        "boundary_expansions": int(boundary_expansions),
        "evaluated_strengths": int(len(evaluated)),
        "selection_tolerance": ACCURACY_TOLERANCE,
        "tie_break": "smaller eta",
    }


def select_exact_accuracy_strength(
    standardized: torch.Tensor,
    correction: torch.Tensor,
    shortlist: torch.Tensor,
    target_columns: torch.Tensor,
    labels: torch.Tensor,
    groups: torch.Tensor,
    active: torch.Tensor,
) -> dict:
    """Exactly maximize weighted accuracy over the one-dimensional strength.

    For one row, the true candidate is the argmax of affine score functions on
    either an interval of ``eta >= 0`` or the empty set.  We intersect its
    pairwise affine inequalities, then sweep all interval endpoints.  This is
    exact for the supplied score and correction tensors and avoids a search
    grid, tolerance-dependent optimizer, or arbitrary upper bound.
    """

    if not (
        standardized.shape == correction.shape == shortlist.shape == active.shape
    ):
        raise ValueError("selector matrices must have identical shapes")
    if standardized.ndim != 2 or target_columns.shape != labels.shape:
        raise ValueError("invalid selector tensor shapes")
    if labels.shape != groups.shape or labels.ndim != 1:
        raise ValueError("labels and groups must be aligned vectors")
    if standardized.shape[0] != labels.numel() or active.dtype != torch.bool:
        raise ValueError("selector rows or active mask are invalid")

    weights_all = class_balanced_session_weights(labels, groups).double()
    hit = (shortlist == target_columns.unsqueeze(1)) & active
    covered = hit.any(1)
    if not bool(covered.any()):
        return {
            "eta": 0.0,
            "accuracy": 0.0,
            "accuracy_at_zero": 0.0,
            "accuracy_improvement": 0.0,
            "factor_scale": 1.0,
            "normalized_strength": 0.0,
            "evaluated_strengths": 1,
            "selection_tolerance": ACCURACY_TOLERANCE,
            "tie_break": "smaller K then smaller deployment-representable eta",
            "algorithm": SELECTOR_ALGORITHM,
            "selection_domain": SELECTION_DOMAIN,
            "covered_rows": 0,
            "feasible_intervals": 0,
            "finite_endpoints": 0,
        }

    score = standardized[covered].double()
    factor = correction[covered].double()
    valid = active[covered]
    truth = hit[covered].float().argmax(1).long()
    rows, width = score.shape
    column = torch.arange(width, device=score.device).unsqueeze(0).expand(rows, -1)
    truth_score = score.gather(1, truth.unsqueeze(1))
    truth_factor = factor.gather(1, truth.unsqueeze(1))
    delta_score = truth_score - score
    delta_factor = truth_factor - factor
    rival = valid & (column != truth.unsqueeze(1))
    strict = rival & (column < truth.unsqueeze(1))

    zero_slope = rival & (delta_factor == 0.0)
    impossible_constant = zero_slope & (
        (delta_score < 0.0) | ((delta_score == 0.0) & strict)
    )
    feasible = ~impossible_constant.any(1)

    positive = rival & (delta_factor > 0.0)
    negative = rival & (delta_factor < 0.0)
    threshold = torch.zeros_like(delta_score)
    nonzero = positive | negative
    threshold[nonzero] = -delta_score[nonzero] / delta_factor[nonzero]

    negative_infinity = torch.full_like(threshold, float("-inf"))
    positive_infinity = torch.full_like(threshold, float("inf"))
    raw_lower = torch.where(positive, threshold, negative_infinity).max(1).values
    lower = torch.maximum(raw_lower, torch.zeros_like(raw_lower))
    upper = torch.where(negative, threshold, positive_infinity).min(1).values

    # Equality is lost only when an earlier shortlist position ties the truth.
    lower_binding_strict = (
        positive & strict & (threshold == lower.unsqueeze(1))
    ).any(1)
    lower_closed = ~lower_binding_strict
    upper_binding_strict = (
        negative & strict & (threshold == upper.unsqueeze(1))
    ).any(1)
    upper_closed = ~upper_binding_strict
    feasible &= (upper > lower) | (
        (upper == lower) & lower_closed & upper_closed
    )
    feasible &= upper >= 0.0

    feasible_rows = covered.nonzero(as_tuple=True)[0][feasible]
    lower = lower[feasible]
    upper = upper[feasible]
    lower_closed = lower_closed[feasible]
    upper_closed = upper_closed[feasible]
    weights = weights_all[covered][feasible]
    if lower.numel() == 0:
        base_accuracy = shortlist_accuracy(
            standardized,
            correction,
            shortlist,
            target_columns,
            weights_all.to(standardized.dtype),
            0.0,
        )
        return {
            "eta": 0.0,
            "accuracy": float(base_accuracy),
            "accuracy_at_zero": float(base_accuracy),
            "accuracy_improvement": 0.0,
            "factor_scale": 1.0,
            "normalized_strength": 0.0,
            "evaluated_strengths": 1,
            "selection_tolerance": ACCURACY_TOLERANCE,
            "tie_break": "smaller K then smaller deployment-representable eta",
            "algorithm": SELECTOR_ALGORITHM,
            "selection_domain": SELECTION_DOMAIN,
            "covered_rows": int(covered.sum()),
            "feasible_intervals": 0,
            "finite_endpoints": 0,
        }

    finite_upper = torch.isfinite(upper)
    endpoints = torch.unique(
        torch.cat((lower, upper[finite_upper])), sorted=True
    )
    count = int(endpoints.numel())
    start_closed = torch.zeros(count, device=score.device, dtype=torch.float64)
    start_open = torch.zeros_like(start_closed)
    end_closed = torch.zeros_like(start_closed)
    end_open = torch.zeros_like(start_closed)
    lower_index = torch.searchsorted(endpoints, lower)
    start_closed.scatter_add_(0, lower_index[lower_closed], weights[lower_closed])
    start_open.scatter_add_(0, lower_index[~lower_closed], weights[~lower_closed])
    if bool(finite_upper.any()):
        upper_index = torch.searchsorted(endpoints, upper[finite_upper])
        finite_weights = weights[finite_upper]
        finite_closed = upper_closed[finite_upper]
        end_closed.scatter_add_(
            0, upper_index[finite_closed], finite_weights[finite_closed]
        )
        end_open.scatter_add_(
            0, upper_index[~finite_closed], finite_weights[~finite_closed]
        )

    all_starts = start_closed + start_open
    all_ends = end_closed + end_open
    after = torch.cumsum(all_starts - all_ends, 0)
    before = torch.cat((torch.zeros_like(after[:1]), after[:-1]))
    at_point = before - end_open + start_closed

    # Every open region receives a deterministic representative in the actual
    # deployed score dtype.  A real-valued interval narrower than that dtype's
    # lattice is not an executable operating region and is excluded.
    interval_eta = torch.empty_like(endpoints)
    has_open_region = torch.zeros(count, device=score.device, dtype=torch.bool)
    positive_infinity_deployed = torch.tensor(
        float("inf"), device=score.device, dtype=standardized.dtype
    )
    negative_infinity_deployed = torch.tensor(
        float("-inf"), device=score.device, dtype=standardized.dtype
    )
    if count > 1:
        left = endpoints[:-1]
        right = endpoints[1:]
        left_lattice = left.to(standardized.dtype)
        left_lattice = torch.where(
            left_lattice.double() > left,
            left_lattice,
            torch.nextafter(left_lattice, positive_infinity_deployed),
        )
        right_lattice = right.to(standardized.dtype)
        right_lattice = torch.where(
            right_lattice.double() < right,
            right_lattice,
            torch.nextafter(right_lattice, negative_infinity_deployed),
        )
        lattice_midpoint = (0.5 * (left + right)).to(standardized.dtype)
        lattice_midpoint = torch.maximum(
            left_lattice, torch.minimum(lattice_midpoint, right_lattice)
        )
        interval_eta[:-1] = lattice_midpoint.double()
        has_open_region[:-1] = (
            (left_lattice <= right_lattice)
            & (interval_eta[:-1] > left)
            & (interval_eta[:-1] < right)
        )
    last = endpoints[-1]
    last_lattice = last.to(standardized.dtype)
    last_lattice = torch.where(
        last_lattice.double() > last,
        last_lattice,
        torch.nextafter(last_lattice, positive_infinity_deployed),
    )
    interval_eta[-1] = last_lattice.double()
    has_open_region[-1] = bool((~finite_upper).any())
    interval_score = torch.where(
        has_open_region, after, torch.full_like(after, float("-inf"))
    )

    # Positive endpoint-only states depend on exact floating-point ties and
    # have no stable neighborhood.  Select over open affine regions instead;
    # eta=0 remains an explicit admissible no-correction operating point.
    zero_endpoint = endpoints == 0.0
    candidate_eta = torch.cat(
        (endpoints[zero_endpoint], interval_eta[has_open_region])
    )
    candidate_accuracy = torch.cat(
        (at_point[zero_endpoint], interval_score[has_open_region])
    )
    order = torch.argsort(candidate_eta, stable=True)
    candidate_eta = candidate_eta[order]
    candidate_accuracy = candidate_accuracy[order]
    best_accuracy = float(candidate_accuracy.max().item())
    chosen_index = int(
        (candidate_accuracy >= best_accuracy - ACCURACY_TOLERANCE)
        .nonzero(as_tuple=True)[0][0]
        .item()
    )
    continuous_eta = float(candidate_eta[chosen_index].item())
    chosen_sweep_accuracy = float(candidate_accuracy[chosen_index].item())

    # Recover the exact per-row correctness state represented by the selected
    # sweep point.  Comparing this vector, rather than only its weighted sum,
    # prevents opposite prediction changes from cancelling in validation.
    eta64 = torch.tensor(
        continuous_eta, device=standardized.device, dtype=torch.float64
    )
    expected_correct = torch.zeros_like(target_columns, dtype=torch.bool)
    expected_feasible = (
        ((eta64 > lower) | ((eta64 == lower) & lower_closed))
        & ((eta64 < upper) | ((eta64 == upper) & upper_closed))
    )
    expected_correct[feasible_rows] = expected_feasible
    expected_accuracy = float(
        (weights_all * expected_correct.double()).sum(dtype=torch.float64)
    )
    if abs(expected_accuracy - chosen_sweep_accuracy) > 1e-10:
        raise RuntimeError(
            "exact selector internal sweep/state mismatch: %.12f versus %.12f"
            % (chosen_sweep_accuracy, expected_accuracy)
        )

    # The sweep is evaluated in float64, while deployed corrected scores retain
    # the source score dtype (normally float32).  A continuous endpoint can
    # round to the wrong side of a tie.  Reconcile only to an adjacent value in
    # that deployment lattice and require the complete correctness vector to
    # match; otherwise fail instead of silently accepting a nearby accuracy.
    center = torch.tensor(
        continuous_eta, device=standardized.device, dtype=standardized.dtype
    )
    eta = continuous_eta
    direct_correct = shortlist_correctness(
        standardized, correction, shortlist, target_columns, float(center.item())
    )
    initial_mismatches = int((direct_correct != expected_correct).sum().item())
    neighbor_steps = 0
    if initial_mismatches:
        negative_infinity_scalar = torch.tensor(
            float("-inf"), device=center.device, dtype=center.dtype
        )
        positive_infinity_scalar = torch.tensor(
            float("inf"), device=center.device, dtype=center.dtype
        )
        below = center
        above = center
        reconciled = None
        minimum_mismatches = initial_mismatches
        for step in range(1, MAX_DEPLOYMENT_ULP_STEPS + 1):
            below = torch.nextafter(below, negative_infinity_scalar)
            above = torch.nextafter(above, positive_infinity_scalar)
            probes = ((below, -step), (above, step))
            for probe, signed_step in probes:
                value = float(probe.item())
                if value < 0.0:
                    continue
                probe_correct = shortlist_correctness(
                    standardized, correction, shortlist, target_columns, value
                )
                mismatches = int(
                    (probe_correct != expected_correct).sum().item()
                )
                minimum_mismatches = min(minimum_mismatches, mismatches)
                if mismatches == 0:
                    reconciled = (value, probe_correct, signed_step)
                    break
            if reconciled is not None:
                break
        if reconciled is None:
            raise RuntimeError(
                "exact selector deployment-lattice mismatch: %d rows at eta "
                "%.17g; no exact state within %d ULPs (minimum %d rows)"
                % (
                    initial_mismatches,
                    continuous_eta,
                    MAX_DEPLOYMENT_ULP_STEPS,
                    minimum_mismatches,
                )
            )
        eta, direct_correct, neighbor_steps = reconciled
    direct_accuracy = float(
        (weights_all * direct_correct.double()).sum(dtype=torch.float64)
    )
    if not torch.equal(direct_correct, expected_correct):
        raise RuntimeError("selector returned a deployment state that was not validated")
    base_accuracy = shortlist_accuracy(
        standardized,
        correction,
        shortlist,
        target_columns,
        weights_all.to(standardized.dtype),
        0.0,
    )
    active_values = correction[active]
    scale = float(active_values.std(unbiased=False)) if active_values.numel() else 1.0
    if not math.isfinite(scale) or scale <= 1e-12:
        scale = 1.0
    return {
        "eta": eta,
        "accuracy": float(direct_accuracy),
        "sweep_accuracy": float(chosen_sweep_accuracy),
        "best_sweep_accuracy": float(best_accuracy),
        "accuracy_at_zero": float(base_accuracy),
        "accuracy_improvement": float(direct_accuracy - base_accuracy),
        "factor_scale": float(scale),
        "normalized_strength": float(eta * scale),
        "evaluated_strengths": int(candidate_eta.numel()),
        "selection_tolerance": ACCURACY_TOLERANCE,
        "tie_break": "smaller K then smaller deployment-representable eta",
        "algorithm": SELECTOR_ALGORITHM,
        "selection_domain": SELECTION_DOMAIN,
        "covered_rows": int(covered.sum()),
        "feasible_intervals": int(lower.numel()),
        "finite_endpoints": int(endpoints.numel()),
        "positive_endpoints_excluded": int((endpoints > 0.0).sum().item()),
        "deployment_representable_open_regions": int(has_open_region.sum().item()),
        "nonrepresentable_open_regions": int(
            count - int(has_open_region.sum().item())
        ),
        "deployment_score_dtype": str(standardized.dtype),
        "deployment_validation": "exact per-row correctness vector",
        "deployment_initial_mismatches": int(initial_mismatches),
        "deployment_neighbor_steps": int(neighbor_steps),
        "float_neighbor_rescue": bool(neighbor_steps),
    }


def conditional_nll_diagnostic(
    standardized: torch.Tensor,
    correction: torch.Tensor,
    shortlist: torch.Tensor,
    target_columns: torch.Tensor,
    labels: torch.Tensor,
    groups: torch.Tensor,
    scale: float,
    normalized_upper: float,
) -> dict:
    """Fit eta by conditional NLL on rows whose truth is in the shortlist.

    Coverage is reported explicitly.  This diagnostic never selects ``K``
    because conditioning populations differ with shortlist width.
    """

    hit = shortlist == target_columns.unsqueeze(1)
    covered = hit.any(1)
    if not bool(covered.any()):
        return {"defined": False, "coverage": 0.0, "reason": "no covered rows"}
    true_position = hit[covered].float().argmax(1).long()
    u = standardized[covered]
    factor = correction[covered]
    weights = class_balanced_session_weights(labels[covered], groups[covered])

    def objective(normalized_eta: float) -> float:
        scores = u + (float(normalized_eta) / float(scale)) * factor
        log_probability = scores.log_softmax(1).gather(
            1, true_position.unsqueeze(1)
        ).squeeze(1)
        return float(-(weights * log_probability).sum())

    upper = max(3.0, min(MAX_NORMALIZED_STRENGTH, normalized_upper))
    result = minimize_scalar(
        objective,
        bounds=(0.0, upper),
        method="bounded",
        options={"xatol": 1e-6, "maxiter": 300},
    )
    return {
        "defined": True,
        "eta": float(result.x / scale),
        "conditional_nll": float(result.fun),
        "conditional_nll_at_zero": float(objective(0.0)),
        "coverage": float(covered.float().mean()),
        "covered_rows": int(covered.sum()),
        "rows": int(covered.numel()),
        "success": bool(result.success),
        "selection_scope": "eta only; K is not compared by conditional NLL",
    }


@torch.no_grad()
def collect_all_k(dataset: str, episodes_count: int, shots: int) -> tuple[dict, dict]:
    bundle = Bundle(dataset, need_maps=False, fill_missing_pair=True)
    # Fail closed against accidental target use after the common loader returns.
    target_rows_deleted = int(bundle.test_f.shape[0])
    del bundle.test_f
    del bundle.test_y
    anchor = ARMS.matched_bimc_anchor(dataset)
    text = (
        bundle.t_resultant
        if anchor.get("text", "resultant") == "resultant"
        else bundle.t_inherited
    )
    chunks = {
        K: {
            "standardized": [],
            "correction": [],
            "shortlist": [],
            "target_columns": [],
            "labels": [],
            "groups": [],
            "active": [],
        }
        for K in K_GRID
    }
    sessions_per_episode: list[int] = []
    for episode_index in range(episodes_count):
        stream = episodes.build_episode(bundle, episode_index, anchor, shots=shots)
        sessions_per_episode.append(len(stream))
        for session in stream:
            ids = session["ids"]
            query = bundle.train_f[session["qrows"]]
            anchor_row = anchor_scores(
                bundle,
                query,
                ids,
                session["V"],
                session["Pinv"],
                text,
                anchor,
                session["isb"],
            )
            pair = bundle.H_all[ids][:, ids]
            axes = antisymmetric_axes(pair)
            means, variances = pair_moments(axes, session["lab"])
            target = (
                ids.unsqueeze(0) == session["qy"].unsqueeze(1)
            ).float().argmax(1).long()
            group = torch.full_like(
                target, episode_index * 1000 + int(session["t"])
            )
            for K in K_GRID:
                output = apply_compact_tiebreak(
                    anchor_row,
                    query,
                    ids,
                    axes,
                    means,
                    variances,
                    session["isb"],
                    CompactTIEBREAKConfig(K=K, eta=0.0),
                )
                width = output.shortlist.shape[1]
                pad = K - width
                if pad:
                    standardized = torch.cat(
                        [
                            output.standardized_anchor,
                            torch.full(
                                (query.shape[0], pad),
                                float("-inf"),
                                device=query.device,
                                dtype=query.dtype,
                            ),
                        ],
                        1,
                    )
                    correction = torch.cat(
                        [
                            output.correction,
                            torch.zeros(
                                query.shape[0], pad, device=query.device, dtype=query.dtype
                            ),
                        ],
                        1,
                    )
                    shortlist = torch.cat(
                        [
                            output.shortlist,
                            torch.full(
                                (query.shape[0], pad),
                                -1,
                                device=query.device,
                                dtype=output.shortlist.dtype,
                            ),
                        ],
                        1,
                    )
                    active = torch.cat(
                        [
                            torch.ones(
                                query.shape[0], width, device=query.device, dtype=torch.bool
                            ),
                            torch.zeros(
                                query.shape[0], pad, device=query.device, dtype=torch.bool
                            ),
                        ],
                        1,
                    )
                else:
                    standardized = output.standardized_anchor
                    correction = output.correction
                    shortlist = output.shortlist
                    active = torch.ones_like(shortlist, dtype=torch.bool)
                record = chunks[K]
                record["standardized"].append(standardized)
                record["correction"].append(correction)
                record["shortlist"].append(shortlist)
                record["target_columns"].append(target)
                record["labels"].append(session["qy"])
                record["groups"].append(group)
                record["active"].append(active)
    packed = {
        K: {name: torch.cat(values) for name, values in record.items()}
        for K, record in chunks.items()
    }
    audit = {
        "target_rows_deleted_before_derivation": target_rows_deleted,
        "episodes": episodes_count,
        "sessions_per_episode": sessions_per_episode,
        "all_pseudo_sessions_included": all(
            count == sessions_per_episode[0] for count in sessions_per_episode
        ),
        "rows_by_K": {
            str(K): int(record["labels"].numel()) for K, record in packed.items()
        },
    }
    return packed, audit


@torch.no_grad()
def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=("cifar100", "cub200", "miniimagenet"))
    parser.add_argument("--episodes", type=int, default=6)
    parser.add_argument("--shots", type=int, default=5)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.episodes < 1 or args.shots < 1:
        parser.error("episodes and shots must be positive")

    started = time.time()
    records, isolation_audit = collect_all_k(args.dataset, args.episodes, args.shots)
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
                "K": K,
                "eta": accuracy["eta"],
                "acc_selector": accuracy,
                "conditional_nll_diagnostic": nll,
                "shortlist_truth_coverage": coverage,
                "rows": int(record["labels"].numel()),
                "pseudo_sessions": int(torch.unique(record["groups"]).numel()),
            }
        )
        print(
            "dataset=%s K=%d eta=%.9f acc=%.9f delta=%+.9f coverage=%.9f"
            % (
                args.dataset,
                K,
                accuracy["eta"],
                accuracy["accuracy"],
                accuracy["accuracy_improvement"],
                coverage,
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
    payload = {
        "schema": "tiebreak_compact-derivation-v2",
        "dataset": args.dataset,
        "public_config": {"K": int(best["K"]), "eta": float(best["eta"])},
        "fixed_method": (
            "raw antisymmetric axes; pooled population variance; bounded "
            "half-log likelihood ratio; uniform novel-touching pairs"
        ),
        "information_boundary": (
            "labelled base rows and base-only pseudo-FSCIL episodes only; "
            "target tensors deleted before episode construction"
        ),
        "decision_rule": "argmax over the corrected top-K anchor shortlist only",
        "selection": (
            "class-balanced pseudo-session accuracy; equal pseudo-session mass; "
            "deployment-representable open affine regions plus eta=0; ties "
            "within 1e-6 prefer smaller K then smaller eta"
        ),
        "candidate_K": list(K_GRID),
        "episodes": args.episodes,
        "shots": args.shots,
        "isolation_audit": isolation_audit,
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
