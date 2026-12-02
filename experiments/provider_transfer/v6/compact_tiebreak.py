"""Canonical compact TIEBREAK with a two-quantity public interface.

The historical multi-arm runner retains switches for rejected mechanisms so
the pruning evidence remains reproducible.  This module is the deployable
method: its only configurable quantities are shortlist width ``K`` and one
nonnegative strength ``eta``.  All other choices are fixed by the paper.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch


VARIANCE_FLOOR = 1e-6
STANDARDIZATION_FLOOR = 1e-6


@dataclass(frozen=True)
class CompactTIEBREAKConfig:
    """The complete deployable operating configuration."""

    K: int
    eta: float

    def __post_init__(self) -> None:
        if isinstance(self.K, bool) or int(self.K) != self.K or int(self.K) < 2:
            raise ValueError("K must be an integer of at least two")
        if not math.isfinite(float(self.eta)) or float(self.eta) < 0:
            raise ValueError("eta must be finite and nonnegative")


@dataclass
class CompactTIEBREAKOutput:
    """Auditable query-level outputs in local seen-class coordinates."""

    shortlist: torch.Tensor
    standardized_anchor: torch.Tensor
    correction: torch.Tensor
    corrected_scores: torch.Tensor
    prediction_columns: torch.Tensor
    prediction_classes: torch.Tensor


def antisymmetric_axes(pair_embeddings: torch.Tensor) -> torch.Tensor:
    """Return fixed raw antisymmetric axes ``h_ij - h_ji``."""

    if pair_embeddings.ndim != 3 or pair_embeddings.shape[0] != pair_embeddings.shape[1]:
        raise ValueError("pair_embeddings must have shape [C,C,d]")
    axes = pair_embeddings - pair_embeddings.transpose(0, 1)
    diagonal = torch.arange(axes.shape[0], device=axes.device)
    axes[diagonal, diagonal] = 0
    return axes


def pair_moments(
    axes: torch.Tensor,
    class_features: list[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit per-class projection means and population variances.

    ``means[i,j]`` and ``variances[i,j]`` describe class ``i`` on axis
    ``a_ij``.  Equal-variance pooling is intentionally deferred until a query
    shortlist is known.
    """

    if axes.ndim != 3 or axes.shape[0] != axes.shape[1]:
        raise ValueError("axes must have shape [C,C,d]")
    classes, _, dimension = axes.shape
    if len(class_features) != classes:
        raise ValueError("one non-empty feature tensor is required per seen class")
    means = torch.empty(classes, classes, device=axes.device, dtype=axes.dtype)
    variances = torch.empty_like(means)
    for class_index, features in enumerate(class_features):
        if features.ndim != 2 or features.shape[0] == 0 or features.shape[1] != dimension:
            raise ValueError("class feature tensors must be non-empty [n_i,d] arrays")
        if features.device != axes.device:
            raise ValueError("axes and class features must use the same device")
        projections = features @ axes[class_index].T
        means[class_index] = projections.mean(0)
        variances[class_index] = projections.var(0, unbiased=False) + VARIANCE_FLOOR
    return means, variances


def apply_compact_tiebreak(
    anchor_scores: torch.Tensor,
    query_features: torch.Tensor,
    class_ids: torch.Tensor,
    axes: torch.Tensor,
    means: torch.Tensor,
    variances: torch.Tensor,
    is_base: torch.Tensor,
    config: CompactTIEBREAKConfig,
) -> CompactTIEBREAKOutput:
    """Apply pooled, bounded, novel-touching TIEBREAK to one anchor score matrix."""

    if anchor_scores.ndim != 2 or query_features.ndim != 2:
        raise ValueError("anchor_scores and query_features must be matrices")
    queries, classes = anchor_scores.shape
    if query_features.shape[0] != queries or class_ids.shape != (classes,):
        raise ValueError("query or class dimension mismatch")
    if axes.shape[:2] != (classes, classes) or axes.shape[2] != query_features.shape[1]:
        raise ValueError("axis tensor does not match query and class dimensions")
    if means.shape != (classes, classes) or variances.shape != (classes, classes):
        raise ValueError("moment tensors must have shape [C,C]")
    if is_base.shape != (classes,) or is_base.dtype != torch.bool:
        raise ValueError("is_base must be a Boolean vector of length C")
    if bool((variances <= 0).any()):
        raise ValueError("predictive variances must be positive")

    width = min(config.K, classes)
    top = anchor_scores.topk(width, dim=1)
    shortlist = top.indices
    standardized = (top.values - top.values.mean(1, keepdim=True)) / top.values.std(
        1, unbiased=False, keepdim=True
    ).clamp_min(STANDARDIZATION_FLOOR)

    correction = torch.zeros_like(standardized)
    flattened_axes = axes.reshape(classes * classes, axes.shape[-1])
    diagonal = torch.eye(width, device=anchor_scores.device, dtype=torch.bool).unsqueeze(0)
    step = max(1, min(queries, int(4e7 // max(width * width, 1))))
    for start in range(0, queries, step):
        stop = min(queries, start + step)
        chunk = stop - start
        candidates = shortlist[start:stop]
        first = candidates.unsqueeze(2).expand(chunk, width, width)
        second = candidates.unsqueeze(1).expand(chunk, width, width)
        flat_pairs = (first * classes + second).reshape(chunk, width * width)

        projection = (query_features[start:stop] @ flattened_axes.T).gather(
            1, flat_pairs
        ).view(chunk, width, width)
        mean_first = means[first, second]
        mean_second = -means[second, first]
        pooled_variance = 0.5 * (
            variances[first, second] + variances[second, first]
        )
        half_log_ratio = 0.5 * (
            (mean_first - mean_second)
            * (projection - 0.5 * (mean_first + mean_second))
            / pooled_variance
        )
        evidence = torch.tanh(half_log_ratio).masked_fill(diagonal, 0)

        novel_touching = ~(is_base[first] & is_base[second])
        novel_touching = novel_touching & ~diagonal
        weights = novel_touching.to(evidence.dtype)
        correction[start:stop] = (weights * evidence).sum(2) / weights.sum(2).clamp_min(
            VARIANCE_FLOOR
        )

    corrected = standardized + float(config.eta) * correction
    prediction_columns = shortlist.gather(1, corrected.argmax(1, keepdim=True)).squeeze(1)
    prediction_classes = class_ids[prediction_columns]
    return CompactTIEBREAKOutput(
        shortlist=shortlist,
        standardized_anchor=standardized,
        correction=correction,
        corrected_scores=corrected,
        prediction_columns=prediction_columns,
        prediction_classes=prediction_classes,
    )
