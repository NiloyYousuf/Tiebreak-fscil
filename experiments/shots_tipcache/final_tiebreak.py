"""Final TIEBREAK rule and its explicitly named diagnostic controls.

The deployable rule retains native scorer margins, regularizes pair variance
with a weak empirical-Bayes prior learned from labelled base classes, averages
the comparative and class-name predictive votes, and aggregates
an antisymmetric pair graph without changing any base--base score difference.

Only ``K`` and ``eta`` are operating quantities.  Every other named variant is
an ablation or negative control and is independently base-derived.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch


REPAIRED = "repaired"
METHOD_REVISION = "arbiter-predictive-pairwise-v1"
ABLATION_QUERY_ZSCORE = "final_query_zscore"
ABLATION_NO_VARIANCE_PRIOR = "final_no_variance_prior"
ABLATION_RELATIVE_FUSION = "final_relative_fusion"
ABLATION_ROW_MEAN = "final_row_mean"
ABLATION_COMPARATIVE_ONLY = "final_comparative_only"
ABLATION_CLASS_NAME_ONLY = "class_name_only"
ABLATION_MISMATCHED_COMPARATIVE = "final_mismatched_comparative"
ABLATION_NO_SUPPORT_CHECK = "final_no_support_check"  # code_v5: rho fixed at 1
VARIANTS = (
    REPAIRED,
    ABLATION_QUERY_ZSCORE,
    ABLATION_NO_VARIANCE_PRIOR,
    ABLATION_RELATIVE_FUSION,
    ABLATION_ROW_MEAN,
    ABLATION_COMPARATIVE_ONLY,
    ABLATION_CLASS_NAME_ONLY,
    ABLATION_MISMATCHED_COMPARATIVE,
    ABLATION_NO_SUPPORT_CHECK,
)
BOUNDARY_PRESERVING_VARIANTS = (
    REPAIRED,
    ABLATION_COMPARATIVE_ONLY,
    ABLATION_CLASS_NAME_ONLY,
    ABLATION_MISMATCHED_COMPARATIVE,
    ABLATION_NO_SUPPORT_CHECK,
)

PRIOR_DEGREES = 1.0
NUMERICAL_FLOOR = 1e-12
LEGACY_VARIANCE_FLOOR = 1e-6
STANDARDIZATION_FLOOR = 1e-6


@dataclass(frozen=True)
class FinalTIEBREAKConfig:
    K: int
    eta: float
    variant: str = REPAIRED

    def __post_init__(self) -> None:
        if isinstance(self.K, bool) or int(self.K) != self.K or int(self.K) < 2:
            raise ValueError("K must be an integer of at least two")
        if not math.isfinite(float(self.eta)) or float(self.eta) < 0.0:
            raise ValueError("eta must be finite and nonnegative")
        if self.variant not in VARIANTS:
            raise ValueError("unknown final-TIEBREAK variant %r" % self.variant)


@dataclass(frozen=True)
class FinalPairMoments:
    mean_first: torch.Tensor
    raw_variance_first: torch.Tensor
    mean_second: torch.Tensor
    raw_variance_second: torch.Tensor
    counts: torch.Tensor
    prior_variance: torch.Tensor
    prior_unit_variance: float
    prior_base_degrees: int


@dataclass(frozen=True)
class FinalTIEBREAKStructure:
    comparative_axes: torch.Tensor
    comparative_moments: FinalPairMoments
    class_name_axes: torch.Tensor
    class_name_moments: FinalPairMoments


@dataclass(frozen=True)
class FinalQueryProjections:
    """Full-bank query projections that can be shared by unchanged scorers."""

    comparative: torch.Tensor
    class_name: torch.Tensor


@dataclass
class FinalTIEBREAKOutput:
    shortlist: torch.Tensor
    anchor_offsets: torch.Tensor
    correction: torch.Tensor
    corrected_scores: torch.Tensor
    prediction_columns: torch.Tensor
    prediction_classes: torch.Tensor
    max_abs_prebound: float
    max_abs_evidence: float
    max_abs_correction_sum: float
    max_abs_base_correction_range: float

    @property
    def standardized_anchor(self) -> torch.Tensor:
        """Compatibility alias for campaign code written for the old rule."""

        return self.anchor_offsets


def _antisymmetric_axes(rows: torch.Tensor) -> torch.Tensor:
    if rows.ndim != 3 or rows.shape[0] != rows.shape[1]:
        raise ValueError("pair embeddings must have shape [C,C,d]")
    axes = rows - rows.transpose(0, 1)
    diagonal = torch.arange(axes.shape[0], device=axes.device)
    axes[diagonal, diagonal] = 0.0
    return axes


def _class_name_axes(rows: torch.Tensor) -> torch.Tensor:
    if rows.ndim != 2:
        raise ValueError("class-name embeddings must have shape [C,d]")
    axes = rows.unsqueeze(1) - rows.unsqueeze(0)
    diagonal = torch.arange(axes.shape[0], device=axes.device)
    axes[diagonal, diagonal] = 0.0
    return axes


def _cyclically_mismatched_pair_embeddings(rows: torch.Tensor) -> torch.Tensor:
    """Reassign every seen-class prompt identity by one cyclic position.

    The same permutation is applied to both ordered endpoints.  It is a
    deterministic derangement for every class set of size at least two and
    therefore preserves bank shape and bidirectional construction while
    breaking the correspondence between prompt semantics and class labels.
    """

    if rows.ndim != 3 or rows.shape[0] != rows.shape[1] or rows.shape[0] < 2:
        raise ValueError("pair embeddings must have shape [C,C,d] with C >= 2")
    permutation = torch.roll(
        torch.arange(rows.shape[0], device=rows.device), shifts=1
    )
    return rows.index_select(0, permutation).index_select(1, permutation)


def _pair_moments(
    axes: torch.Tensor,
    class_features: list[torch.Tensor],
    is_base: torch.Tensor,
) -> FinalPairMoments:
    classes, second_classes, dimension = axes.shape
    if classes != second_classes:
        raise ValueError("axes must have shape [C,C,d]")
    if len(class_features) != classes:
        raise ValueError("one feature block is required per seen class")
    if is_base.shape != (classes,) or is_base.dtype != torch.bool:
        raise ValueError("is_base must be a Boolean vector of length C")
    if int(is_base.sum()) < 2:
        raise ValueError("the variance prior requires at least two base classes")

    means = torch.empty(classes, classes, device=axes.device, dtype=axes.dtype)
    raw_variances = torch.empty_like(means)
    counts = torch.empty(classes, device=axes.device, dtype=torch.long)
    base_residual_sum = torch.zeros((), device=axes.device, dtype=axes.dtype)
    base_degrees = 0
    for class_index, features in enumerate(class_features):
        if (
            features.ndim != 2
            or features.shape[0] == 0
            or features.shape[1] != dimension
            or features.device != axes.device
        ):
            raise ValueError("class features must be non-empty aligned [n,d] tensors")
        projections = features @ axes[class_index].T
        means[class_index] = projections.mean(0)
        raw_variances[class_index] = projections.var(0, unbiased=False)
        counts[class_index] = int(features.shape[0])
        if bool(is_base[class_index]):
            centered = features - features.mean(0, keepdim=True)
            base_residual_sum += centered.square().sum()
            base_degrees += max(int(features.shape[0]) - 1, 0)

    axis_norm_squared = axes.square().sum(-1)
    if base_degrees < 1:
        raise ValueError("base classes provide no residual degrees of freedom")
    # Maximum-likelihood within-class variance under a deliberately weak
    # isotropic base residual model.  The axis-specific prior is then exactly
    # sigma_B^2 ||a_ij||^2, so rescaling an axis cannot change the evidence.
    prior_unit = (
        base_residual_sum / float(base_degrees * dimension)
    ).clamp_min(NUMERICAL_FLOOR)
    prior_variance = (prior_unit * axis_norm_squared).clamp_min(NUMERICAL_FLOOR)
    return FinalPairMoments(
        mean_first=means,
        raw_variance_first=raw_variances,
        mean_second=-means.T,
        raw_variance_second=raw_variances.T,
        counts=counts,
        prior_variance=prior_variance,
        prior_unit_variance=float(prior_unit.item()),
        prior_base_degrees=int(base_degrees),
    )


def build_final_structure(
    pair_embeddings: torch.Tensor,
    class_name_embeddings: torch.Tensor,
    class_features: list[torch.Tensor],
    is_base: torch.Tensor,
    variant: str = REPAIRED,
) -> FinalTIEBREAKStructure:
    """Fit both semantic branches using labelled supports and base rows only."""

    if variant not in VARIANTS:
        raise ValueError("unknown final-TIEBREAK variant %r" % variant)
    if variant == ABLATION_MISMATCHED_COMPARATIVE:
        pair_embeddings = _cyclically_mismatched_pair_embeddings(pair_embeddings)
    comparative = _antisymmetric_axes(pair_embeddings)
    names = _class_name_axes(class_name_embeddings)
    if comparative.shape != names.shape:
        raise ValueError("pair and class-name embeddings are not aligned")
    return FinalTIEBREAKStructure(
        comparative_axes=comparative,
        comparative_moments=_pair_moments(comparative, class_features, is_base),
        class_name_axes=names,
        class_name_moments=_pair_moments(names, class_features, is_base),
    )


def _student_log_density(
    values: torch.Tensor,
    means: torch.Tensor,
    scale_squared: torch.Tensor,
    degrees: torch.Tensor,
) -> torch.Tensor:
    return (
        torch.lgamma(0.5 * (degrees + 1.0))
        - torch.lgamma(0.5 * degrees)
        - 0.5 * (torch.log(degrees * math.pi) + torch.log(scale_squared))
        - 0.5
        * (degrees + 1.0)
        * torch.log1p((values - means).square() / (degrees * scale_squared))
    )


def _branch_evidence(
    projection: torch.Tensor,
    moments: FinalPairMoments,
    first: torch.Tensor,
    second: torch.Tensor,
    use_variance_prior: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    mean_first = moments.mean_first[first, second]
    mean_second = moments.mean_second[first, second]
    raw_first = moments.raw_variance_first[first, second]
    raw_second = moments.raw_variance_second[first, second]
    first_n = moments.counts[first].to(projection.dtype)
    second_n = moments.counts[second].to(projection.dtype)
    data_degrees = first_n + second_n - 2.0
    residual_sum = raw_first * first_n + raw_second * second_n

    if use_variance_prior:
        degrees = data_degrees + PRIOR_DEGREES
        pooled_variance = (
            residual_sum
            + PRIOR_DEGREES * moments.prior_variance[first, second]
        ) / degrees
        pooled_variance = pooled_variance.clamp_min(NUMERICAL_FLOOR)
        first_scale = pooled_variance * (1.0 + 1.0 / first_n)
        second_scale = pooled_variance * (1.0 + 1.0 / second_n)
        log_ratio = _student_log_density(
            projection, mean_first, first_scale, degrees
        ) - _student_log_density(projection, mean_second, second_scale, degrees)
    else:
        safe_degrees = data_degrees.clamp_min(1.0)
        pooled_variance = (
            residual_sum / safe_degrees + LEGACY_VARIANCE_FLOOR
        )
        first_scale = pooled_variance * (1.0 + 1.0 / first_n)
        second_scale = pooled_variance * (1.0 + 1.0 / second_n)
        predictive = _student_log_density(
            projection, mean_first, first_scale, safe_degrees
        ) - _student_log_density(
            projection, mean_second, second_scale, safe_degrees
        )
        fallback_variance = 0.5 * (raw_first + raw_second) + LEGACY_VARIANCE_FLOOR
        gaussian = (
            (mean_first - mean_second)
            * (projection - 0.5 * (mean_first + mean_second))
            / fallback_variance
        )
        log_ratio = torch.where(data_degrees >= 1.0, predictive, gaussian)
        pooled_variance = torch.where(
            data_degrees >= 1.0, pooled_variance, fallback_variance
        )

    prebound = 0.5 * log_ratio
    evidence = torch.tanh(prebound)
    gap_squared = (mean_first - mean_second).square()
    mean_uncertainty = pooled_variance * (1.0 / first_n + 1.0 / second_n)
    reliability = torch.ones_like(gap_squared)  # legacy return slot; no reliability factor
    separation = torch.sqrt(
        gap_squared / mean_uncertainty.clamp_min(NUMERICAL_FLOOR)
    )
    return evidence, reliability.clamp(0.0, 1.0), separation, prebound


def build_final_query_projections(
    query_features: torch.Tensor,
    structure: FinalTIEBREAKStructure,
) -> FinalQueryProjections:
    """Evaluate the original full-bank GEMMs once for reuse across scorers."""

    if query_features.ndim != 2:
        raise ValueError("query features must be a matrix")
    classes, second_classes, dimension = structure.comparative_axes.shape
    if classes != second_classes or query_features.shape[1] != dimension:
        raise ValueError("query and final-structure dimensions do not align")
    if structure.class_name_axes.shape != structure.comparative_axes.shape:
        raise ValueError("final branches do not have aligned axes")
    return FinalQueryProjections(
        comparative=query_features
        @ structure.comparative_axes.reshape(classes * classes, dimension).T,
        class_name=query_features
        @ structure.class_name_axes.reshape(classes * classes, dimension).T,
    )


def apply_final_tiebreak(
    scorer_scores: torch.Tensor,
    query_features: torch.Tensor,
    class_ids: torch.Tensor,
    structure: FinalTIEBREAKStructure,
    is_base: torch.Tensor,
    config: FinalTIEBREAKConfig,
    query_projections=None,
) -> FinalTIEBREAKOutput:
    """Apply the repaired rule to one unchanged higher-is-better scorer."""

    if scorer_scores.ndim != 2 or query_features.ndim != 2:
        raise ValueError("scores and query features must be matrices")
    queries, classes = scorer_scores.shape
    if query_features.shape[0] != queries or class_ids.shape != (classes,):
        raise ValueError("query or class dimension mismatch")
    if is_base.shape != (classes,) or is_base.dtype != torch.bool:
        raise ValueError("is_base must be a Boolean vector of length C")
    if structure.comparative_axes.shape[:2] != (classes, classes):
        raise ValueError("structure class dimensions do not match the scores")

    width = min(int(config.K), classes)
    # ``topk`` does not promise a stable order for equal values.  That can make
    # an otherwise zero correction disagree with ``scorer_scores.argmax`` on
    # an exact tie.  A stable descending sort gives the shortlist an explicit
    # lexicographic contract: preserve the scorer ranking and resolve equal raw
    # scores by the original class-column order.  Consequently position zero
    # is exactly the scorer's full-row argmax, even when a tie crosses the K
    # boundary.  Corrected-score ties then conservatively prefer that anchor
    # ranking as well.
    sorted_scores, sorted_columns = torch.sort(
        scorer_scores, dim=1, descending=True, stable=True
    )
    top_values = sorted_scores[:, :width]
    shortlist = sorted_columns[:, :width]
    if config.variant == ABLATION_QUERY_ZSCORE:
        anchor_offsets = (
            top_values - top_values.mean(1, keepdim=True)
        ) / top_values.std(1, unbiased=False, keepdim=True).clamp_min(
            STANDARDIZATION_FLOOR
        )
    else:
        # Subtracting the row maximum is argmax-invariant and preserves every
        # raw scorer margin.  Eta consequently remains in the scorer's units.
        anchor_offsets = top_values - top_values[:, :1]

    correction = torch.zeros_like(anchor_offsets)
    primary_axes = structure.comparative_axes.reshape(
        classes * classes, query_features.shape[1]
    )
    secondary_axes = structure.class_name_axes.reshape(
        classes * classes, query_features.shape[1]
    )
    if query_projections is not None:
        expected = (queries, classes * classes)
        if not isinstance(query_projections, FinalQueryProjections):
            raise TypeError("query_projections must be FinalQueryProjections")
        if (
            query_projections.comparative.shape != expected
            or query_projections.class_name.shape != expected
        ):
            raise ValueError("cached query projections have the wrong shape")
    diagonal = torch.eye(width, device=scorer_scores.device, dtype=torch.bool).unsqueeze(0)
    use_prior = config.variant != ABLATION_NO_VARIANCE_PRIOR
    absolute_fusion = config.variant != ABLATION_RELATIVE_FUSION
    boundary_aggregation = config.variant != ABLATION_ROW_MEAN
    comparative_only = config.variant == ABLATION_COMPARATIVE_ONLY
    class_name_only = config.variant == ABLATION_CLASS_NAME_ONLY
    max_abs_prebound = 0.0
    max_abs_evidence = 0.0

    step = max(1, min(queries, int(4e7 // max(width * width, 1))))
    for start in range(0, queries, step):
        stop = min(queries, start + step)
        chunk = stop - start
        candidates = shortlist[start:stop]
        first = candidates.unsqueeze(2).expand(chunk, width, width)
        second = candidates.unsqueeze(1).expand(chunk, width, width)
        flat_pairs = (first * classes + second).reshape(chunk, width * width)
        if query_projections is None:
            primary_bank = query_features[start:stop] @ primary_axes.T
            secondary_bank = query_features[start:stop] @ secondary_axes.T
        else:
            primary_bank = query_projections.comparative[start:stop]
            secondary_bank = query_projections.class_name[start:stop]
        primary_projection = primary_bank.gather(1, flat_pairs).view(
            chunk, width, width
        )
        secondary_projection = secondary_bank.gather(1, flat_pairs).view(
            chunk, width, width
        )
        primary, primary_reliability, primary_separation, primary_prebound = (
            _branch_evidence(
                primary_projection,
                structure.comparative_moments,
                first,
                second,
                use_prior,
            )
        )
        secondary, secondary_reliability, secondary_separation, secondary_prebound = (
            _branch_evidence(
                secondary_projection,
                structure.class_name_moments,
                first,
                second,
                use_prior,
            )
        )
        if comparative_only:
            evidence = primary
        elif class_name_only:
            evidence = secondary
        elif config.variant == ABLATION_NO_SUPPORT_CHECK:
            evidence = 0.5 * (primary + secondary)
        elif absolute_fusion:
            evidence = 0.5 * (primary + secondary)
        else:
            secondary_weight = torch.sigmoid(
                secondary_separation - primary_separation
            )
            evidence = torch.lerp(primary, secondary, secondary_weight)

        # Enforce the graph invariant explicitly instead of relying on
        # cancellation of separately evaluated floating-point expressions.
        evidence = 0.5 * (evidence - evidence.transpose(1, 2))
        evidence = evidence.masked_fill(diagonal, 0.0)
        if comparative_only:
            prebound = primary_prebound.abs()
        elif class_name_only:
            prebound = secondary_prebound.abs()
        else:
            prebound = torch.maximum(primary_prebound.abs(), secondary_prebound.abs())
        prebound = prebound.masked_fill(diagonal, 0.0)
        if evidence.numel():
            max_abs_evidence = max(max_abs_evidence, float(evidence.abs().max().item()))
            max_abs_prebound = max(max_abs_prebound, float(prebound.max().item()))

        candidate_is_base = is_base[candidates]
        allowed = ~(
            candidate_is_base.unsqueeze(2) & candidate_is_base.unsqueeze(1)
        ) & ~diagonal
        weighted = evidence * allowed.to(evidence.dtype)
        if boundary_aggregation:
            row = weighted.sum(2) / float(max(width - 1, 1))
            base_count = candidate_is_base.sum(1, keepdim=True)
            base_mean = (
                (row * candidate_is_base.to(row.dtype)).sum(1, keepdim=True)
                / base_count.clamp_min(1).to(row.dtype)
            )
            row = torch.where(candidate_is_base, base_mean, row)
        else:
            weights = allowed.to(evidence.dtype)
            row = weighted.sum(2) / weights.sum(2).clamp_min(1.0)
        correction[start:stop] = row

    corrected = anchor_offsets + float(config.eta) * correction
    prediction_columns = shortlist.gather(
        1, corrected.argmax(1, keepdim=True)
    ).squeeze(1)
    candidate_is_base = is_base[shortlist]
    base_min = correction.masked_fill(~candidate_is_base, float("inf")).min(1).values
    base_max = correction.masked_fill(~candidate_is_base, float("-inf")).max(1).values
    has_two_base = candidate_is_base.sum(1) >= 2
    base_range = torch.where(
        has_two_base, base_max - base_min, torch.zeros_like(base_min)
    )
    return FinalTIEBREAKOutput(
        shortlist=shortlist,
        anchor_offsets=anchor_offsets,
        correction=correction,
        corrected_scores=corrected,
        prediction_columns=prediction_columns,
        prediction_classes=class_ids[prediction_columns],
        max_abs_prebound=max_abs_prebound,
        max_abs_evidence=max_abs_evidence,
        max_abs_correction_sum=float(correction.sum(1).abs().max().item()),
        max_abs_base_correction_range=float(base_range.max().item()),
    )
