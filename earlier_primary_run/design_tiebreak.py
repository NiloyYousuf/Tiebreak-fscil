"""Predeclared design controls around compact TIEBREAK.

These controls are analysis arms, not deployable knobs.  Every arm preserves
the compact public interface ``(K, eta)`` and changes exactly one stated
structural choice unless the arm is explicitly a distribution-family control.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F

from compact_tiebreak import STANDARDIZATION_FLOOR, VARIANCE_FLOOR


@dataclass(frozen=True)
class DesignSpec:
    key: str
    question: str
    statistic: str = "pooled_bounded"
    axis: str = "antisymmetric"
    pair_roles: str = "novel_touching"
    secondary_axis: str | None = None
    secondary_statistic: str | None = None
    fusion: str = "single"
    predictive_weight: float | None = None
    selection_margin: float = 0.0
    axis_selector: str = "effect_size"
    aggregation: str = "row_mean"
    rival_temperature: float | None = None
    confidence_scale: float | None = None
    confidence_scope: str = "all"
    rival_mix: float | None = None
    support_reliability: bool = False
    semantic_temperature: float | None = None


SPECS = {
    "canonical": DesignSpec(
        "canonical", "Is the submitted pooled, bounded antisymmetric rule effective?"
    ),
    "cosine": DesignSpec(
        "cosine",
        "Does predictive evidence beat a fairly re-scaled comparative cosine?",
        statistic="cosine",
    ),
    "heteroscedastic": DesignSpec(
        "heteroscedastic",
        "Does unequal-variance Gaussian evidence improve on pooled variance?",
        statistic="heteroscedastic_bounded",
    ),
    "heteroscedastic_raw": DesignSpec(
        "heteroscedastic_raw",
        "Does an unbounded unequal-variance likelihood ratio remain stable?",
        statistic="heteroscedastic_raw",
    ),
    "pooled_raw": DesignSpec(
        "pooled_raw",
        "Is bounding necessary when variance is pooled?",
        statistic="pooled_raw",
    ),
    "global_lda": DesignSpec(
        "global_lda",
        "Is one global pair-projection variance sufficient?",
        statistic="global_lda",
    ),
    "student_t": DesignSpec(
        "student_t",
        "Do separately estimated endpoint Student-t predictives fit better?",
        statistic="student_t",
    ),
    "pooled_predictive_t": DesignSpec(
        "pooled_predictive_t",
        "Does a common-variance finite-sample predictive improve calibration?",
        statistic="pooled_predictive_t",
    ),
    "unit_axis": DesignSpec(
        "unit_axis",
        "Is the result invariant to normalizing each comparative axis?",
        axis="antisymmetric_unit",
    ),
    "forward_axis": DesignSpec(
        "forward_axis",
        "Can the forward directed prompt replace antisymmetrization?",
        axis="forward",
    ),
    "reverse_axis": DesignSpec(
        "reverse_axis",
        "Can the sign-aligned reverse prompt replace antisymmetrization?",
        axis="reverse",
    ),
    "directed_mean_axis": DesignSpec(
        "directed_mean_axis",
        "Does the directed mean reproduce the antisymmetric decision?",
        axis="directed_mean",
    ),
    "class_name_axis": DesignSpec(
        "class_name_axis",
        "Are comparative descriptions more useful than class-name differences?",
        axis="class_name",
    ),
    "class_name_predictive_t": DesignSpec(
        "class_name_predictive_t",
        "Does finite-sample prediction improve class-name-difference evidence?",
        statistic="pooled_predictive_t",
        axis="class_name",
    ),
    "dual_semantic": DesignSpec(
        "dual_semantic",
        "Do comparative and class-name evidence provide complementary signal?",
        secondary_axis="class_name",
        secondary_statistic="pooled_bounded",
        fusion="equal_evidence_mean",
    ),
    "dual_semantic_predictive_t": DesignSpec(
        "dual_semantic_predictive_t",
        "Does finite-sample prediction improve fixed dual-semantic evidence?",
        statistic="pooled_predictive_t",
        secondary_axis="class_name",
        secondary_statistic="pooled_predictive_t",
        fusion="equal_evidence_mean",
    ),
    "support_selected_semantic": DesignSpec(
        "support_selected_semantic",
        "Can labelled endpoint separation select the more discriminative semantic axis?",
        secondary_axis="class_name",
        secondary_statistic="pooled_bounded",
        fusion="support_separation",
    ),
    "support_selected_semantic_predictive_t": DesignSpec(
        "support_selected_semantic_predictive_t",
        "Does finite-sample prediction improve support-selected semantic axes?",
        statistic="pooled_predictive_t",
        secondary_axis="class_name",
        secondary_statistic="pooled_predictive_t",
        fusion="support_separation",
    ),
    "all_pairs": DesignSpec(
        "all_pairs",
        "Does adding base-base pair correction help?",
        pair_roles="all",
    ),
}


# Frozen adaptive controls around the prospectively retained method.  They
# stay inside TIEBREAK's existing information boundary: both quantities affect
# only bounded pair evidence computed from labelled support.  The incumbent
# endpoint (predictive_weight=1, selection_margin=0) is represented by
# ``support_selected_semantic_predictive_t`` and is deliberately not aliased.
ADAPTIVE_PREDICTIVE_WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)
ADAPTIVE_SELECTION_MARGINS = (0.0, 0.25, 0.5)


def adaptive_variant_key(predictive_weight: float, selection_margin: float) -> str:
    weight = int(round(100 * float(predictive_weight)))
    margin = int(round(100 * float(selection_margin)))
    return f"adaptive_l{weight:03d}_d{margin:03d}"


ADAPTIVE_VARIANTS = []
for _predictive_weight in ADAPTIVE_PREDICTIVE_WEIGHTS:
    for _selection_margin in ADAPTIVE_SELECTION_MARGINS:
        _key = adaptive_variant_key(_predictive_weight, _selection_margin)
        SPECS[_key] = DesignSpec(
            _key,
            "Can base-only evidence mixing and a semantic-switch margin improve the retained rule?",
            statistic="pooled_bounded",
            secondary_axis="class_name",
            secondary_statistic="pooled_bounded",
            fusion="support_separation",
            predictive_weight=_predictive_weight,
            selection_margin=_selection_margin,
        )
        if not (_predictive_weight == 1.0 and _selection_margin == 0.0):
            ADAPTIVE_VARIANTS.append(_key)
ADAPTIVE_VARIANTS = tuple(ADAPTIVE_VARIANTS)


# Failure-driven controls around the retained predictive TIEBREAK.  The constants
# are global, scorer-independent choices frozen after inspecting only prior
# development evidence and the already-consumed episodes 1201--1206.  The
# candidates must still pass a fresh disjoint base gate before target support
# seeds may be materialized.
_FAILURE_BASE = {
    "statistic": "pooled_predictive_t",
    "secondary_axis": "class_name",
    "secondary_statistic": "pooled_predictive_t",
    "fusion": "support_separation",
}
SPECS.update(
    {
        "failure_common_degree": DesignSpec(
            "failure_common_degree",
            "Does zero-sum common-degree aggregation prevent early base-class overcorrection?",
            aggregation="common_degree",
            **_FAILURE_BASE,
        ),
        "failure_predictive_axis": DesignSpec(
            "failure_predictive_axis",
            "Does finite-support uncertainty improve semantic-axis selection?",
            axis_selector="predictive_effect_size",
            **_FAILURE_BASE,
        ),
        "failure_conf_s100": DesignSpec(
            "failure_conf_s100",
            "Does a smooth anchor-margin guard suppress confident harmful flips?",
            confidence_scale=1.0,
            **_FAILURE_BASE,
        ),
        "failure_rival_t100": DesignSpec(
            "failure_rival_t100",
            "Does focusing aggregation on plausible anchor rivals reduce pair dilution?",
            aggregation="rival_softmax",
            rival_temperature=1.0,
            **_FAILURE_BASE,
        ),
        "failure_common_predictive_axis": DesignSpec(
            "failure_common_predictive_axis",
            "Are zero-sum aggregation and uncertainty-aware axis selection complementary?",
            aggregation="common_degree",
            axis_selector="predictive_effect_size",
            **_FAILURE_BASE,
        ),
        "failure_conf_s100_common": DesignSpec(
            "failure_conf_s100_common",
            "Are confidence guarding and zero-sum aggregation complementary?",
            aggregation="common_degree",
            confidence_scale=1.0,
            **_FAILURE_BASE,
        ),
        "failure_conf_s100_predictive_axis": DesignSpec(
            "failure_conf_s100_predictive_axis",
            "Are confidence guarding and uncertainty-aware axis selection complementary?",
            axis_selector="predictive_effect_size",
            confidence_scale=1.0,
            **_FAILURE_BASE,
        ),
        "failure_conf_s100_rival_t100": DesignSpec(
            "failure_conf_s100_rival_t100",
            "Are confidence guarding and plausible-rival aggregation complementary?",
            aggregation="rival_softmax",
            rival_temperature=1.0,
            confidence_scale=1.0,
            **_FAILURE_BASE,
        ),
    }
)
FAILURE_VARIANTS = (
    "failure_common_degree",
    "failure_predictive_axis",
    "failure_conf_s100",
    "failure_rival_t100",
    "failure_common_predictive_axis",
    "failure_conf_s100_common",
    "failure_conf_s100_predictive_axis",
    "failure_conf_s100_rival_t100",
)


# Final failure-driven round.  These candidates address only the residual
# patterns left by the preceding fresh-base screen: broad confidence shrinkage
# suppresses useful novel-side corrections, full rival replacement is mildly
# unstable on CIFAR-100, and weak-support or near-tied semantic pairs remain
# equally influential.  No target seed has informed these definitions.
_FAILURE2_BASE = {
    "statistic": "pooled_predictive_t",
    "secondary_axis": "class_name",
    "secondary_statistic": "pooled_predictive_t",
    "fusion": "support_separation",
}
SPECS.update(
    {
        "failure2_base_anchor_guard": DesignSpec(
            "failure2_base_anchor_guard",
            "Can confidence shrinkage be restricted to base-anchor decisions where harms concentrate?",
            confidence_scale=1.0,
            confidence_scope="base_anchor",
            **_FAILURE2_BASE,
        ),
        "failure2_rival_mix50": DesignSpec(
            "failure2_rival_mix50",
            "Does partial rather than full plausible-rival weighting preserve cross-dataset stability?",
            aggregation="rival_mixture",
            rival_temperature=1.0,
            rival_mix=0.5,
            **_FAILURE2_BASE,
        ),
        "failure2_support_reliability": DesignSpec(
            "failure2_support_reliability",
            "Does support-separation reliability suppress noisy pair votes?",
            support_reliability=True,
            **_FAILURE2_BASE,
        ),
        "failure2_semantic_soft": DesignSpec(
            "failure2_semantic_soft",
            "Does soft support-conditioned semantic fusion avoid unstable hard axis switches?",
            fusion="support_softmax",
            semantic_temperature=1.0,
            **{k: v for k, v in _FAILURE2_BASE.items() if k != "fusion"},
        ),
        "failure2_base_guard_reliability": DesignSpec(
            "failure2_base_guard_reliability",
            "Are base-anchor guarding and support-reliability weighting complementary?",
            confidence_scale=1.0,
            confidence_scope="base_anchor",
            support_reliability=True,
            **_FAILURE2_BASE,
        ),
        "failure2_base_guard_semantic_soft": DesignSpec(
            "failure2_base_guard_semantic_soft",
            "Are base-anchor guarding and soft semantic fusion complementary?",
            fusion="support_softmax",
            semantic_temperature=1.0,
            confidence_scale=1.0,
            confidence_scope="base_anchor",
            **{k: v for k, v in _FAILURE2_BASE.items() if k != "fusion"},
        ),
        "failure2_rival_reliability": DesignSpec(
            "failure2_rival_reliability",
            "Does support reliability stabilize full plausible-rival weighting?",
            aggregation="rival_softmax",
            rival_temperature=1.0,
            support_reliability=True,
            **_FAILURE2_BASE,
        ),
        "failure2_semantic_soft_reliability": DesignSpec(
            "failure2_semantic_soft_reliability",
            "Are soft semantic fusion and support-reliability weighting complementary?",
            fusion="support_softmax",
            semantic_temperature=1.0,
            support_reliability=True,
            **{k: v for k, v in _FAILURE2_BASE.items() if k != "fusion"},
        ),
    }
)
# Leave-one-out arms for the component table.  Each removes exactly one
# component from the deployed rule while holding the rest fixed, so the table
# can report what a component contributes in the presence of the others rather
# than what it adds to a stripped-down precursor.
_FULL_RULE = {
    "secondary_axis": "class_name",
    "fusion": "support_softmax",
    "semantic_temperature": 1.0,
}
SPECS.update(
    {
        "loo_unbounded": DesignSpec(
            "loo_unbounded",
            "What does the tanh bound contribute inside the deployed rule?",
            statistic="pooled_predictive_t_raw",
            secondary_statistic="pooled_predictive_t_raw",
            **_FULL_RULE,
        ),
        "loo_unpooled": DesignSpec(
            "loo_unpooled",
            "What does pooling the endpoint variance contribute inside the deployed rule?",
            statistic="student_t",
            secondary_statistic="student_t",
            **_FULL_RULE,
        ),
    }
)

FAILURE2_VARIANTS = (
    "failure2_base_anchor_guard",
    "failure2_rival_mix50",
    "failure2_support_reliability",
    "failure2_semantic_soft",
    "failure2_base_guard_reliability",
    "failure2_base_guard_semantic_soft",
    "failure2_rival_reliability",
    "failure2_semantic_soft_reliability",
)


# Frozen component controls for the submitted rule.  Unlike the older design
# ladder above, each starts from the final guard-free soft-fusion predictive
# rule and changes exactly the named structural choice.  These arms are
# explanatory ablations only and cannot replace the frozen method.
_FINAL_COMPONENT_BASE = {
    "statistic": "pooled_predictive_t",
    "secondary_axis": "class_name",
    "secondary_statistic": "pooled_predictive_t",
    "fusion": "support_softmax",
    "semantic_temperature": 1.0,
}
SPECS.update(
    {
        "component_no_bound": DesignSpec(
            "component_no_bound",
            "Does the submitted rule need bounded posterior-predictive evidence?",
            statistic="pooled_predictive_t_raw",
            secondary_axis="class_name",
            secondary_statistic="pooled_predictive_t_raw",
            fusion="support_softmax",
            semantic_temperature=1.0,
        ),
        "component_separate_predictive": DesignSpec(
            "component_separate_predictive",
            "Does a shared residual variance help relative to separate endpoint predictives?",
            statistic="student_t",
            secondary_axis="class_name",
            secondary_statistic="student_t",
            fusion="support_softmax",
            semantic_temperature=1.0,
        ),
        "component_gaussian": DesignSpec(
            "component_gaussian",
            "Historical Gaussian control (also changes the variance estimator when endpoint counts differ).",
            statistic="pooled_bounded",
            secondary_axis="class_name",
            secondary_statistic="pooled_bounded",
            fusion="support_softmax",
            semantic_temperature=1.0,
        ),
        "component_plugin_gaussian": DesignSpec(
            "component_plugin_gaussian",
            "Does finite-support posterior prediction help beyond a matched plug-in Gaussian?",
            statistic="pooled_residual_gaussian",
            secondary_axis="class_name",
            secondary_statistic="pooled_residual_gaussian",
            fusion="support_softmax",
            semantic_temperature=1.0,
        ),
        "component_comparative_only": DesignSpec(
            "component_comparative_only",
            "Does the support-conditioned class-name branch add complementary evidence?",
            statistic="pooled_predictive_t",
        ),
        "component_class_name_only": DesignSpec(
            "component_class_name_only",
            "Does the comparative-description branch add evidence beyond class names?",
            statistic="pooled_predictive_t",
            axis="class_name",
        ),
        "component_equal_fusion": DesignSpec(
            "component_equal_fusion",
            "Does support-conditioned fusion help beyond an equal average of both axes?",
            statistic="pooled_predictive_t",
            secondary_axis="class_name",
            secondary_statistic="pooled_predictive_t",
            fusion="equal_evidence_mean",
        ),
        "component_forward_axis": DesignSpec(
            "component_forward_axis",
            "Does the antisymmetric comparative axis help beyond the forward prompt?",
            axis="forward",
            **_FINAL_COMPONENT_BASE,
        ),
        "component_reverse_axis": DesignSpec(
            "component_reverse_axis",
            "Does the antisymmetric comparative axis help beyond the aligned reverse prompt?",
            axis="reverse",
            **_FINAL_COMPONENT_BASE,
        ),
        "component_all_pairs": DesignSpec(
            "component_all_pairs",
            "Does restricting correction to novel-touching pairs protect the base geometry?",
            pair_roles="all",
            **_FINAL_COMPONENT_BASE,
        ),
    }
)
FINAL_COMPONENT_VARIANTS = (
    "component_no_bound",
    "component_separate_predictive",
    "component_plugin_gaussian",
    "component_comparative_only",
    "component_class_name_only",
    "component_equal_fusion",
    "component_forward_axis",
    "component_reverse_axis",
    "component_all_pairs",
)


@dataclass(frozen=True)
class DesignConfig:
    K: int
    eta: float
    variant: str

    def __post_init__(self) -> None:
        if self.variant not in SPECS:
            raise ValueError("unknown design variant %r" % self.variant)
        if isinstance(self.K, bool) or int(self.K) != self.K or int(self.K) < 2:
            raise ValueError("K must be an integer of at least two")
        if not math.isfinite(float(self.eta)) or float(self.eta) < 0:
            raise ValueError("eta must be finite and nonnegative")


@dataclass
class PairMoments:
    mean_first: torch.Tensor
    variance_first: torch.Tensor
    mean_second: torch.Tensor
    variance_second: torch.Tensor
    counts: torch.Tensor
    variance_floor_activations: int


@dataclass
class DesignOutput:
    shortlist: torch.Tensor
    standardized_anchor: torch.Tensor
    correction: torch.Tensor
    corrected_scores: torch.Tensor
    prediction_columns: torch.Tensor
    prediction_classes: torch.Tensor
    max_abs_prebound: float
    max_abs_evidence: float


def design_axes(
    pair_embeddings: torch.Tensor,
    class_name_embeddings: torch.Tensor,
    mode: str,
) -> torch.Tensor:
    if pair_embeddings.ndim != 3 or pair_embeddings.shape[0] != pair_embeddings.shape[1]:
        raise ValueError("pair embeddings must have shape [C,C,d]")
    classes, _, dimension = pair_embeddings.shape
    if class_name_embeddings.shape != (classes, dimension):
        raise ValueError("class-name tensor does not match the pair tensor")
    if mode in {"antisymmetric", "antisymmetric_unit"}:
        axes = pair_embeddings - pair_embeddings.transpose(0, 1)
    elif mode == "forward":
        axes = pair_embeddings.clone()
    elif mode == "reverse":
        axes = -pair_embeddings.transpose(0, 1)
    elif mode == "directed_mean":
        axes = 0.5 * (pair_embeddings - pair_embeddings.transpose(0, 1))
    elif mode == "class_name":
        axes = class_name_embeddings.unsqueeze(1) - class_name_embeddings.unsqueeze(0)
    else:
        raise ValueError("unknown axis mode %r" % mode)
    diagonal = torch.arange(classes, device=axes.device)
    axes[diagonal, diagonal] = 0
    if mode == "antisymmetric_unit":
        axes = F.normalize(axes, dim=-1)
        axes[diagonal, diagonal] = 0
    return axes


def design_pair_moments(
    axes: torch.Tensor,
    class_features: list[torch.Tensor],
    antisymmetric: bool,
) -> PairMoments:
    classes, _, dimension = axes.shape
    if len(class_features) != classes:
        raise ValueError("one feature block is required per seen class")
    mean_first = torch.empty(classes, classes, device=axes.device, dtype=axes.dtype)
    raw_first = torch.empty_like(mean_first)
    counts = torch.empty(classes, device=axes.device, dtype=torch.long)
    for first, features in enumerate(class_features):
        if features.ndim != 2 or not features.shape[0] or features.shape[1] != dimension:
            raise ValueError("invalid class-feature block")
        projections = features @ axes[first].T
        mean_first[first] = projections.mean(0)
        raw_first[first] = projections.var(0, unbiased=False)
        counts[first] = int(features.shape[0])
    if antisymmetric:
        mean_second = -mean_first.T
        raw_second = raw_first.T
    else:
        mean_second = torch.empty_like(mean_first)
        raw_second = torch.empty_like(mean_first)
        for second, features in enumerate(class_features):
            projections = features @ axes[:, second].T
            mean_second[:, second] = projections.mean(0)
            raw_second[:, second] = projections.var(0, unbiased=False)
    floor_activations = int((raw_first <= VARIANCE_FLOOR).sum().item()) + int(
        (raw_second <= VARIANCE_FLOOR).sum().item()
    )
    return PairMoments(
        mean_first=mean_first,
        variance_first=raw_first + VARIANCE_FLOOR,
        mean_second=mean_second,
        variance_second=raw_second + VARIANCE_FLOOR,
        counts=counts,
        variance_floor_activations=floor_activations,
    )


def _student_log_density(
    values: torch.Tensor,
    means: torch.Tensor,
    population_variance: torch.Tensor,
    counts: torch.Tensor,
) -> torch.Tensor:
    if bool((counts < 2).any()):
        raise ValueError("Student-t posterior predictive requires at least two shots")
    n = counts.to(values.dtype)
    degrees = n - 1.0
    raw_population = (population_variance - VARIANCE_FLOOR).clamp_min(0.0)
    sample_variance = raw_population * n / degrees + VARIANCE_FLOOR
    scale_squared = sample_variance * (1.0 + 1.0 / n)
    return (
        torch.lgamma(0.5 * (degrees + 1.0))
        - torch.lgamma(0.5 * degrees)
        - 0.5 * (torch.log(degrees * math.pi) + torch.log(scale_squared))
        - 0.5
        * (degrees + 1.0)
        * torch.log1p((values - means) ** 2 / (degrees * scale_squared))
    )


def _student_log_density_from_scale(
    values: torch.Tensor,
    means: torch.Tensor,
    scale_squared: torch.Tensor,
    degrees: torch.Tensor,
) -> torch.Tensor:
    """Student-t log density with tensor-valued scale and degrees of freedom."""

    return (
        torch.lgamma(0.5 * (degrees + 1.0))
        - torch.lgamma(0.5 * degrees)
        - 0.5 * (torch.log(degrees * math.pi) + torch.log(scale_squared))
        - 0.5
        * (degrees + 1.0)
        * torch.log1p((values - means) ** 2 / (degrees * scale_squared))
    )


def _pooled_predictive_log_ratio(
    projection: torch.Tensor,
    mean_first: torch.Tensor,
    variance_first: torch.Tensor,
    mean_second: torch.Tensor,
    variance_second: torch.Tensor,
    count_first: torch.Tensor,
    count_second: torch.Tensor,
) -> torch.Tensor:
    """Common-variance finite-sample posterior-predictive log ratio.

    The two endpoints share the pooled within-class sample variance and its
    residual degrees of freedom.  Their predictive scales differ only through
    mean-estimation uncertainty, ``1 + 1/n``.  When both endpoints contain one
    sample, the pooled posterior is undefined; that element falls back to the
    submitted equal-variance Gaussian log ratio.  This is a mathematical
    boundary rule, not a selected hyperparameter.
    """

    dtype = projection.dtype
    first_n = count_first.to(dtype)
    second_n = count_second.to(dtype)
    degrees = first_n + second_n - 2.0
    first_raw = (variance_first - VARIANCE_FLOOR).clamp_min(0.0)
    second_raw = (variance_second - VARIANCE_FLOOR).clamp_min(0.0)
    # ``population_variance`` uses denominator n, so n*v is the within-class
    # residual sum of squares.  Pool the unfloored residuals first, then add
    # the numerical floor exactly once.
    residual_sum = first_raw * first_n + second_raw * second_n
    safe_degrees = degrees.clamp_min(1.0)
    pooled_sample_variance = residual_sum / safe_degrees + VARIANCE_FLOOR
    first_scale_squared = pooled_sample_variance * (1.0 + 1.0 / first_n)
    second_scale_squared = pooled_sample_variance * (1.0 + 1.0 / second_n)
    predictive = _student_log_density_from_scale(
        projection, mean_first, first_scale_squared, safe_degrees
    ) - _student_log_density_from_scale(
        projection, mean_second, second_scale_squared, safe_degrees
    )
    gaussian_variance = 0.5 * (variance_first + variance_second)
    gaussian = (
        (mean_first - mean_second)
        * (projection - 0.5 * (mean_first + mean_second))
        / gaussian_variance
    )
    return torch.where(degrees >= 1.0, predictive, gaussian)


def _evidence(
    statistic: str,
    projection: torch.Tensor,
    mean_first: torch.Tensor,
    variance_first: torch.Tensor,
    mean_second: torch.Tensor,
    variance_second: torch.Tensor,
    count_first: torch.Tensor,
    count_second: torch.Tensor,
    global_variance: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if statistic == "cosine":
        return projection, projection
    if statistic.startswith("heteroscedastic"):
        log_ratio = (
            -0.5 * torch.log(variance_first / variance_second)
            - (projection - mean_first) ** 2 / (2.0 * variance_first)
            + (projection - mean_second) ** 2 / (2.0 * variance_second)
        )
        prebound = 0.5 * log_ratio
        return (
            prebound if statistic == "heteroscedastic_raw" else torch.tanh(prebound),
            prebound,
        )
    if statistic == "student_t":
        log_ratio = _student_log_density(
            projection, mean_first, variance_first, count_first
        ) - _student_log_density(
            projection, mean_second, variance_second, count_second
        )
        prebound = 0.5 * log_ratio
        return torch.tanh(prebound), prebound
    if statistic in {"pooled_predictive_t", "pooled_predictive_t_raw"}:
        log_ratio = _pooled_predictive_log_ratio(
            projection,
            mean_first,
            variance_first,
            mean_second,
            variance_second,
            count_first,
            count_second,
        )
        prebound = 0.5 * log_ratio
        return (
            prebound
            if statistic == "pooled_predictive_t_raw"
            else torch.tanh(prebound),
            prebound,
        )
    if statistic == "pooled_residual_gaussian":
        dtype = projection.dtype
        first_n = count_first.to(dtype)
        second_n = count_second.to(dtype)
        degrees = first_n + second_n - 2.0
        first_raw = (variance_first - VARIANCE_FLOOR).clamp_min(0.0)
        second_raw = (variance_second - VARIANCE_FLOOR).clamp_min(0.0)
        residual_sum = first_raw * first_n + second_raw * second_n
        pooled_residual = residual_sum / degrees.clamp_min(1.0) + VARIANCE_FLOOR
        fallback = 0.5 * (variance_first + variance_second)
        matched_variance = torch.where(degrees >= 1.0, pooled_residual, fallback)
        log_ratio = (
            (mean_first - mean_second)
            * (projection - 0.5 * (mean_first + mean_second))
            / matched_variance
        )
        prebound = 0.5 * log_ratio
        return torch.tanh(prebound), prebound
    pooled = (
        global_variance
        if statistic == "global_lda"
        else 0.5 * (variance_first + variance_second)
    )
    prebound = 0.5 * (
        (mean_first - mean_second)
        * (projection - 0.5 * (mean_first + mean_second))
        / pooled
    )
    if statistic == "pooled_raw":
        return prebound, prebound
    if statistic in {"pooled_bounded", "global_lda"}:
        return torch.tanh(prebound), prebound
    raise ValueError("unknown statistic %r" % statistic)


def _configured_evidence(
    spec: DesignSpec,
    statistic: str,
    projection: torch.Tensor,
    mean_first: torch.Tensor,
    variance_first: torch.Tensor,
    mean_second: torch.Tensor,
    variance_second: torch.Tensor,
    count_first: torch.Tensor,
    count_second: torch.Tensor,
    global_variance: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate one fixed statistic or a bounded Gaussian--predictive mix."""

    if spec.predictive_weight is None:
        return _evidence(
            statistic,
            projection,
            mean_first,
            variance_first,
            mean_second,
            variance_second,
            count_first,
            count_second,
            global_variance,
        )
    weight = float(spec.predictive_weight)
    if not 0.0 <= weight <= 1.0:
        raise ValueError("predictive weight must lie in [0,1]")
    gaussian, gaussian_prebound = _evidence(
        "pooled_bounded",
        projection,
        mean_first,
        variance_first,
        mean_second,
        variance_second,
        count_first,
        count_second,
        global_variance,
    )
    predictive, predictive_prebound = _evidence(
        "pooled_predictive_t",
        projection,
        mean_first,
        variance_first,
        mean_second,
        variance_second,
        count_first,
        count_second,
        global_variance,
    )
    evidence = torch.lerp(gaussian, predictive, weight)
    diagnostic = torch.maximum(gaussian_prebound.abs(), predictive_prebound.abs())
    return evidence, diagnostic


def _support_separation(
    moments: PairMoments,
    first: torch.Tensor,
    second: torch.Tensor,
    mode: str,
) -> torch.Tensor:
    """Support-only separation used to choose between semantic axes.

    ``effect_size`` is the retained rule. ``predictive_effect_size`` is its
    finite-support counterpart: it compares endpoint means in units of the
    average posterior-predictive variance and therefore discounts axes whose
    apparent separation is supported by an uncertain few-shot endpoint.
    """

    variance_first = moments.variance_first[first, second]
    variance_second = moments.variance_second[first, second]
    if mode == "effect_size":
        denominator_squared = 0.5 * (variance_first + variance_second)
    elif mode == "predictive_effect_size":
        count_first = moments.counts[first].to(variance_first.dtype)
        count_second = moments.counts[second].to(variance_second.dtype)
        denominator_squared = 0.5 * (
            variance_first * (1.0 + 1.0 / count_first)
            + variance_second * (1.0 + 1.0 / count_second)
        )
    elif mode == "welch_t":
        count_first = moments.counts[first].to(variance_first.dtype)
        count_second = moments.counts[second].to(variance_second.dtype)
        denominator_squared = (
            variance_first / count_first + variance_second / count_second
        )
    else:
        raise ValueError("unknown support-axis selector %r" % mode)
    return (
        moments.mean_first[first, second] - moments.mean_second[first, second]
    ).abs() / torch.sqrt(denominator_squared).clamp_min(VARIANCE_FLOOR)


def apply_design_tiebreak(
    anchor_scores: torch.Tensor,
    query_features: torch.Tensor,
    class_ids: torch.Tensor,
    axes: torch.Tensor,
    moments: PairMoments,
    is_base: torch.Tensor,
    config: DesignConfig,
    *,
    secondary_axes: torch.Tensor | None = None,
    secondary_moments: PairMoments | None = None,
) -> DesignOutput:
    spec = SPECS[config.variant]
    expects_secondary = spec.secondary_axis is not None
    if expects_secondary != (secondary_axes is not None):
        raise ValueError("secondary axes do not match the selected design arm")
    if expects_secondary != (secondary_moments is not None):
        raise ValueError("secondary moments do not match the selected design arm")
    if secondary_axes is not None and secondary_axes.shape != axes.shape:
        raise ValueError("primary and secondary axes must have identical shapes")
    if moments.counts.numel() != axes.shape[0]:
        raise ValueError("primary moment count does not match the class count")
    if secondary_moments is not None and not torch.equal(
        moments.counts, secondary_moments.counts
    ):
        raise ValueError("semantic branches must use identical labelled samples")
    queries, classes = anchor_scores.shape
    width = min(int(config.K), classes)
    top = anchor_scores.topk(width, dim=1)
    shortlist = top.indices
    standardized = (top.values - top.values.mean(1, keepdim=True)) / top.values.std(
        1, unbiased=False, keepdim=True
    ).clamp_min(STANDARDIZATION_FLOOR)
    correction = torch.zeros_like(standardized)
    flat_axes = axes.reshape(classes * classes, axes.shape[-1])
    flat_secondary_axes = (
        None
        if secondary_axes is None
        else secondary_axes.reshape(classes * classes, secondary_axes.shape[-1])
    )
    diagonal = torch.eye(width, device=anchor_scores.device, dtype=torch.bool).unsqueeze(0)
    off_diagonal = ~torch.eye(classes, device=anchor_scores.device, dtype=torch.bool)
    global_variance = 0.5 * (
        moments.variance_first[off_diagonal].mean()
        + moments.variance_second[off_diagonal].mean()
    )
    secondary_global_variance = (
        None
        if secondary_moments is None
        else 0.5
        * (
            secondary_moments.variance_first[off_diagonal].mean()
            + secondary_moments.variance_second[off_diagonal].mean()
        )
    )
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
        projection = (query_features[start:stop] @ flat_axes.T).gather(
            1, flat_pairs
        ).view(chunk, width, width)
        count_first = moments.counts[first]
        count_second = moments.counts[second]
        evidence, prebound = _configured_evidence(
            spec,
            spec.statistic,
            projection,
            moments.mean_first[first, second],
            moments.variance_first[first, second],
            moments.mean_second[first, second],
            moments.variance_second[first, second],
            count_first,
            count_second,
            global_variance,
        )
        pair_reliability = None
        if secondary_axes is not None and secondary_moments is not None:
            secondary_projection = (
                query_features[start:stop] @ flat_secondary_axes.T
            ).gather(1, flat_pairs).view(chunk, width, width)
            secondary_evidence, secondary_prebound = _configured_evidence(
                spec,
                spec.secondary_statistic or spec.statistic,
                secondary_projection,
                secondary_moments.mean_first[first, second],
                secondary_moments.variance_first[first, second],
                secondary_moments.mean_second[first, second],
                secondary_moments.variance_second[first, second],
                secondary_moments.counts[first],
                secondary_moments.counts[second],
                secondary_global_variance,
            )
            if spec.fusion == "equal_evidence_mean":
                evidence = 0.5 * (evidence + secondary_evidence)
                prebound_max = torch.maximum(
                    prebound.abs(), secondary_prebound.abs()
                )
            elif spec.fusion in {"support_separation", "support_softmax"}:
                primary_separation = _support_separation(
                    moments, first, second, spec.axis_selector
                )
                secondary_separation = _support_separation(
                    secondary_moments, first, second, spec.axis_selector
                )
                if spec.fusion == "support_separation":
                    if not math.isfinite(float(spec.selection_margin)) or float(
                        spec.selection_margin
                    ) < 0.0:
                        raise ValueError(
                            "selection margin must be finite and nonnegative"
                        )
                    use_secondary = secondary_separation > (
                        primary_separation + float(spec.selection_margin)
                    )
                    evidence = torch.where(
                        use_secondary, secondary_evidence, evidence
                    )
                    prebound_max = torch.where(
                        use_secondary, secondary_prebound.abs(), prebound.abs()
                    )
                    pair_reliability = torch.where(
                        use_secondary, secondary_separation, primary_separation
                    )
                else:
                    temperature = spec.semantic_temperature
                    if (
                        temperature is None
                        or not math.isfinite(float(temperature))
                        or float(temperature) <= 0.0
                    ):
                        raise ValueError(
                            "semantic-softmax temperature must be positive"
                        )
                    secondary_weight = torch.sigmoid(
                        (secondary_separation - primary_separation)
                        / float(temperature)
                    )
                    evidence = torch.lerp(
                        evidence, secondary_evidence, secondary_weight
                    )
                    prebound_max = torch.maximum(
                        prebound.abs(), secondary_prebound.abs()
                    )
                    pair_reliability = torch.lerp(
                        primary_separation,
                        secondary_separation,
                        secondary_weight,
                    )
            else:
                raise ValueError("unknown evidence-fusion rule %r" % spec.fusion)
        else:
            if spec.fusion != "single":
                raise ValueError("single-axis arm has a non-single fusion rule")
            prebound_max = prebound.abs()
        evidence = evidence.masked_fill(diagonal, 0.0)
        prebound_max = prebound_max.masked_fill(diagonal, 0.0)
        if evidence.numel():
            max_abs_evidence = max(max_abs_evidence, float(evidence.abs().max().item()))
            max_abs_prebound = max(max_abs_prebound, float(prebound_max.max().item()))
        if spec.pair_roles == "novel_touching":
            allowed = ~(is_base[first] & is_base[second]) & ~diagonal
        elif spec.pair_roles == "all":
            allowed = ~diagonal.expand(chunk, -1, -1)
        else:
            raise ValueError("unknown pair-role policy %r" % spec.pair_roles)
        reliability = None
        if spec.support_reliability:
            if pair_reliability is None:
                raise ValueError(
                    "support reliability requires support-conditioned semantic fusion"
                )
            reliability = pair_reliability / (1.0 + pair_reliability)
            reliability = reliability.masked_fill(~allowed, 0.0)
        if spec.aggregation == "row_mean":
            weights = allowed.to(evidence.dtype)
            if reliability is not None:
                weights = weights * reliability
            correction[start:stop] = (weights * evidence).sum(2) / weights.sum(
                2
            ).clamp_min(VARIANCE_FLOOR)
        elif spec.aggregation == "common_degree":
            # A shared denominator preserves the zero-sum property of an
            # antisymmetric pair-evidence graph.  Unlike the retained row
            # mean, it does not amplify a base candidate merely because only
            # a few novel rivals are currently present.
            weights = allowed.to(evidence.dtype)
            correction[start:stop] = (weights * evidence).sum(2) / float(
                max(width - 1, 1)
            )
        elif spec.aggregation in {"rival_softmax", "rival_mixture"}:
            temperature = spec.rival_temperature
            if (
                temperature is None
                or not math.isfinite(float(temperature))
                or float(temperature) <= 0.0
            ):
                raise ValueError("rival-softmax temperature must be positive")
            rival_logits = standardized[start:stop].unsqueeze(1).expand(
                chunk, width, width
            ) / float(temperature)
            has_rival = allowed.any(2, keepdim=True)
            masked_logits = rival_logits.masked_fill(~allowed, float("-inf"))
            masked_logits = torch.where(
                has_rival, masked_logits, torch.zeros_like(masked_logits)
            )
            rival_weights = torch.softmax(masked_logits, dim=2) * allowed.to(
                evidence.dtype
            )
            uniform_weights = allowed.to(evidence.dtype)
            if reliability is not None:
                rival_weights = rival_weights * reliability
                uniform_weights = uniform_weights * reliability
            rival_weights = rival_weights / rival_weights.sum(2, keepdim=True).clamp_min(
                VARIANCE_FLOOR
            )
            if spec.aggregation == "rival_softmax":
                weights = rival_weights
            else:
                mix = spec.rival_mix
                if (
                    mix is None
                    or not math.isfinite(float(mix))
                    or not 0.0 <= float(mix) <= 1.0
                ):
                    raise ValueError("rival-mixture weight must lie in [0,1]")
                uniform_weights = uniform_weights / uniform_weights.sum(
                    2, keepdim=True
                ).clamp_min(VARIANCE_FLOOR)
                weights = torch.lerp(
                    uniform_weights, rival_weights, float(mix)
                )
            correction[start:stop] = (weights * evidence).sum(2)
        else:
            raise ValueError("unknown pair-evidence aggregation %r" % spec.aggregation)
    if spec.confidence_scale is not None:
        scale = float(spec.confidence_scale)
        if not math.isfinite(scale) or scale <= 0.0:
            raise ValueError("confidence scale must be finite and positive")
        if standardized.shape[1] >= 2:
            top_two = standardized.topk(2, dim=1).values
            anchor_margin = top_two[:, 0] - top_two[:, 1]
            confidence_gate = scale / (scale + anchor_margin)
            if spec.confidence_scope == "base_anchor":
                anchor_is_base = is_base[shortlist[:, 0]]
                confidence_gate = torch.where(
                    anchor_is_base,
                    confidence_gate,
                    torch.ones_like(confidence_gate),
                )
            elif spec.confidence_scope != "all":
                raise ValueError(
                    "unknown confidence-gate scope %r" % spec.confidence_scope
                )
            correction = correction * confidence_gate.unsqueeze(1)
    corrected = standardized + float(config.eta) * correction
    prediction_columns = shortlist.gather(
        1, corrected.argmax(1, keepdim=True)
    ).squeeze(1)
    return DesignOutput(
        shortlist=shortlist,
        standardized_anchor=standardized,
        correction=correction,
        corrected_scores=corrected,
        prediction_columns=prediction_columns,
        prediction_classes=class_ids[prediction_columns],
        max_abs_prebound=max_abs_prebound,
        max_abs_evidence=max_abs_evidence,
    )
