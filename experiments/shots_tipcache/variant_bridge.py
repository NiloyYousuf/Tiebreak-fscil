"""Let the exact campaign harness evaluate a promoted design variant.

``canonical`` keeps the compact implementation on exactly the code path it
already used, so every existing campaign artifact reproduces byte for byte.
Any other name routes to the design implementation that carries the promoted
structure, so the campaign never re-implements a rule that already has tests.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from compact_tiebreak import (
    CompactTIEBREAKConfig,
    antisymmetric_axes,
    apply_compact_tiebreak,
    pair_moments,
)
from derive_design_multiscore import ANTISYMMETRIC_AXES
from design_tiebreak import (
    SPECS as DESIGN_SPECS,
    DesignConfig,
    apply_design_tiebreak,
    design_axes,
    design_pair_moments,
)
from final_tiebreak import (
    VARIANTS as FINAL_VARIANTS,
    FinalTIEBREAKConfig,
    apply_final_tiebreak,
    build_final_structure,
)

CANONICAL = "canonical"


def validate_variant(name: str) -> str:
    if name != CANONICAL and name not in DESIGN_SPECS and name not in FINAL_VARIANTS:
        raise ValueError(
            "unknown variant %r; expected %s or a member of %s"
            % (name, CANONICAL, tuple(DESIGN_SPECS) + tuple(FINAL_VARIANTS))
        )
    return name


def make_config(variant: str, K: int, eta: float):
    """Build the operating configuration the matching implementation expects."""

    validate_variant(variant)
    if variant == CANONICAL:
        return CompactTIEBREAKConfig(K=int(K), eta=float(eta))
    if variant in FINAL_VARIANTS:
        return FinalTIEBREAKConfig(K=int(K), eta=float(eta), variant=variant)
    return DesignConfig(K=int(K), eta=float(eta), variant=variant)


@dataclass(frozen=True)
class Structure:
    """Per-session structural quantities for one variant."""

    variant: str
    axes: torch.Tensor
    moments: object
    secondary_axes: torch.Tensor | None
    secondary_moments: object | None


def build_structure(
    variant: str,
    pair: torch.Tensor,
    class_features: list[torch.Tensor],
    text_names: torch.Tensor | None = None,
    is_base: torch.Tensor | None = None,
) -> Structure:
    """Compute axes and pair moments exactly as the owning implementation does."""

    validate_variant(variant)
    if variant == CANONICAL:
        axes = antisymmetric_axes(pair)
        return Structure(variant, axes, pair_moments(axes, class_features), None, None)

    if variant in FINAL_VARIANTS:
        if text_names is None or is_base is None:
            raise ValueError("final variants require class names and a base mask")
        repaired = build_final_structure(
            pair, text_names, class_features, is_base, variant=variant
        )
        return Structure(variant, repaired, None, None, None)

    spec = DESIGN_SPECS[variant]
    if text_names is None:
        raise ValueError("design variants require class-name embeddings")
    axes = design_axes(pair, text_names, spec.axis)
    moments = design_pair_moments(
        axes, class_features, antisymmetric=spec.axis in ANTISYMMETRIC_AXES
    )
    secondary_axes = None
    secondary_moments = None
    if spec.secondary_axis is not None:
        secondary_axes = design_axes(pair, text_names, spec.secondary_axis)
        secondary_moments = design_pair_moments(
            secondary_axes,
            class_features,
            antisymmetric=spec.secondary_axis in ANTISYMMETRIC_AXES,
        )
    return Structure(variant, axes, moments, secondary_axes, secondary_moments)


def apply_variant(
    structure: Structure,
    scores: torch.Tensor,
    query: torch.Tensor,
    ids: torch.Tensor,
    is_base: torch.Tensor,
    config,
    final_query_projections=None,
):
    """Apply the variant's correction and return its auditable output."""

    if structure.variant == CANONICAL:
        means, variances = structure.moments
        return apply_compact_tiebreak(
            scores, query, ids, structure.axes, means, variances, is_base, config
        )
    if structure.variant in FINAL_VARIANTS:
        return apply_final_tiebreak(
            scores,
            query,
            ids,
            structure.axes,
            is_base,
            config,
            query_projections=final_query_projections,
        )
    return apply_design_tiebreak(
        scores,
        query,
        ids,
        structure.axes,
        structure.moments,
        is_base,
        config,
        secondary_axes=structure.secondary_axes,
        secondary_moments=structure.secondary_moments,
    )
