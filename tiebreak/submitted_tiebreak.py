"""Public reference wrapper for the submitted TIEBREAK rule.

The experiment implementation retains named structural variants so that the
ablations remain reproducible.  Those names are not deployment options.  This
module fixes the promoted structure internally and exposes only the two public
operating quantities described in the paper: shortlist width ``K`` and
nonnegative correction strength ``eta``.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from design_tiebreak import (
    DesignConfig,
    DesignOutput,
    PairMoments,
    apply_design_tiebreak,
    design_axes,
    design_pair_moments,
)


SUBMITTED_EXPERIMENT_KEY = "failure2_semantic_soft"


@dataclass(frozen=True)
class TIEBREAKConfig:
    """Complete public operating configuration."""

    K: int
    eta: float

    def __post_init__(self) -> None:
        if isinstance(self.K, bool) or int(self.K) != self.K or int(self.K) < 2:
            raise ValueError("K must be an integer of at least two")
        if not math.isfinite(float(self.eta)) or float(self.eta) < 0.0:
            raise ValueError("eta must be finite and nonnegative")


@dataclass(frozen=True)
class TIEBREAKStructure:
    """Query-independent axes and legal support statistics."""

    comparative_axes: torch.Tensor
    comparative_moments: PairMoments
    class_name_axes: torch.Tensor
    class_name_moments: PairMoments


def build_tiebreak_structure(
    pair_embeddings: torch.Tensor,
    class_name_embeddings: torch.Tensor,
    class_features: list[torch.Tensor],
) -> TIEBREAKStructure:
    """Build the fixed dual-axis structure from legal labeled features."""

    comparative_axes = design_axes(
        pair_embeddings, class_name_embeddings, "antisymmetric"
    )
    class_name_axes = design_axes(
        pair_embeddings, class_name_embeddings, "class_name"
    )
    comparative_moments = design_pair_moments(
        comparative_axes, class_features, antisymmetric=True
    )
    class_name_moments = design_pair_moments(
        class_name_axes, class_features, antisymmetric=True
    )
    return TIEBREAKStructure(
        comparative_axes=comparative_axes,
        comparative_moments=comparative_moments,
        class_name_axes=class_name_axes,
        class_name_moments=class_name_moments,
    )


def apply_tiebreak(
    scorer_scores: torch.Tensor,
    query_features: torch.Tensor,
    class_ids: torch.Tensor,
    structure: TIEBREAKStructure,
    is_base: torch.Tensor,
    config: TIEBREAKConfig,
) -> DesignOutput:
    """Apply the submitted rule to an unchanged higher-is-better score row."""

    internal_config = DesignConfig(
        K=int(config.K),
        eta=float(config.eta),
        variant=SUBMITTED_EXPERIMENT_KEY,
    )
    return apply_design_tiebreak(
        scorer_scores,
        query_features,
        class_ids,
        structure.comparative_axes,
        structure.comparative_moments,
        is_base,
        internal_config,
        secondary_axes=structure.class_name_axes,
        secondary_moments=structure.class_name_moments,
    )
