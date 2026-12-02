"""The bridge must not change canonical numerics anywhere the campaign uses it."""
from __future__ import annotations

import unittest

import torch

from compact_tiebreak import (
    CompactTIEBREAKConfig,
    antisymmetric_axes,
    apply_compact_tiebreak,
    pair_moments,
)
from design_tiebreak import DesignConfig, apply_design_tiebreak, design_axes, design_pair_moments
from variant_bridge import (
    CANONICAL,
    apply_variant,
    build_structure,
    make_config,
    validate_variant,
)

PROMOTED = "failure2_semantic_soft"


def _fixture(classes: int = 6, dimension: int = 8, queries: int = 24, shots: int = 5):
    generator = torch.Generator().manual_seed(20260814)
    pair = torch.randn(classes, classes, dimension, generator=generator)
    text_names = torch.randn(classes, dimension, generator=generator)
    class_features = [
        torch.randn(shots, dimension, generator=generator) for _ in range(classes)
    ]
    query = torch.randn(queries, dimension, generator=generator)
    scores = torch.randn(queries, classes, generator=generator)
    ids = torch.arange(classes)
    is_base = ids < classes // 2
    return pair, text_names, class_features, query, scores, ids, is_base


class BridgeParity(unittest.TestCase):
    def test_canonical_structure_matches_compact(self) -> None:
        pair, text_names, class_features, *_ = _fixture()
        structure = build_structure(
            CANONICAL, pair, class_features, text_names=text_names
        )
        axes = antisymmetric_axes(pair)
        means, variances = pair_moments(axes, class_features)
        self.assertTrue(torch.equal(structure.axes, axes))
        self.assertTrue(torch.equal(structure.moments[0], means))
        self.assertTrue(torch.equal(structure.moments[1], variances))
        self.assertIsNone(structure.secondary_axes)
        self.assertIsNone(structure.secondary_moments)

    def test_canonical_output_matches_compact_exactly(self) -> None:
        pair, text_names, class_features, query, scores, ids, is_base = _fixture()
        config = make_config(CANONICAL, 4, 0.75)
        self.assertIsInstance(config, CompactTIEBREAKConfig)
        structure = build_structure(
            CANONICAL, pair, class_features, text_names=text_names
        )
        bridged = apply_variant(structure, scores, query, ids, is_base, config)
        axes = antisymmetric_axes(pair)
        means, variances = pair_moments(axes, class_features)
        direct = apply_compact_tiebreak(
            scores,
            query,
            ids,
            axes,
            means,
            variances,
            is_base,
            CompactTIEBREAKConfig(K=4, eta=0.75),
        )
        self.assertTrue(torch.equal(bridged.corrected_scores, direct.corrected_scores))
        self.assertTrue(torch.equal(bridged.correction, direct.correction))
        self.assertTrue(
            torch.equal(bridged.prediction_classes, direct.prediction_classes)
        )

    def test_promoted_output_matches_design_exactly(self) -> None:
        pair, text_names, class_features, query, scores, ids, is_base = _fixture()
        config = make_config(PROMOTED, 4, 0.75)
        self.assertIsInstance(config, DesignConfig)
        structure = build_structure(
            PROMOTED, pair, class_features, text_names=text_names
        )
        bridged = apply_variant(structure, scores, query, ids, is_base, config)

        from derive_design_multiscore import ANTISYMMETRIC_AXES
        from design_tiebreak import SPECS

        spec = SPECS[PROMOTED]
        axes = design_axes(pair, text_names, spec.axis)
        moments = design_pair_moments(
            axes, class_features, antisymmetric=spec.axis in ANTISYMMETRIC_AXES
        )
        secondary_axes = design_axes(pair, text_names, spec.secondary_axis)
        secondary_moments = design_pair_moments(
            secondary_axes,
            class_features,
            antisymmetric=spec.secondary_axis in ANTISYMMETRIC_AXES,
        )
        direct = apply_design_tiebreak(
            scores,
            query,
            ids,
            axes,
            moments,
            is_base,
            DesignConfig(K=4, eta=0.75, variant=PROMOTED),
            secondary_axes=secondary_axes,
            secondary_moments=secondary_moments,
        )
        self.assertTrue(torch.equal(bridged.corrected_scores, direct.corrected_scores))
        self.assertTrue(
            torch.equal(bridged.prediction_classes, direct.prediction_classes)
        )

    def test_promoted_differs_from_canonical(self) -> None:
        """Guards against a silent fall-through to the canonical path."""

        pair, text_names, class_features, query, scores, ids, is_base = _fixture()
        outputs = {}
        for variant in (CANONICAL, PROMOTED):
            structure = build_structure(
                variant, pair, class_features, text_names=text_names
            )
            outputs[variant] = apply_variant(
                structure, scores, query, ids, is_base, make_config(variant, 4, 0.75)
            )
        self.assertFalse(
            torch.equal(
                outputs[CANONICAL].corrected_scores,
                outputs[PROMOTED].corrected_scores,
            )
        )

    def test_zero_eta_scores_reduce_to_standardized_anchor(self) -> None:
        """The derivation applies eta=0 to harvest corrections, so the tensor is
        non-zero by design; what must vanish is its contribution to the score."""

        pair, text_names, class_features, query, scores, ids, is_base = _fixture()
        for variant in (CANONICAL, PROMOTED):
            structure = build_structure(
                variant, pair, class_features, text_names=text_names
            )
            output = apply_variant(
                structure, scores, query, ids, is_base, make_config(variant, 4, 0.0)
            )
            self.assertTrue(
                torch.equal(output.corrected_scores, output.standardized_anchor),
                msg="%s: eta=0 must leave the standardized anchor untouched" % variant,
            )
            self.assertTrue(
                bool(output.correction.abs().sum() > 0),
                msg="%s: eta=0 must still expose corrections to derive eta" % variant,
            )

    def test_unknown_variant_rejected(self) -> None:
        with self.assertRaises(ValueError):
            validate_variant("not_a_variant")
        with self.assertRaises(ValueError):
            make_config("not_a_variant", 4, 0.5)

    def test_design_variant_requires_class_names(self) -> None:
        pair, _, class_features, *_ = _fixture()
        with self.assertRaises(ValueError):
            build_structure(PROMOTED, pair, class_features, text_names=None)

if __name__ == "__main__":
    unittest.main()
