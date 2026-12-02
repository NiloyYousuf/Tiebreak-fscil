"""Parity and interface tests for the public submitted-TIEBREAK wrapper."""
from __future__ import annotations

import unittest

import torch

from design_tiebreak import (
    DesignConfig,
    apply_design_tiebreak,
    design_axes,
    design_pair_moments,
)
from submitted_tiebreak import (
    SUBMITTED_EXPERIMENT_KEY,
    TIEBREAKConfig,
    apply_tiebreak,
    build_tiebreak_structure,
)


def _fixture(
    classes: int = 7,
    dimension: int = 11,
    queries: int = 29,
    shots: int = 5,
):
    generator = torch.Generator().manual_seed(20260816)
    pair = torch.randn(classes, classes, dimension, generator=generator)
    names = torch.randn(classes, dimension, generator=generator)
    features = [
        torch.randn(shots + (index % 2), dimension, generator=generator)
        for index in range(classes)
    ]
    query = torch.randn(queries, dimension, generator=generator)
    scores = torch.randn(queries, classes, generator=generator)
    class_ids = torch.arange(classes)
    is_base = class_ids < 4
    return pair, names, features, query, scores, class_ids, is_base


class SubmittedTIEBREAKParity(unittest.TestCase):
    def test_public_config_has_only_two_fields(self) -> None:
        self.assertEqual(tuple(TIEBREAKConfig.__dataclass_fields__), ("K", "eta"))
        with self.assertRaises(ValueError):
            TIEBREAKConfig(K=1, eta=1.0)
        with self.assertRaises(ValueError):
            TIEBREAKConfig(K=5, eta=-0.1)

    def test_structure_matches_promoted_experiment_path(self) -> None:
        pair, names, features, *_ = _fixture()
        structure = build_tiebreak_structure(pair, names, features)
        comparative = design_axes(pair, names, "antisymmetric")
        class_name = design_axes(pair, names, "class_name")
        self.assertTrue(torch.equal(structure.comparative_axes, comparative))
        self.assertTrue(torch.equal(structure.class_name_axes, class_name))

        expected_comparative = design_pair_moments(
            comparative, features, antisymmetric=True
        )
        expected_class_name = design_pair_moments(
            class_name, features, antisymmetric=True
        )
        for actual, expected in (
            (structure.comparative_moments, expected_comparative),
            (structure.class_name_moments, expected_class_name),
        ):
            self.assertTrue(torch.equal(actual.mean_first, expected.mean_first))
            self.assertTrue(torch.equal(actual.mean_second, expected.mean_second))
            self.assertTrue(
                torch.equal(actual.variance_first, expected.variance_first)
            )
            self.assertTrue(
                torch.equal(actual.variance_second, expected.variance_second)
            )
            self.assertTrue(torch.equal(actual.counts, expected.counts))

    def test_output_is_exactly_the_promoted_experiment_rule(self) -> None:
        pair, names, features, query, scores, class_ids, is_base = _fixture()
        structure = build_tiebreak_structure(pair, names, features)
        config = TIEBREAKConfig(K=5, eta=0.73)
        public = apply_tiebreak(
            scores, query, class_ids, structure, is_base, config
        )
        direct = apply_design_tiebreak(
            scores,
            query,
            class_ids,
            structure.comparative_axes,
            structure.comparative_moments,
            is_base,
            DesignConfig(
                K=config.K,
                eta=config.eta,
                variant=SUBMITTED_EXPERIMENT_KEY,
            ),
            secondary_axes=structure.class_name_axes,
            secondary_moments=structure.class_name_moments,
        )
        self.assertTrue(torch.equal(public.corrected_scores, direct.corrected_scores))
        self.assertTrue(torch.equal(public.correction, direct.correction))
        self.assertTrue(
            torch.equal(public.prediction_classes, direct.prediction_classes)
        )

    def test_session_zero_prediction_is_unchanged(self) -> None:
        pair, names, features, query, scores, class_ids, _ = _fixture()
        structure = build_tiebreak_structure(pair, names, features)
        all_base = torch.ones_like(class_ids, dtype=torch.bool)
        output = apply_tiebreak(
            scores,
            query,
            class_ids,
            structure,
            all_base,
            TIEBREAKConfig(K=5, eta=3.0),
        )
        expected = scores.topk(5, dim=1).indices[:, 0]
        self.assertTrue(torch.equal(output.prediction_columns, expected))
        self.assertTrue(torch.equal(output.correction, torch.zeros_like(output.correction)))


if __name__ == "__main__":
    unittest.main()
