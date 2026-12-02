"""Invariant and finite-support tests for the final-facing TIEBREAK repair."""
from __future__ import annotations

import unittest

import torch

from final_tiebreak import (
    ABLATION_QUERY_ZSCORE,
    REPAIRED,
    FinalTIEBREAKConfig,
    apply_final_tiebreak,
    build_final_query_projections,
    build_final_structure,
)


def _fixture():
    generator = torch.Generator().manual_seed(20260825)
    classes, dimension = 8, 13
    pair = torch.randn(classes, classes, dimension, generator=generator)
    names = torch.randn(classes, dimension, generator=generator)
    is_base = torch.arange(classes) < 4
    features = [
        torch.randn(11 + index, dimension, generator=generator)
        if bool(is_base[index])
        else torch.randn(1, dimension, generator=generator)
        for index in range(classes)
    ]
    query = torch.randn(31, dimension, generator=generator)
    scores = torch.randn(31, classes, generator=generator)
    ids = torch.arange(classes)
    return pair, names, features, is_base, query, scores, ids


class FinalTIEBREAKTests(unittest.TestCase):
    def test_shared_full_bank_projection_is_bit_exact(self) -> None:
        pair, names, features, is_base, query, scores, ids = _fixture()
        structure = build_final_structure(pair, names, features, is_base)
        config = FinalTIEBREAKConfig(K=7, eta=0.9)
        direct = apply_final_tiebreak(
            scores, query, ids, structure, is_base, config
        )
        shared = apply_final_tiebreak(
            scores,
            query,
            ids,
            structure,
            is_base,
            config,
            query_projections=build_final_query_projections(query, structure),
        )
        for field in (
            "shortlist",
            "anchor_offsets",
            "correction",
            "corrected_scores",
            "prediction_columns",
            "prediction_classes",
        ):
            self.assertTrue(torch.equal(getattr(direct, field), getattr(shared, field)))
        self.assertEqual(direct.max_abs_prebound, shared.max_abs_prebound)
        self.assertEqual(direct.max_abs_evidence, shared.max_abs_evidence)
        self.assertEqual(direct.max_abs_correction_sum, shared.max_abs_correction_sum)
        self.assertEqual(
            direct.max_abs_base_correction_range,
            shared.max_abs_base_correction_range,
        )

    def test_public_configuration_validation(self) -> None:
        self.assertEqual(
            tuple(FinalTIEBREAKConfig.__dataclass_fields__), ("K", "eta", "variant")
        )
        with self.assertRaises(ValueError):
            FinalTIEBREAKConfig(K=1, eta=0.5)
        with self.assertRaises(ValueError):
            FinalTIEBREAKConfig(K=5, eta=-0.1)
        with self.assertRaises(ValueError):
            FinalTIEBREAKConfig(K=5, eta=0.1, variant="unknown")

    def test_one_shot_pairs_have_a_data_scaled_variance_prior(self) -> None:
        pair, names, features, is_base, *_ = _fixture()
        structure = build_final_structure(pair, names, features, is_base)
        novel = (~is_base).nonzero(as_tuple=True)[0]
        block = structure.comparative_moments.prior_variance[novel][:, novel]
        off = ~torch.eye(novel.numel(), dtype=torch.bool)
        self.assertTrue(torch.isfinite(block[off]).all())
        self.assertTrue((block[off] > 1e-10).all())
        self.assertGreater(
            structure.comparative_moments.prior_base_degrees, 0
        )

    def test_repaired_rule_is_finite_bounded_and_zero_sum(self) -> None:
        pair, names, features, is_base, query, scores, ids = _fixture()
        structure = build_final_structure(pair, names, features, is_base)
        output = apply_final_tiebreak(
            scores,
            query,
            ids,
            structure,
            is_base,
            FinalTIEBREAKConfig(K=8, eta=0.7),
        )
        self.assertTrue(torch.isfinite(output.corrected_scores).all())
        self.assertLessEqual(float(output.correction.abs().max()), 1.0 + 1e-6)
        self.assertLessEqual(output.max_abs_evidence, 1.0 + 1e-6)
        self.assertLessEqual(output.max_abs_correction_sum, 2e-6)

    def test_all_shortlisted_base_differences_are_exactly_preserved(self) -> None:
        pair, names, features, is_base, query, scores, ids = _fixture()
        structure = build_final_structure(pair, names, features, is_base)
        eta = 2.3
        output = apply_final_tiebreak(
            scores,
            query,
            ids,
            structure,
            is_base,
            FinalTIEBREAKConfig(K=8, eta=eta),
        )
        base = is_base[output.shortlist]
        for row in range(scores.shape[0]):
            base_correction = output.correction[row, base[row]]
            self.assertGreaterEqual(base_correction.numel(), 2)
            self.assertTrue(
                torch.equal(
                    base_correction,
                    base_correction[:1].expand_as(base_correction),
                )
            )
            repaired_difference = (
                output.corrected_scores[row, base[row]][:, None]
                - output.corrected_scores[row, base[row]][None, :]
            )
            anchor_difference = (
                output.anchor_offsets[row, base[row]][:, None]
                - output.anchor_offsets[row, base[row]][None, :]
            )
            self.assertTrue(
                torch.allclose(
                    repaired_difference, anchor_difference, atol=2e-7, rtol=2e-7
                )
            )
        self.assertEqual(output.max_abs_base_correction_range, 0.0)

    def test_session_zero_is_identical_to_the_anchor(self) -> None:
        pair, names, features, _, query, scores, ids = _fixture()
        all_base = torch.ones(ids.numel(), dtype=torch.bool)
        structure = build_final_structure(pair, names, features, all_base)
        output = apply_final_tiebreak(
            scores,
            query,
            ids,
            structure,
            all_base,
            FinalTIEBREAKConfig(K=6, eta=100.0),
        )
        self.assertTrue(torch.equal(output.correction, torch.zeros_like(output.correction)))
        self.assertTrue(
            torch.equal(output.prediction_columns, scores.argmax(1))
        )

    def test_exact_ties_preserve_full_anchor_argmax(self) -> None:
        pair, names, features, is_base, query, _, ids = _fixture()
        structure = build_final_structure(pair, names, features, is_base)
        scores = torch.full((3, ids.numel()), -4.0)
        scores[0, [2, 5]] = 7.0
        scores[1] = 3.0
        scores[2, [1, 3, 6]] = 2.0
        output = apply_final_tiebreak(
            scores,
            query[:3],
            ids,
            structure,
            is_base,
            FinalTIEBREAKConfig(K=2, eta=0.0),
        )
        expected = scores.argmax(1)
        self.assertTrue(torch.equal(output.shortlist[:, 0], expected))
        self.assertTrue(torch.equal(output.prediction_columns, expected))

        all_base = torch.ones_like(is_base)
        all_base_structure = build_final_structure(
            pair, names, features, all_base
        )
        session_zero = apply_final_tiebreak(
            scores,
            query[:3],
            ids,
            all_base_structure,
            all_base,
            FinalTIEBREAKConfig(K=2, eta=100.0),
        )
        self.assertTrue(
            torch.equal(
                session_zero.correction,
                torch.zeros_like(session_zero.correction),
            )
        )
        self.assertTrue(torch.equal(session_zero.prediction_columns, expected))

    def test_raw_score_margins_are_not_collapsed_at_k_two(self) -> None:
        pair, names, features, is_base, query, _, ids = _fixture()
        structure = build_final_structure(pair, names, features, is_base)
        scores = torch.full((2, ids.numel()), -200.0)
        scores[0, 0], scores[0, 4] = 0.0001, 0.0
        scores[1, 0], scores[1, 4] = 100.0, 0.0
        repaired = apply_final_tiebreak(
            scores,
            query[:2],
            ids,
            structure,
            is_base,
            FinalTIEBREAKConfig(K=2, eta=0.0),
        )
        zscore = apply_final_tiebreak(
            scores,
            query[:2],
            ids,
            structure,
            is_base,
            FinalTIEBREAKConfig(K=2, eta=0.0, variant=ABLATION_QUERY_ZSCORE),
        )
        repaired_gap = repaired.anchor_offsets[:, 0] - repaired.anchor_offsets[:, 1]
        zscore_gap = zscore.anchor_offsets[:, 0] - zscore.anchor_offsets[:, 1]
        self.assertAlmostEqual(float(repaired_gap[0]), 0.0001, places=6)
        self.assertAlmostEqual(float(repaired_gap[1]), 100.0, places=5)
        self.assertAlmostEqual(float(zscore_gap[0]), 2.0, places=5)
        self.assertAlmostEqual(float(zscore_gap[1]), 2.0, places=5)

    def test_semantic_axis_rescaling_does_not_change_the_rule(self) -> None:
        pair, names, features, is_base, query, scores, ids = _fixture()
        first = build_final_structure(pair, names, features, is_base)
        second = build_final_structure(3.0 * pair, 3.0 * names, features, is_base)
        config = FinalTIEBREAKConfig(K=7, eta=0.9, variant=REPAIRED)
        output_a = apply_final_tiebreak(
            scores, query, ids, first, is_base, config
        )
        output_b = apply_final_tiebreak(
            scores, query, ids, second, is_base, config
        )
        self.assertTrue(
            torch.allclose(output_a.correction, output_b.correction, atol=2e-5, rtol=2e-5)
        )
        self.assertTrue(
            torch.equal(output_a.prediction_classes, output_b.prediction_classes)
        )


if __name__ == "__main__":
    unittest.main()
