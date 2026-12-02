"""Frozen-protocol tests for the final failure-driven TIEBREAK round."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

from design_tiebreak import FAILURE2_VARIANTS, SPECS
from select_final_failure_tiebreak import CANDIDATES
from select_failure_driven_tiebreak import TIE_TOLERANCE


class FinalFailureExtensionTest(unittest.TestCase):
    def test_protocol_candidates_match_registered_order(self) -> None:
        protocol = json.loads(
            Path(__file__)
            .with_name("TIEBREAK_FINAL_FAILURE_PROTOCOL_20260814.json")
            .read_text()
        )
        self.assertEqual(
            protocol["challengers_in_simplicity_order"], list(FAILURE2_VARIANTS)
        )
        self.assertEqual(CANDIDATES[0], "support_selected_semantic_predictive_t")
        self.assertEqual(CANDIDATES[1:], FAILURE2_VARIANTS)
        self.assertEqual(len(FAILURE2_VARIANTS), 8)
        self.assertEqual(len(set(FAILURE2_VARIANTS)), 8)

    def test_no_candidate_exceeds_two_new_global_quantities(self) -> None:
        for variant in FAILURE2_VARIANTS:
            spec = SPECS[variant]
            active = sum(
                value is not None
                for value in (
                    spec.confidence_scale,
                    spec.rival_temperature,
                    spec.rival_mix,
                    spec.semantic_temperature,
                )
            )
            self.assertLessEqual(active, 2, variant)
            self.assertEqual(spec.predictive_weight, None, variant)
            self.assertEqual(spec.selection_margin, 0.0, variant)

    def test_frozen_natural_scale_values(self) -> None:
        for variant in FAILURE2_VARIANTS:
            spec = SPECS[variant]
            if spec.confidence_scale is not None:
                self.assertEqual(spec.confidence_scale, 1.0, variant)
            if spec.rival_temperature is not None:
                self.assertEqual(spec.rival_temperature, 1.0, variant)
            if spec.semantic_temperature is not None:
                self.assertEqual(spec.semantic_temperature, 1.0, variant)
            if spec.rival_mix is not None:
                self.assertEqual(spec.rival_mix, 0.5, variant)

    def test_base_guard_is_restricted_to_base_anchor_rows(self) -> None:
        spec = SPECS["failure2_base_anchor_guard"]
        self.assertEqual(spec.confidence_scope, "base_anchor")
        self.assertEqual(spec.aggregation, "row_mean")
        self.assertFalse(spec.support_reliability)

    def test_fresh_base_wins_use_the_predeclared_tolerance(self) -> None:
        self.assertEqual(TIE_TOLERANCE, 0.0001)


if __name__ == "__main__":
    unittest.main()
