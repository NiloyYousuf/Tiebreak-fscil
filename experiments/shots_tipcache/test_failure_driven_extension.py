"""Frozen-protocol tests for the failure-driven TIEBREAK extension."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

from design_tiebreak import FAILURE_VARIANTS, SPECS
from select_failure_driven_tiebreak import CANDIDATES, choose_best
from validate_failure_driven_base import normalized_fit_structure, structural_config


class FailureDrivenExtensionTest(unittest.TestCase):
    def test_protocol_candidates_match_registered_order(self) -> None:
        protocol = json.loads(
            Path(__file__)
            .with_name("TIEBREAK_FAILURE_DRIVEN_PROTOCOL_20260814.json")
            .read_text()
        )
        self.assertEqual(
            protocol["challengers_in_simplicity_order"], list(FAILURE_VARIANTS)
        )
        self.assertEqual(CANDIDATES[0], "support_selected_semantic_predictive_t")
        self.assertEqual(CANDIDATES[1:], FAILURE_VARIANTS)
        self.assertEqual(len(FAILURE_VARIANTS), 8)
        self.assertEqual(len(set(FAILURE_VARIANTS)), 8)

    def test_parameter_budget_is_never_exceeded(self) -> None:
        for variant in FAILURE_VARIANTS:
            spec = SPECS[variant]
            active = sum(
                value is not None
                for value in (spec.rival_temperature, spec.confidence_scale)
            )
            self.assertLessEqual(active, 2, variant)
            self.assertEqual(spec.predictive_weight, None, variant)
            self.assertEqual(spec.selection_margin, 0.0, variant)

    def test_legacy_incumbent_structure_normalizes_to_current_defaults(self) -> None:
        legacy = {
            "structure": {
                "statistic": "pooled_predictive_t",
                "axis": "antisymmetric",
                "pair_roles": "novel_touching",
                "secondary_axis": "class_name",
                "secondary_statistic": "pooled_predictive_t",
                "fusion": "support_separation",
                "predictive_weight": None,
                "selection_margin": 0.0,
            }
        }
        self.assertEqual(
            normalized_fit_structure(legacy),
            structural_config("support_selected_semantic_predictive_t"),
        )

    def test_selection_tie_prefers_simpler_priority(self) -> None:
        records = [
            {"variant": "later", "mean_accuracy": 0.81, "priority": 2},
            {"variant": "earlier", "mean_accuracy": 0.81005, "priority": 1},
        ]
        self.assertEqual(choose_best(records)["variant"], "earlier")


if __name__ == "__main__":
    unittest.main()
