from __future__ import annotations

import json
import unittest
from pathlib import Path

from analyze_adaptive_upgrade import holm, summarize
from design_tiebreak import (
    ADAPTIVE_PREDICTIVE_WEIGHTS,
    ADAPTIVE_SELECTION_MARGINS,
    ADAPTIVE_VARIANTS,
    SPECS,
    adaptive_variant_key,
)
from select_adaptive_tiebreak import CANDIDATES, INCUMBENT, effective_parameters


class AdaptiveExtensionTest(unittest.TestCase):
    def test_grid_has_fourteen_unique_challengers(self):
        self.assertEqual(len(ADAPTIVE_VARIANTS), 14)
        self.assertEqual(len(set(ADAPTIVE_VARIANTS)), 14)
        self.assertNotIn(adaptive_variant_key(1.0, 0.0), ADAPTIVE_VARIANTS)
        self.assertIn(adaptive_variant_key(1.0, 0.0), SPECS)

    def test_candidate_order_prefers_incumbent_then_one_parameter(self):
        self.assertEqual(CANDIDATES[0], INCUMBENT)
        active = []
        for variant in CANDIDATES:
            weight, margin = effective_parameters(variant)
            active.append(int(weight != 1.0) + int(margin != 0.0))
        self.assertEqual(active, sorted(active))

    def test_protocol_grid_matches_registered_grid(self):
        path = Path(__file__).with_name("TIEBREAK_ADAPTIVE_EXTENSION_PROTOCOL_20260813.json")
        protocol = json.loads(path.read_text())
        grid = protocol["candidate_grid"]
        self.assertEqual(
            grid["predictive_weight_lambda"], list(ADAPTIVE_PREDICTIVE_WEIGHTS)
        )
        self.assertEqual(
            grid["semantic_switch_margin_delta"], list(ADAPTIVE_SELECTION_MARGINS)
        )
        self.assertEqual(grid["challengers"], len(ADAPTIVE_VARIANTS))

    def test_holm_harm_direction(self):
        harmful = summarize([-0.1] * 20)
        harmless = summarize([0.1] * 20)
        holm([harmful, harmless])
        self.assertTrue(harmful["holm_significant_negative"])
        self.assertFalse(harmless["holm_significant_negative"])


if __name__ == "__main__":
    unittest.main()
