from __future__ import annotations

import unittest

from analyze_tiebreak_simplification import holm, noninferiority, summarize


class SimplificationGateTest(unittest.TestCase):
    def test_positive_effect_is_not_labeled_harm(self):
        record = summarize([0.1] * 20)
        holm([record], "one_sided_negative_p", "holm_significant_negative")
        self.assertFalse(record["holm_significant_negative"])

    def test_consistent_negative_effect_is_labeled_harm(self):
        record = summarize([-0.1] * 20)
        holm([record], "one_sided_negative_p", "holm_significant_negative")
        self.assertTrue(record["holm_significant_negative"])

    def test_effect_inside_margin_is_noninferior(self):
        record = noninferiority([-0.04] * 20, 0.10)
        holm(
            [record],
            "one_sided_noninferiority_p",
            "holm_significant_noninferior",
        )
        self.assertTrue(record["holm_significant_noninferior"])

    def test_effect_outside_margin_is_not_noninferior(self):
        record = noninferiority([-0.11] * 20, 0.10)
        holm(
            [record],
            "one_sided_noninferiority_p",
            "holm_significant_noninferior",
        )
        self.assertFalse(record["holm_significant_noninferior"])


if __name__ == "__main__":
    unittest.main()
