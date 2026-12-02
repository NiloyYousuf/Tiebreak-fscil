"""Direction and multiplicity tests for the prospective TIEBREAK promotion gate."""
from __future__ import annotations

import unittest

from analyze_tiebreak_upgrade import (
    MAX_CONTEXT_HARM,
    MIN_MEAN_AVG_GAIN,
    holm,
    summarize,
)
from select_tiebreak_upgrade import MIN_MEAN_GAIN


class UpgradeStatisticsTest(unittest.TestCase):
    def test_base_and_target_gain_thresholds_use_their_declared_units(self) -> None:
        # Base-only validation accuracy is a fraction; target metrics are
        # emitted in percentage points by precise_metric().
        self.assertEqual(MIN_MEAN_GAIN, 0.0005)
        self.assertEqual(MIN_MEAN_AVG_GAIN, 0.05)
        self.assertEqual(MAX_CONTEXT_HARM, -0.25)

    def test_positive_effect_is_never_labeled_significant_harm(self) -> None:
        records = [summarize([0.1] * 20) for _ in range(9)]
        holm(records)
        self.assertTrue(all(record["one_sided_negative_p"] == 1.0 for record in records))
        self.assertFalse(any(record["holm_significant_negative"] for record in records))

    def test_consistent_negative_effect_is_holm_significant_harm(self) -> None:
        records = [summarize([-0.1] * 20) for _ in range(9)]
        holm(records)
        self.assertTrue(all(record["mean"] < 0.0 for record in records))
        self.assertTrue(all(record["holm_significant_negative"] for record in records))


if __name__ == "__main__":
    unittest.main()
