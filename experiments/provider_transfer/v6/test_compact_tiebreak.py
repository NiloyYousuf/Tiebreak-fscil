"""Formula-level tests for the canonical two-quantity TIEBREAK implementation."""
from __future__ import annotations

import unittest

import torch
import torch.nn.functional as F

from compact_tiebreak import (
    CompactTIEBREAKConfig,
    antisymmetric_axes,
    apply_compact_tiebreak,
    pair_moments,
)


class CompactTIEBREAKTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(17)
        self.classes, self.dimension, self.queries = 6, 9, 13
        pair = F.normalize(
            torch.randn(self.classes, self.classes, self.dimension), dim=-1
        )
        self.axes = antisymmetric_axes(pair)
        self.class_features = [
            F.normalize(torch.randn(8 if index < 3 else 5, self.dimension), dim=-1)
            for index in range(self.classes)
        ]
        self.means, self.variances = pair_moments(self.axes, self.class_features)
        self.query = F.normalize(torch.randn(self.queries, self.dimension), dim=-1)
        self.anchor = torch.randn(self.queries, self.classes)
        self.ids = torch.arange(self.classes)
        self.is_base = self.ids < 3

    def test_vectorized_result_matches_direct_formula(self) -> None:
        config = CompactTIEBREAKConfig(K=5, eta=0.73)
        observed = apply_compact_tiebreak(
            self.anchor,
            self.query,
            self.ids,
            self.axes,
            self.means,
            self.variances,
            self.is_base,
            config,
        )
        expected = torch.zeros_like(observed.correction)
        for row in range(self.queries):
            for left in range(config.K):
                i = int(observed.shortlist[row, left])
                values = []
                for right in range(config.K):
                    j = int(observed.shortlist[row, right])
                    if i == j or (bool(self.is_base[i]) and bool(self.is_base[j])):
                        continue
                    y = self.query[row] @ self.axes[i, j]
                    mu_i = self.means[i, j]
                    mu_j = -self.means[j, i]
                    pooled = 0.5 * (self.variances[i, j] + self.variances[j, i])
                    values.append(
                        torch.tanh(
                            0.5
                            * (mu_i - mu_j)
                            * (y - 0.5 * (mu_i + mu_j))
                            / pooled
                        )
                    )
                expected[row, left] = torch.stack(values).mean() if values else 0
        torch.testing.assert_close(observed.correction, expected)
        torch.testing.assert_close(
            observed.corrected_scores,
            observed.standardized_anchor + config.eta * expected,
        )

    def test_base_only_session_is_exact_anchor(self) -> None:
        all_base = torch.ones(self.classes, dtype=torch.bool)
        observed = apply_compact_tiebreak(
            self.anchor,
            self.query,
            self.ids,
            self.axes,
            self.means,
            self.variances,
            all_base,
            CompactTIEBREAKConfig(K=4, eta=3.0),
        )
        self.assertTrue(torch.equal(observed.prediction_columns, self.anchor.argmax(1)))
        self.assertTrue(torch.equal(observed.correction, torch.zeros_like(observed.correction)))

    def test_only_two_operating_quantities_are_accepted(self) -> None:
        with self.assertRaises(TypeError):
            CompactTIEBREAKConfig(K=5, eta=1.0, gate=True)  # type: ignore[call-arg]
        with self.assertRaises(ValueError):
            CompactTIEBREAKConfig(K=1, eta=1.0)
        with self.assertRaises(ValueError):
            CompactTIEBREAKConfig(K=5, eta=-0.1)


if __name__ == "__main__":
    unittest.main()
