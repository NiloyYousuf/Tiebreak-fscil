"""Formula and boundary tests for the released ULA inference rule."""
from __future__ import annotations

import math
import unittest

import torch

from ula_anchor import ula_adjust_logits, ula_ncm_scores


class ULAAnchorTest(unittest.TestCase):
    def test_matches_released_algorithm_one_formula(self) -> None:
        generator = torch.Generator().manual_seed(93)
        logits = torch.randn(23, 7, generator=generator) * 0.03
        is_base = torch.tensor([True, False, True, True, False, True, False])

        top = logits.topk(2, dim=1)
        first_value, second_value = top.values[:, 0], top.values[:, 1]
        first_index, second_index = top.indices[:, 0], top.indices[:, 1]
        margin = first_value - second_value
        h = (0.04 - margin).clamp_min(0.0) / 0.04
        probability = torch.softmax(logits[:, is_base] / 0.25, dim=1)
        entropy = -(probability * probability.clamp_min(1e-12).log()).sum(1)
        entropy = entropy / math.log(float(is_base.sum()) + 1e-12)
        weight = torch.sigmoid(8.0 * (entropy - 0.06))
        active = is_base[first_index] & ~is_base[second_index] & (margin < 0.04)
        expected = logits.clone()
        rows = active.nonzero(as_tuple=True)[0]
        delta = 0.4 * h[active] * weight[active]
        expected[rows, first_index[active]] -= delta
        expected[rows, second_index[active]] += delta

        observed = ula_adjust_logits(logits, is_base)
        torch.testing.assert_close(observed, expected, atol=1e-7, rtol=1e-7)

    def test_only_ambiguous_base_to_incremental_top_two_changes(self) -> None:
        is_base = torch.tensor([True, True, False, False])
        logits = torch.tensor(
            [
                [0.020, 0.000, 0.019, -0.2],
                [0.019, 0.000, 0.020, -0.2],
                [0.100, 0.000, 0.010, -0.2],
                [0.020, 0.019, 0.018, -0.2],
            ]
        )
        observed = ula_adjust_logits(logits, is_base)
        self.assertLess(float(observed[0, 0]), float(logits[0, 0]))
        self.assertGreater(float(observed[0, 2]), float(logits[0, 2]))
        torch.testing.assert_close(observed[1:], logits[1:])

    def test_all_base_session_is_identity(self) -> None:
        logits = torch.tensor([[0.3, 0.2, 0.1], [0.0, 0.4, 0.2]])
        observed = ula_adjust_logits(logits, torch.ones(3, dtype=torch.bool))
        torch.testing.assert_close(observed, logits)

    def test_temperature_scaled_ncm_is_finite(self) -> None:
        generator = torch.Generator().manual_seed(71)
        query = torch.randn(7, 5, generator=generator)
        prototypes = torch.randn(4, 5, generator=generator)
        output = ula_ncm_scores(
            query,
            prototypes,
            torch.tensor([True, True, False, False]),
        )
        self.assertEqual(tuple(output.shape), (7, 4))
        self.assertTrue(bool(torch.isfinite(output).all()))


if __name__ == "__main__":
    unittest.main()
