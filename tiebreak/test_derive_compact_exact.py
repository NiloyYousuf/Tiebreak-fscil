"""Decision-rule tests for the canonical compact-TIEBREAK selector."""
from __future__ import annotations

import unittest

import torch

from derive_compact_exact import (
    class_balanced_session_weights,
    select_exact_accuracy_strength,
    shortlist_accuracy,
)


class CompactSelectorTest(unittest.TestCase):
    def test_outside_shortlist_class_can_never_win(self) -> None:
        # Column 2 represents a tempting outside-anchor class, but it is absent
        # from the deployed shortlist and therefore cannot become the prediction.
        standardized = torch.tensor([[1.0, 0.9]])
        correction = torch.tensor([[-3.0, -3.0]])
        shortlist = torch.tensor([[0, 1]])
        target = torch.tensor([2])
        weights = torch.ones(1)
        self.assertEqual(
            shortlist_accuracy(
                standardized, correction, shortlist, target, weights, eta=1.0
            ),
            0.0,
        )

    def test_session_and_class_weights_are_balanced(self) -> None:
        labels = torch.tensor([0, 0, 1, 2, 3, 3, 3, 3])
        groups = torch.tensor([0, 0, 0, 1, 1, 1, 1, 1])
        weights = class_balanced_session_weights(labels, groups)
        self.assertAlmostEqual(float(weights[groups == 0].sum()), 0.5, places=6)
        self.assertAlmostEqual(float(weights[groups == 1].sum()), 0.5, places=6)
        self.assertAlmostEqual(float(weights[(groups == 0) & (labels == 0)].sum()), 0.25, places=6)
        self.assertAlmostEqual(float(weights[(groups == 0) & (labels == 1)].sum()), 0.25, places=6)
        self.assertAlmostEqual(float(weights[(groups == 1) & (labels == 2)].sum()), 0.25, places=6)
        self.assertAlmostEqual(float(weights[(groups == 1) & (labels == 3)].sum()), 0.25, places=6)

    def test_shortlist_accuracy_uses_double_precision_reduction(self) -> None:
        rows = 200_000
        standardized = torch.tensor([[1.0, 0.0]]).repeat(rows, 1)
        correction = torch.zeros_like(standardized)
        shortlist = torch.tensor([[0, 1]]).repeat(rows, 1)
        targets = torch.zeros(rows, dtype=torch.long)
        weights = torch.linspace(1e-8, 2e-8, rows, dtype=torch.float32)
        observed = shortlist_accuracy(
            standardized, correction, shortlist, targets, weights, eta=0.0
        )
        expected = float(weights.double().sum())
        self.assertEqual(observed, expected)

    def test_exact_selector_finds_an_open_unbounded_optimum(self) -> None:
        # Row 0 is correct through eta=0.5. Rows 1 and 2 become correct only
        # strictly after 0.5 because their truth is the later argmax column.
        anchor = torch.tensor([[1.0, 0.0]] * 3)
        correction = torch.tensor([[-2.0, 0.0], [0.0, 2.0], [0.0, 2.0]])
        shortlist = torch.tensor([[0, 1]] * 3)
        target = torch.tensor([0, 1, 1])
        labels = torch.tensor([0, 1, 2])
        groups = torch.tensor([0, 1, 2])
        result = select_exact_accuracy_strength(
            anchor,
            correction,
            shortlist,
            target,
            labels,
            groups,
            torch.ones_like(shortlist, dtype=torch.bool),
        )
        self.assertGreater(result["eta"], 0.5)
        self.assertAlmostEqual(result["accuracy"], 2.0 / 3.0, places=6)
        self.assertEqual(
            result["algorithm"],
            "exact deployment-stable affine interval sweep",
        )

    def test_exact_selector_respects_argmax_ties_at_an_endpoint(self) -> None:
        # The truth occupies column zero and therefore wins its eta=1 tie.
        anchor = torch.tensor([[1.0, 0.0]])
        correction = torch.tensor([[-1.0, 0.0]])
        shortlist = torch.tensor([[4, 8]])
        result = select_exact_accuracy_strength(
            anchor,
            correction,
            shortlist,
            torch.tensor([4]),
            torch.tensor([4]),
            torch.tensor([0]),
            torch.ones_like(shortlist, dtype=torch.bool),
        )
        self.assertEqual(result["eta"], 0.0)
        self.assertEqual(result["accuracy"], 1.0)

    def test_exact_selector_selects_a_float32_open_region(self) -> None:
        # The exact continuous lower endpoint rounds one float32 ULP too low.
        # The stable selector must choose an executable point inside the open
        # region rather than rely on that endpoint tie.
        anchor = torch.tensor([[-0.290804922580719, 0.9652506113052368]])
        correction = torch.tensor([[0.7178961038589478, -1.6059317588806152]])
        shortlist = torch.tensor([[0, 1]])
        result = select_exact_accuracy_strength(
            anchor,
            correction,
            shortlist,
            torch.tensor([0]),
            torch.tensor([0]),
            torch.tensor([0]),
            torch.ones_like(shortlist, dtype=torch.bool),
        )
        self.assertEqual(result["accuracy"], 1.0)
        self.assertEqual(result["eta"], float(torch.tensor(result["eta"]).item()))
        self.assertEqual(result["deployment_initial_mismatches"], 0)
        self.assertEqual(result["deployment_neighbor_steps"], 0)
        self.assertFalse(result["float_neighbor_rescue"])
        self.assertEqual(
            result["deployment_validation"], "exact per-row correctness vector"
        )

    def test_exact_selector_does_not_exploit_an_isolated_tie(self) -> None:
        # Both rows are correct only at eta=1 exactly.  Either open neighbor has
        # accuracy 1/2, so the stable rule excludes the measure-zero optimum
        # and chooses the explicit no-correction point by its smaller-eta tie.
        anchor = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        correction = torch.tensor([[-1.0, 0.0], [1.0, 0.0]])
        shortlist = torch.tensor([[0, 1], [0, 1]])
        result = select_exact_accuracy_strength(
            anchor,
            correction,
            shortlist,
            torch.tensor([0, 0]),
            torch.tensor([0, 1]),
            torch.tensor([0, 1]),
            torch.ones_like(shortlist, dtype=torch.bool),
        )
        self.assertEqual(result["eta"], 0.0)
        self.assertEqual(result["accuracy"], 0.5)
        self.assertEqual(
            result["selection_domain"],
            "eta=0 plus deployment-representable open affine regions",
        )


if __name__ == "__main__":
    unittest.main()
