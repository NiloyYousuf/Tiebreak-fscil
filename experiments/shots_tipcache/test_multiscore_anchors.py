"""Formula tests for exact multi-scorer portability anchors."""
from __future__ import annotations

import unittest

import torch
import torch.nn.functional as F

from multiscore_anchors import (
    quadratic_logits,
    shared_lda_metric_from_classes,
    target_unit_prototypes,
    teen_prototypes_masked,
)
from run_exact_multiscore import (
    _event_counts,
    _event_matrix,
    _grouped_event_counts,
)


class MultiScoreAnchorTest(unittest.TestCase):
    def test_batched_failure_counts_match_scalar_reference(self) -> None:
        generator = torch.Generator().manual_seed(412)
        queries, groups = 137, 9
        changed = torch.rand(queries, generator=generator) > 0.6
        anchor_ok = torch.rand(queries, generator=generator) > 0.4
        method_ok = torch.rand(queries, generator=generator) > 0.5
        covered = torch.rand(queries, generator=generator) > 0.2
        index = torch.randint(groups, (queries,), generator=generator)
        events = _event_matrix(changed, anchor_ok, method_ok, covered)
        observed = _grouped_event_counts(index, groups, events)
        expected = [
            _event_counts(
                index == group, changed, anchor_ok, method_ok, covered
            )
            for group in range(groups)
        ]
        self.assertEqual(observed, expected)

    def test_teen_changes_only_novel_prototypes(self) -> None:
        prototypes = F.normalize(
            torch.tensor(
                [
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [0.8, 0.1, 0.5],
                    [0.1, 0.8, 0.5],
                ]
            ),
            dim=-1,
        )
        is_base = torch.tensor([True, True, False, False])
        observed = teen_prototypes_masked(prototypes, is_base)
        torch.testing.assert_close(observed[is_base], prototypes[is_base])
        self.assertFalse(torch.equal(observed[~is_base], prototypes[~is_base]))
        torch.testing.assert_close(
            observed.norm(dim=1), torch.ones(observed.shape[0]), atol=1e-6, rtol=1e-6
        )

    def test_shared_lda_metric_and_logits_are_finite(self) -> None:
        generator = torch.Generator().manual_seed(9)
        blocks = [
            F.normalize(torch.randn(12, 7, generator=generator), dim=-1)
            for _ in range(4)
        ]
        metric, diagnostics = shared_lda_metric_from_classes(blocks)
        torch.testing.assert_close(metric, metric.T, atol=1e-5, rtol=1e-5)
        self.assertTrue(bool(torch.isfinite(metric).all()))
        self.assertEqual(diagnostics["base_classes"], 4)
        means = torch.stack([F.normalize(block.mean(0), dim=0) for block in blocks])
        logits = quadratic_logits(torch.cat(blocks), means, metric)
        self.assertEqual(tuple(logits.shape), (48, 4))
        self.assertTrue(bool(torch.isfinite(logits).all()))

    def test_target_prototypes_do_not_read_future_classes(self) -> None:
        base = {
            0: torch.tensor([[1.0, 0.0], [0.8, 0.2]]),
            1: torch.tensor([[0.0, 1.0], [0.2, 0.8]]),
            # Deliberately impossible future-class contents; class 3 must not
            # be accessed when count=3.
            3: torch.full((2, 2), float("nan")),
        }
        support = {"support_by_class": {2: torch.tensor([[1.0, 1.0]])}}
        observed = target_unit_prototypes(base, support, count=3, num_base=2)
        self.assertEqual(tuple(observed.shape), (3, 2))
        self.assertTrue(bool(torch.isfinite(observed).all()))
        torch.testing.assert_close(observed.norm(dim=1), torch.ones(3))


if __name__ == "__main__":
    unittest.main()
