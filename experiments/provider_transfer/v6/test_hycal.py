"""Numerical and protocol tests for the matched HyCal reconstruction."""
from __future__ import annotations

import unittest

import torch

from hycal import class_statistics, combine_scores, hycal_weight, squared_mahalanobis


class HyCalTests(unittest.TestCase):
    def test_low_rank_distance_matches_dense_inverse(self):
        generator = torch.Generator().manual_seed(91)
        features = torch.randn(7, 11, generator=generator)
        queries = torch.randn(13, 11, generator=generator)
        record = class_statistics(features)
        actual = squared_mahalanobis(queries, record, chunk_rows=4)

        centered = features - features.mean(0, keepdim=True)
        covariance = centered.T @ centered / (features.shape[0] - 1)
        regularized = (1.0 - 1e-4) * covariance + 1e-4 * torch.eye(features.shape[1])
        delta = queries - features.mean(0, keepdim=True)
        expected = ((delta @ torch.linalg.inv(regularized)) * delta).sum(1)
        self.assertLess(
            float(((actual - expected).abs() / expected.abs().clamp_min(1.0)).max()),
            1e-3,
        )

    def test_published_five_shot_weight_is_mahalanobis_only(self):
        counts = torch.tensor([5.0, 20.0, 500.0])
        self.assertTrue(torch.equal(hycal_weight(counts), torch.ones_like(counts)))
        edge = hycal_weight(torch.tensor([0.0, 1.0, 2.0]))
        self.assertTrue(torch.equal(edge, torch.tensor([0.0, 0.5, 1.0])))

    def test_higher_score_means_smaller_distance(self):
        features_a = torch.tensor([[1.0, 0.0], [0.9, 0.1], [1.1, -0.1], [1.0, 0.1], [0.9, 0.0]])
        features_b = torch.tensor([[0.0, 1.0], [0.1, 0.9], [-0.1, 1.1], [0.1, 1.0], [0.0, 0.9]])
        stats = [class_statistics(features_a), class_statistics(features_b)]
        query = torch.tensor([[1.0, 0.0]])
        distances = torch.stack([squared_mahalanobis(query, stat) for stat in stats], 1)
        text = torch.nn.functional.normalize(torch.tensor([[1.0, 0.1], [0.1, 1.0]]), dim=1)
        score = combine_scores(query, distances, stats, text)
        self.assertEqual(int(score.argmax(1).item()), 0)


if __name__ == "__main__":
    unittest.main()
