from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

from fdr_anchor import ASSET_SCHEMA, FDRScorer


class FDRScorerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.path = Path(self.directory.name) / "asset.pt"
        masks = (
            torch.tensor([[1, 1, 0, 0]], dtype=torch.bool),
            torch.tensor([[0, 0, 1, 1]], dtype=torch.bool),
            torch.tensor([[1, 1, 0, 0]], dtype=torch.bool),
        )
        payload = {
            "schema": ASSET_SCHEMA,
            "dataset": "cifar100",
            "num_classes": 3,
            "num_base": 2,
            "description_features": torch.tensor(
                [[1.0, 0.5, 0.0, 0.0], [0.0, 0.0, 1.0, 0.5], [1.0, 0.7, 0.0, 0.0]]
            ),
            "classes": [
                {
                    "class_id": 0,
                    "normalized_keywords": ["round"],
                    "keyword_masks": masks[0],
                },
                {
                    "class_id": 1,
                    "normalized_keywords": ["metal"],
                    "keyword_masks": masks[1],
                },
                {
                    "class_id": 2,
                    "normalized_keywords": ["round"],
                    "keyword_masks": masks[2],
                },
            ],
            "config": {
                "top_q": 2,
                "top_r": 1,
                "alpha": 0.5,
                "softmax_temperature": 4.0,
                "top_r_weighting": "released-source zero-fill then global softmax",
            },
            "description_source": "synthetic",
            "description_source_sha256": "0" * 64,
            "official_repository_commit": "4c50adc",
            "reconstruction_status": "matched_not_source_parity",
            "information_boundary": (
                "class names and pre-existing class-name-only descriptions; no target "
                "images, supports, queries, labels, or performance"
            ),
            "audit": {"all_classes_have_keywords": True},
        }
        torch.save(payload, self.path)
        self.scorer = FDRScorer(self.path, "cifar100", "cpu")

    def tearDown(self) -> None:
        self.directory.cleanup()

    def test_base_session_is_cosine_ncm(self) -> None:
        prototypes = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]])
        queries = torch.tensor([[0.8, 0.2, 0.1, 0.0], [0.0, 0.0, 0.9, 0.1]])
        scores = self.scorer.score(
            queries,
            torch.tensor([0, 1]),
            prototypes,
            torch.tensor([True, True]),
        )
        expected = F.normalize(queries, dim=-1) @ F.normalize(prototypes, dim=-1).T
        torch.testing.assert_close(scores, expected)

    def test_novel_recomposition_is_finite_and_changes_scores(self) -> None:
        prototypes = torch.tensor(
            [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 0.0]]
        )
        queries = torch.eye(4)[:3]
        scores = self.scorer.score(
            queries,
            torch.tensor([0, 1, 2]),
            prototypes,
            torch.tensor([True, True, False]),
        )
        baseline = F.normalize(queries, dim=-1) @ F.normalize(prototypes, dim=-1).T
        self.assertTrue(torch.isfinite(scores).all())
        self.assertFalse(torch.equal(scores[:, 2], baseline[:, 2]))


if __name__ == "__main__":
    unittest.main()
