"""Matched, query-local reconstruction of the CVPR 2026 HyCal scorer.

The paper specifies frozen CLIP ViT-B/16 features, image--text summation,
class means, class-specific regularized covariance matrices, and a dynamic
cosine/Mahalanobis mixture.  It does not release code and prints a positive
Mahalanobis *distance* inside an ``argmax``.  We implement the only
higher-is-better interpretation consistent with that decision rule: query-wise
``1 - minmax(distance)``.  For the published five-shot configuration
``(alpha, beta) = (1, 0)``, every class in our matched protocol has more than
one labelled example and the limiting Mahalanobis weight is exactly one.
Consequently, the unspecified affine distance normalization cannot affect
HyCal's prediction or TIEBREAK's row-standardized correction.

All statistics use labelled support rows only.  Target query labels are used
solely to select the benchmark's already-seen query rows, never to construct a
prototype, covariance, hyperparameter, or score.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import torch
import torch.nn.functional as F


HYCAL_ALPHA = 1.0
HYCAL_BETA = 0.0
HYCAL_LAMBDA = 1e-4
HYCAL_GAMMA = 1.0
HYCAL_SCORE_CONVENTION = "1 - per-query minmax positive Mahalanobis distance"


@dataclass(frozen=True)
class HyCalClassStatistics:
    """Low-rank representation of one regularized class covariance."""

    mean: torch.Tensor
    basis: torch.Tensor
    precision_adjustment: torch.Tensor
    count: int
    ridge_precision: float


def hycal_weight(
    counts: torch.Tensor,
    alpha: float = HYCAL_ALPHA,
    beta: float = HYCAL_BETA,
) -> torch.Tensor:
    """Evaluate HyCal's logistic weight, including its published beta=0 limit."""

    values = counts.float() - float(alpha)
    if float(beta) == 0.0:
        # Right-sided beta -> 0 limit of sigmoid((K_c - alpha) / beta).
        return torch.where(
            values > 0,
            torch.ones_like(values),
            torch.where(values < 0, torch.zeros_like(values), 0.5 * torch.ones_like(values)),
        )
    if float(beta) < 0.0:
        raise ValueError("HyCal beta must be nonnegative")
    return torch.sigmoid(values / float(beta))


def class_statistics(
    features: torch.Tensor,
    covariance_lambda: float = HYCAL_LAMBDA,
    covariance_gamma: float = HYCAL_GAMMA,
) -> HyCalClassStatistics:
    """Build an exact low-rank form of ``((1-lambda) cov + lambda gamma I)^-1``."""

    if features.ndim != 2 or features.shape[0] < 1:
        raise ValueError("HyCal class features must be a non-empty matrix")
    if not 0.0 <= float(covariance_lambda) <= 1.0:
        raise ValueError("HyCal lambda must lie in [0, 1]")
    ridge = float(covariance_lambda) * float(covariance_gamma)
    if ridge <= 0.0:
        raise ValueError("HyCal regularized covariance must have a positive ridge")

    values = features.float()
    mean = values.mean(0)
    centered = values - mean.unsqueeze(0)
    if values.shape[0] == 1:
        basis = values.new_empty((0, values.shape[1]))
        adjustment = values.new_empty((0,))
    else:
        # cov = V diag(s^2/(n-1)) V^T.  The orthogonal complement has
        # precision 1/ridge; rows of Vh supply the only required correction.
        _, singular, basis = torch.linalg.svd(centered, full_matrices=False)
        covariance_eigenvalues = (
            (1.0 - float(covariance_lambda))
            * singular.square()
            / float(values.shape[0] - 1)
        )
        adjustment = (
            1.0 / (ridge + covariance_eigenvalues) - 1.0 / ridge
        )
    return HyCalClassStatistics(
        mean=mean,
        basis=basis,
        precision_adjustment=adjustment,
        count=int(values.shape[0]),
        ridge_precision=1.0 / ridge,
    )


def squared_mahalanobis(
    queries: torch.Tensor,
    statistics: HyCalClassStatistics,
    chunk_rows: int = 4096,
) -> torch.Tensor:
    """Score one class without materializing its dense 512x512 precision matrix."""

    if queries.ndim != 2 or queries.shape[1] != statistics.mean.numel():
        raise ValueError("HyCal query/statistic shape mismatch")
    if chunk_rows < 1:
        raise ValueError("chunk_rows must be positive")
    output = []
    mean = statistics.mean
    mean_norm = mean.square().sum()
    mean_projection = (
        mean @ statistics.basis.T
        if statistics.basis.shape[0]
        else mean.new_empty((0,))
    )
    for start in range(0, queries.shape[0], int(chunk_rows)):
        query = queries[start : start + int(chunk_rows)].float()
        euclidean = (
            query.square().sum(1)
            + mean_norm
            - 2.0 * (query @ mean)
        ).clamp_min(0.0)
        if statistics.basis.shape[0]:
            projection = query @ statistics.basis.T - mean_projection.unsqueeze(0)
            projection_square = projection.square()
            # Sum positive row-space and orthogonal-complement contributions
            # rather than adding an O(1/lambda) term to an almost equally large
            # negative adjustment.  This is algebraically identical but avoids
            # catastrophic float32 cancellation in the five-shot regime.
            orthogonal_square = (
                euclidean - projection_square.sum(1)
            ).clamp_min(0.0)
            row_precision = (
                statistics.precision_adjustment
                + float(statistics.ridge_precision)
            )
            distance = (
                float(statistics.ridge_precision) * orthogonal_square
                + (projection_square * row_precision.unsqueeze(0)).sum(1)
            )
        else:
            distance = float(statistics.ridge_precision) * euclidean
        # Roundoff can leave a tiny negative residue although the quadratic
        # form is positive semidefinite.
        output.append(distance.clamp_min(0.0))
    result = torch.cat(output)
    if result.shape != (queries.shape[0],) or not bool(torch.isfinite(result).all()):
        raise RuntimeError("HyCal produced invalid Mahalanobis distances")
    return result


def distance_bank(
    queries: torch.Tensor,
    class_features: Sequence[torch.Tensor],
    progress_prefix: str | None = None,
) -> tuple[torch.Tensor, list[HyCalClassStatistics]]:
    """Compute query-to-class distances and retain reproducible class statistics."""

    columns = []
    statistics = []
    total = len(class_features)
    if not total:
        raise ValueError("HyCal requires at least one candidate class")
    for index, features in enumerate(class_features):
        stat = class_statistics(features)
        statistics.append(stat)
        columns.append(squared_mahalanobis(queries, stat))
        if progress_prefix and ((index + 1) % 10 == 0 or index + 1 == total):
            print(
                "%s classes=%d/%d" % (progress_prefix, index + 1, total),
                flush=True,
            )
    distances = torch.stack(columns, dim=1)
    if not bool(torch.isfinite(distances).all()):
        raise RuntimeError("HyCal distance bank contains non-finite values")
    return distances, statistics


def _cosine_fused_scores(
    queries: torch.Tensor,
    means: torch.Tensor,
    text: torch.Tensor,
) -> torch.Tensor:
    """Cosine between ``query + text_c`` and ``mean_c + text_c`` without QxCxD."""

    query_mean = queries @ means.T
    query_text = queries @ text.T
    text_mean = (text * means).sum(1).unsqueeze(0)
    text_norm = text.square().sum(1).unsqueeze(0)
    numerator = query_mean + query_text + text_mean + text_norm
    query_fused_norm = (
        queries.square().sum(1, keepdim=True)
        + text_norm
        + 2.0 * query_text
    ).clamp_min(1e-12).sqrt()
    mean_fused_norm = (
        means.square().sum(1)
        + text.square().sum(1)
        + 2.0 * (means * text).sum(1)
    ).clamp_min(1e-12).sqrt().unsqueeze(0)
    return numerator / (query_fused_norm * mean_fused_norm)


def combine_scores(
    queries: torch.Tensor,
    distances: torch.Tensor,
    statistics: Sequence[HyCalClassStatistics],
    text: torch.Tensor,
    alpha: float = HYCAL_ALPHA,
    beta: float = HYCAL_BETA,
) -> torch.Tensor:
    """Convert distances to higher-is-better HyCal scores and apply dynamic fusion."""

    if distances.shape != (queries.shape[0], len(statistics)):
        raise ValueError("HyCal distance/statistic shape mismatch")
    if text.shape != (len(statistics), queries.shape[1]):
        raise ValueError("HyCal text/statistic shape mismatch")
    lower = distances.min(1, keepdim=True).values
    span = distances.max(1, keepdim=True).values - lower
    maha_similarity = torch.where(
        span > 1e-12,
        1.0 - (distances - lower) / span.clamp_min(1e-12),
        torch.ones_like(distances),
    )
    counts = torch.tensor(
        [record.count for record in statistics],
        device=queries.device,
        dtype=queries.dtype,
    )
    weight = hycal_weight(counts, alpha=alpha, beta=beta)
    if bool((weight == 1.0).all()):
        scores = maha_similarity
    else:
        means = torch.stack([record.mean for record in statistics])
        cosine = _cosine_fused_scores(queries.float(), means, text.float())
        scores = weight.unsqueeze(0) * maha_similarity + (1.0 - weight).unsqueeze(0) * cosine
    if not bool(torch.isfinite(scores).all()):
        raise RuntimeError("HyCal produced non-finite hybrid scores")
    return scores


class PseudoEpisodeBank:
    """One distance cache for all sessions of a base-only pseudo episode."""

    def __init__(self, bundle, sessions: Sequence[Mapping], episode_index: int):
        if not sessions:
            raise ValueError("HyCal pseudo episode has no sessions")
        final = sessions[-1]
        class_ids = list(map(int, final["ids"].tolist()))
        features_by_id = {
            int(class_id): features
            for class_id, features in zip(final["ids"].tolist(), final["lab"])
        }
        all_rows = torch.unique(torch.cat([session["qrows"] for session in sessions]))
        self._row_lookup = torch.full(
            (bundle.train_f.shape[0],),
            -1,
            device=all_rows.device,
            dtype=torch.long,
        )
        self._row_lookup[all_rows] = torch.arange(all_rows.numel(), device=all_rows.device)
        self._class_lookup = {class_id: index for index, class_id in enumerate(class_ids)}
        self._queries = bundle.train_f[all_rows]
        self._distances, self._statistics = distance_bank(
            self._queries,
            [features_by_id[class_id] for class_id in class_ids],
            progress_prefix="hycal pseudo episode=%d" % int(episode_index),
        )
        self._text = bundle.text_names[class_ids]

    def scores(self, bundle, session: Mapping) -> torch.Tensor:
        rows = self._row_lookup[session["qrows"]]
        if bool((rows < 0).any()):
            raise RuntimeError("HyCal pseudo query was absent from the episode cache")
        columns = torch.tensor(
            [self._class_lookup[int(class_id)] for class_id in session["ids"].tolist()],
            device=rows.device,
            dtype=torch.long,
        )
        queries = bundle.train_f[session["qrows"]]
        statistics = [self._statistics[int(column)] for column in columns.tolist()]
        return combine_scores(
            queries,
            self._distances[rows][:, columns],
            statistics,
            self._text[columns],
        )


class TargetBaseBank:
    """Seed-invariant base-class portion of the matched target evaluation."""

    def __init__(self, bundle, feats_by_class: Mapping[int, torch.Tensor], num_base: int):
        # The frozen target harness applies its ``nrm`` helper once more after
        # selecting seen test rows.  Cache that exact query representation so
        # HyCal shares bit-identical rows with every existing scorer.
        self.queries = F.normalize(bundle.test_f.float(), dim=-1)
        self.labels = bundle.test_y
        self.text = bundle.text_names
        self.num_base = int(num_base)
        self.base_distances, self.base_statistics = distance_bank(
            self.queries,
            [feats_by_class[class_id] for class_id in range(self.num_base)],
            progress_prefix="hycal target base",
        )

    def for_support(self, support_state: Mapping) -> "TargetSeedBank":
        class_ids = sorted(map(int, support_state["support_by_class"]))
        expected = list(range(self.num_base, self.text.shape[0]))
        if class_ids != expected:
            raise RuntimeError("HyCal target support does not cover every novel class")
        novel_distances, novel_statistics = distance_bank(
            self.queries,
            [support_state["support_by_class"][class_id] for class_id in class_ids],
            progress_prefix="hycal target novel",
        )
        return TargetSeedBank(self, novel_distances, novel_statistics)


class TargetSeedBank:
    """Complete target distance bank for one matched support seed."""

    def __init__(
        self,
        base: TargetBaseBank,
        novel_distances: torch.Tensor,
        novel_statistics: Sequence[HyCalClassStatistics],
    ):
        self.base = base
        self.distances = torch.cat([base.base_distances, novel_distances], dim=1)
        self.statistics = list(base.base_statistics) + list(novel_statistics)

    def scores(self, queries: torch.Tensor, labels: torch.Tensor, count: int) -> torch.Tensor:
        mask = self.base.labels < int(count)
        expected_queries = self.base.queries[mask]
        expected_labels = self.base.labels[mask]
        if not torch.equal(labels, expected_labels) or not torch.equal(queries, expected_queries):
            raise RuntimeError("HyCal target query rows differ from the matched benchmark rows")
        return combine_scores(
            queries,
            self.distances[mask, : int(count)],
            self.statistics[: int(count)],
            self.base.text[: int(count)],
        )


def method_config() -> dict:
    """Machine-readable reconstruction choices archived with every result."""

    return {
        "display_name": "HyCal",
        "training_free": True,
        "target_query_adaptation": False,
        "frozen_representation": "OpenAI CLIP ViT-B/16",
        "implementation": "matched reconstruction from CVPR 2026 equations; no official code released",
        "image_text_fusion": "sum in the shared 512-dimensional CLIP space",
        "covariance": "class-specific empirical covariance",
        "lambda": HYCAL_LAMBDA,
        "gamma": HYCAL_GAMMA,
        "alpha": HYCAL_ALPHA,
        "beta": HYCAL_BETA,
        "beta_zero_convention": "right-sided logistic limit",
        "mahalanobis_score_convention": HYCAL_SCORE_CONVENTION,
        "five_shot_invariance": (
            "all class counts exceed alpha, hence weight=1; score convention is a "
            "positive per-query affine transform of negative distance and cannot "
            "change anchor argmax or TIEBREAK row standardization"
        ),
        "paper": "Lee et al., CVPR 2026, arXiv:2604.15678",
    }
