# Matched HyCal reconstruction for VENUE Table 1

This campaign evaluates HyCal and HyCal + TIEBREAK on the manuscript's canonical
OpenAI CLIP ViT-B/16 feature caches, FSCIL schedules, 20 verified five-shot
support maps, query rows, class order, and prompt-pair tensor. It does not copy
the four-seed cross-discipline results published by Lee et al. and it does not
run or fine-tune a trained comparator.

## Source-defined choices

- Image and text features are summed in CLIP's shared 512-dimensional space.
- Each class stores the mean of its fused support embeddings and the inverse of
  `(1 - lambda) * empirical_covariance + lambda * gamma * I`.
- `lambda = 1e-4`, `gamma = 1`, and the published five-shot configuration is
  `(alpha, beta) = (1, 0)`.
- A query is class-conditionally fused with the candidate class's text feature.

The implementation source is the CVPR 2026 paper and supplement associated
with arXiv:2604.15678. No official implementation was linked by the paper or
located as of 11 August 2026.

## Declared reconstruction choices

The paper calls its Mahalanobis quantity a positive distance, says it is
normalized to `[0, 1]`, and then places it with a positive coefficient inside
an `argmax`. The matched implementation uses the higher-is-better convention
`1 - per-query minmax(positive distance)`. For beta zero it uses the
right-sided limiting value of the printed logistic rule: weight 1 when
`K_c > alpha`, 0.5 at equality, and 0 below it.

These choices cannot affect this five-shot comparison. Every base class and
every novel class has more than one labelled example, so every Mahalanobis
weight is exactly one. The implemented score is therefore a positive
per-query affine transform of negative Mahalanobis distance: it preserves the
HyCal argmax, and TIEBREAK's per-query standardization removes that affine
transform exactly.

Class-specific precision matrices are evaluated through their exact compact
SVD form instead of materializing all dense inverses. `test_hycal.py` verifies
the resulting quadratic form against an explicit dense inverse on a synthetic
problem, verifies the beta-zero limit, and verifies the score direction.

## Information boundary

The HyCal class mean and covariance use labelled base rows or the five selected
novel support rows only. Target query labels are never used to construct a
prototype, covariance, score, TIEBREAK operating point, or hyperparameter. TIEBREAK's
`(K, eta)` is independently selected for HyCal from the same six deterministic
base-only pseudo-FSCIL episodes used for the other Table 1 scorers; target
query tensors are deleted before that derivation.
