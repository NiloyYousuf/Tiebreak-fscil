"""Released ULA inference rule and fixed matched-transfer configurations.

Formula source: Woo et al., CVPR Findings 2026, Algorithm 1.
Code source: https://github.com/sungwon-woo/ULA at commit
``be499e0ca109c8979e0cb15a812e8ecfc90278bc`` (2026-06-14).

The paper treats classifier temperature as an inherited backbone value.  The
public CLI defaults to 4.0, while its README example uses 16.0.  Both are
predeclared here; neither may be selected from target performance.
"""
from __future__ import annotations

import math

import torch


ULA_SOURCE_REPOSITORY = "https://github.com/sungwon-woo/ULA"
ULA_SOURCE_COMMIT = "be499e0ca109c8979e0cb15a812e8ecfc90278bc"
ULA_LOGIT_TEMPERATURE = 4.0
ULA_README_LOGIT_TEMPERATURE = 16.0
ULA_MARGIN_THRESHOLD = 0.04
ULA_ADJUSTMENT_SCALE = 0.4
ULA_BASE_ENTROPY_TEMPERATURE = 0.25
ULA_ENTROPY_SLOPE = 8.0
ULA_ENTROPY_THRESHOLD = 0.06


def ula_adjust_logits(
    logits: torch.Tensor,
    is_base: torch.Tensor,
    *,
    margin_threshold: float = ULA_MARGIN_THRESHOLD,
    adjustment_scale: float = ULA_ADJUSTMENT_SCALE,
    base_entropy_temperature: float = ULA_BASE_ENTROPY_TEMPERATURE,
    entropy_slope: float = ULA_ENTROPY_SLOPE,
    entropy_threshold: float = ULA_ENTROPY_THRESHOLD,
) -> torch.Tensor:
    """Apply ULA Algorithm 1 using a Boolean base-class mask.

    The released source assumes that base columns are contiguous.  A Boolean
    mask is exactly equivalent in the standard stream and also supports the
    noncontiguous pseudo-base IDs used by leakage-free base derivation.
    """

    if logits.ndim != 2 or logits.shape[1] < 2:
        raise ValueError("ULA requires a two-dimensional logit row with >=2 classes")
    if is_base.shape != (logits.shape[1],) or is_base.dtype != torch.bool:
        raise ValueError("ULA base mask does not match the logit columns")
    if int(is_base.sum()) < 2:
        raise ValueError("ULA requires at least two base classes")
    if min(
        float(margin_threshold),
        float(adjustment_scale),
        float(base_entropy_temperature),
        float(entropy_slope),
    ) <= 0:
        raise ValueError("ULA scale and temperature constants must be positive")
    if not bool(torch.isfinite(logits).all()):
        raise ValueError("ULA logits must be finite")

    top = logits.topk(2, dim=1)
    first_value, second_value = top.values[:, 0], top.values[:, 1]
    first_index, second_index = top.indices[:, 0], top.indices[:, 1]
    margin_weight = (
        (float(margin_threshold) - (first_value - second_value))
        / float(margin_threshold)
    ).clamp(0.0, 1.0)

    base_probability = torch.softmax(
        logits[:, is_base] / float(base_entropy_temperature), dim=1
    )
    normalized_entropy = -(
        base_probability * base_probability.clamp_min(1e-12).log()
    ).sum(1) / math.log(float(is_base.sum()) + 1e-12)
    entropy_weight = torch.sigmoid(
        float(entropy_slope)
        * (normalized_entropy - float(entropy_threshold))
    )
    delta = float(adjustment_scale) * margin_weight * entropy_weight
    active = is_base[first_index] & ~is_base[second_index] & (margin_weight > 0)

    output = logits.clone()
    rows = active.nonzero(as_tuple=True)[0]
    if rows.numel():
        output[rows, first_index[rows]] -= delta[rows]
        output[rows, second_index[rows]] += delta[rows]
    return output


def ula_ncm_scores(
    query: torch.Tensor,
    prototypes: torch.Tensor,
    is_base: torch.Tensor,
    *,
    logit_temperature: float = ULA_LOGIT_TEMPERATURE,
) -> torch.Tensor:
    """Transfer the released ULA rule to temperature-scaled cosine NCM."""

    if float(logit_temperature) <= 0:
        raise ValueError("ULA inherited logit temperature must be positive")
    logits = float(logit_temperature) * (query @ prototypes.T)
    return ula_adjust_logits(logits, is_base)
