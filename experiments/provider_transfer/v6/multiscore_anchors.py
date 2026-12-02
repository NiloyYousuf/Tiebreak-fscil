"""Exact frozen-feature anchor definitions for compact-TIEBREAK portability.

The canonical six anchors and the optional matched HyCal reconstruction share
the same CLIP ViT-B/16 query and support features.  None is trained or updated
on target queries.  BiMC-Ens is supplied by the frozen legacy scorer; BiMC-Sgl
is its exact fused-only branch.  The remaining definitions match the analytic
implementations used by OJCS-E003.
"""
from __future__ import annotations

from collections.abc import Mapping

import torch
import torch.nn.functional as F

import arms as ARMS
from core import AnchorCfg, anchor_scores as legacy_anchor_scores
from ula_anchor import (
    ULA_LOGIT_TEMPERATURE,
    ULA_README_LOGIT_TEMPERATURE,
    ula_ncm_scores,
)
from extra_anchors import (
    EXTRA_ANCHORS,
    EXTRA_DISPLAY_NAMES,
    extra_pseudo_scores,
    extra_target_scores,
)


ANCHORS = (
    "clip_zeroshot",
    "cosine_ncm",
    "teen",
    "shared_lda",
    "bimc_sgl",
    "bimc_ens",
)
HYCAL_ANCHOR = "hycal"
FDR_ANCHOR = "fdr"
ULA_ANCHOR = "ula_ncm"
ULA_README_ANCHOR = "ula_ncm_readme"
ALL_ANCHORS = ANCHORS + (
    HYCAL_ANCHOR,
    FDR_ANCHOR,
    ULA_ANCHOR,
    ULA_README_ANCHOR,
) + EXTRA_ANCHORS

DISPLAY_NAMES = {
    "clip_zeroshot": "CLIP zero-shot",
    "cosine_ncm": "cosine NCM",
    "teen": "TEEN",
    "shared_lda": "shared LDA",
    "bimc_sgl": "BiMC-Sgl",
    "bimc_ens": "BiMC-Ens",
    "hycal": "HyCal",
    "fdr": "FDR",
    "ula_ncm": "ULA-on-NCM transfer",
    "ula_ncm_readme": "ULA-on-NCM transfer (README scale)",
}
DISPLAY_NAMES.update(EXTRA_DISPLAY_NAMES)

TEEN_TEMPERATURE = 16.0
TEEN_SHIFT = 0.5

def validate_anchor_name(name: str) -> None:
    if name not in ALL_ANCHORS:
        raise ValueError("unknown anchor %r; expected one of %s" % (name, ALL_ANCHORS))


def episode_anchor_config(dataset: str, name: str) -> AnchorCfg:
    """Return only the state needed to construct matched pseudo-episodes."""

    validate_anchor_name(name)
    config = AnchorCfg(ARMS.matched_bimc_anchor(dataset))
    if name in {
        "clip_zeroshot",
        "cosine_ncm",
        "teen",
        "shared_lda",
        "hycal",
        "fdr",
        "ula_ncm",
        "ula_ncm_readme",
    } | set(EXTRA_ANCHORS):
        # Analytic anchors use the uncalibrated support mean.  The covariance
        # built by the common episode generator is ignored by shared LDA,
        # whose own fixed pseudo-base metric is constructed below.
        config.update(novel="support_only", load="inherited")
    if name == "bimc_sgl":
        config.update(experts="fused")
    return config


def teen_prototypes_masked(
    prototypes: torch.Tensor,
    is_base: torch.Tensor,
    temperature: float = TEEN_TEMPERATURE,
    shift: float = TEEN_SHIFT,
) -> torch.Tensor:
    """Apply TEEN to novel rows when pseudo-base rows are not contiguous."""

    if prototypes.ndim != 2 or is_base.shape != (prototypes.shape[0],):
        raise ValueError("prototype/base-mask shape mismatch")
    if is_base.dtype != torch.bool:
        raise ValueError("is_base must be Boolean")
    if not bool(is_base.any()) or not bool((~is_base).any()):
        return F.normalize(prototypes.float(), dim=-1)
    output = F.normalize(prototypes.float(), dim=-1).clone()
    base = output[is_base]
    novel = output[~is_base]
    weights = torch.softmax((novel @ base.T) * float(temperature), dim=1)
    transported = F.normalize(weights @ base, dim=-1)
    output[~is_base] = F.normalize(
        (1.0 - float(shift)) * novel + float(shift) * transported,
        dim=-1,
    )
    return output


def _positive_inverse(matrix: torch.Tensor) -> tuple[torch.Tensor, str]:
    matrix = 0.5 * (matrix + matrix.T)
    chol, info = torch.linalg.cholesky_ex(matrix)
    if int(info.item()) == 0:
        return torch.cholesky_inverse(chol), "cholesky_inverse"
    return torch.linalg.pinv(matrix, hermitian=True), "hermitian_pinv"


def shared_lda_metric_from_classes(
    class_features: list[torch.Tensor],
) -> tuple[torch.Tensor, dict]:
    """Match E003's pooled within-class base covariance and one fixed load."""

    if not class_features:
        raise ValueError("shared LDA requires at least one base class")
    dimension = int(class_features[0].shape[1])
    device = class_features[0].device
    scatter = torch.zeros((dimension, dimension), device=device, dtype=torch.float32)
    degrees = 0
    for features in class_features:
        if features.ndim != 2 or features.shape[0] == 0 or features.shape[1] != dimension:
            raise ValueError("invalid class-feature block for shared LDA")
        normalized = F.normalize(features.float(), dim=-1)
        centered = normalized - normalized.mean(0, keepdim=True)
        scatter += centered.T @ centered
        degrees += max(int(normalized.shape[0]) - 1, 0)
    covariance = scatter / float(max(degrees, 1))
    diagonal_mean = torch.diagonal(covariance).mean().clamp_min(1e-10)
    regularized = covariance + diagonal_mean * torch.eye(dimension, device=device)
    metric, solver = _positive_inverse(regularized)
    return metric, {
        "diagonal_mean": float(diagonal_mean.item()),
        "solver": solver,
        "base_classes": len(class_features),
        "degrees_of_freedom": int(degrees),
    }


def quadratic_logits(
    queries: torch.Tensor, means: torch.Tensor, metric: torch.Tensor
) -> torch.Tensor:
    query_metric = queries @ metric
    mean_metric = means @ metric
    return -(
        (query_metric * queries).sum(1, keepdim=True)
        + (mean_metric * means).sum(1).unsqueeze(0)
        - 2.0 * (query_metric @ means.T)
    )


def pseudo_episode_lda_metric(session_zero: Mapping) -> tuple[torch.Tensor, dict]:
    base_blocks = [
        features
        for features, base in zip(session_zero["lab"], session_zero["isb"].tolist())
        if bool(base)
    ]
    return shared_lda_metric_from_classes(base_blocks)


def pseudo_anchor_scores(
    name: str,
    bundle,
    query: torch.Tensor,
    session: Mapping,
    lda_metric: torch.Tensor | None = None,
    hycal_scores: torch.Tensor | None = None,
    fdr_scores: torch.Tensor | None = None,
) -> torch.Tensor:
    """Score one base-only pseudo-session with an anchor's deployed rule."""

    validate_anchor_name(name)
    ids = session["ids"]
    prototypes = session["V"]
    is_base = session["isb"]
    if name == "fdr":
        if fdr_scores is None:
            raise ValueError("FDR requires its matched frozen score bank")
        scores = fdr_scores
    elif name == "hycal":
        if hycal_scores is None:
            raise ValueError("HyCal requires its leakage-free pseudo-episode score bank")
        scores = hycal_scores
    elif name in EXTRA_ANCHORS:
        scores = extra_pseudo_scores(name, bundle, query, session)
    elif name == "clip_zeroshot":
        scores = query @ bundle.text_names[ids].T
    elif name == "cosine_ncm":
        scores = query @ prototypes.T
    elif name in {"ula_ncm", "ula_ncm_readme"}:
        scores = ula_ncm_scores(
            query,
            prototypes,
            is_base,
            logit_temperature=(
                ULA_LOGIT_TEMPERATURE
                if name == "ula_ncm"
                else ULA_README_LOGIT_TEMPERATURE
            ),
        )
    elif name == "teen":
        scores = query @ teen_prototypes_masked(prototypes, is_base).T
    elif name == "shared_lda":
        if lda_metric is None:
            raise ValueError("shared LDA requires its fixed pseudo-base metric")
        scores = quadratic_logits(query, prototypes, lda_metric)
    else:
        config = episode_anchor_config(bundle.ds, name)
        text = bundle.t_inherited
        scores = legacy_anchor_scores(
            bundle,
            query,
            ids,
            prototypes,
            session["Pinv"],
            text,
            config,
            is_base,
        )
    if scores.shape != (query.shape[0], ids.numel()) or not bool(torch.isfinite(scores).all()):
        raise RuntimeError("%s produced invalid pseudo-session scores" % name)
    return scores


def target_unit_prototypes(
    feats_by_class: Mapping[int, torch.Tensor],
    support_state: Mapping,
    count: int,
    num_base: int,
) -> torch.Tensor:
    rows = []
    for class_id in range(int(count)):
        features = (
            feats_by_class[class_id]
            if class_id < int(num_base)
            else support_state["support_by_class"][class_id]
        )
        rows.append(F.normalize(features.float().mean(0, keepdim=True), dim=-1)[0])
    return torch.stack(rows)


def target_shared_lda_metric(
    feats_by_class: Mapping[int, torch.Tensor], num_base: int
) -> tuple[torch.Tensor, dict]:
    return shared_lda_metric_from_classes(
        [feats_by_class[class_id] for class_id in range(int(num_base))]
    )


def exact_bimc_sgl_scores(
    bundle,
    cache: Mapping,
    query: torch.Tensor,
    feats_by_class: Mapping[int, torch.Tensor],
    support_state: Mapping,
    count: int,
    num_base: int,
) -> torch.Tensor:
    """Exact fused-only BiMC path used by the archived BiMC-Sgl evaluation."""

    image = target_unit_prototypes(
        feats_by_class, support_state, count=count, num_base=num_base
    )
    if count > num_base:
        base = image[:num_base]
        novel = image[num_base:]
        weights = torch.softmax((novel @ base.T) * float(cache["tau"]), dim=1)
        prior = F.normalize(weights @ base, dim=-1)
        image[num_base:] = F.normalize(
            (1.0 - float(cache["lambda_i"])) * novel
            + float(cache["lambda_i"]) * prior,
            dim=-1,
        )
    fused = F.normalize(
        float(cache["beta"]) * bundle.t_inherited[:count]
        + (1.0 - float(cache["beta"])) * image,
        dim=-1,
    )
    return torch.softmax(query @ fused.T, dim=1)


def target_anchor_scores(
    name: str,
    bundle,
    cache: Mapping,
    query: torch.Tensor,
    feats_by_class: Mapping[int, torch.Tensor],
    support_state: Mapping,
    count: int,
    num_base: int,
    exact_bimc_ens: torch.Tensor,
    lda_metric: torch.Tensor,
    hycal_scores: torch.Tensor | None = None,
    fdr_scores: torch.Tensor | None = None,
) -> torch.Tensor:
    """Score one target session without reading target labels or batch state."""

    validate_anchor_name(name)
    if name == "fdr":
        if fdr_scores is None:
            raise ValueError("FDR requires its matched target score bank")
        scores = fdr_scores
    elif name == "hycal":
        if hycal_scores is None:
            raise ValueError("HyCal requires its matched target score bank")
        scores = hycal_scores
    elif name == "bimc_ens":
        scores = exact_bimc_ens
    elif name in EXTRA_ANCHORS:
        scores = extra_target_scores(
            name, bundle, query, feats_by_class, support_state, count, num_base
        )
    elif name == "clip_zeroshot":
        scores = query @ bundle.text_names[:count].T
    else:
        prototypes = target_unit_prototypes(
            feats_by_class, support_state, count=count, num_base=num_base
        )
        if name == "cosine_ncm":
            scores = query @ prototypes.T
        elif name in {"ula_ncm", "ula_ncm_readme"}:
            is_base = torch.arange(count, device=query.device) < int(num_base)
            scores = ula_ncm_scores(
                query,
                prototypes,
                is_base,
                logit_temperature=(
                    ULA_LOGIT_TEMPERATURE
                    if name == "ula_ncm"
                    else ULA_README_LOGIT_TEMPERATURE
                ),
            )
        elif name == "teen":
            is_base = torch.arange(count, device=query.device) < int(num_base)
            scores = query @ teen_prototypes_masked(prototypes, is_base).T
        elif name == "shared_lda":
            scores = quadratic_logits(query, prototypes, lda_metric)
        elif name == "bimc_sgl":
            scores = exact_bimc_sgl_scores(
                bundle,
                cache,
                query,
                feats_by_class,
                support_state,
                count,
                num_base,
            )
        else:  # pragma: no cover - validate_anchor_name makes this unreachable
            raise AssertionError(name)
    if scores.shape != (query.shape[0], int(count)) or not bool(torch.isfinite(scores).all()):
        raise RuntimeError("%s produced invalid target scores" % name)
    return scores
