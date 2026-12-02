"""Goswami et al. (CVPRW 2024) covariance-calibrated FeCAM as a scorer for Arbiter.

Released code: github.com/dipamgoswami/FSCIL-Calibration (MIT), models/adam_adapter.py (replace_fc) and
models/base.py (_mahalanobis, shrink_cov). The scorer is a *trained* model: a ViT-B/16 with AdaptFormer adapters
tuned on the base session (calib_train.py). This module reads the frozen adapter features of each image and
applies the released classification rule:

* class mean of the adapter features of the labelled rows; covariance torch.cov of those rows;
* base classes: corrcoef(cov + 100 I) (ridge 100 is the value the released code sets in session 0);
* new classes: prototype alpha * u(mean) + (1 - alpha) * u(w @ u(base means)) with w = softmax(16 u(mean) u(base)^T),
  alpha = 0.75 for CIFAR-100 and 0.9 for CUB-200 (the values stated in the released code); covariance
  sum_b w_b cov_b + cov_c, then corrcoef(. + 100 I);
* score = - (u(x) - u(mu))^T pinv(Sigma) (u(x) - u(mu)) (higher is better).

Arbiter passes CLIP feature rows; each row is mapped to its image index by an exact match against the frozen
CLIP bank (the rows are copies of that bank), and the adapter features of the same image are used. In a base-only
pseudo-episode the adapter trained on that episode's pseudo-base statistic rows only is used, identified by the
hash of the episode's pseudo-base rows, so the selector never sees a scorer trained on its pseudo-new classes.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F

from core import DEV

NAME = "calib_fecam"
DISPLAY = "FeCAM with calibrated covariances"
ALPHA = {"cifar100": 0.75, "cub200": 0.9}
RIDGE = 100.0
SOFTMAX_T = 16.0
CONFIG = {
    "implementation": "Goswami et al. CVPRW 2024 released rule (FSCIL-Calibration, MIT): ViT-B/16 + AdaptFormer "
                      "adapter tuned on the base session, calibrated prototypes and covariances, FeCAM Mahalanobis",
    "training_free": False,
    "frozen_representation": "ViT-B/16 (timm vit_base_patch16_224) with base-session adapter; Arbiter axes use CLIP ViT-B/16",
    "ridge": RIDGE, "softmax_temperature": SOFTMAX_T, "alpha": ALPHA,
    "source_commit": "fc4c232",
}

def _pinv(m: torch.Tensor) -> torch.Tensor:
    """Pseudo-inverse on the CPU (LAPACK), as in the released code, whose covariances live on the CPU. The CUDA SVD
    fails to converge on these near-identity correlation matrices with many repeated singular values."""
    return torch.linalg.pinv(m.double().cpu()).float().to(DEV)


_FEATS: dict = {}
_STATS: dict = {}
_NEW: dict = {}


def _sha(t: torch.Tensor) -> str:
    return hashlib.sha1(t.detach().contiguous().cpu().numpy().tobytes()).hexdigest()


def _load(ds: str):
    if ds in _FEATS:
        return _FEATS[ds]
    root = Path(os.environ["CALIB_FEATS"]) / ds
    models = {}
    for p in sorted(root.glob("feats_*.pt")):
        d = torch.load(p, map_location="cpu")
        if d["dataset"] != ds:
            raise RuntimeError("feature file dataset mismatch: %s" % p)
        key = "target" if d["model"] == "target" else d["pb_rows_sha1"]
        models[key] = {"train": d["train"].float().to(DEV), "test": (d["test"].float().to(DEV) if d.get("test") is not None else None),
                       "model": d["model"], "file": str(p)}
    if "target" not in models:
        raise RuntimeError("no target adapter features for %s" % ds)
    _FEATS[ds] = models
    return models


def _rows(x: torch.Tensor, bank: torch.Tensor, labels: torch.Tensor | None = None, cls: int | None = None) -> torch.Tensor:
    """Indices of the bank rows that x copies (cosine 1 up to float error). With cls, only rows of that class are
    candidates: the datasets contain exact duplicate images, and a duplicate can carry another class's label."""
    cand = None
    if cls is not None:
        cand = (labels == int(cls)).nonzero(as_tuple=True)[0]
        bank = bank[cand]
    out = []
    for i in range(0, x.shape[0], 4096):
        s = x[i:i + 4096].float() @ bank.T
        v, j = s.max(1)
        if bool((v < 1.0 - 1e-5).any()):
            raise RuntimeError("a scored row is not a row of the frozen CLIP bank (min cos %.6f)" % float(v.min()))
        out.append(j)
    idx = torch.cat(out)
    return cand[idx] if cand is not None else idx


def _base_stats(key, base_blocks):
    if key in _STATS:
        return _STATS[key]
    means, covs, precs = [], [], []
    eye = None
    for X in base_blocks:
        X = X.double()
        mu = X.mean(0)
        cov = torch.cov(X.T)
        eye = torch.eye(cov.shape[0], dtype=cov.dtype, device=cov.device) if eye is None else eye
        precs.append(_pinv(torch.corrcoef(cov + RIDGE * eye)))
        means.append(mu)
        covs.append(cov)
    for k in [k for k in _STATS if k[0] == key[0] and k != key]:
        del _STATS[k]
    _STATS[key] = (torch.stack(means), covs, precs)
    return _STATS[key]


def _scores(ds, feats, query_idx, query_bank, block_idx, is_base, base_key):
    Aq = feats[query_bank][query_idx]
    isb = is_base.tolist()
    if not bool(torch.isfinite(Aq).all()) or not all(bool(torch.isfinite(feats["train"][b]).all()) for b in block_idx):
        raise RuntimeError("a gathered adapter feature is not finite (row outside the model's extracted rows)")
    base_blocks = [feats["train"][b] for b, f in zip(block_idx, isb) if f]
    bmeans, bcovs, bprecs = _base_stats(base_key, base_blocks)
    base_n = F.normalize(bmeans, dim=-1)
    alpha = ALPHA[ds]
    eye = torch.eye(bmeans.shape[1], dtype=torch.float64, device=DEV)
    xn = F.normalize(Aq.float(), dim=-1)
    out = torch.empty(Aq.shape[0], len(block_idx), device=DEV)
    bi = 0
    for j, (rows, f) in enumerate(zip(block_idx, isb)):
        if f:
            mu_n = base_n[bi].float(); P = bprecs[bi]; bi += 1
        else:
            ck = (base_key, _sha(rows))
            if ck in _NEW:
                mu_n, P = _NEW[ck]
                diff = xn - mu_n
                out[:, j] = -((diff @ P) * diff).sum(1)
                continue
            X = feats["train"][rows].double()
            cur_n = F.normalize(X.mean(0), dim=-1)
            w = torch.softmax(SOFTMAX_T * (cur_n @ base_n.T), dim=0)
            delta = F.normalize(w @ base_n, dim=-1)
            mu_n = F.normalize(alpha * cur_n + (1.0 - alpha) * delta, dim=-1).float()
            cov = sum(float(w[b]) * bcovs[b] for b in range(len(bcovs))) + torch.cov(X.T)
            P = _pinv(torch.corrcoef(cov + RIDGE * eye))
            if len(_NEW) > 4096:
                _NEW.clear()
            _NEW[ck] = (mu_n, P)
        diff = xn - mu_n
        out[:, j] = -((diff @ P) * diff).sum(1)
    return out


def pseudo_scores(bundle, query, session):
    models = _load(bundle.ds)
    key = _sha(session["pb_rows"])
    if key not in models:
        raise RuntimeError("no episode adapter for pseudo-base rows %s" % key)
    feats = models[key]
    q_idx = session["qrows"]
    if q_idx.numel() != query.shape[0] or not torch.equal(bundle.train_f[q_idx], query):
        raise RuntimeError("pseudo-session query rows do not match the session's qrows")
    blocks = [_rows(b, bundle.train_f, bundle.tr_y, c) for b, c in zip(session["lab"], session["ids"].tolist())]
    return _scores(bundle.ds, feats, q_idx, "train", blocks, session["isb"], ("pseudo", key))


def target_scores(bundle, query, feats_by_class, support_state, count, num_base):
    models = _load(bundle.ds)
    feats = models["target"]
    q_idx = _rows(query, bundle.test_f)
    blocks = [_rows(feats_by_class[c] if c < int(num_base) else support_state["support_by_class"][c], bundle.train_f,
                    bundle.tr_y, c) for c in range(int(count))]
    is_base = torch.arange(int(count), device=DEV) < int(num_base)
    return _scores(bundle.ds, feats, q_idx, "test", blocks, is_base, ("target", bundle.ds))
