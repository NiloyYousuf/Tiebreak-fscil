"""Four further training-free scorers for the Arbiter (run-record name TIEBREAK) comparison.

Each scorer reads only frozen CLIP ViT-B/16 features of labelled rows that are legal at the current
session (all training rows of a base class, the supports of a new class) and, for Tip-Adapter, the
frozen class-name text embeddings. Nothing is trained by gradient descent and no target query or
target label is used to build a score. Their own hyperparameters are fixed by the authors' recipes
or selected on base-session data only, as the authors select them on held-out training data.

* SimpleShot (Wang et al., 2019), CL2N variant: centre by the mean base feature, L2-normalise,
  nearest class mean in Euclidean distance.
* FeCAM (Goswami et al., NeurIPS 2023), official per-class rule (models/base.py, utils/maha_utils.py):
  np.cov per class, shrinkage cov + a1*mean(diag)*I + a2*mean(nonzero off-diag)*(1-I) with
  a1 = a2 = 1, correlation normalisation, squared Mahalanobis with pinv between L2-normalised query
  and class mean. Tukey's transform is off, as the authors' README prescribes for pre-trained ViTs
  (CLIP features are signed).
* RanPAC without first-session adaptation (McDonnell et al., NeurIPS 2023, run 4 of the official
  ViT-B/16 table): h(x) = ReLU(x W), W ~ N(0, 1) of size d x 10000 (fixed seed), ridge head
  logits = h(x) (G + lambda I)^-1 Q with lambda from 10^-8..10^8 chosen by an 80/20 split.
  FSCIL adaptation (the verbatim rule never predicts a new class: diagnose_scorers.py): every
  class's rows are weighted by 1/n_c in G and Q (class-balanced ridge), and lambda is chosen once on
  the base session, because re-selecting it on 20 support rows is degenerate.
* Tip-Adapter, training-free (Zhang et al., ECCV 2022): logits = 100 x T^T + alpha exp(-beta(1 - x K^T)) V
  with one-hot V; (alpha, beta) searched on the official ImageNet grid (search_scale [7, 3],
  search_step [200, 20]). FSCIL instantiation: the method's own N-shot cache with N = 5 for every
  class (5 fixed rows of each base class, the supports of each new class); caching every base row
  makes new classes unreachable. The search validates on the remaining base rows.

Exact solves use float64. The expensive base-session pieces (eigendecompositions, covariance
pseudo-inverses, Tip-Adapter search) are cached per base-session identity.
"""
from __future__ import annotations

import hashlib
import os
from collections.abc import Mapping

import numpy as np
import torch
import torch.nn.functional as F

from core import DEV

EXTRA_ANCHORS = ("simpleshot", "fecam", "ranpac", "tip_adapter")
EXTRA_DISPLAY_NAMES = {
    "simpleshot": "SimpleShot",
    "fecam": "FeCAM",
    "ranpac": "RanPAC",
    "tip_adapter": "Tip-Adapter",
}
EXTRA_CONFIG = {
    "simpleshot": {"implementation": "CL2N nearest class mean (base-mean centring, L2 normalisation, Euclidean)"},
    "fecam": {"implementation": "official per-class FeCAM rule without Tukey transform",
              "alpha1": 1.0, "alpha2": 1.0, "norm_cov": True, "inverse": "pinv"},
    "ranpac": {"implementation": "RanPAC without first-session adaptation, class-balanced ridge (FSCIL adaptation)",
               "M": 10000, "projection": "N(0,1), seed 0", "nonlinearity": "ReLU",
               "ridge_grid": "10^-8..10^8", "ridge_selection": "once, 80/20 split of base-session rows",
               "class_weight": "1/n_c"},
    "tip_adapter": {"implementation": "training-free Tip-Adapter, k-shot cache per class (k = support budget)",
                    "cache_shots": int(os.environ.get("ARBITER_TIP_CACHE_SHOTS", "5")),
                    "clip_logit_scale": 100.0,
                    "search": "ImageNet grid, beta 200 x alpha 20, validated on base rows outside the cache"},
}

FECAM_ALPHA1 = 1.0
FECAM_ALPHA2 = 1.0
RANPAC_M = 10000
RANPAC_SEED = 0
RANPAC_RIDGES = 10.0 ** np.arange(-8, 9)
TIP_SEARCH_SCALE = (7.0, 3.0)
TIP_SEARCH_STEP = (200, 20)
TIP_LOGIT_SCALE = 100.0
# The few-shot form caches the same number of images for every class: k rows of each base class and the
# k supports of each new class.  The primary five-shot study uses k = 5; the support-budget study sets
# ARBITER_TIP_CACHE_SHOTS to its budget so that base and new classes stay balanced in the cache.
TIP_CACHE_SHOTS = int(os.environ.get("ARBITER_TIP_CACHE_SHOTS", "5"))
SPLIT_SEED = 20261122
CHUNK = 2048

_CACHE: dict = {}


def _put(kind: str, key, value):
    """Keep one base-session entry per heavy kind (RanPAC eigenbasis, Tip-Adapter search, FeCAM base set)."""
    for old in [k for k in _CACHE if k[0] == kind and k != key]:
        del _CACHE[old]
    _CACHE[key] = value
    return value


def _key_of(tensor: torch.Tensor) -> str:
    return hashlib.sha1(tensor.detach().contiguous().cpu().numpy().tobytes()).hexdigest()


def _split(n: int, key: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic shuffled 80/20 split of n rows (first 80% fit, last 20% held out)."""
    seed = (SPLIT_SEED + int(hashlib.sha1(key.encode()).hexdigest()[:8], 16)) % (2**31)
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    cut = int(n * 0.8)
    return perm[:cut].to(DEV), perm[cut:].to(DEV)


# --------------------------------------------------------------------------------------- SimpleShot
def simpleshot_scores(query, blocks, is_base):
    base_mean = torch.cat([b for b, isb in zip(blocks, is_base.tolist()) if isb]).float().mean(0)
    def cl2n(x):
        return F.normalize(x.float() - base_mean, dim=-1)
    centroids = torch.stack([cl2n(b).mean(0) for b in blocks])
    q = cl2n(query)
    return -((q * q).sum(1, keepdim=True) + (centroids * centroids).sum(1)[None] - 2.0 * q @ centroids.T)


# --------------------------------------------------------------------------------------- FeCAM
def _fecam_class(block: torch.Tensor):
    x = block.double()
    if x.shape[0] < 2:
        raise ValueError("FeCAM needs at least two labelled rows per class")
    cov = torch.cov(x.T)
    diag_mean = torch.diagonal(cov).mean()
    off = cov.clone()
    off.fill_diagonal_(0.0)
    mask = off != 0.0
    off_mean = (off * mask).sum() / mask.sum()
    eye = torch.eye(cov.shape[0], dtype=cov.dtype, device=cov.device)
    cov = cov + FECAM_ALPHA1 * diag_mean * eye + FECAM_ALPHA2 * off_mean * (1.0 - eye)
    sd = torch.sqrt(torch.diagonal(cov))
    cov = cov / (sd[:, None] * sd[None, :])
    precision = torch.linalg.pinv(cov, hermitian=True).float()
    mean = F.normalize(block.float().mean(0), dim=-1)
    return mean, precision


def fecam_scores(query, blocks, base_key):
    q = F.normalize(query.float(), dim=-1)
    out = torch.empty((q.shape[0], len(blocks)), device=q.device)
    for j, block in enumerate(blocks):
        k = (base_key, _key_of(block[:8]), int(block.shape[0]))
        store = _CACHE.get(("fecam", base_key))
        if store is None:
            store = _put("fecam", ("fecam", base_key), {})
        if k not in store:
            store[k] = _fecam_class(block)
        mean, precision = store[k]
        diff = q - mean
        out[:, j] = -((diff @ precision) * diff).sum(1)
    return out


# --------------------------------------------------------------------------------------- RanPAC
def _projection(dim: int) -> torch.Tensor:
    k = ("ranpac_W", dim)
    if k not in _CACHE:
        g = torch.Generator().manual_seed(RANPAC_SEED)
        _CACHE[k] = torch.randn(dim, RANPAC_M, generator=g).to(DEV)
    return _CACHE[k]


def _h(x: torch.Tensor) -> torch.Tensor:
    return F.relu(x.float() @ _projection(x.shape[1]))


def _gram_balanced(x: torch.Tensor, labels: torch.Tensor, n_cls: int):
    """G = sum_c (1/n_c) sum_{i in c} h_i h_i^T and Q = sum_c (1/n_c) sum_{i in c} h_i e_c^T."""
    counts = torch.bincount(labels, minlength=n_cls).double()
    G = torch.zeros((RANPAC_M, RANPAC_M), dtype=torch.float64, device=DEV)
    Q = torch.zeros((RANPAC_M, n_cls), dtype=torch.float64, device=DEV)
    for s0 in range(0, x.shape[0], CHUNK):
        h = _h(x[s0:s0 + CHUNK]).double()
        w = (1.0 / counts[labels[s0:s0 + CHUNK]])[:, None]
        G += (h * w).T @ h
        Q += (h * w).T @ F.one_hot(labels[s0:s0 + CHUNK], n_cls).double()
    return G, Q


def _ridge_base(x, labels, n_cls, key):
    """Ridge chosen once on the base session: fit on 80% of the rows, MSE on the other 20%."""
    fit, hold = _split(x.shape[0], key)
    G, Q = _gram_balanced(x[fit], labels[fit], n_cls)
    s, V = torch.linalg.eigh(G)
    del G
    VtQ = V.T @ Q
    HV = _h(x[hold]).double() @ V
    Yh = F.one_hot(labels[hold], n_cls).double()
    losses = [float(((HV @ (VtQ / (s + float(r))[:, None]) - Yh) ** 2).mean()) for r in RANPAC_RIDGES]
    return float(RANPAC_RIDGES[int(np.argmin(losses))])


def ranpac_scores(query, blocks, is_base, base_key):
    n = len(blocks)
    base_idx = [j for j, b in enumerate(is_base.tolist()) if b]
    new_idx = [j for j, b in enumerate(is_base.tolist()) if not b]
    kb = ("ranpac_base", base_key)
    if kb not in _CACHE:
        xb = torch.cat([blocks[j] for j in base_idx]).float()
        yb = torch.cat([torch.full((blocks[j].shape[0],), i, device=DEV, dtype=torch.long)
                        for i, j in enumerate(base_idx)])
        G, Qb = _gram_balanced(xb, yb, len(base_idx))
        s, V = torch.linalg.eigh(G)
        del G
        lam = _ridge_base(xb, yb, len(base_idx), base_key)
        _put("ranpac_base", kb, (s, V, Qb, lam))
    s, V, Qb, lam = _CACHE[kb]
    Q = torch.zeros((RANPAC_M, n), dtype=torch.float64, device=DEV)
    for i, j in enumerate(base_idx):
        Q[:, j] = Qb[:, i]
    U = None
    if new_idx:   # each new class adds (1/n_c) H_c^T H_c to G: rows scaled by n_c^-1/2 (Woodbury update)
        U = torch.cat([_h(blocks[j]).double() / float(blocks[j].shape[0]) ** 0.5 for j in new_idx])
        for j in new_idx:
            Q[:, j] = _h(blocks[j]).double().mean(0)
    inv = 1.0 / (s + lam)
    def a_inv(m):
        return V @ (inv[:, None] * (V.T @ m))
    B = a_inv(Q)
    if U is not None:
        C = a_inv(U.T)
        M = torch.eye(U.shape[0], dtype=torch.float64, device=DEV) + U @ C
        B = B - C @ torch.linalg.solve(M, U @ B)
    W = B.float()
    return torch.cat([_h(query[i:i + CHUNK]) @ W for i in range(0, query.shape[0], CHUNK)])


# --------------------------------------------------------------------------------------- Tip-Adapter
def _tip_grid():
    betas = [i * (TIP_SEARCH_SCALE[0] - 0.1) / TIP_SEARCH_STEP[0] + 0.1 for i in range(TIP_SEARCH_STEP[0])]
    alphas = [i * (TIP_SEARCH_SCALE[1] - 0.1) / TIP_SEARCH_STEP[1] + 0.1 for i in range(TIP_SEARCH_STEP[1])]
    return betas, alphas


def _cache_rows(block: torch.Tensor, key: str) -> torch.Tensor:
    """The class's N-shot cache: all rows of a few-shot class, else N fixed rows of a base class."""
    if block.shape[0] <= TIP_CACHE_SHOTS:
        return torch.arange(block.shape[0], device=DEV)
    seed = (SPLIT_SEED + int(hashlib.sha1(key.encode()).hexdigest()[:8], 16)) % (2**31)
    return torch.randperm(block.shape[0], generator=torch.Generator().manual_seed(seed))[:TIP_CACHE_SHOTS].to(DEV)


def _tip_search(blocks, text, key):
    """Official alpha/beta grid search: N-shot cache per base class, validated on its other rows.

    If no base class has a row outside its N-shot cache (small pseudo-base classes at large N), the search
    caches half of each class's rows instead, so that it has rows to validate on; deployment keeps N rows."""
    halve = all(b.shape[0] <= TIP_CACHE_SHOTS for b in blocks)
    keys, vals, qx, qy = [], [], [], []
    for c, b in enumerate(blocks):
        pick = _cache_rows(b, key + ":" + _key_of(b[:8]))
        if halve:
            pick = pick[:max(1, b.shape[0] // 2)]
        rest = torch.ones(b.shape[0], dtype=torch.bool, device=DEV)
        rest[pick] = False
        keys.append(b[pick]); vals.append(torch.full((pick.numel(),), c, device=DEV, dtype=torch.long))
        qx.append(b[rest]); qy.append(torch.full((int(rest.sum()),), c, device=DEV, dtype=torch.long))
    Kc = F.normalize(torch.cat(keys).float(), dim=-1)
    Vc = F.one_hot(torch.cat(vals), len(blocks)).float()
    X = F.normalize(torch.cat(qx).float(), dim=-1)
    y = torch.cat(qy)
    clip = TIP_LOGIT_SCALE * X @ text.T
    betas, alphas = _tip_grid()
    best, best_beta, best_alpha = -1.0, betas[0], alphas[0]
    for beta in betas:
        cache = torch.cat([torch.exp(-(beta - beta * (X[i:i + CHUNK] @ Kc.T))) @ Vc
                           for i in range(0, X.shape[0], CHUNK)])
        for alpha in alphas:
            acc = float(((clip + alpha * cache).argmax(1) == y).float().mean())
            if acc > best:
                best, best_beta, best_alpha = acc, beta, alpha
    return best_beta, best_alpha


def tip_scores(query, blocks, is_base, text, base_key):
    kb = ("tip", base_key)
    if kb not in _CACHE:
        bidx = [j for j, b in enumerate(is_base.tolist()) if b]
        _put("tip", kb, _tip_search([blocks[j] for j in bidx], text[bidx], base_key))
    beta, alpha = _CACHE[kb]
    keys, vals = [], []
    for j, b in enumerate(blocks):
        pick = _cache_rows(b, base_key + ":" + _key_of(b[:8])) if bool(is_base[j]) else torch.arange(b.shape[0], device=DEV)
        keys.append(b[pick]); vals.append(torch.full((pick.numel(),), j, device=DEV, dtype=torch.long))
    Kc = F.normalize(torch.cat(keys).float(), dim=-1)
    Vc = F.one_hot(torch.cat(vals), len(blocks)).float()
    out = []
    for i in range(0, query.shape[0], CHUNK):
        x = F.normalize(query[i:i + CHUNK].float(), dim=-1)
        out.append(TIP_LOGIT_SCALE * x @ text.T + alpha * (torch.exp(-(beta - beta * (x @ Kc.T))) @ Vc))
    return torch.cat(out)


# --------------------------------------------------------------------------------------- dispatch
def _scores(name, query, blocks, is_base, text, base_key):
    if name == "simpleshot":
        return simpleshot_scores(query, blocks, is_base)
    if name == "fecam":
        return fecam_scores(query, blocks, base_key)
    if name == "ranpac":
        return ranpac_scores(query, blocks, is_base, base_key)
    if name == "tip_adapter":
        return tip_scores(query, blocks, is_base, text, base_key)
    raise ValueError(name)


def extra_pseudo_scores(name: str, bundle, query: torch.Tensor, session: Mapping) -> torch.Tensor:
    """Base-only pseudo-session: pseudo-base blocks are the statistic rows, pseudo-new blocks the supports."""
    base_key = "pseudo:%s:%s" % (bundle.ds, _key_of(session["pb_rows"]))
    return _scores(name, query, list(session["lab"]), session["isb"],
                   F.normalize(bundle.text_names[session["ids"]].float(), dim=-1), base_key)


def extra_target_scores(name: str, bundle, query, feats_by_class, support_state, count, num_base):
    blocks = [feats_by_class[c] if c < int(num_base) else support_state["support_by_class"][c]
              for c in range(int(count))]
    is_base = torch.arange(int(count), device=query.device) < int(num_base)
    base_key = "target:%s:%d" % (bundle.ds, int(num_base))
    return _scores(name, query, blocks, is_base, F.normalize(bundle.text_names[:int(count)].float(), dim=-1), base_key)
