# ARCHIVE: the verbatim RanPAC (per-task ridge) and Tip-Adapter (all-rows cache) rules, kept only to reproduce
# the S1 Text diagnostic (run_diagnostics.sh). The results use extra_anchors.py.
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
  ViT-B/16 table): h(x) = ReLU(x W), W ~ N(0, 1) of size d x 10000 (fixed seed); cumulative
  G = sum h h^T and Q = sum h y^T over all labelled rows; logits = h(x) (G + lambda I)^-1 Q with
  lambda chosen per task from 10^-8..10^8 by an 80/20 split of that task's labelled rows.
* Tip-Adapter, training-free (Zhang et al., ECCV 2022): logits = 100 x T^T + alpha exp(-beta(1 - x K^T)) V
  with the cache K of all labelled features and one-hot V; (alpha, beta) searched on the official
  ImageNet grid (search_scale [7, 3], search_step [200, 20]) on an 80/20 split of base-session rows.

Exact solves use float64. The expensive base-session pieces (eigendecompositions, covariance
pseudo-inverses, Tip-Adapter search) are cached per base-session identity.
"""
from __future__ import annotations

import hashlib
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
    "ranpac": {"implementation": "RanPAC without first-session adaptation", "M": 10000,
               "projection": "N(0,1), seed 0", "nonlinearity": "ReLU",
               "ridge_grid": "10^-8..10^8", "ridge_split": "80/20 of each task's labelled rows"},
    "tip_adapter": {"implementation": "training-free Tip-Adapter", "clip_logit_scale": 100.0,
                    "search": "ImageNet grid, beta 200 x alpha 20, 80/20 split of base-session rows"},
}

FECAM_ALPHA1 = 1.0
FECAM_ALPHA2 = 1.0
RANPAC_M = 10000
RANPAC_SEED = 0
RANPAC_RIDGES = 10.0 ** np.arange(-8, 9)
TIP_SEARCH_SCALE = (7.0, 3.0)
TIP_SEARCH_STEP = (200, 20)
TIP_LOGIT_SCALE = 100.0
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


def _gram(x: torch.Tensor, labels: torch.Tensor, n_cls: int):
    G = torch.zeros((RANPAC_M, RANPAC_M), dtype=torch.float64, device=DEV)
    Q = torch.zeros((RANPAC_M, n_cls), dtype=torch.float64, device=DEV)
    for s in range(0, x.shape[0], CHUNK):
        h = _h(x[s:s + CHUNK]).double()
        G += h.T @ h
        Q += h.T @ F.one_hot(labels[s:s + CHUNK], n_cls).double()
    return G, Q


def _ridge_primal(x, labels, n_cls, key):
    """Ridge choice on a many-row task (the base session): primal form via one eigendecomposition."""
    fit, hold = _split(x.shape[0], key)
    G, Q = _gram(x[fit], labels[fit], n_cls)
    s, V = torch.linalg.eigh(G)
    VtQ = V.T @ Q
    del G
    losses = []
    Hh = _h(x[hold]).double()
    Yh = F.one_hot(labels[hold], n_cls).double()
    HV = Hh @ V
    for r in RANPAC_RIDGES:
        pred = HV @ (VtQ / (s + float(r))[:, None])
        losses.append(float(((pred - Yh) ** 2).mean()))
    return float(RANPAC_RIDGES[int(np.argmin(losses))])


def _ridge_dual(x, labels, n_cls, key):
    """Ridge choice on a few-row task (a new session): identical estimator in kernel form."""
    fit, hold = _split(x.shape[0], key)
    Hf = _h(x[fit]).double()
    Hh = _h(x[hold]).double()
    Yf = F.one_hot(labels[fit], n_cls).double()
    Yh = F.one_hot(labels[hold], n_cls).double()
    Kff = Hf @ Hf.T
    Khf = Hh @ Hf.T
    eye = torch.eye(Kff.shape[0], dtype=Kff.dtype, device=Kff.device)
    losses = []
    for r in RANPAC_RIDGES:
        pred = Khf @ torch.linalg.solve(Kff + float(r) * eye, Yf)
        losses.append(float(((pred - Yh) ** 2).mean()))
    return float(RANPAC_RIDGES[int(np.argmin(losses))])


def ranpac_scores(query, blocks, is_base, base_key, stream_state):
    n = len(blocks)
    base_idx = [j for j, b in enumerate(is_base.tolist()) if b]
    new_idx = [j for j, b in enumerate(is_base.tolist()) if not b]
    xb = torch.cat([blocks[j] for j in base_idx]).float()
    yb = torch.cat([torch.full((blocks[j].shape[0],), i, device=DEV, dtype=torch.long)
                    for i, j in enumerate(base_idx)])
    kb = ("ranpac_base", base_key)
    if kb not in _CACHE:
        G, Q = _gram(xb, yb, len(base_idx))
        s, V = torch.linalg.eigh(G)
        del G
        lam0 = _ridge_primal(xb, yb, len(base_idx), base_key)
        _put("ranpac_base", kb, (s, V, Q, lam0))
    s, V, Qb, lam0 = _CACHE[kb]
    # task bookkeeping: the classes new at this session are those not seen at the previous call
    novel_keys = {j: _key_of(blocks[j][:8]) for j in new_idx}
    prev, prev_lam = stream_state.get(base_key, (set(), lam0))
    cur = set(novel_keys.values())
    if cur == prev:                      # the same session scored again: keep its ridge
        lam = prev_lam
    else:
        if not prev <= cur:              # a new stream (next seed or episode) starts
            prev = set()
        task = [j for j in new_idx if novel_keys[j] not in prev]
        if task:
            xt = torch.cat([blocks[j] for j in task]).float()
            yt = torch.cat([torch.full((blocks[j].shape[0],), i, device=DEV, dtype=torch.long)
                            for i, j in enumerate(task)])
            lam = _ridge_dual(xt, yt, len(task), "|".join(sorted(novel_keys[j] for j in task)))
        else:
            lam = lam0
    stream_state[base_key] = (cur, lam)
    # Q over all classes in session order; G = G_base + U^T U (U: projected supports), solved by Woodbury
    Q = torch.zeros((RANPAC_M, n), dtype=torch.float64, device=DEV)
    for i, j in enumerate(base_idx):
        Q[:, j] = Qb[:, i]
    U = None
    if new_idx:
        U = torch.cat([_h(blocks[j]).double() for j in new_idx])
        col = torch.cat([torch.full((blocks[j].shape[0],), j, device=DEV, dtype=torch.long) for j in new_idx])
        Q += U.T @ F.one_hot(col, n).double()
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


def _tip_search(blocks, text, key):
    """Official alpha/beta grid search, on an 80/20 split of each base class's labelled rows."""
    keys, vals, qx, qy = [], [], [], []
    for c, b in enumerate(blocks):
        fit, hold = _split(b.shape[0], key + ":%d" % c)
        keys.append(b[fit]); vals.append(torch.full((fit.numel(),), c, device=DEV, dtype=torch.long))
        qx.append(b[hold]); qy.append(torch.full((hold.numel(),), c, device=DEV, dtype=torch.long))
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
    Kc = F.normalize(torch.cat(blocks).float(), dim=-1)
    Vc = F.one_hot(torch.cat([torch.full((b.shape[0],), j, device=DEV, dtype=torch.long)
                              for j, b in enumerate(blocks)]), len(blocks)).float()
    out = []
    for i in range(0, query.shape[0], CHUNK):
        x = F.normalize(query[i:i + CHUNK].float(), dim=-1)
        out.append(TIP_LOGIT_SCALE * x @ text.T + alpha * (torch.exp(-(beta - beta * (x @ Kc.T))) @ Vc))
    return torch.cat(out)


# --------------------------------------------------------------------------------------- dispatch
_STREAM_STATE: dict = {}


def _scores(name, query, blocks, is_base, text, base_key):
    if name == "simpleshot":
        return simpleshot_scores(query, blocks, is_base)
    if name == "fecam":
        return fecam_scores(query, blocks, base_key)
    if name == "ranpac":
        return ranpac_scores(query, blocks, is_base, base_key, _STREAM_STATE)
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
