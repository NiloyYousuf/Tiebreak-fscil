"""OJCS matched ablation harness -- shared numerics.

The data-derived anchor and the TIEBREAK score are copied verbatim from
``experiments/clef_ablations/code/stage3.py`` (itself gated against the frozen
CLEF anchor/TIEBREAK rows), then generalised so that every final-requested arm
runs inside ONE session loop on the SAME regenerated 20-seed support draws.
No mean is ever copied across harnesses and no arm is evaluated on rows that a
comparison arm did not also see.

Covers OJCS-E014/E015/E016/E025/E026/E027/E029/E030/E031.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

DEV = "cuda" if torch.cuda.is_available() else "cpu"
# The frozen legacy module chdir()s on import, so pin this package's directory
# absolutely before that happens or sibling imports break.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = Path(os.environ.get("BIMC_ROOT", "${BIMC_ROOT}"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "iterative-refinement" / "second-stage"))

import run_unified_legacy_transfer_matrix as frozen  # noqa: E402

portable, SPECS = frozen.portable, frozen.SPECS

MAPS = ROOT / "experiments/clef_ablations/support_maps"
OUT = ROOT / "experiments/ojcs_ablations"

DATASETS = ("cifar100", "cub200", "miniimagenet")

# ---------------------------------------------------------------- constants
# Frozen data-derived anchor constants (paper Tables 1-2).
DERIVED = {
    "cifar100":     dict(alpha=0.7177773536, beta=0.5636471256, kappa=0.772974, gb=1.0, gi=5.0),
    "cub200":       dict(alpha=0.7978265826, beta=0.3120682185, kappa=0.066772, gb=0.5, gi=2.5),
    "miniimagenet": dict(alpha=0.6957437267, beta=0.7053779518, kappa=0.0,      gb=1.0, gi=2.5),
}
# Inherited BiMC-Ens operating values: alpha/beta are the hand-set pair carried
# in stage3.HAND; the covariance loadings are configs/trainers/bimc.yaml
# GAMMA_BASE / GAMMA_INC.
INHERITED_AB = {"cifar100": (0.6, 0.65), "cub200": (0.8, 0.3), "miniimagenet": (0.6, 0.65)}
INHERITED_GB, INHERITED_GI = 1.0, 5.0

# Deployed TIEBREAK operating quantities.
TIEBREAK = {
    "cifar100":     dict(K=11, ca=328, cn=480, nuD=2.0, etaN=0.526970, etaB=0.051133),
    "cub200":       dict(K=9,  ca=263, cn=800, nuD=2.0, etaN=0.428022, etaB=0.036919),
    "miniimagenet": dict(K=10, ca=447, cn=480, nuD=0.0, etaN=0.464106, etaB=0.045033),
}
TARGET_ANCHOR = {"cifar100": 76.452, "cub200": 76.526, "miniimagenet": 93.505}
TARGET_TIEBREAK = {"cifar100": 76.791, "cub200": 76.979, "miniimagenet": 93.657}


def gate_q(ds):
    """Deployed gate coverage fraction q = ca/cn."""
    return TIEBREAK[ds]["ca"] / TIEBREAK[ds]["cn"]


def kappa_d(R, d):
    Rb = R.clamp(0.0, 0.999)
    return Rb * (d - Rb ** 2) / (1.0 - Rb ** 2).clamp_min(1e-8)


# ------------------------------------------------------------------ loading
class Bundle:
    """Everything a dataset needs, loaded once and held on device."""

    def __init__(self, ds, need_maps=True, map_dir=None, map_shots=5,
                 seeds=tuple(range(1, 21)), pair_cache=None,
                 fill_missing_pair=False):
        self.ds = ds
        spec = SPECS[ds]
        cache = torch.load(ROOT / ("bimc_cache_%s.pt" % ds), map_location="cpu", weights_only=False)
        tr_raw, te_raw, te_lab = portable.load_features(spec["feature_cache"])
        l14 = torch.load(ROOT / spec["vitl_cache"], map_location="cpu", weights_only=False)

        self.train_f = F.normalize(tr_raw.float(), dim=-1).to(DEV)
        self.test_f = F.normalize(te_raw.float(), dim=-1).to(DEV)
        self.test_y = te_lab.long().to(DEV)
        self.tr_y = l14["train_labels"].long().to(DEV)
        self.d = int(self.train_f.shape[1])
        self.nb = int(cache["num_base"])
        self.ncls = int(cache["text_features"].shape[0])

        pair_path = Path(pair_cache) if pair_cache else ROOT / spec["pair_cache"]
        pp = torch.load(pair_path, map_location="cpu", weights_only=False)["pair_proto"]
        if tuple(pp.shape) != (self.ncls, self.ncls, self.d):
            raise RuntimeError(
                "pair-cache shape mismatch: %s %s" % (pair_path, tuple(pp.shape))
            )
        if fill_missing_pair:
            # Match the frozen BiMC/TIEBREAK loader exactly: an absent directed
            # pair prompt falls back to the normalized source-class name.
            missing = pp.norm(dim=-1) == 0
            missing.fill_diagonal_(False)
            if bool(missing.any()):
                rows = missing.nonzero(as_tuple=False)[:, 0]
                name_rows = F.normalize(cache["text_features"].float(), dim=-1)
                pp[missing] = name_rows[rows]
        self.H_all = F.normalize(pp.float(), dim=-1).to(DEV)
        self.pair_cache_path = str(pair_path)

        names = F.normalize(cache["text_features"].float(), dim=-1).to(DEV)
        dproto = F.normalize(cache["description_proto"].float(), dim=-1).to(DEV)
        self.text_names = names
        self.description_proto = dproto
        dres = cache["desc_resultant"].float().to(DEV)
        rho_t = kappa_d(dres, self.d)
        # deployed text prototype: resultant-precision mixture
        self.t_resultant = F.normalize(
            float(rho_t[:self.nb].mean()) * names + rho_t.unsqueeze(1) * dproto, dim=-1)
        # inherited text prototype: the pipeline's lambda_t name/description mixture
        lam_t = float(cache["lambda_t"]) if "lambda_t" in cache else 0.5
        self.lambda_t = lam_t
        self.t_inherited = F.normalize((1.0 - lam_t) * names + lam_t * dproto, dim=-1)
        # Exact matched BiMC-Ens novel-prototype calibration.  These values are
        # part of the inherited scorer and must remain untouched in the
        # matched-anchor TIEBREAK experiment.
        self.lambda_i = float(cache["lambda_i"])
        self.tau = float(cache["tau"])

        dfeat = F.normalize(cache["description_features"].float(), dim=-1).to(DEV)
        dtgt = cache["description_targets"].long().to(DEV)
        self.dblocks = []
        for c in range(self.ncls):
            blk = dfeat[dtgt == c]
            self.dblocks.append(blk if blk.numel() else dproto[c:c + 1])

        self.base_v = F.normalize(
            torch.stack([self.train_f[self.tr_y == c].sum(0) for c in range(self.nb)]), dim=-1)
        self.base_L = [self.train_f[self.tr_y == c] for c in range(self.nb)]
        base_rows = self.train_f[self.tr_y < self.nb]
        self.S0 = torch.cov(base_rows.double().T)
        self.M0 = int(base_rows.shape[0])
        retained = [
            self.train_f, self.test_f, self.test_y, self.tr_y, self.H_all,
            self.text_names, self.description_proto, self.t_resultant,
            self.t_inherited, self.base_v, self.S0,
        ] + self.dblocks
        self.retained_feature_state_bytes = sum(
            int(t.numel() * t.element_size()) for t in retained
        )
        self.encoded_pair_tensor_bytes = int(
            self.H_all.numel() * self.H_all.element_size()
        )
        self.asset_file_bytes = {}
        for key in ("feature_cache", "pair_cache", "vitl_cache"):
            path = pair_path if key == "pair_cache" else ROOT / spec[key]
            self.asset_file_bytes[key] = int(path.stat().st_size)

        self.maps = {}
        rng = tuple(seeds) if need_maps else (1,)
        source = Path(map_dir) if map_dir else MAPS
        for s in rng:
            name = (
                "support_%s_k%d_seed%d.json" % (ds, int(map_shots), s)
                if map_dir else "support_%s_seed%d.json" % (ds, s)
            )
            path = source / name
            if not path.is_file():
                raise FileNotFoundError("missing verified support map: %s" % path)
            payload = json.load(open(path))
            if payload.get("dataset") != ds or int(payload.get("seed", s)) != int(s):
                raise RuntimeError("support-map identity mismatch: %s" % path)
            if map_dir and int(payload.get("shots", -1)) != int(map_shots):
                raise RuntimeError("support-map shot mismatch: %s" % path)
            if float(payload.get("reconstruction_error", 0.0)) > 1e-5:
                raise RuntimeError("unverified support map: %s" % path)
            self.maps[s] = payload
        # the dataset's own incremental schedule, reused by the base-only
        # pseudo-episodes so they grow exactly as deployment does
        self.nsessions = len(self.maps[1]["task_novel_classes"])

    def support(self, seed):
        if seed not in self.maps:
            raise KeyError("support seed %s was not loaded" % seed)
        m = self.maps[seed]
        sup = {int(k): torch.tensor(v, device=DEV) for k, v in m["support_by_class"].items()}
        tasks = {int(k): list(map(int, v)) for k, v in m["task_novel_classes"].items()}
        return sup, tasks


# ------------------------------------------------------------- anchor family
def novel_prototype(Zc, base_v, kappa, d, mode, lambda_i=None, tau=None):
    """Novel-class prototype.

    mode='derived'        deployed transport + resultant precision
    mode='uniform_donors' identical but with uniform donor weights (kappa=0)
    mode='support_only'   plain normalised support prototype, no transport
    mode='bimc'           inherited BiMC soft calibration, unchanged
    """
    u = F.normalize(Zc.sum(0), dim=-1)
    if mode == "support_only":
        return u
    if mode == "bimc":
        if lambda_i is None or tau is None:
            raise ValueError("BiMC novel calibration requires lambda_i and tau")
        weights = torch.softmax((u.unsqueeze(0) @ base_v.T) * float(tau), dim=1)
        prior = F.normalize(weights @ base_v, dim=-1).squeeze(0)
        return F.normalize(
            (1.0 - float(lambda_i)) * u + float(lambda_i) * prior,
            dim=-1,
        )
    ka = 0.0 if mode == "uniform_donors" else kappa
    sim = base_v @ u
    z = (sim - sim.mean()) / sim.std(unbiased=False).clamp_min(1e-12)
    pi = torch.softmax(ka * z, dim=0)
    mix = (pi.unsqueeze(1) * base_v).sum(0)
    return F.normalize(
        Zc.shape[0] * kappa_d(Zc.mean(0).norm(), d) * u
        + kappa_d(mix.norm(), d) * F.normalize(mix, dim=-1), dim=-1)


class AnchorCfg(dict):
    """Anchor arm definition.

    family : 'clef' | 'ncm' | 'lda'
    alpha, beta                    : floats (clef only)
    experts: 'full' | 'fused' | 'aux'
    text   : 'resultant' | 'inherited'
    cov    : 'on' | 'off'          ('off' routes base classes to the description expert)
    novel  : 'derived' | 'uniform_donors' | 'support_only' | 'bimc'
    load   : 'derived' | 'inherited'
    """

    def key(self):
        return (self["family"], round(self.get("alpha", -1), 10), round(self.get("beta", -1), 10),
                self.get("experts"), self.get("text"), self.get("cov"),
                self.get("novel"), self.get("load"))


def anchor_defaults(ds, **over):
    p = DERIVED[ds]
    cfg = AnchorCfg(family="clef", alpha=p["alpha"], beta=p["beta"], experts="full",
                    text="resultant", cov="on", novel="derived", load="derived")
    cfg.update(over)
    return cfg


def anchor_scores(B, Z, ids, V, Pinv, t_all, cfg, isb):
    """Anchor score matrix, rows=queries, cols=`ids` order.

    `isb` is a boolean mask over `ids` marking base-role classes, so the same
    code serves real sessions and base-only pseudo-episodes.
    """
    fam = cfg["family"]
    if fam == "ncm":
        return Z @ V.T
    if fam == "lda":
        ZP, VP = Z @ Pinv, V @ Pinv
        return -((ZP * Z).sum(1, keepdim=True) - 2 * (ZP @ V.T)
                 + (VP * V).sum(1).unsqueeze(0)) / B.d

    al, be = cfg["alpha"], cfg["beta"]
    Fc = F.normalize(be * t_all[ids] + (1 - be) * V, dim=-1)
    qF = torch.softmax(Z @ Fc.T, dim=1)
    if cfg["experts"] == "fused":
        return qF
    qR = torch.softmax(
        torch.stack([(Z @ B.dblocks[int(c)].T).max(1).values for c in ids.tolist()], 1), dim=1)
    if cfg["cov"] == "off":
        aux = qR
    else:
        ZP, VP = Z @ Pinv, V @ Pinv
        maha = -((ZP * Z).sum(1, keepdim=True) - 2 * (ZP @ V.T)
                 + (VP * V).sum(1).unsqueeze(0)) / B.d
        qS = torch.softmax(maha, dim=1)
        aux = torch.where(isb.unsqueeze(0), qS, qR)
    if cfg["experts"] == "aux":
        return aux
    return al * qF + (1 - al) * aux


# --------------------------------------------------------------- TIEBREAK parts
def pair_stats(ids, A, labfeats, nuD, d, explicit_other=False):
    """Class-conditional moments on A[i,j].

    The deployed antisymmetric axis can reuse the reverse cell for the class-j
    distribution. Directed prompt controls request the explicit distribution
    on the same axis instead.
    """
    C = ids.numel()
    mu = torch.zeros(C, C, device=A.device)
    s2r = torch.zeros(C, C, device=A.device)
    Ns = torch.zeros(C, device=A.device)
    resid, total = 0.0, 0
    for i in range(C):
        L = labfeats[i]
        Ns[i] = L.shape[0]
        m = L.mean(0)
        resid = resid + float(((L - m) ** 2).sum())
        total += L.shape[0]
        Y = L @ A[i].T
        mu[i] = Y.mean(0)
        s2r[i] = Y.var(0, unbiased=False)
    sig_e = resid / (d * max(total, 1))
    varpi = sig_e * (A ** 2).sum(-1)
    di = (Ns - 1).clamp_min(1.0).unsqueeze(1)
    s2 = (di * s2r + nuD * varpi) / (di + nuD) + 1e-6
    if not explicit_other:
        return mu, s2

    mu_other = torch.zeros(C, C, device=A.device)
    s2r_other = torch.zeros(C, C, device=A.device)
    for j in range(C):
        Y = labfeats[j] @ A[:, j].T
        mu_other[:, j] = Y.mean(0)
        s2r_other[:, j] = Y.var(0, unbiased=False)
    dj = (Ns - 1).clamp_min(1.0).unsqueeze(0)
    s2_other = (dj * s2r_other + nuD * varpi) / (dj + nuD) + 1e-6
    return mu, s2, mu_other, s2_other


def class_agreement(H, labfeats):
    """Symmetric prompt/support agreement edge weights and support reliability."""
    C = H.shape[0]
    zbar = torch.stack([F.normalize(L.mean(0), dim=-1) for L in labfeats])
    rho = torch.stack([L.mean(0).norm() for L in labfeats])
    o = ((1.0 + (H * zbar.unsqueeze(1)).sum(-1)) / 2.0).clamp(0, 1)
    e = (o * o.T).sqrt()
    e.fill_diagonal_(0.0)
    return e, rho


def prompt_axis(H, mode="antisym"):
    """Construct the frozen pair direction for a prompt-structure arm."""
    if mode == "antisym":
        axis = H - H.transpose(0, 1)
    elif mode == "forward":
        axis = H.clone()
    elif mode == "reverse":
        axis = -H.transpose(0, 1)
    elif mode == "directed_mean":
        # Mean of the forward direction and sign-aligned reverse. This is half
        # the antisymmetric axis, so independent strength derivation should
        # expose the expected scale reparameterization.
        axis = 0.5 * (H - H.transpose(0, 1))
    else:
        raise ValueError("unknown prompt-axis mode: %s" % mode)
    idx = torch.arange(H.shape[0], device=H.device)
    axis[idx, idx] = 0.0
    return axis


def margin_threshold(s0_base, q):
    """m-hat = midpoint order statistic of labelled-base top-two margins at coverage q."""
    top2 = s0_base.topk(2, dim=1).values
    m = (top2[:, 0] - top2[:, 1]).sort().values
    N = m.numel()
    a = max(1, min(N - 1, math.ceil(q * N)))
    return float((m[a - 1] + m[a]) / 2.0)


def pair_bonus(Y, MU, S2, MUj, S2j, stat, pooled_global=None):
    if stat == "cosine":
        return Y
    if stat in ("lr", "lr_raw"):
        lr = (-0.5 * torch.log(S2 / S2j)
              - (Y - MU) ** 2 / (2 * S2) + (Y - MUj) ** 2 / (2 * S2j))
        return lr if stat == "lr_raw" else torch.tanh(0.5 * lr)
    if stat == "lr_pooled":
        Sp = 0.5 * (S2 + S2j)
        return torch.tanh(0.5 * ((MU - MUj) * (Y - 0.5 * (MU + MUj)) / Sp))
    if stat == "lda":
        Sp = pooled_global
        return torch.tanh(0.5 * ((MU - MUj) * (Y - 0.5 * (MU + MUj)) / Sp))
    raise ValueError(stat)


class TieBreakParts:
    """Per-query TIEBREAK pieces that do not depend on the correction strengths."""

    __slots__ = ("u", "cols", "gate", "facN", "facB", "zeta", "s0")

    def __init__(self, u, cols, gate, facN, facB, zeta, s0):
        self.u, self.cols, self.gate = u, cols, gate
        self.facN, self.facB = facN, facB
        self.zeta, self.s0 = zeta, s0

    def score(self, etaN, etaB):
        return self.u + self.gate * (etaN * self.facN + etaB * self.facB)


def tiebreak_parts(s0, Z, ids, H, A, st, cfg, mhat, isb, pooled_global=None):
    """cfg keys: K, gate, stat, agree, rel, roles.  `isb` marks base-role classes."""
    n, C = Z.shape[0], ids.numel()
    K = C if cfg["K"] == "all" else min(int(cfg["K"]), C)
    top = s0.topk(K, dim=1)
    zeta, cols = top.values, top.indices
    u = (zeta - zeta.mean(1, keepdim=True)) / zeta.std(1, unbiased=False, keepdim=True).clamp_min(1e-6)

    if cfg["gate"] == "open":
        gate = torch.ones(n, 1, device=Z.device)
    elif cfg["gate"] == "closed":
        gate = torch.zeros(n, 1, device=Z.device)
    else:
        t2 = s0.topk(2, dim=1).values
        gate = (t2[:, 0] - t2[:, 1] <= mhat).float().unsqueeze(1)

    mu, s2 = st["mu"], st["s2"]
    e, rho = st["e"], st["rho"]
    Aflat = A.reshape(C * C, A.shape[-1])
    eye = torch.eye(K, device=Z.device, dtype=torch.bool).unsqueeze(0)
    valid = torch.ones(C, C, device=Z.device)
    valid.fill_diagonal_(0.0)
    W = e if cfg["agree"] else valid
    bothbase = (isb.unsqueeze(1) & isb.unsqueeze(0)).float()
    roles = cfg["roles"]
    maskN = valid if roles == "shared" else (1.0 - bothbase)
    maskB = bothbase
    WN, WB = W * maskN, W * maskB

    facN = torch.zeros(n, K, device=Z.device)
    facB = torch.zeros(n, K, device=Z.device)
    # Bound the (chunk, K, K) working set.  The all-classes shortlist arm makes
    # K equal to the class count (200 on CUB), and pair_bonus holds several
    # tensors of that shape at once, so keep the chunk small enough that the
    # whole arm fits comfortably beside the other arms' cached state.
    step = max(1, min(n, int(4e7 // max(K * K, 1))))
    for a in range(0, n, step):
        b = min(n, a + step)
        m = b - a
        cc = cols[a:b]
        ci = cc.unsqueeze(2).expand(m, K, K)
        cj = cc.unsqueeze(1).expand(m, K, K)
        flat = (ci * C + cj).reshape(m, K * K)
        Y = (Z[a:b] @ Aflat.T).gather(1, flat).view(m, K, K)
        MU, S2 = mu[ci, cj], s2[ci, cj]
        if "mu_other" in st:
            MUj, S2j = st["mu_other"][ci, cj], st["s2_other"][ci, cj]
        else:
            MUj, S2j = -mu[cj, ci], s2[cj, ci]
        bon = pair_bonus(Y, MU, S2, MUj, S2j, cfg["stat"], pooled_global)
        bon = bon.masked_fill(eye, 0.0)
        del Y, MU, S2, MUj, S2j

        def fac(Wm):
            Wk = Wm[ci, cj].masked_fill(eye, 0.0)
            out = (Wk * bon).sum(2) / Wk.sum(2).clamp_min(1e-6)
            return rho[cc] * out if cfg["rel"] else out

        if roles in ("shared", "novel_only", "separate"):
            facN[a:b] = fac(WN)
        if roles in ("base_only", "separate"):
            facB[a:b] = fac(WB)
        del bon
    return TieBreakParts(u, cols, gate, facN, facB, zeta, s0)


def tiebreak_defaults(ds, **over):
    cfg = dict(K=TIEBREAK[ds]["K"], gate="derived", stat="lr", agree=True, rel=True,
               roles="separate", nuD=TIEBREAK[ds]["nuD"], axis="raw",
               axis_mode="antisym", q=gate_q(ds))
    cfg.update(over)
    return cfg


# ------------------------------------------------------------------ metrics
def harmonic(a, b):
    return 0.0 if (a + b) <= 0 else 2.0 * a * b / (a + b)


def paired_ci(diffs):
    """Paired mean difference with a Student-t 95% interval and W/T/L counts."""
    n = len(diffs)
    if n == 0:
        return dict(mean=None, ci95=[None, None], wtl=[0, 0, 0], n=0)
    m = sum(diffs) / n
    if n == 1:
        return dict(mean=m, ci95=[None, None], wtl=[int(m > 0), int(m == 0), int(m < 0)], n=1)
    var = sum((x - m) ** 2 for x in diffs) / (n - 1)
    se = math.sqrt(var / n)
    tcrit = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365,
             9: 2.306, 10: 2.262, 11: 2.228, 12: 2.201, 13: 2.179, 14: 2.160,
             15: 2.145, 16: 2.131, 17: 2.120, 18: 2.110, 19: 2.101, 20: 2.093}.get(n, 1.96)
    return dict(mean=m, ci95=[m - tcrit * se, m + tcrit * se],
                wtl=[sum(1 for x in diffs if x > 0), sum(1 for x in diffs if x == 0),
                     sum(1 for x in diffs if x < 0)], n=n, se=se)


def ece_stats(conf, correct, nbins=15):
    """Fixed-width ECE/MCE, adaptive (equal-mass) ECE, correctness Brier, reliability bins."""
    conf = conf.detach().float().cpu()
    correct = correct.detach().float().cpu()
    n = conf.numel()
    out = {"n": int(n), "acc": float(correct.mean()), "mean_conf": float(conf.mean()),
           "brier_correctness": float(((conf - correct) ** 2).mean())}
    edges = torch.linspace(0, 1, nbins + 1)
    ece, mce, bins = 0.0, 0.0, []
    for i in range(nbins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        m = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        cnt = int(m.sum())
        if cnt == 0:
            bins.append({"lo": lo, "hi": hi, "count": 0, "acc": None, "conf": None})
            continue
        a, c = float(correct[m].mean()), float(conf[m].mean())
        gap = abs(a - c)
        ece += cnt / n * gap
        mce = max(mce, gap)
        bins.append({"lo": lo, "hi": hi, "count": cnt, "acc": a, "conf": c})
    out["ece"] = ece
    out["mce"] = mce
    out["reliability"] = bins
    order = conf.argsort()
    ada, k = 0.0, nbins
    for i in range(k):
        idx = order[i * n // k:(i + 1) * n // k]
        if idx.numel() == 0:
            continue
        ada += idx.numel() / n * abs(float(correct[idx].mean()) - float(conf[idx].mean()))
    out["ece_adaptive"] = ada
    return out
