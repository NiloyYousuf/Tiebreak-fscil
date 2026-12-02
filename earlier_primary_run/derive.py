"""Base-only derivation of the TIEBREAK operating quantities.

Preregistered procedure (identical for every arm and every anchor, so that no
control is handicapped by inheriting BiMC-Ens numbers):

  1. Build R base-only pseudo-FSCIL episodes.  Half of the labelled base
     classes act as pseudo-base (full training rows available), half act as
     pseudo-novel (the requested number of support rows only).  Nothing outside the labelled base
     split is touched: no novel-session row, no query/test row, no target label.
  2. Inside each episode compute the arm's own anchor, its own labelled-base
     margin threshold at coverage q, and its own TIEBREAK factors.
  3. Choose (K, q, nu_D) and solve the correction strengths by minimising the
     class-balanced conditional negative log-likelihood of the true class over
     the shortlist -- the decision set the method actually ranks.  The problem
     is convex in the strengths; the solution is reported with its gradient
     (KKT) check and the shortlist coverage it was fitted under.

Rows whose true class falls outside the shortlist cannot contribute a finite
conditional likelihood; they are excluded from the objective and reported as
the coverage statistic instead of being silently dropped.
"""
from __future__ import annotations

import hashlib
import math

import torch
import torch.nn.functional as F
from scipy.optimize import minimize

from core import (DEV, DERIVED, TIEBREAK, anchor_scores, class_agreement, tiebreak_parts,
                  kappa_d, margin_threshold, novel_prototype, pair_stats,
                  prompt_axis)

R_EPISODES = 6
SHOTS = 5
QUERY_CAP = 120


def _seed(ds, r):
    h = hashlib.sha256(("ojcs-pseudo|%s|%d" % (ds, r)).encode()).hexdigest()
    return int(h[:8], 16)


_EPI_CACHE = {}


def build_episode(B, r, acfg, shots=SHOTS):
    """One base-only pseudo-FSCIL episode (cached: depends only on novel/load)."""
    ck = (B.ds, r, acfg["novel"], acfg["load"], int(shots))
    if ck in _EPI_CACHE:
        return _EPI_CACHE[ck]
    ep = _build_episode(B, r, acfg, int(shots))
    _EPI_CACHE[ck] = ep
    return ep


def _build_episode(B, r, acfg, shots=SHOTS):
    """A base-only replica of the deployment schedule.

    The labelled base classes are split into pseudo-base and pseudo-novel using
    the dataset's OWN base fraction (nb/ncls), and the pseudo-novel classes
    arrive over the dataset's OWN number of incremental sessions.  The class
    count therefore grows exactly as it does at deployment, which is what makes
    a strength derived here transferable to the real sessions.
    """
    nb, d = B.nb, B.d
    g = torch.Generator().manual_seed(_seed(B.ds, r))
    nsess = B.nsessions
    n_pb = max(1, int(round(nb * B.nb / B.ncls)))
    per = max(1, (nb - n_pb) // nsess)
    n_pb = nb - per * nsess
    perm = torch.randperm(nb, generator=g)
    pbase = sorted(perm[:n_pb].tolist())
    novel_seq = [sorted(perm[n_pb + i * per: n_pb + (i + 1) * per].tolist())
                 for i in range(nsess)]

    rows_by_c = {c: (B.tr_y == c).nonzero(as_tuple=True)[0] for c in range(nb)}
    sup_by_c = {}
    for grp in novel_seq:
        for c in grp:
            idx = rows_by_c[c]
            if idx.numel() <= shots:
                raise RuntimeError(
                    "%s pseudo class %d has %d rows for %d shots" %
                    (B.ds, c, idx.numel(), shots)
                )
            pick = torch.randperm(idx.numel(), generator=g)[:shots]
            sup_by_c[c] = idx[pick.to(idx.device)]

    # A pseudo-base class must not both DEFINE the class-conditional pair
    # statistics and supply fitting queries: at deployment the queries are test
    # rows, disjoint from every labelled row that builds the prototypes, the
    # covariance and the pair moments.  Split each pseudo-base class in half so
    # the derivation sees genuinely out-of-sample evidence; without this the
    # correction looks far more reliable than it is and the fitted strength is
    # biased upward.  Pseudo-novel classes are already disjoint (the requested support
    # shots define them, the remaining rows are queried).
    stat_rows, query_rows = {}, {}
    for c in range(nb):
        idx = rows_by_c[c]
        if c in sup_by_c:
            stat_rows[c] = sup_by_c[c]
            m = torch.ones(idx.numel(), dtype=torch.bool, device=idx.device)
            m[torch.isin(idx, sup_by_c[c])] = False
            query_rows[c] = idx[m]
        else:
            perm_c = torch.randperm(idx.numel(), generator=g).to(idx.device)
            half = max(1, idx.numel() // 2)
            stat_rows[c] = idx[perm_c[:half]]
            query_rows[c] = idx[perm_c[half:]]

    ka = DERIVED[B.ds]["kappa"]
    gb = DERIVED[B.ds]["gb"] if acfg["load"] == "derived" else 1.0
    gi = DERIVED[B.ds]["gi"] if acfg["load"] == "derived" else 5.0
    eyeD = torch.eye(d, dtype=torch.float64, device=DEV)

    pbase_v = F.normalize(
        torch.stack([B.train_f[stat_rows[c]].sum(0) for c in pbase]), dim=-1)
    V, lab = {}, {}
    for j, c in enumerate(pbase):
        V[c] = pbase_v[j]
        lab[c] = B.train_f[stat_rows[c]]

    pb_rows = torch.cat([stat_rows[c] for c in pbase])
    Xb = B.train_f[pb_rows]
    Sb = torch.cov(Xb.double().T)
    num = Xb.shape[0] * (Sb + gb * torch.trace(Sb) / d * eyeD)
    den = Xb.shape[0]

    sessions, seen = [], list(pbase)
    for t in range(nsess + 1):
        if t > 0:
            grp = novel_seq[t - 1]
            Zs = []
            for c in grp:
                Zc = B.train_f[sup_by_c[c]]
                lab[c] = Zc
                Zs.append(Zc)
                V[c] = novel_prototype(
                    Zc,
                    pbase_v,
                    ka,
                    d,
                    acfg["novel"],
                    lambda_i=B.lambda_i,
                    tau=B.tau,
                )
            Zc = torch.cat(Zs)
            Sg = torch.cov(Zc.double().T)
            num = num + Zc.shape[0] * (Sg + gi * torch.trace(Sg) / d * eyeD)
            den = den + Zc.shape[0]
            seen = seen + grp
        ids = torch.tensor(sorted(seen), device=DEV)
        isb = torch.tensor([int(c) in set(pbase) for c in ids.tolist()], device=DEV)
        qrows = []
        for c in ids.tolist():
            keep = query_rows[int(c)]
            pick = torch.randperm(keep.numel(), generator=g)[:QUERY_CAP]
            qrows.append(keep[pick.to(keep.device)])
        qrows = torch.cat(qrows)
        sessions.append(dict(
            t=t, ids=ids, V=torch.stack([V[int(c)] for c in ids]),
            Pinv=torch.linalg.pinv(num / den).float(), isb=isb,
            lab=[lab[int(c)] for c in ids], qrows=qrows, qy=B.tr_y[qrows],
            pb_rows=pb_rows))
    return sessions


def collect(B, acfg, dcfg, K_list, nuD_list, q_list, R=R_EPISODES, verbose=False,
            shots=SHOTS):
    """Anchor + TIEBREAK factors on the pseudo-episodes for every (K, nu_D) pair.

    Returns {(K, nuD): dict(u, facN, facB, tcol, margin, epi, mhat_by_q, y)}.
    """
    t_all = B.t_resultant if acfg.get("text", "resultant") == "resultant" else B.t_inherited
    store = {}
    Kmax = max([k for k in K_list if k != "all"] or [2])
    for r in range(R):
        sessions = build_episode(B, r, acfg, shots=shots)
        # m-hat is derived once, on the pseudo-session-0 labelled-base rows,
        # exactly as deployment derives it on the real session-0 base rows.
        ep0 = sessions[0]
        s0b = anchor_scores(B, B.train_f[ep0["pb_rows"]], ep0["ids"], ep0["V"],
                            ep0["Pinv"], t_all, acfg, ep0["isb"])
        mhat_by_q = {q: margin_threshold(s0b, q) for q in q_list}
        del s0b

        for ep in sessions:
            ids, isb = ep["ids"], ep["isb"]
            if ids.numel() <= Kmax:
                continue
            Zq = B.train_f[ep["qrows"]]
            s0 = anchor_scores(B, Zq, ids, ep["V"], ep["Pinv"], t_all, acfg, isb)
            H = B.H_all[ids][:, ids]
            axis_mode = dcfg.get("axis_mode", "antisym")
            A = prompt_axis(H, axis_mode)
            if dcfg.get("axis") == "unit":
                A = F.normalize(A, dim=-1)
            e, rho = class_agreement(H, ep["lab"])
            t2 = s0.topk(2, dim=1).values
            margin = t2[:, 0] - t2[:, 1]
            for nuD in nuD_list:
                moments = pair_stats(
                    ids, A, ep["lab"], nuD, B.d,
                    explicit_other=axis_mode != "antisym",
                )
                mu, s2 = moments[:2]
                st = dict(mu=mu, s2=s2, e=e, rho=rho)
                if len(moments) == 4:
                    st.update(mu_other=moments[2], s2_other=moments[3])
                off = ~torch.eye(ids.numel(), dtype=torch.bool, device=DEV)
                pooled_src = (0.5 * (s2 + moments[3]) if len(moments) == 4 else s2)
                pooled = float(pooled_src[off].mean())
                for K in K_list:
                    cfg = dict(dcfg)
                    cfg.update(K=K, gate="open")
                    P = tiebreak_parts(s0, Zq, ids, H, A, st, cfg, 0.0, isb, pooled)
                    # P.cols indexes positions inside `ids`, not class labels
                    tgt = (ids.unsqueeze(0) == ep["qy"].unsqueeze(1)).float().argmax(1)
                    hit = (P.cols == tgt.unsqueeze(1))
                    z = P.zeta
                    rec = store.setdefault((K, nuD), dict(
                        s0=[], cols=[], facN=[], facB=[], mu=[], sd=[], tgt=[],
                        covered=[], margin=[], epi=[], y=[], grp=[], mhat={}))
                    rec["s0"].append(s0)
                    rec["cols"].append(P.cols)
                    rec["facN"].append(P.facN)
                    rec["facB"].append(P.facB)
                    rec["mu"].append(z.mean(1, keepdim=True))
                    rec["sd"].append(z.std(1, unbiased=False, keepdim=True).clamp_min(1e-6))
                    rec["tgt"].append(tgt)
                    rec["covered"].append(hit.any(1))
                    rec["margin"].append(margin)
                    rec["epi"].append(torch.full_like(tgt, r))
                    rec["grp"].append(torch.full_like(tgt, r * 1000 + ep["t"]))
                    rec["y"].append(ep["qy"])
                    rec["mhat"][r] = mhat_by_q
            del s0, A, H
        if verbose:
            print("      episode %d: %d pseudo-sessions" % (r, len(sessions)), flush=True)

    def pad(chunks, fill, width=None):
        """Sessions differ in class count and (for K='all') in shortlist width.

        Anchor scores are padded with -inf so a padded class can never win and
        contributes exactly zero softmax mass; shortlist indices are padded to a
        sentinel column that is itself -inf, so a padded slot is inert.
        """
        w = width or max(c.shape[1] for c in chunks)
        return torch.cat([c if c.shape[1] == w else
                          torch.cat([c, torch.full((c.shape[0], w - c.shape[1]), fill,
                                                   device=c.device, dtype=c.dtype)], 1)
                          for c in chunks])

    out = {}
    for key, rec in store.items():
        Cmax = max(c.shape[1] for c in rec["s0"])
        s0 = pad(rec["s0"], float("-inf"), Cmax + 1)   # last column = sentinel
        Kmax = max(c.shape[1] for c in rec["cols"])
        cols = pad(rec["cols"], Cmax, Kmax)            # pad -> sentinel column
        out[key] = dict(
            s0=s0, cols=cols, facN=pad(rec["facN"], 0.0, Kmax),
            facB=pad(rec["facB"], 0.0, Kmax),
            mu=torch.cat(rec["mu"]), sd=torch.cat(rec["sd"]),
            tgt=torch.cat(rec["tgt"]), covered=torch.cat(rec["covered"]),
            margin=torch.cat(rec["margin"]), epi=torch.cat(rec["epi"]),
            y=torch.cat(rec["y"]), grp=torch.cat(rec["grp"]), mhat=rec["mhat"])
    return out


def _gate_of(rec, q):
    g = torch.zeros_like(rec["margin"])
    for r, mh in rec["mhat"].items():
        m = rec["epi"] == r
        g[m] = (rec["margin"][m] <= mh[q]).float()
    return g.unsqueeze(1)


def solve_eta(rec, q, free=("N", "B")):
    """Class-balanced FULL-CLASS conditional NLL over the correction strengths.

    The objective scores every seen class, not just the shortlist, so it stays
    comparable across shortlist widths: a narrow shortlist cannot win simply by
    being scored on a smaller decision set or on fewer rows.  Classes outside
    the shortlist keep the anchor score under the same affine map the method
    itself applies, which is exactly the deployed full-class row.
    """
    gate = _gate_of(rec, q)
    s0, cols = rec["s0"], rec["cols"]
    fN, fB = rec["facN"], rec["facB"]
    mu, sd = rec["mu"], rec["sd"]
    g, tgt, y, grp = gate, rec["tgt"], rec["y"], rec["grp"]
    coverage = float(rec["covered"].float().mean())
    U = (s0 - mu) / sd
    Ushort = U.gather(1, cols)
    # class-balanced WITHIN each pseudo-session, then every pseudo-session
    # weighted equally -- the deployment metric is a per-session average, so a
    # late session with more classes must not dominate the derivation.
    uq, gidx = torch.unique(grp, return_inverse=True)
    key = gidx * (int(y.max()) + 1) + y
    cnt = torch.bincount(key).float().clamp_min(1.0)
    w = 1.0 / cnt[key]
    gsum = torch.zeros(uq.numel(), device=w.device).index_add_(0, gidx, w)
    w = w / gsum[gidx] / uq.numel()

    # The correction factors of different pair statistics live on wildly
    # different scales (a bounded tanh ratio is O(1); a raw cosine projection is
    # O(1e-2)).  Optimise in units of each factor's own spread so that no arm is
    # handicapped by a badly-scaled search or truncated at an arbitrary bound.
    sN = float(fN.std()) if "N" in free else 1.0
    sB = float(fB.std()) if "B" in free else 1.0
    sN = sN if sN > 1e-12 else 1.0
    sB = sB if sB > 1e-12 else 1.0
    UPPER = 1e4

    def obj(vec):
        e = torch.tensor(vec, dtype=torch.float32, device=U.device, requires_grad=True)
        eN = e[0] / sN if "N" in free else torch.zeros((), device=U.device)
        eB = e[1] / sB if "B" in free else torch.zeros((), device=U.device)
        S = U.scatter(1, cols, Ushort + g * (eN * fN + eB * fB))
        lp = S.log_softmax(1).gather(1, tgt.unsqueeze(1)).squeeze(1)
        loss = -(w * lp).sum()
        loss.backward()
        return float(loss.item()), e.grad.detach().cpu().double().numpy()

    hiN = UPPER * sN if "N" in free else 0.0
    hiB = UPPER * sB if "B" in free else 0.0
    res = minimize(obj, [0.1, 0.01], jac=True, method="L-BFGS-B",
                   bounds=[(0.0, hiN), (0.0, hiB)],
                   options={"ftol": 1e-16, "gtol": 1e-14, "maxiter": 2000,
                            "maxfun": 4000})
    etaN, etaB = float(res.x[0]) / sN, float(res.x[1]) / sB
    f0, g0 = obj([0.0, 0.0])
    at_bound = [bool("N" in free and res.x[0] >= hiN * (1 - 1e-9)),
                bool("B" in free and res.x[1] >= hiB * (1 - 1e-9))]
    return dict(etaN=etaN, etaB=etaB, nll=float(res.fun), nll_at_zero=float(f0),
                improvement=float(f0 - res.fun), coverage=coverage,
                grad=[float(v) for v in res.jac], boundary=[etaN <= 1e-9, etaB <= 1e-9],
                at_upper_bound=at_bound, scale=[sN, sB],
                kkt=bool(all(abs(float(v)) < 1e-4 or (x <= 1e-9 and float(v) >= -1e-6)
                             for v, x in zip(res.jac, [res.x[0], res.x[1]]))),
                grad_at_zero=[float(v) for v in g0], rows=int(y.numel()),
                success=bool(res.success), message=str(res.message))


def solve_eta_acc(rec, q, free=("N", "B"), npts=21, span=3.0):
    """Base-only pseudo-episode ACCURACY maximisation over the strengths.

    The paper's endpoint is session-averaged accuracy, not likelihood, and the
    two disagree: a proper scoring rule rewards confident re-ranking well beyond
    the point where the argmax stops improving.  This selector optimises the
    reported endpoint directly while still seeing only labelled base rows.
    Accuracy is piecewise constant in the strengths, so it is gridded in units
    of each factor's own spread and then locally refined.
    """
    gate = _gate_of(rec, q)
    U = (rec["s0"] - rec["mu"]) / rec["sd"]
    cols, fN, fB = rec["cols"], rec["facN"], rec["facB"]
    Ushort, tgt, y, grp = U.gather(1, cols), rec["tgt"], rec["y"], rec["grp"]
    uq, gidx = torch.unique(grp, return_inverse=True)
    key = gidx * (int(y.max()) + 1) + y
    cnt = torch.bincount(key).float().clamp_min(1.0)
    w = 1.0 / cnt[key]
    gsum = torch.zeros(uq.numel(), device=w.device).index_add_(0, gidx, w)
    w = w / gsum[gidx] / uq.numel()

    sN = float(fN.std()) or 1.0
    sB = float(fB.std()) or 1.0
    sN, sB = (sN if sN > 1e-12 else 1.0), (sB if sB > 1e-12 else 1.0)

    # The strengths only move shortlist columns, so the best NON-shortlist score
    # is constant across the grid.  Precomputing it turns each grid point into a
    # (rows x K) reduction instead of a (rows x classes) scatter and argmax.
    Uout = U.scatter(1, cols, float("-inf"))
    best_out, arg_out = Uout.max(1)
    del Uout

    def acc(aN, aB):
        corr = Ushort + gate * ((aN / sN) * fN + (aB / sB) * fB)
        mx, am = corr.max(1)
        pred = torch.where(mx >= best_out, cols.gather(1, am.unsqueeze(1)).squeeze(1),
                           arg_out)
        return float((w * (pred == tgt).float()).sum())

    def search(loN, hiN, loB, hiB, n):
        gN = torch.linspace(loN, hiN, n).tolist() if "N" in free else [0.0]
        gB = torch.linspace(loB, hiB, n).tolist() if "B" in free else [0.0]
        best = (-1.0, 0.0, 0.0)
        for aN in gN:
            for aB in gB:
                a = acc(aN, aB)
                if a > best[0]:
                    best = (a, aN, aB)
        return best

    a1, nN, nB = search(0.0, span, 0.0, span, npts)
    step = span / (npts - 1)
    a2, nN, nB = search(max(0.0, nN - step), nN + step,
                        max(0.0, nB - step), nB + step, 11)
    base = acc(0.0, 0.0)
    return dict(etaN=nN / sN, etaB=nB / sB, acc=max(a1, a2), acc_at_zero=base,
                acc_improvement=max(a1, a2) - base, scale=[sN, sB],
                criterion="base-only pseudo-episode accuracy",
                coverage=float(rec["covered"].float().mean()), rows=int(y.numel()))


def derive(B, acfg, dcfg, K_list, nuD_list, q_list, free=("N", "B"), R=R_EPISODES,
           verbose=False, criterion="acc", shots=SHOTS):
    """Full base-only derivation of (K, q, nu_D) and the correction strengths.

    Both selectors are always reported: `acc` targets the paper's own endpoint,
    `nll` is the proper-scoring-rule alternative.  `criterion` only decides
    which one drives the (K, q, nu_D) choice and the returned best row.
    """
    packs = collect(
        B, acfg, dcfg, K_list, nuD_list, q_list, R=R, verbose=verbose,
        shots=shots,
    )
    # GPU reductions can differ at the final float32 bit across otherwise
    # identical cold runs.  Treat changes below the declared tolerance as a
    # tie, then choose the least intervention: smaller shortlist, lower gate
    # coverage, and weaker variance shrinkage.  This prevents an arbitrary
    # 1e-7 reduction perturbation from changing a frozen operating point.
    select_tol = 1e-6 if criterion == "acc" else 1e-8

    def parsimony_key(row):
        kval = 10 ** 9 if row["K"] == "all" else int(row["K"])
        return (kval, float(row["q"]), float(row["nuD"]))

    best, trace = None, []
    for (K, nuD), rec in packs.items():
        for q in q_list:
            nll_sol = solve_eta(rec, q, free=free)
            acc_sol = solve_eta_acc(rec, q, free=free)
            row = dict(K=K, nuD=nuD, q=q, **nll_sol)
            row["acc_selector"] = acc_sol
            trace.append(row)
            if best is None:
                better = True
            else:
                value = row["acc_selector"]["acc"] if criterion == "acc" else -row["nll"]
                prior = (best["acc_selector"]["acc"] if criterion == "acc"
                         else -best["nll"])
                better = value > prior + select_tol
                if abs(value - prior) <= select_tol:
                    better = parsimony_key(row) < parsimony_key(best)
            if better:
                best = row
    best["selection_policy"] = {
        "criterion": criterion,
        "numeric_tolerance": select_tol,
        "tie_break": "smaller shortlist, then lower gate coverage, then lower nuD",
    }
    return best, trace
