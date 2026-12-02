#!/usr/bin/env python3
"""Descriptive probe for the PLOS manuscript's motivation and mechanism figures.

Replays the frozen primary evaluation (canonical ViT-B/16 features, canonical
prompt bank, base-derived (K, eta) from derived/primary/k5, the 20 released
five-shot support manifests). It reuses the campaign's own functions. Nothing
is selected or fitted here: every quantity is a measurement of the frozen
method on its frozen inputs.

Outputs one JSON per dataset:
  error_locality[scorer]   rank of the true class among anchor scores for anchor
                           errors, split by base/incremental truth and prediction,
                           summed over seeds and sessions 1..T;
  tiebreak_by_type[scorer]     repairs and harms by error type;
  pairs                    per confused ordered pair (truth i, prediction j),
                           final session, seeds 1..P, scorer BiMC-Ens (and LDA):
                           signed test-image separation along the comparative
                           axis, the class-name axis, the prototype-difference axis
                           and the comparative axis with the prototype component
                           removed; the support-side reliability weights; error
                           and repair counts;
  projections              exact 2-D coordinates for the most confused
                           incremental pairs: x = unit comparative axis,
                           y = the unit prototype-difference direction made
                           orthogonal to x.
Test labels are used only to describe the frozen method; they never feed back
into any operating choice.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--code-dir", required=True)
    ap.add_argument("--operating-dir", required=True)
    ap.add_argument("--support-map-dir", required=True)
    ap.add_argument("--seeds", default="1-20")
    ap.add_argument("--pair-seeds", type=int, default=5)
    ap.add_argument("--pair-cache", default=None)
    ap.add_argument("--anchors", default=None, help="comma list of scorers (default: the frozen six)")
    ap.add_argument("--pair-scorers", default="bimc_ens,shared_lda,cosine_ncm",
                    help="scorers whose confused pairs are measured")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    sys.path.insert(0, args.code_dir)

    import run_exact_multiscore as R
    from core import DEV, ROOT, SPECS, Bundle, frozen
    from multiscore_anchors import ANCHORS, target_anchor_scores, target_shared_lda_metric
    from variant_bridge import apply_variant, build_structure
    from final_tiebreak import REPAIRED, build_final_query_projections, _branch_evidence

    ds = args.dataset
    lo, hi = (int(x) for x in args.seeds.split("-"))
    seeds = list(range(lo, hi + 1))
    anchors = tuple(args.anchors.split(",")) if args.anchors else tuple(ANCHORS)
    operating, _, _ = R.load_operating(Path(args.operating_dir), ds,
                                       expected_pair_cache=args.pair_cache,
                                       anchor_names=anchors, variant=REPAIRED)
    spec = SPECS[ds]
    cfg = frozen.ref.setup_cfg(str(ROOT / spec["data_cfg"]), str(ROOT / "configs/trainers/bimc.yaml"))
    cfg.defrost(); cfg.SEED = seeds[0]; cfg.DATASET.NUM_INC_SHOT = 5
    cfg.TRAINER.BiMC.USING_ENSEMBLE = True; cfg.DEVICE.GPU_ID = "0"; cfg.freeze()
    frozen.ref.set_seed(seeds[0]); random.seed(seeds[0])
    bundle = Bundle(ds, need_maps=False, fill_missing_pair=True, pair_cache=args.pair_cache)
    cache = torch.load(ROOT / ("bimc_cache_%s.pt" % ds), map_location="cpu", weights_only=False)
    if args.pair_cache:
        pair = bundle.H_all
    else:
        pair = frozen.ref.load_pair(str(ROOT / spec["pair_cache"]), cache["text_features"])
    feats_by_class, _ = frozen.ref.build_feature_maps(bundle.tr_y.detach().cpu().numpy(), bundle.train_f, DEV)
    nb = int(cache["num_base"])
    lda_metric, _ = target_shared_lda_metric(feats_by_class, nb)

    rank_bins = ["2", "3", "4-5", "6-10", ">10"]

    def rbin(r):
        return "2" if r == 2 else "3" if r == 3 else "4-5" if r <= 5 else "6-10" if r <= 10 else ">10"

    locality = {a: {"errors": 0, "queries": 0, "by_type": Counter(), "rank": Counter(),
                    "rank_by_type": defaultdict(Counter), "per_session_err": defaultdict(int),
                    "per_session_q": defaultdict(int)} for a in anchors}
    by_type = {a: defaultdict(Counter) for a in anchors}
    pair_rows = []
    evidence_stats = {}
    projections = []
    pair_scorers = tuple(args.pair_scorers.split(","))
    gen = torch.Generator(device="cpu").manual_seed(0)

    for seed in seeds:
        cfg.defrost(); cfg.SEED = int(seed); cfg.freeze()
        frozen.ref.set_seed(int(seed)); random.seed(int(seed))
        dm = frozen.ref.DatasetManager(cfg)
        support_state = frozen.ref.build_seed_support_state(dm, bundle.train_f)
        R.validate_support_manifest(Path(args.support_map_dir), ds, 5, int(seed), bundle, support_state)
        for task in range(1, dm.num_tasks):
            query, labels, ens = frozen.ref.build_ensemble_scores(
                cache, dm, bundle.test_f, bundle.test_y, feats_by_class, support_state, task, cfg)
            count = int(ens.shape[1])
            ids = torch.arange(count, device=DEV)
            is_base = ids < nb
            lab = {c: feats_by_class[c] for c in range(nb)}
            for s in range(1, task + 1):
                for c in support_state["task_novel_classes"][s]:
                    lab[int(c)] = support_state["support_by_class"][int(c)]
            class_feats = [lab[c] for c in range(count)]
            structure = build_structure(REPAIRED, pair[:count, :count], class_feats,
                                        text_names=bundle.text_names[:count], is_base=is_base)
            proj = build_final_query_projections(query, structure.axes)
            final = task == dm.num_tasks - 1
            for name in anchors:
                scores = target_anchor_scores(name, bundle, cache, query, feats_by_class, support_state,
                                              count, nb, ens, lda_metric)
                corrected = apply_variant(structure, scores, query, ids, is_base, operating[name],
                                          final_query_projections=proj)
                apred = scores.argmax(1)
                dpred = corrected.prediction_classes
                order = torch.sort(scores, dim=1, descending=True, stable=True).indices
                rank = (order == labels.unsqueeze(1)).float().argmax(1) + 1
                wrong = apred != labels
                L = locality[name]
                L["queries"] += int(labels.numel()); L["errors"] += int(wrong.sum())
                L["per_session_err"][task] += int(wrong.sum()); L["per_session_q"][task] += int(labels.numel())
                tb = is_base[labels]; pb = is_base[apred]
                for w_idx in torch.nonzero(wrong).flatten().tolist():
                    typ = ("B" if tb[w_idx] else "N") + ("B" if pb[w_idx] else "N")
                    r = rbin(int(rank[w_idx]))
                    L["by_type"][typ] += 1; L["rank"][r] += 1; L["rank_by_type"][typ][r] += 1
                fixed = wrong & (dpred == labels)
                broke = (~wrong) & (dpred != labels)
                for mask, key in ((fixed, "repair"), (broke, "harm")):
                    for w_idx in torch.nonzero(mask).flatten().tolist():
                        typ = ("B" if tb[w_idx] else "N") + ("B" if (is_base[apred[w_idx]] if key == "repair" else is_base[dpred[w_idx]]) else "N")
                        by_type[name][key][typ] += 1

                if final:
                    # ------------- does pair evidence point to the truth? (final session, all seeds)
                    C = count
                    second = torch.where(apred == labels, order[:, 1], apred)
                    novel_touch = ~(is_base[labels] & is_base[second])
                    def fused(first_idx, second_idx, q_idx):
                        flat = first_idx * C + second_idx
                        pc = proj.comparative[q_idx, flat]
                        pn = proj.class_name[q_idx, flat]
                        ec, rc, _, _ = _branch_evidence(pc, structure.axes.comparative_moments, first_idx, second_idx, True)
                        en, rn, _, _ = _branch_evidence(pn, structure.axes.class_name_moments, first_idx, second_idx, True)
                        return ec, en, 0.5 * (rc * ec + rn * en)
                    q_all = torch.arange(labels.numel(), device=DEV)
                    ec_tp, en_tp, f_tp = fused(labels, second, q_all)
                    _, _, f_pt = fused(second, labels, q_all)
                    e_tilde = 0.5 * (f_tp - f_pt)
                    E = evidence_stats.setdefault(name, defaultdict(lambda: Counter()))
                    for group, mask in (("scorer_wrong", (apred != labels) & novel_touch),
                                        ("scorer_right", (apred == labels) & novel_touch)):
                        E[group]["n"] += int(mask.sum())
                        E[group]["comparative_for_truth"] += int(((ec_tp > 0) & mask).sum())
                        E[group]["name_for_truth"] += int(((en_tp > 0) & mask).sum())
                        E[group]["fused_for_truth"] += int(((e_tilde > 0) & mask).sum())
                        E[group]["sum_fused"] += float((e_tilde * mask).sum())
                        # margin of the scorer between truth and its rival, in rank units
                        gap = (scores.gather(1, labels[:, None]) - scores.gather(1, second[:, None])).squeeze(1)
                        E[group]["sum_abs_gap"] += float((gap.abs() * mask).sum())
                        # Scorer margin in units of the deployed strength: the correction can
                        # reverse a decision only when |gap| < 2 eta.
                        eta = max(float(operating[name].eta), 1e-30)
                        rel = gap.abs() / eta
                        edges = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, float("inf")]
                        for b in range(len(edges) - 1):
                            inb = mask & (rel >= edges[b]) & (rel < edges[b + 1])
                            E[group]["bin%d_n" % b] += int(inb.sum())
                            E[group]["bin%d_fused_for_truth" % b] += int(((e_tilde > 0) & inb).sum())
                            E[group]["bin%d_comparative_for_truth" % b] += int(((ec_tp > 0) & inb).sum())
                if not (final and name in pair_scorers and seed <= seeds[0] + args.pair_seeds - 1):
                    continue
                # ---------------- per confused pair geometry (final session)
                errs = torch.nonzero(wrong & ~(tb & pb)).flatten()
                cnt = Counter()
                fixc = Counter()
                for w_idx in errs.tolist():
                    key = (int(labels[w_idx]), int(apred[w_idx]))
                    cnt[key] += 1
                    fixc[key] += int(dpred[w_idx] == labels[w_idx])
                ax = structure.axes.comparative_axes
                nx = structure.axes.class_name_axes
                cm = structure.axes.comparative_moments
                nm = structure.axes.class_name_moments
                protos = torch.stack([F.normalize(f.mean(0), dim=0) for f in class_feats])
                for (i, j), n in cnt.items():
                    ti = bundle.test_f[bundle.test_y == i]; tj = bundle.test_f[bundle.test_y == j]

                    def sep(a):
                        a = a / a.norm().clamp_min(1e-12)
                        yi, yj = ti @ a, tj @ a
                        pooled = torch.sqrt(0.5 * (yi.var() + yj.var())).clamp_min(1e-12)
                        return float((yi.mean() - yj.mean()) / pooled)

                    def sup(m, a_i, a_j):
                        mi = float(m.mean_first[a_i, a_j]); mj = float(m.mean_second[a_i, a_j])
                        ni = int(m.counts[a_i]); nj = int(m.counts[a_j])
                        resid = float(m.raw_variance_first[a_i, a_j]) * ni + float(m.raw_variance_second[a_i, a_j]) * nj
                        dof = ni + nj - 2 + 1.0
                        pooled = (resid + float(m.prior_variance[a_i, a_j])) / dof
                        unc = pooled * (1.0 / ni + 1.0 / nj)
                        rho = (mi - mj) ** 2 / max((mi - mj) ** 2 + unc, 1e-30)
                        return rho, (mi - mj) / max(pooled, 1e-30) ** 0.5

                    a = ax[i, j]; an = nx[i, j]
                    u = protos[i] - protos[j]; u = u / u.norm().clamp_min(1e-12)
                    aperp = a - (a @ u) * u
                    r_c, s_c = sup(cm, i, j)
                    r_n, s_n = sup(nm, i, j)
                    rnd = F.normalize(torch.randn(ax.shape[-1], generator=gen), dim=0).to(DEV)
                    pair_rows.append({
                        "scorer": name, "seed": seed, "truth": i, "pred": j, "errors": n, "repaired": fixc[(i, j)],
                        "truth_base": bool(i < nb), "pred_base": bool(j < nb),
                        "n_truth": int(lab[i].shape[0]), "n_pred": int(lab[j].shape[0]),
                        "test_sep_comparative": sep(a), "test_sep_name": sep(an), "test_sep_prototype": sep(u),
                        "test_sep_comparative_perp": sep(aperp), "test_sep_random": abs(sep(rnd)),
                        "cos_comparative_prototype": float(F.normalize(a, dim=0) @ u),
                        "support_rho_comparative": r_c, "support_rho_name": r_n,
                        "support_sep_comparative": s_c, "support_sep_name": s_n,
                        "axis_norm_comparative": float(a.norm()), "axis_norm_name": float(an.norm()),
                    })
                if name == "bimc_ens" and seed == seeds[0]:
                    top = [k for k, _ in cnt.most_common(40) if not (k[0] < nb and k[1] < nb)][:12]
                    for (i, j) in top:
                        a = ax[i, j]; x = a / a.norm()
                        u = protos[i] - protos[j]; y = u - (u @ x) * x; y = y / y.norm().clamp_min(1e-12)
                        def xy(Z):
                            return [[round(float(v), 5) for v in row] for row in torch.stack([Z @ x, Z @ y], 1).tolist()]
                        ti = bundle.test_f[bundle.test_y == i]; tj = bundle.test_f[bundle.test_y == j]
                        projections.append({
                            "truth": i, "pred": j, "errors": cnt[(i, j)], "repaired": fixc[(i, j)],
                            "truth_base": bool(i < nb), "pred_base": bool(j < nb),
                            "test_truth": xy(ti), "test_pred": xy(tj),
                            "support_truth": xy(lab[i]) if i >= nb else xy(lab[i][:200]),
                            "support_pred": xy(lab[j]) if j >= nb else xy(lab[j][:200]),
                            "proto_truth": xy(protos[i:i + 1])[0], "proto_pred": xy(protos[j:j + 1])[0],
                        })
        print(f"[{ds}] seed {seed} done", flush=True)

    names = list(torch.load(ROOT / spec["pair_cache"], map_location="cpu", weights_only=False)["class_names"])
    out = {
        "schema": "tiebreak-plos-geometry-probe-v1",
        "dataset": ds, "seeds": seeds, "pair_seeds": args.pair_seeds, "num_base": nb,
        "class_names": names,
        "operating": {a: {"K": int(operating[a].K), "eta": float(operating[a].eta)} for a in anchors},
        "error_locality": {a: {"errors": v["errors"], "queries": v["queries"], "by_type": dict(v["by_type"]),
                               "rank": dict(v["rank"]),
                               "rank_by_type": {k: dict(c) for k, c in v["rank_by_type"].items()},
                               "per_session_error_rate": {int(t): v["per_session_err"][t] / v["per_session_q"][t]
                                                           for t in sorted(v["per_session_q"])}}
                           for a, v in locality.items()},
        "tiebreak_by_type": {a: {k: dict(c) for k, c in v.items()} for a, v in by_type.items()},
        "evidence_final_session": {a: {g: dict(c) for g, c in v.items()} for a, v in evidence_stats.items()},
        "pairs": pair_rows,
        "projections": projections,
        "pair_cache": args.pair_cache,
        "target_labels_use": "descriptive only; no operating choice is read from this file",
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
