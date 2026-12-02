#!/usr/bin/env python3
"""Exact two-dimensional view of chosen confusable pairs for the case figures.

For one support manifest and the final session, each listed ordered pair
(i, j) is drawn in the plane spanned by
  x: u = p_i - p_j, the difference of the two unit prototypes (the cosine
     nearest-mean boundary between i and j is exactly x = 0 for unit features),
  y: the comparative axis a_ij with its component along u removed.
Every test image of i and j is recorded with its scorer prediction and its
corrected prediction under the frozen operating point of each requested
scorer, together with the supports, the prototypes and the comparative
evidence of the pair. Descriptive only.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--code-dir", required=True)
    ap.add_argument("--operating-dir", required=True)
    ap.add_argument("--support-map-dir", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--pairs", required=True, help="comma list of truth:rival class indices")
    ap.add_argument("--scorers", default="cosine_ncm,bimc_ens")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    sys.path.insert(0, args.code_dir)
    import run_exact_multiscore as R
    from core import DEV, ROOT, SPECS, Bundle, frozen
    from multiscore_anchors import target_anchor_scores, target_shared_lda_metric
    from variant_bridge import apply_variant, build_structure
    from final_tiebreak import REPAIRED, build_final_query_projections, _branch_evidence

    ds = args.dataset
    scorers = tuple(args.scorers.split(","))
    operating, _, _ = R.load_operating(Path(args.operating_dir), ds, anchor_names=scorers, variant=REPAIRED)
    spec = SPECS[ds]
    cfg = frozen.ref.setup_cfg(str(ROOT / spec["data_cfg"]), str(ROOT / "configs/trainers/bimc.yaml"))
    cfg.defrost(); cfg.SEED = args.seed; cfg.DATASET.NUM_INC_SHOT = 5
    cfg.TRAINER.BiMC.USING_ENSEMBLE = True; cfg.DEVICE.GPU_ID = "0"; cfg.freeze()
    frozen.ref.set_seed(args.seed); random.seed(args.seed)
    bundle = Bundle(ds, need_maps=False, fill_missing_pair=True)
    cache = torch.load(ROOT / ("bimc_cache_%s.pt" % ds), map_location="cpu", weights_only=False)
    pair = frozen.ref.load_pair(str(ROOT / spec["pair_cache"]), cache["text_features"])
    names = list(torch.load(ROOT / spec["pair_cache"], map_location="cpu", weights_only=False)["class_names"])
    feats_by_class, _ = frozen.ref.build_feature_maps(bundle.tr_y.detach().cpu().numpy(), bundle.train_f, DEV)
    nb = int(cache["num_base"])
    lda_metric, _ = target_shared_lda_metric(feats_by_class, nb)
    dm = frozen.ref.DatasetManager(cfg)
    support_state = frozen.ref.build_seed_support_state(dm, bundle.train_f)
    R.validate_support_manifest(Path(args.support_map_dir), ds, 5, args.seed, bundle, support_state)
    task = dm.num_tasks - 1
    query, labels, ens = frozen.ref.build_ensemble_scores(
        cache, dm, bundle.test_f, bundle.test_y, feats_by_class, support_state, task, cfg)
    count = int(ens.shape[1]); ids = torch.arange(count, device=DEV); is_base = ids < nb
    lab = {c: feats_by_class[c] for c in range(nb)}
    for s in range(1, task + 1):
        for c in support_state["task_novel_classes"][s]:
            lab[int(c)] = support_state["support_by_class"][int(c)]
    class_feats = [lab[c] for c in range(count)]
    structure = build_structure(REPAIRED, pair[:count, :count], class_feats,
                                text_names=bundle.text_names[:count], is_base=is_base)
    proj = build_final_query_projections(query, structure.axes)
    preds = {}
    for name in scorers:
        scores = target_anchor_scores(name, bundle, cache, query, feats_by_class, support_state,
                                      count, nb, ens, lda_metric)
        corrected = apply_variant(structure, scores, query, ids, is_base, operating[name],
                                  final_query_projections=proj)
        preds[name] = (scores.argmax(1), corrected.prediction_classes, corrected.shortlist, scores)

    out = {"dataset": ds, "seed": args.seed, "session": task, "num_base": nb, "pairs": []}
    protos = torch.stack([F.normalize(f.mean(0), dim=0) for f in class_feats])
    for item in args.pairs.split(","):
        i, j = (int(v) for v in item.split(":"))
        u = protos[i] - protos[j]; x = u / u.norm()
        a = structure.axes.comparative_axes[i, j]
        y = a - (a @ x) * x; y = y / y.norm()
        def xy(Z):
            return torch.stack([Z @ x, Z @ y], 1).tolist()
        rows = []
        for c in (i, j):
            qidx = torch.nonzero(labels == c).flatten()
            Z = query[qidx]
            # comparative-branch evidence for i against j at each image
            flat = i * count + j
            pc = proj.comparative[qidx, flat]
            first = torch.full_like(qidx, i); second = torch.full_like(qidx, j)
            ec, rc, _, _ = _branch_evidence(pc, structure.axes.comparative_moments, first, second, True)
            for k, q in enumerate(qidx.tolist()):
                rec = {"label": c, "xy": [round(v, 6) for v in xy(Z[k:k + 1])[0]],
                       "comparative_evidence": round(float(ec[k]), 5)}
                for name in scorers:
                    ap_, dp_, sl, sc = preds[name]
                    rec[name] = {"scorer": int(ap_[q]), "ours": int(dp_[q]),
                                 "top": [int(v) for v in sl[q].tolist()]}
                rows.append(rec)
        out["pairs"].append({
            "truth": i, "rival": j, "truth_name": names[i], "rival_name": names[j],
            "truth_base": bool(i < nb), "rival_base": bool(j < nb),
            "cos_axis_prototype": float(F.normalize(a, dim=0) @ x),
            "support_truth": [[round(v, 6) for v in r] for r in xy(lab[i][:400])],
            "support_rival": [[round(v, 6) for v in r] for r in xy(lab[j][:400])],
            "n_support_truth": int(lab[i].shape[0]), "n_support_rival": int(lab[j].shape[0]),
            "proto_truth": xy(protos[i:i + 1])[0], "proto_rival": xy(protos[j:j + 1])[0],
            "test": rows,
            "reliability_comparative": float(structure.axes.comparative_moments.mean_first[i, j]),
        })
    out["operating"] = {n: {"K": int(operating[n].K), "eta": float(operating[n].eta)} for n in scorers}
    Path(args.out).write_text(json.dumps(out))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
