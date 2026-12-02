"""Diagnostic for S1 Text: per-session accuracy of the extra scorers on one base-only pseudo-episode,
split into pseudo-base and pseudo-new queries. Run from a code tree (code_v3, or the archived
verbatim-RanPAC/Tip-Adapter tree) with: diagnose_scorers.py <dataset> <scorers> <out.json> <label>."""
import json
import sys

import torch

import derive as episodes
import extra_anchors as X
from core import Bundle
from multiscore_anchors import episode_anchor_config

ds = sys.argv[1]
names = sys.argv[2].split(",")
bundle = Bundle(ds, need_maps=False, fill_missing_pair=True)
del bundle.test_f
rows = []
stream = episodes.build_episode(bundle, 0, episode_anchor_config(ds, names[0]), shots=5)
for name in names:
    for s in stream:
        q = bundle.train_f[s["qrows"]]
        sc = X.extra_pseudo_scores(name, bundle, q, s)
        tgt = (s["ids"].unsqueeze(0) == s["qy"].unsqueeze(1)).float().argmax(1)
        pred = sc.argmax(1)
        qb = s["isb"][tgt]
        acc = lambda m: float((pred[m] == tgt[m]).float().mean()) if bool(m.any()) else float("nan")
        lam = next((v[3] for k, v in X._CACHE.items() if k[0] == "ranpac_base"), "") if name == "ranpac" else ""
        share_new = float((~s["isb"][pred]).float().mean())
        rows.append({"scorer": name, "session": int(s["t"]), "classes": len(s["ids"]),
                     "acc": acc(torch.ones_like(qb)), "base": acc(qb), "new": acc(~qb),
                     "predicted_new_share": share_new, "ridge": lam if name == "ranpac" else None})
        print(f"{name:12s} t={int(s['t']):2d} classes={len(s['ids']):3d} acc={acc(torch.ones_like(qb)):.3f} "
              f"base={acc(qb):.3f} new={acc(~qb):.3f} predicted_new_share={share_new:.3f} lambda={lam}")
json.dump({"dataset": ds, "episode": 0, "label": sys.argv[4], "module": X.__file__,
           "verbatim_rules": hasattr(X, "_ridge_dual"), "rows": rows}, open(sys.argv[3], "w"), indent=1)
