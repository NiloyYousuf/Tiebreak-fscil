#!/usr/bin/env python3
"""Encode a comparative-prompt bank into a TIEBREAK pair cache.

The recipe is the canonical one: encode each caption with the repository's
OpenAI CLIP ViT-B/16 loader (models.clip.clip), L2-normalise it, average the
members of each ordered direction, and L2-normalise the mean. The output has
the canonical shape {"pair_proto": [C, C, 512], "class_names", "metadata"},
so derive_multiscore_compact.py and run_exact_multiscore.py read it through
--pair-cache without modification.

--reference re-encodes a bank whose canonical cache is known and reports the
largest absolute difference. This confirms the path reproduces the cache
before a new provider's bank is encoded.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bank", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--bimc-root", default=os.environ.get("BIMC_ROOT", "${BIMC_ROOT}"))
    ap.add_argument("--reference", type=Path, default=None)
    ap.add_argument("--batch", type=int, default=512)
    args = ap.parse_args()

    sys.path.insert(0, args.bimc_root)
    from models.clip import clip  # repository loader used for every canonical cache

    payload = json.loads(args.bank.read_text(encoding="utf-8"))
    names = list(payload["metadata"]["class_list"])
    pairs = payload["pairs"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = clip.load("ViT-B/16", device=device)
    model = model.float().eval()

    n = len(names)
    texts, index = [], []
    for i, t in enumerate(names):
        for j, c in enumerate(names):
            if i == j:
                continue
            caps = pairs[t][c]
            if len(caps) != 3:
                raise SystemExit(f"{t} -> {c}: {len(caps)} members")
            for m, cap in enumerate(caps):
                texts.append(cap)
                index.append((i, j, m))

    members = torch.zeros(n, n, 3, 512, dtype=torch.float32)
    with torch.no_grad():
        for s in range(0, len(texts), args.batch):
            tok = clip.tokenize(texts[s:s + args.batch], truncate=True).to(device)
            feat = F.normalize(model.encode_text(tok).float(), dim=-1).cpu()
            for (i, j, m), v in zip(index[s:s + args.batch], feat):
                members[i, j, m] = v
    pair_proto = F.normalize(members.mean(dim=2), dim=-1)
    eye = torch.eye(n, dtype=torch.bool)
    pair_proto[eye] = 0.0
    meta = dict(payload["metadata"])
    meta["encoder"] = "OpenAI CLIP ViT-B/16 via models.clip.clip"
    meta["recipe"] = "normalize each caption, mean over 3 members, normalize"
    meta["bank_sha256"] = hashlib.sha256(args.bank.read_bytes()).hexdigest()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"pair_proto": pair_proto, "class_names": names, "metadata": meta}, args.out)
    members_out = args.out.with_name(args.out.stem.replace("pair_proto", "pair_members") + ".pt")
    torch.save({"pair_members": members, "class_names": names, "metadata": meta}, members_out)
    report = {"out": str(args.out), "classes": n, "captions": len(texts)}
    if args.reference is not None:
        ref = torch.load(args.reference, map_location="cpu", weights_only=False)["pair_proto"].float()
        off = ~eye
        report["reference_max_abs_diff"] = float((ref[off] - pair_proto[off]).abs().max())
        report["reference_min_cosine"] = float((ref[off] * pair_proto[off]).sum(-1).min())
    print(json.dumps(report))


if __name__ == "__main__":
    main()
