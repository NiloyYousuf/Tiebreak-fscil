#!/usr/bin/env python3
"""Freeze every singleton, pair, and full comparative-prompt member subset."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F


SUBSETS = {
    "m1": (0,),
    "m2": (1,),
    "m3": (2,),
    "m12": (0, 1),
    "m13": (0, 2),
    "m23": (1, 2),
    "m123": (0, 1, 2),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    bundle_path = Path(args.bundle).resolve()
    payload = torch.load(bundle_path, map_location="cpu", weights_only=False)
    if (
        payload.get("schema") != "tiebreak_backbone-bundle-v1"
        or payload.get("backbone_tag") != "vitb16"
        or not payload.get("integrity", {}).get("all_pass")
    ):
        raise RuntimeError("prompt-member study requires the validated B/16 bundle")
    members = F.normalize(payload["pair_members"].float(), dim=-1)
    if members.ndim != 4 or members.shape[2] != 3:
        raise RuntimeError("expected exactly three comparative-prompt members")
    count, _, _, dimension = members.shape
    diagonal = torch.arange(count)
    output_dir = Path(args.out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    source_hash = sha256_file(bundle_path)
    manifest = {
        "schema": "tiebreak_pair-member-subset-manifest-v1",
        "source_bundle": str(bundle_path),
        "source_bundle_sha256": source_hash,
        "subsets": {},
    }
    for name, indices in SUBSETS.items():
        pair = F.normalize(members[:, :, list(indices)].mean(2), dim=-1)
        pair[diagonal, diagonal] = 0.0
        record = {
            "schema": "tiebreak_pair-member-subset-v1",
            "dataset": "miniimagenet",
            "backbone": payload["backbone"],
            "backbone_tag": payload["backbone_tag"],
            "source_bundle": str(bundle_path),
            "source_bundle_sha256": source_hash,
            "member_subset": name,
            "member_indices_zero_based": list(indices),
            "member_count": len(indices),
            "pair_proto": pair,
            "shape": [count, count, dimension],
            "all_directed_pairs_present": bool(
                (pair.norm(dim=-1)[~torch.eye(count, dtype=torch.bool)] > 0).all()
            ),
            "target_accuracy_opened": False,
        }
        path = output_dir / (name + ".pt")
        temporary = path.with_suffix(".pt.tmp")
        torch.save(record, temporary)
        temporary.replace(path)
        manifest["subsets"][name] = {
            "path": str(path.resolve()),
            "sha256": sha256_file(path),
            "indices": list(indices),
            "all_directed_pairs_present": record["all_directed_pairs_present"],
        }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=1) + "\n")
    print("wrote %d prompt-member subsets to %s" % (len(SUBSETS), output_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
