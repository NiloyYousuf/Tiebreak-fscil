#!/usr/bin/env python3
"""Freeze all seven prompt-member subsets from canonical ViT-B/16 caches."""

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
EXPECTED_CLASSES = {"cifar100": 100, "cub200": 200, "miniimagenet": 100}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=tuple(EXPECTED_CLASSES))
    parser.add_argument("--member-cache", type=Path, required=True)
    parser.add_argument("--full-pair-cache", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    member_path = args.member_cache.resolve()
    full_path = args.full_pair_cache.resolve()
    member_payload = torch.load(member_path, map_location="cpu")
    full_payload = torch.load(full_path, map_location="cpu")
    members = member_payload.get("pair_members")
    mask = member_payload.get("member_mask")
    reference = full_payload.get("pair_proto")
    count = EXPECTED_CLASSES[args.dataset]
    if not isinstance(members, torch.Tensor) or tuple(members.shape) != (
        count,
        count,
        3,
        512,
    ):
        raise RuntimeError("canonical prompt-member tensor shape mismatch")
    if not isinstance(mask, torch.Tensor) or tuple(mask.shape) != (count, count, 3):
        raise RuntimeError("canonical prompt-member mask shape mismatch")
    if not isinstance(reference, torch.Tensor) or tuple(reference.shape) != (
        count,
        count,
        512,
    ):
        raise RuntimeError("canonical full-pair tensor shape mismatch")
    off_diagonal = ~torch.eye(count, dtype=torch.bool)
    if not bool(mask[off_diagonal].all()):
        raise RuntimeError("a canonical directed pair is missing a prompt member")

    members = members.float()
    reference = reference.float()
    diagonal = torch.arange(count)
    reconstructed = F.normalize(members.mean(2), dim=-1)
    reconstructed[diagonal, diagonal] = 0.0
    if not torch.equal(reconstructed, reference):
        raise RuntimeError(
            "the three-member mean does not exactly reconstruct the deployed pair cache"
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    member_hash = sha256_file(member_path)
    full_hash = sha256_file(full_path)
    manifest = {
        "schema": "tiebreak_canonical-pair-member-subset-manifest-v1",
        "dataset": args.dataset,
        "representation": "canonical deployed OpenAI CLIP ViT-B/16",
        "source_member_cache": str(member_path),
        "source_member_cache_sha256": member_hash,
        "source_full_pair_cache": str(full_path),
        "source_full_pair_cache_sha256": full_hash,
        "full_three_member_reconstruction_exact": True,
        "target_accuracy_opened": False,
        "subsets": {},
    }
    for name, indices in SUBSETS.items():
        pair = F.normalize(members[:, :, list(indices)].mean(2), dim=-1)
        pair[diagonal, diagonal] = 0.0
        if not bool((pair.norm(dim=-1)[off_diagonal] > 0).all()):
            raise RuntimeError("zero directed pair in subset %s" % name)
        record = {
            "schema": "tiebreak_canonical-pair-member-subset-v1",
            "dataset": args.dataset,
            "representation": "canonical deployed OpenAI CLIP ViT-B/16",
            "source_member_cache": str(member_path),
            "source_member_cache_sha256": member_hash,
            "source_full_pair_cache": str(full_path),
            "source_full_pair_cache_sha256": full_hash,
            "member_subset": name,
            "member_indices_zero_based": list(indices),
            "member_count": len(indices),
            "pair_proto": pair,
            "shape": list(pair.shape),
            "all_directed_pairs_present": True,
            "full_pair_reconstruction_exact": bool(
                name != "m123" or torch.equal(pair, reference)
            ),
            "target_accuracy_opened": False,
        }
        path = args.out_dir / (name + ".pt")
        temporary = path.with_suffix(".pt.tmp")
        torch.save(record, temporary)
        temporary.replace(path)
        manifest["subsets"][name] = {
            "path": str(path.resolve()),
            "sha256": sha256_file(path),
            "indices": list(indices),
            "full_pair_reconstruction_exact": record[
                "full_pair_reconstruction_exact"
            ],
        }
    manifest_path = args.out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=1) + "\n")
    print("wrote %d canonical %s subsets" % (len(SUBSETS), args.dataset))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
