#!/usr/bin/env python3
"""Build code_v4 = code_v3 + one aggregation variant for the hybrid test.

Variant "final_active_mean_equal_base": each shortlisted candidate's correction is the mean of its
pair evidence over its own active edges (edges that touch a new class), as in the "mean over active
edges" ablation; then every base candidate receives one common shift (the mean of the base rows), as in
the frozen rule. It keeps the frozen rule's base--base invariance and |correction| <= 1 bound and gives
up only the zero-sum property. The frozen rule and every other variant are untouched; the evaluator
enforces the base--base invariance for this variant as it does for the frozen rule.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
if dst.exists():
    raise SystemExit(f"{dst} exists; refusing to overwrite")
shutil.copytree(src, dst)


def patch(path: Path, edits):
    text = path.read_text()
    for old, new in edits:
        if text.count(old) != 1:
            raise SystemExit(f"{path.name}: anchor text not found exactly once: {old[:60]!r}")
        text = text.replace(old, new)
    path.write_text(text)


patch(dst / "final_tiebreak.py", [
    ('ABLATION_ROW_MEAN = "final_row_mean"\n',
     'ABLATION_ROW_MEAN = "final_row_mean"\n'
     'HYBRID_ACTIVE_MEAN = "final_active_mean_equal_base"  # code_v4 hybrid test\n'),
    ("    ABLATION_ROW_MEAN,\n)\n", "    ABLATION_ROW_MEAN,\n    HYBRID_ACTIVE_MEAN,\n)\n"),
    ("        if boundary_aggregation:\n            row = weighted.sum(2) / float(max(width - 1, 1))\n",
     "        if config.variant == HYBRID_ACTIVE_MEAN:\n"
     "            # mean over each candidate's active edges, then one common shift for every base candidate\n"
     "            weights = allowed.to(evidence.dtype)\n"
     "            row = weighted.sum(2) / weights.sum(2).clamp_min(1.0)\n"
     "            base_count = candidate_is_base.sum(1, keepdim=True)\n"
     "            base_mean = (\n"
     "                (row * candidate_is_base.to(row.dtype)).sum(1, keepdim=True)\n"
     "                / base_count.clamp_min(1).to(row.dtype)\n"
     "            )\n"
     "            row = torch.where(candidate_is_base, base_mean, row)\n"
     "        elif boundary_aggregation:\n            row = weighted.sum(2) / float(max(width - 1, 1))\n"),
])
patch(dst / "run_exact_multiscore.py", [
    ("                    if (\n                        variant == REPAIRED\n                        and\n"
     "                        corrected.max_abs_base_correction_range\n",
     "                    if (\n                        variant in (REPAIRED, \"final_active_mean_equal_base\")\n"
     "                        and\n                        corrected.max_abs_base_correction_range\n"),
])


def tree(root: Path) -> dict:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.glob("*")) if p.is_file()}


a, b = tree(src), tree(dst)
changed = sorted(k for k in a if a[k] != b.get(k))
if set(changed) != {"final_tiebreak.py", "run_exact_multiscore.py"}:
    raise SystemExit(f"unexpected changes: {changed}")
(dst / "CODE_V4_PROVENANCE.json").write_text(json.dumps(
    {"source": str(src), "changed": changed, "variant": "final_active_mean_equal_base",
     "sha256_v3": a, "sha256_v4": b}, indent=1))
print("code_v4 built; changed:", changed)
