#!/usr/bin/env python3
"""Build code_v5 for the eight-scorer studies.

code_v5 = frozen code_v2
        + the frozen semantic-control variants (final_tiebreak.py, run_exact_multiscore.py, variant_bridge.py
          and their analysis script copied unchanged from the semantic-controls campaign): comparative axis
          only, class-name axis only, cyclically mismatched comparative bank
        + one new control, final_no_support_check: both evidence branches enter unweighted (support
          weight rho fixed at 1); everything else, including the base--base invariance, is unchanged
        + the four further scorers (extra_anchors.py and the dispatch of make_code_v3.py).
The deployable rule repaired is untouched; the script records the hashes of every source.
usage: make_code_v5.py <code_v2> <semantic_controls_code> <extra_anchors.py> <out>
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

v2, sem, extra, dst = (Path(a) for a in sys.argv[1:5])
if dst.exists():
    raise SystemExit(f"{dst} exists; refusing to overwrite")
shutil.copytree(v2, dst)
for name in ("final_tiebreak.py", "run_exact_multiscore.py", "variant_bridge.py", "analyze_final_semantic_controls.py"):
    shutil.copy2(sem / name, dst / name)
shutil.copy2(extra, dst / "extra_anchors.py")


def patch(path: Path, edits):
    text = path.read_text()
    for old, new in edits:
        if text.count(old) != 1:
            raise SystemExit(f"{path.name}: anchor text not found exactly once: {old[:70]!r}")
        text = text.replace(old, new)
    path.write_text(text)


# ---- new control: no support check
patch(dst / "final_tiebreak.py", [
    ('ABLATION_MISMATCHED_COMPARATIVE = "final_mismatched_comparative"\n',
     'ABLATION_MISMATCHED_COMPARATIVE = "final_mismatched_comparative"\n'
     'ABLATION_NO_SUPPORT_CHECK = "final_no_support_check"  # code_v5: rho fixed at 1\n'),
    ("    ABLATION_MISMATCHED_COMPARATIVE,\n)\nBOUNDARY_PRESERVING_VARIANTS = (\n",
     "    ABLATION_MISMATCHED_COMPARATIVE,\n    ABLATION_NO_SUPPORT_CHECK,\n)\nBOUNDARY_PRESERVING_VARIANTS = (\n"),
    ("    ABLATION_MISMATCHED_COMPARATIVE,\n)\n\nPRIOR_DEGREES",
     "    ABLATION_MISMATCHED_COMPARATIVE,\n    ABLATION_NO_SUPPORT_CHECK,\n)\n\nPRIOR_DEGREES"),
    ("        elif class_name_only:\n            evidence = secondary_reliability * secondary\n",
     "        elif class_name_only:\n            evidence = secondary_reliability * secondary\n"
     "        elif config.variant == ABLATION_NO_SUPPORT_CHECK:\n"
     "            evidence = 0.5 * (primary + secondary)\n"),
])
# ---- four further scorers (identical dispatch to make_code_v3.py)
patch(dst / "multiscore_anchors.py", [
    ("    ula_ncm_scores,\n)\n",
     "    ula_ncm_scores,\n)\nfrom extra_anchors import (\n    EXTRA_ANCHORS,\n    EXTRA_DISPLAY_NAMES,\n"
     "    extra_pseudo_scores,\n    extra_target_scores,\n)\n"),
    ("    ULA_README_ANCHOR,\n)\n", "    ULA_README_ANCHOR,\n) + EXTRA_ANCHORS\n"),
    ("    \"ula_ncm_readme\": \"ULA-on-NCM transfer (README scale)\",\n}\n",
     "    \"ula_ncm_readme\": \"ULA-on-NCM transfer (README scale)\",\n}\nDISPLAY_NAMES.update(EXTRA_DISPLAY_NAMES)\n"),
    ("        \"ula_ncm_readme\",\n    }:\n", "        \"ula_ncm_readme\",\n    } | set(EXTRA_ANCHORS):\n"),
    ("    elif name == \"clip_zeroshot\":\n        scores = query @ bundle.text_names[ids].T\n",
     "    elif name in EXTRA_ANCHORS:\n        scores = extra_pseudo_scores(name, bundle, query, session)\n"
     "    elif name == \"clip_zeroshot\":\n        scores = query @ bundle.text_names[ids].T\n"),
    ("    elif name == \"clip_zeroshot\":\n        scores = query @ bundle.text_names[:count].T\n",
     "    elif name in EXTRA_ANCHORS:\n        scores = extra_target_scores(\n"
     "            name, bundle, query, feats_by_class, support_state, count, num_base\n        )\n"
     "    elif name == \"clip_zeroshot\":\n        scores = query @ bundle.text_names[:count].T\n"),
])
patch(dst / "run_exact_multiscore.py", [
    ("def _config_for_anchor(\n",
     "from extra_anchors import EXTRA_ANCHORS, EXTRA_CONFIG  # further training-free scorers\n\n\n"
     "def _config_for_anchor(\n"),
    ("    if name == \"hycal\":\n        return {\n            **hycal_method_config(),\n",
     "    if name in EXTRA_ANCHORS:\n        return {**common, **EXTRA_CONFIG[name]}\n"
     "    if name == \"hycal\":\n        return {\n            **hycal_method_config(),\n"),
])


def tree(root: Path) -> dict:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.glob("*")) if p.is_file()}


a, b = tree(v2), tree(dst)
changed = sorted(k for k in a if a[k] != b.get(k))
added = sorted(k for k in b if k not in a)
allowed = {"final_tiebreak.py", "run_exact_multiscore.py", "variant_bridge.py", "multiscore_anchors.py"}
if set(changed) - allowed or set(added) - {"extra_anchors.py", "analyze_final_semantic_controls.py"}:
    raise SystemExit(f"unexpected changes: changed={changed} added={added}")
(dst / "CODE_V5_PROVENANCE.json").write_text(json.dumps(
    {"code_v2": str(v2), "semantic_controls_code": str(sem), "changed": changed, "added": added,
     "sha256_v2": a, "sha256_semantic": tree(sem), "sha256_v5": b}, indent=1))
print("code_v5 built; changed:", changed, "added:", added)
