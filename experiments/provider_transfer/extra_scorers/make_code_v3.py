#!/usr/bin/env python3
"""Build code_v3 = frozen code_v2 + four further training-free scorers.

Only dispatch is added: multiscore_anchors.py learns the new scorer names and routes them to
extra_anchors.py, and run_exact_multiscore.py records their configuration. Every other file,
including the Arbiter (TIEBREAK) method code and the (K, eta) derivation, is copied unchanged; the
script verifies this and writes CODE_V3_PROVENANCE.json with the hashes of both trees.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

src, dst, extra = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
if dst.exists():
    raise SystemExit(f"{dst} exists; refusing to overwrite")
shutil.copytree(src, dst)
shutil.copy2(extra, dst / "extra_anchors.py")


def patch(path: Path, edits: list[tuple[str, str]]):
    text = path.read_text()
    for old, new in edits:
        if text.count(old) != 1:
            raise SystemExit(f"{path.name}: anchor text not found exactly once: {old[:60]!r}")
        text = text.replace(old, new)
    path.write_text(text)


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
     "from extra_anchors import EXTRA_ANCHORS, EXTRA_CONFIG  # code_v3: further training-free scorers\n\n\n"
     "def _config_for_anchor(\n"),
    ("    if name == \"hycal\":\n        return {\n            **hycal_method_config(),\n",
     "    if name in EXTRA_ANCHORS:\n        return {**common, **EXTRA_CONFIG[name]}\n"
     "    if name == \"hycal\":\n        return {\n            **hycal_method_config(),\n"),
])


def tree(root: Path) -> dict:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.glob("*")) if p.is_file()}


a, b = tree(src), tree(dst)
changed = sorted(k for k in a if a[k] != b.get(k))
added = sorted(k for k in b if k not in a)
allowed = {"multiscore_anchors.py", "run_exact_multiscore.py"}
if set(changed) - allowed or added != ["extra_anchors.py"]:
    raise SystemExit(f"unexpected changes: changed={changed} added={added}")
(dst / "CODE_V3_PROVENANCE.json").write_text(json.dumps(
    {"source": str(src), "changed": changed, "added": added,
     "unchanged_method_files": {k: a[k] for k in ("final_tiebreak.py", "derive_multiscore_compact.py",
                                                   "variant_bridge.py", "core.py") if k in a},
     "sha256_v2": a, "sha256_v3": b}, indent=1))
print("code_v3 built; changed:", changed, "added:", added)
