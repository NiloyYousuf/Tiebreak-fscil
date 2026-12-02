"""Build code_v7 from the frozen code_v6: add the Goswami et al. calibrated-FeCAM scorer (calib_anchor.py) to the
extra-scorer dispatch. Every other file is copied byte for byte; CODE_V7_PROVENANCE.json records all hashes."""
import hashlib, json, shutil, sys
from pathlib import Path

v6, v7, src = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
if v7.exists():
    shutil.rmtree(v7)
shutil.copytree(v6, v7, ignore=shutil.ignore_patterns("__pycache__"))
shutil.copy2(src / "calib_anchor.py", v7 / "calib_anchor.py")
p = v7 / "extra_anchors.py"
s = p.read_text()
edits = [
    ('EXTRA_ANCHORS = ("simpleshot", "fecam", "ranpac", "tip_adapter")',
     'import calib_anchor\nEXTRA_ANCHORS = ("simpleshot", "fecam", "ranpac", "tip_adapter", calib_anchor.NAME)'),
    ('    "tip_adapter": "Tip-Adapter",\n}',
     '    "tip_adapter": "Tip-Adapter",\n    calib_anchor.NAME: calib_anchor.DISPLAY,\n}'),
    ('def extra_pseudo_scores(name: str, bundle, query: torch.Tensor, session: Mapping) -> torch.Tensor:\n    """Base-only pseudo-session: pseudo-base blocks are the statistic rows, pseudo-new blocks the supports."""\n',
     'def extra_pseudo_scores(name: str, bundle, query: torch.Tensor, session: Mapping) -> torch.Tensor:\n    """Base-only pseudo-session: pseudo-base blocks are the statistic rows, pseudo-new blocks the supports."""\n    if name == calib_anchor.NAME:\n        return calib_anchor.pseudo_scores(bundle, query, session)\n'),
    ('def extra_target_scores(name: str, bundle, query, feats_by_class, support_state, count, num_base):\n',
     'def extra_target_scores(name: str, bundle, query, feats_by_class, support_state, count, num_base):\n    if name == calib_anchor.NAME:\n        return calib_anchor.target_scores(bundle, query, feats_by_class, support_state, count, num_base)\n'),
]
for old, new in edits:
    if s.count(old) != 1:
        raise SystemExit("edit anchor not found exactly once: %r" % old[:60])
    s = s.replace(old, new)
cfg_anchor = '\nFECAM_ALPHA1 = 1.0'
s = s.replace(cfg_anchor, '\nEXTRA_CONFIG[calib_anchor.NAME] = calib_anchor.CONFIG\n' + cfg_anchor, 1)
p.write_text(s)
h = lambda f: hashlib.sha256(f.read_bytes()).hexdigest()
files = sorted(f.relative_to(v7).as_posix() for f in v7.rglob("*") if f.is_file())
changed = [f for f in files if not (v6 / f).is_file() or h(v6 / f) != h(v7 / f)]
assert set(changed) == {"extra_anchors.py", "calib_anchor.py"}, changed
json.dump({"base": str(v6), "changed": changed, "sha256": {f: h(v7 / f) for f in files}}, open(v7 / "CODE_V7_PROVENANCE.json", "w"), indent=1)
print("code_v7 ok; changed:", changed)
