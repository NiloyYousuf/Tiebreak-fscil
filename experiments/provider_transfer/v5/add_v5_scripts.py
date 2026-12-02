#!/usr/bin/env python3
"""Add to code_v5 the frozen scalar-offset control scripts and a TIEBREAK_ANCHORS override.

derive_global_novel_bias.py and run_global_novel_bias.py are copied unchanged from the protocol-extension
campaign. In them and in build_operating_sensitivity.py, the scorer list ANCHORS (the six primary scorers)
can be replaced by the environment variable TIEBREAK_ANCHORS; without it every script behaves exactly as frozen.
usage: add_v5_scripts.py <code_v5> <protocol_extension_code>
"""
import hashlib, json, shutil, sys
from pathlib import Path

v5, ext = Path(sys.argv[1]), Path(sys.argv[2])
for name in ("derive_global_novel_bias.py", "run_global_novel_bias.py"):
    shutil.copy2(ext / name, v5 / name)
OVERRIDE = ('import os as _tiebreak_os\nif _tiebreak_os.environ.get("TIEBREAK_ANCHORS"):  # code_v5: scorer list override\n'
            '    ANCHORS = tuple(_tiebreak_os.environ["TIEBREAK_ANCHORS"].split(","))\n\n\n')
for name in ("derive_global_novel_bias.py", "run_global_novel_bias.py", "build_operating_sensitivity.py"):
    path = v5 / name; text = path.read_text()
    marker = 'if __name__ == "__main__":'
    assert text.count(marker) == 1, name
    if "TIEBREAK_ANCHORS" not in text:
        text = text.replace(marker, OVERRIDE + marker)
        path.write_text(text)
prov = json.loads((v5 / "CODE_V5_PROVENANCE.json").read_text())
prov["added_scripts"] = {n: hashlib.sha256((v5 / n).read_bytes()).hexdigest()
                         for n in ("derive_global_novel_bias.py", "run_global_novel_bias.py", "build_operating_sensitivity.py")}
prov["added_scripts_source"] = str(ext)
(v5 / "CODE_V5_PROVENANCE.json").write_text(json.dumps(prov, indent=1))
print("added scalar-offset scripts and TIEBREAK_ANCHORS override")
