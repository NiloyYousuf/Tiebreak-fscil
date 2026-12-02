#!/usr/bin/env python3
"""Write the single-file LaTeX source that PLOS asks for (main_plos_submission.tex).

The PLOS template requires the manuscript source in one file, without \\input or \\bibliography. This inlines
every \\input{...} (generated numbers and tables), replaces \\bibliography{...} with the BibTeX output
(main_plos.bbl) and switches off the figure previews, since figures are uploaded separately as TIFF files.
"""
from __future__ import annotations

import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]


def inline(text: str) -> str:
    def rep(m):
        name = m.group(1)
        f = HERE / (name if name.endswith(".tex") else name + ".tex")
        body = "\n".join(l for l in f.read_text().splitlines() if not l.lstrip().startswith("%"))
        return inline(body)
    return _sub(text, rep)


def _sub(text, rep):
    out, pos = [], 0
    for m in re.finditer(r"\\input\{([^}]+)\}", text):
        out.append(text[pos:m.start()]); out.append(rep(m)); pos = m.end()
    out.append(text[pos:])
    return "".join(out)


def main():
    src = (HERE / "main_plos.tex").read_text()
    src = src.replace("\\newif\\ifpreviewfigures \\previewfigurestrue", "\\newif\\ifpreviewfigures \\previewfiguresfalse")
    src = inline(src)
    bbl = (HERE / "main_plos.bbl").read_text()
    src = src.replace("\\bibliography{references}", bbl.strip())
    assert "\\input{" not in src and "\\bibliography{" not in src
    (HERE / "main_plos_submission.tex").write_text(src)
    print("wrote main_plos_submission.tex (single file, no figures)")


if __name__ == "__main__":
    main()
