#!/usr/bin/env python3
"""Rewrite the generated tables (generated/tab_*.tex) in the ruling style of the PLOS LaTeX template.

The table generators write booktabs tables. The PLOS template (plos_latex_template.tex) uses cell-based
tables: vertical rules between columns, \\hline after every row and \\thickhline under the header. PLOS
also forbids spacing used for layout inside tables, so \\addlinespace, \\quad indents, \\shortstack line
breaks and small-size sub-cells are removed. Every table is set full width (tabularx at \\linewidth). Runs last
in tools/build.sh and is idempotent.
"""
from __future__ import annotations

import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
MARK = "% PLOS template ruling (tools/plos_tables.py)\n"
RULE = re.compile(r"^\s*(\\hline|\\thickhline|\\cline\{[^}]*\})")


def _group(s: str, i: int) -> int:
    """Index just past the brace group that starts at s[i] == '{'."""
    depth = 0
    for k in range(i, len(s)):
        depth += {"{": 1, "}": -1}.get(s[k], 0)
        if depth == 0:
            return k + 1
    raise ValueError(f"unbalanced braces in {s!r}")


def ruled_spec(spec: str) -> str:
    """'lc>{..}p{3cm}r' -> '|l|c|>{..}p{3cm}|r|'."""
    cols, i, pre = [], 0, ""
    while i < len(spec):
        ch = spec[i]
        if ch.isspace() or ch == "|":
            i += 1
        elif ch in "><@!":
            j = _group(spec, i + 1)
            if ch in "@!":                       # inter-column material is dropped with the rule
                i = j
                continue
            pre += spec[i:j]
            i = j
        elif ch in "pmb":
            j = _group(spec, i + 1)
            cols.append(pre + spec[i:j]); pre = ""; i = j
        else:
            cols.append(pre + ch); pre = ""; i += 1
    return "|" + "|".join(cols) + "|"


XC = r">{\centering\arraybackslash}X"


def full_width(tex: str) -> str:
    """Ruled tabular -> tabularx at the full text width. Text columns (l, p) keep their natural width;
    the number columns (c, r) become equal centred X columns that share the rest of the line."""
    m = re.search(r"\\begin\{tabular\}", tex)
    if not m:
        return tex
    j = _group(tex, m.end())
    cols = ruled_spec(tex[m.end() + 1:j - 1]).strip("|").split("|")
    # width of each column: its longest cell in the last header row and the body (merged cells skipped)
    head, _, body = tex[j:].partition("\\thickhline")
    rows = head.strip().split("\\\\")[-2:-1] + body.split("\\\\")
    longest = [1] * len(cols)
    for r, row in enumerate(rows):
        if "\\multicolumn" in row:
            continue
        cells = re.sub(r"\\(hline|cline\{[^}]*\}|rowcolor\{[^}]*\}|end\{tabular\})", "", row).split("&")
        if len(cells) != len(cols):
            continue
        for k, c in enumerate(cells):
            vis = re.sub(r"\\method\{\}", "TieBreak", c).replace("\\pm", "+").replace("~", " ")
            vis = re.sub(r"\\[a-zA-Z]+|[{}$^]", "", vis).strip()
            # header text may wrap between words; numbers may not
            size = max(map(len, vis.split()), default=0) if r == 0 else len(vis)
            longest[k] = max(longest[k], size + 3)       # + 3 characters for the column padding
    xs = [k for k, c in enumerate(cols) if re.sub(r"^>\{[^}]*\}(\{[^}]*\})?", "", c) in ("c", "r")]
    mean = sum(longest[k] for k in xs) / max(len(xs), 1)
    scale = len(xs) / max(sum(min(max(longest[k] / mean, 0.4), 2.5) for k in xs), 1e-9)
    out = []
    for k, c in enumerate(cols):
        core = re.sub(r"^>\{[^}]*\}(\{[^}]*\})?", "", c)
        if core in ("c", "r"):
            w = scale * min(max(longest[k] / mean, 0.4), 2.5)
            out.append(XC if abs(w - 1) < 0.15 else XC.replace("X", f">{{\\hsize={w:.3f}\\hsize}}X"))
        elif core.startswith("p") and k == 0:
            out.append("l")
        else:
            out.append(c)
    tex = tex[:m.start()] + "\\begin{tabularx}{\\linewidth}{|" + "|".join(out) + "|}" + tex[j:]
    return tex.replace("\\end{tabular}", "\\end{tabularx}")


def ties(tex: str) -> str:
    """A number cell never wraps: tie a value to its gain, interval or count, and the parts of an interval."""
    head, sep, body = tex.partition("\\thickhline")
    body = re.sub(r"(\d|\}|\$)\s+([(\[])", r"\1~\2", body)
    body = re.sub(r"\s*\$\\pm\$\s*", "~$\\\\pm$~", body)
    body = re.sub(r",\s+(?=[-+$\d])", ",~", body)
    return head + sep + body


def convert(tex: str) -> str:
    m = re.search(r"\\begin\{tabular\}", tex)
    j = _group(tex, m.end())
    tex = tex[:m.end()] + "{" + ruled_spec(tex[m.end() + 1:j - 1]) + "}" + tex[j:]
    # cell content: no layout spacing, no line breaks inside cells, no reduced-size sub-cells
    tex = re.sub(r"\\,\{\\scriptsize\s*\(([^)]*)\)\}", r"~(\1)", tex)   # value and gain stay on one line
    tex = tex.replace("\\,$\\pm$\\,", " $\\pm$ ")
    tex = re.sub(r"\\quad\s*\+\s*", "+ ", tex)
    tex = re.sub(r"\\shortstack\{([^}]*)\}", lambda m: m.group(1).replace("\\\\", " "), tex)
    tex = re.sub(r"\\addlinespace(\[[^\]]*\])?", "", tex)
    # rules
    tex = tex.replace("\\toprule", "\\hline").replace("\\bottomrule", "\\hline").replace("\\midrule", "\\thickhline")
    tex = re.sub(r"\\cmidrule(\([a-z]*\))?\{([0-9]+-[0-9]+)\}", r"\\cline{\2}", tex)
    out = []
    for line in tex.splitlines():
        # vertical rules on merged cells: a row-initial multicolumn gets a left rule as well
        def mc(mm, line=line):
            before = line[:mm.start()]
            first = re.sub(r"\\rowcolor\{[^}]*\}|\s", "", before) == ""
            spec = mm.group(2).strip("|")
            return f"\\multicolumn{{{mm.group(1)}}}{{{'|' if first else ''}{spec}|}}"
        line = re.sub(r"\\multicolumn\{(\d+)\}\{([^}]*)\}", mc, line)
        out.append(line)
    # every row is closed by a rule, as in the template
    lines, res = [l for l in out if l.strip()], []
    for k, line in enumerate(lines):
        res.append(line)
        if line.rstrip().endswith("\\\\"):
            nxt = lines[k + 1] if k + 1 < len(lines) else ""
            if not RULE.match(nxt):
                res[-1] = line.rstrip() + " \\hline"
    # collapse doubled rules (e.g. \hline directly followed by \hline from \bottomrule)
    text = "\n".join(res) + "\n"
    text = re.sub(r"\\hline\s*\n\s*\\hline", r"\\hline", text)
    text = re.sub(r"\\hline\s*\n\s*\\thickhline", r"\\thickhline", text)
    return MARK + text


def main():
    n = 0
    for f in sorted((HERE / "generated").glob("tab_*.tex")):
        s = f.read_text()
        if "\\begin{tabular}" not in s:              # already a full-width tabularx
            if ties(s) != s:
                f.write_text(ties(s)); n += 1
            continue
        head = "".join(l + "\n" for l in s.splitlines() if l.startswith("%") and l + "\n" != MARK)
        body = "\n".join(l for l in s.splitlines() if not l.startswith("%"))
        if "\\toprule" in body:
            body = convert(body)[len(MARK):]
        f.write_text(head + MARK + ties(full_width(body)))
        n += 1
    print(f"plos_tables: ruled {n} table(s)")


if __name__ == "__main__":
    main()
