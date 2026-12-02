#!/usr/bin/env python3
"""Collect the frozen secondary studies into paper/data/studies.json.

Each study was analysed by its campaign's own script, which wrote a Markdown
results table next to its analysis JSON. This script parses those tables
without changing any value. Interval strings "+a [+l,+u]" become
{"mean", "lo", "hi"}; "w/t/l" becomes three integers. Input hashes are recorded.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[2]
RES = HERE.parent / "paper/experiments/results"
V2 = RES / "TIEBREAK_FINAL-REPAIRED-STABLE-TIES-V2-20260825"
STUDIES = {
    "multishot": V2 / "multishot/analysis/RESULTS.md",
    "repair_ablation": V2 / "repair_ablation/analysis/RESULTS.md",
    "operating_sensitivity": V2 / "operating_sensitivity/analysis/RESULTS.md",
    "backbones": V2 / "backbones/analysis/RESULTS.md",
    "novel_orders": V2 / "novel_orders/analysis/RESULTS.md",
    "ula_transfer": V2 / "ula_transfer/analysis/RESULTS.md",
    "support_corruption": V2 / "support_corruption/analysis/RESULTS.md",
    "prompt_members_all": V2 / "prompt_members_all_datasets/analysis/RESULTS.md",
    "failures": V2 / "analysis/failures/RESULTS.md",
    "matched_bias": RES / "TIEBREAK_PROTOCOL-EXTENSION-20260826/matched_bias/analysis/RESULTS.md",
    "semantic_controls": RES / "TIEBREAK_SEMANTIC-CONTROLS-20260827/analysis/analysis.md",
    "runtime": V2 / "runtime_invariance/analysis/RESULTS.md",
}
INTERVAL = re.compile(r"^([+-]?[\d.]+(?:e[+-]?\d+)?)\s*\[([+-]?[\d.]+),\s*([+-]?[\d.]+)\]$")
WTL = re.compile(r"^(\d+)/(\d+)/(\d+)$")
NUM = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)(e[+-]?\d+)?$")


def cell(v: str):
    v = v.strip()
    m = INTERVAL.match(v)
    if m:
        return {"mean": float(m.group(1)), "lo": float(m.group(2)), "hi": float(m.group(3))}
    m = WTL.match(v)
    if m:
        return {"w": int(m.group(1)), "t": int(m.group(2)), "l": int(m.group(3))}
    if NUM.match(v):
        return float(v)
    return v


def tables(text: str):
    out, cur, header = [], None, None
    for line in text.splitlines():
        if line.startswith("|"):
            parts = [p.strip() for p in line.strip().strip("|").split("|")]
            if header is None:
                header = parts
                cur = []
            elif set("".join(parts)) <= set("-: "):
                continue
            else:
                cur.append({h: cell(p) for h, p in zip(header, parts)})
        else:
            if header is not None:
                out.append({"columns": header, "rows": cur})
            header, cur = None, None
    if header is not None:
        out.append({"columns": header, "rows": cur})
    return out


def main():
    data = {"schema": "plos-secondary-studies-v1", "inputs": {}, "studies": {}}
    for key, path in STUDIES.items():
        if not path.exists():
            data["studies"][key] = None
            continue
        text = path.read_text()
        data["inputs"][str(path.relative_to(REPO))] = hashlib.sha256(text.encode()).hexdigest()
        data["studies"][key] = tables(text)
    out_dir = HERE / "data/studies"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "INPUTS.json").write_text(json.dumps(data["inputs"], indent=1))
    for key, tabs in data["studies"].items():
        (out_dir / f"{key}.json").write_text(json.dumps(tabs, separators=(",", ":")))
    for k, v in data["studies"].items():
        print(k, None if v is None else [len(t["rows"]) for t in v])


if __name__ == "__main__":
    main()
