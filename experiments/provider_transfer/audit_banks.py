#!/usr/bin/env python3
"""Text-level contract audit of every prompt bank in the provider-transfer study.

Applies the unchanged audit used for the canonical banks (audit_prompt_bank.py,
copied from the archived OJCS evaluation code) to the canonical Gemini banks and
to each regenerated bank. Reads text only.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_prompt_bank import FINE_GRAINED_BAND, GENERAL_BAND, audit_bank  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--providers", default="qwen3-8b,ministral-8b,qwen3-30b-a3b,mistral-small-24b")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    out = {}
    banks = {"gemini-3.5-flash": {ds: args.run_dir / "canonical_banks" / f"{ds}_prompt_tensor_legacy.json"
                                  for ds in ("cifar100", "cub200", "miniimagenet")}}
    for p in args.providers.split(","):
        banks[p] = {ds: args.run_dir / "banks" / p / f"{ds}.json" for ds in ("cifar100", "cub200", "miniimagenet")}
    for prov, per in banks.items():
        out[prov] = {}
        for ds, path in per.items():
            band = FINE_GRAINED_BAND if ds == "cub200" else GENERAL_BAND
            out[prov][ds] = audit_bank(path, key=ds, band=band, label=f"{prov}:{ds}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
