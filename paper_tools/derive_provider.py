#!/usr/bin/env python3
"""Provider-transfer summary (paper/data/provider_transfer.json).

Reads the analyses and the text audit copied back from the WORKERA campaign into
projects/tiebreak/experiments/provider-transfer-20261121/collected/ (see that
folder's README). Writes nothing if the campaign has not completed, so the
manuscript keeps its pending markers.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[2]
COL = HERE.parent / "experiments/provider-transfer-20261121/collected"
PROVIDERS = ["gemini-reencode", "qwen3-8b", "ministral-8b", "qwen3-30b-a3b", "mistral-small-24b"]
GENERATED = PROVIDERS[1:]
DS = ["cifar100", "cub200", "miniimagenet"]
SC = ["clip_zeroshot", "cosine_ncm", "teen", "shared_lda", "bimc_sgl", "bimc_ens"]


def main():
    if not (COL / "COMPLETE").exists():
        print("provider-transfer campaign not collected; nothing written")
        return
    out = {"schema": "plos-provider-transfer-v1", "inputs": {}, "providers": {}, "audit": {}, "operating": {}}
    for prov in PROVIDERS:
        path = COL / "analysis" / prov / "analysis.json"
        out["inputs"][str(path.relative_to(REPO))] = hashlib.sha256(path.read_bytes()).hexdigest()
        a = json.loads(path.read_text())
        out["providers"][prov] = {}
        out["operating"][prov] = {}
        for ds in DS:
            out["providers"][prov][ds] = {}
            out["operating"][prov][ds] = {}
            for sc in SC:
                p = a["datasets"][ds][sc]["paired_tiebreak_minus_anchor"]["avg"]
                out["providers"][prov][ds][sc] = {"mean": p["mean"], "lo": p["ci95"][0], "hi": p["ci95"][1],
                                                  "wins": p["wins"], "losses": p["losses"],
                                                  "anchor_avg": a["datasets"][ds][sc]["anchor"]["mean_avg"],
                                                  "ours_avg": a["datasets"][ds][sc]["tiebreak"]["mean_avg"]}
                out["operating"][prov][ds][sc] = a["datasets"][ds][sc]["public_config"]
    audit_path = COL / "analysis/prompt_audit.json"
    out["inputs"][str(audit_path.relative_to(REPO))] = hashlib.sha256(audit_path.read_bytes()).hexdigest()
    audit = json.loads(audit_path.read_text())
    for prov, per in audit.items():
        out["audit"][prov] = {}
        for ds, rec in per.items():
            c = rec["contract"]
            out["audit"][prov][ds] = {
                "target_named_pct": 100.0 * c["target_named_rate"],
                "rival_named_pct": 100.0 * c["contrast_leak_rate"],
                "contract": c, "length": rec.get("length"), "diversity": rec.get("diversity"),
                "coverage": rec.get("coverage")}
    gen = {}
    for prov in GENERATED:
        gen[prov] = {}
        for ds in DS:
            meta = json.loads((COL / "banks" / prov / f"{ds}.metadata.json").read_text())
            out["inputs"][f"collected/banks/{prov}/{ds}.metadata.json"] = meta.get("canonical_bank_sha256", "")
            gen[prov][ds] = {"contract_outcome": meta["contract_outcome"], "wall_seconds": meta["wall_seconds"],
                             "model": meta["model"], "vllm_version": meta["vllm_version"]}
    out["generation"] = gen
    dst = HERE / "data/provider_transfer.json"
    dst.write_text(json.dumps(out, indent=1))
    print("wrote", dst)


if __name__ == "__main__":
    main()
