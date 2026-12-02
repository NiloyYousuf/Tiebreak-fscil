#!/usr/bin/env python3
"""Compare pre-hardening and deployment-stable primary target evaluations."""
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path


DATASETS = ("cifar100", "cub200", "miniimagenet")
ANCHORS = (
    "clip_zeroshot",
    "cosine_ncm",
    "teen",
    "shared_lda",
    "bimc_sgl",
    "bimc_ens",
)


def load(path: Path) -> dict:
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise RuntimeError("expected JSON object: %s" % path)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--old-results", required=True, type=Path)
    parser.add_argument("--new-results", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    rows = []
    all_seed_payloads_equal = True
    all_configs_effectively_equal = True
    for dataset in DATASETS:
        old = load(args.old_results / (dataset + ".json"))
        new = load(args.new_results / (dataset + ".json"))
        if old.get("completed_seeds") != list(range(1, 21)):
            raise RuntimeError("old result is incomplete: %s" % dataset)
        if new.get("completed_seeds") != list(range(1, 21)):
            raise RuntimeError("new result is incomplete: %s" % dataset)
        for anchor in ANCHORS:
            arm = "tiebreak_" + anchor
            old_arm = old["arms"][arm]
            new_arm = new["arms"][arm]
            seed_equal = old_arm["per_seed"] == new_arm["per_seed"]
            old_config = old_arm["config"]
            new_config = new_arm["config"]
            effective_equal = int(old_config["K"]) == int(new_config["K"])
            # Both executions multiply float32 score tensors, so casting the
            # published scalar to IEEE float32 captures its effective value.
            old_eta32 = struct.unpack("!f", struct.pack("!f", float(old_config["eta"])))[0]
            new_eta32 = struct.unpack("!f", struct.pack("!f", float(new_config["eta"])))[0]
            effective_equal &= old_eta32 == new_eta32
            all_seed_payloads_equal &= seed_equal
            all_configs_effectively_equal &= effective_equal
            rows.append(
                {
                    "dataset": dataset,
                    "anchor": anchor,
                    "old_config": {"K": old_config["K"], "eta": old_config["eta"]},
                    "new_config": {"K": new_config["K"], "eta": new_config["eta"]},
                    "old_eta_float32": old_eta32,
                    "new_eta_float32": new_eta32,
                    "effective_config_equal": effective_equal,
                    "all_seed_metric_payloads_bit_exact": seed_equal,
                }
            )
    report = {
        "schema": "tiebreak_primary-target-rerun-audit-v1",
        "old_results": str(args.old_results.resolve()),
        "new_results": str(args.new_results.resolve()),
        "all_effective_public_configs_equal": all_configs_effectively_equal,
        "all_seed_metric_payloads_bit_exact": all_seed_payloads_equal,
        "cells": len(rows),
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(args.out.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(args.out)
    print(json.dumps({
        "all_effective_public_configs_equal": all_configs_effectively_equal,
        "all_seed_metric_payloads_bit_exact": all_seed_payloads_equal,
        "cells": len(rows),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
