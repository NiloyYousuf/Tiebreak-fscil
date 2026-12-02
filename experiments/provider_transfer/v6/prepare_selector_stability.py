#!/usr/bin/env python3
"""Freeze the selector-stability matrix without reading target results."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from multiscore_anchors import ANCHORS


DATASETS = ("cifar100", "cub200", "miniimagenet")
SETTINGS = {
    "ep03": {"episodes": 3, "salt": "canonical", "offset": 0},
    "ep06": {"episodes": 6, "salt": "canonical", "offset": 0, "reuse": True},
    "ep12": {"episodes": 12, "salt": "canonical", "offset": 0},
    "off101": {"episodes": 6, "salt": "canonical", "offset": 101},
    "off211": {"episodes": 6, "salt": "canonical", "offset": 211},
    "salt_a": {"episodes": 6, "salt": "strict-final-a", "offset": 0},
    "salt_b": {"episodes": 6, "salt": "strict-final-b", "offset": 0},
    **{
        "loo%d" % omitted: {
            "episodes": 5,
            "salt": "canonical",
            "indices": [index for index in range(6) if index != omitted],
        }
        for omitted in range(6)
    },
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    source = Path(args.source_dir)
    output = Path(args.out_dir)
    for setting, spec in SETTINGS.items():
        target = output / setting
        target.mkdir(parents=True, exist_ok=True)
        for dataset in DATASETS:
            for anchor in ANCHORS:
                if anchor == "bimc_ens" and not spec.get("reuse"):
                    continue
                source_path = source / ("%s_%s.json" % (dataset, anchor))
                payload = json.loads(source_path.read_text())
                payload["selector_stability_passthrough"] = True
                payload["selector_stability_setting"] = setting
                destination = target / source_path.name
                destination.write_text(json.dumps(payload, indent=1) + "\n")
    manifest = {
        "schema": "tiebreak_selector-stability-manifest-v1",
        "settings": SETTINGS,
        "source_dir": str(source.resolve()),
        "anchor_under_test": "bimc_ens",
        "target_accuracy_opened": False,
        "target_results_may_not_replace_the_canonical_ep06_selector": True,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print("froze %d selector settings" % len(SETTINGS))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
