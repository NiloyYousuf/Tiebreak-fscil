#!/usr/bin/env python3
"""Freeze target-diagnostic one-variable K and eta operating artifacts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from multiscore_anchors import ANCHORS


DATASETS = ("cifar100", "cub200", "miniimagenet")
K_SETTINGS = {
    "k002": 2,
    "k005": 5,
    "k010": 10,
    "k015": 15,
    "k020": 20,
    "k030": 30,
    "k040": 40,
    "kall": None,
}
ETA_SETTINGS = {
    "e000": 0.0,
    "e025": 0.25,
    "e050": 0.50,
    "e075": 0.75,
    "e100": 1.00,
    "e125": 1.25,
    "e150": 1.50,
    "e200": 2.00,
}
CLASS_COUNTS = {"cifar100": 100, "cub200": 200, "miniimagenet": 100}


def write_artifact(source: Path, destination: Path, setting: str) -> None:
    payload = json.loads(source.read_text())
    if payload.get("schema") != "tiebreak_compact-multiscore-derivation-v1":
        raise RuntimeError("invalid source derivation %s" % source)
    original = dict(payload["public_config"])
    public = dict(original)
    if setting in K_SETTINGS:
        value = K_SETTINGS[setting]
        public["K"] = int(CLASS_COUNTS[payload["dataset"]] if value is None else value)
        variable = "K"
        diagnostic_value = "all" if value is None else int(value)
    elif setting in ETA_SETTINGS:
        multiplier = ETA_SETTINGS[setting]
        public["eta"] = float(original["eta"]) * float(multiplier)
        variable = "eta_multiplier"
        diagnostic_value = float(multiplier)
    else:
        raise ValueError(setting)
    payload.update(
        schema="tiebreak_compact-multiscore-diagnostic-operating-v1",
        diagnostic_only=True,
        diagnostic_setting=setting,
        diagnostic_variable=variable,
        diagnostic_value=diagnostic_value,
        source_public_config=original,
        source_derivation=str(source.resolve()),
        public_config=public,
        target_result_may_not_select_operating_point=True,
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=1) + "\n")
    temporary.replace(destination)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    source_dir = Path(args.source_dir)
    output_dir = Path(args.out_dir)
    settings = tuple(K_SETTINGS) + tuple(ETA_SETTINGS)
    for setting in settings:
        for dataset in DATASETS:
            for anchor in ANCHORS:
                source = source_dir / ("%s_%s.json" % (dataset, anchor))
                destination = output_dir / setting / source.name
                write_artifact(source, destination, setting)
    manifest = {
        "schema": "tiebreak_operating-sensitivity-manifest-v1",
        "diagnostic_only": True,
        "source_dir": str(source_dir.resolve()),
        "K_settings": K_SETTINGS,
        "eta_multiplier_settings": ETA_SETTINGS,
        "settings": list(settings),
        "target_result_may_not_select_operating_point": True,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print("wrote %d operating settings" % len(settings))
    return 0


import os as _tiebreak_os
if _tiebreak_os.environ.get("TIEBREAK_ANCHORS"):  # code_v5: scorer list override
    ANCHORS = tuple(_tiebreak_os.environ["TIEBREAK_ANCHORS"].split(","))


if __name__ == "__main__":
    raise SystemExit(main())
