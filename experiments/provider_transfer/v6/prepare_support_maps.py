"""Build and verify support maps for shot and class-order experiments.

The maps are produced by the released BiMC data manager and checked by
reconstructing the support tensors from their row indices.  This is the same
identity gate used for the canonical five-shot maps.  No query feature or
target metric is read by this script.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from pathlib import Path

import torch
import torch.nn.functional as F

from core import ROOT, SPECS, frozen, portable


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def seed_range(text):
    if "-" not in text:
        return (int(text),)
    lo, hi = map(int, text.split("-", 1))
    if lo < 1 or hi < lo:
        raise ValueError("invalid seed range: %s" % text)
    return tuple(range(lo, hi + 1))


def canonical_five_shot(ds, seed):
    return ROOT / "experiments" / "clef_ablations" / "support_maps" / (
        "support_%s_seed%d.json" % (ds, seed)
    )


def build_map(ds, shots, seed, train_cpu):
    spec = SPECS[ds]
    ref = frozen.ref
    support_index = frozen.support_index
    cfg = ref.setup_cfg(
        str(ROOT / spec["data_cfg"]), str(ROOT / "configs/trainers/bimc.yaml")
    )
    cfg.defrost()
    cfg.SEED = int(seed)
    cfg.DATASET.NUM_INC_SHOT = int(shots)
    cfg.TRAINER.BiMC.USING_ENSEMBLE = True
    cfg.DEVICE.GPU_ID = "0"
    cfg.freeze()

    ref.set_seed(seed)
    random.seed(seed)
    dm = ref.DatasetManager(cfg)
    state = ref.build_seed_support_state(dm, train_cpu)

    ref.set_seed(seed)
    random.seed(seed)
    dm_index = ref.DatasetManager(cfg)
    indices = support_index.build_support_indices(dm_index)
    err = float(support_index.validate_support_indices(state, indices, train_cpu))
    if err > 1e-5:
        raise RuntimeError(
            "%s k=%d seed=%d support reconstruction error %.3e" %
            (ds, shots, seed, err)
        )

    support = {
        str(int(cls)): list(map(int, rows.tolist()))
        for cls, rows in indices["support_by_class"].items()
    }
    widths = sorted({len(rows) for rows in support.values()})
    if widths != [shots]:
        raise RuntimeError("%s k=%d seed=%d widths=%s" % (ds, shots, seed, widths))
    flat = [row for rows in support.values() for row in rows]
    if len(flat) != len(set(flat)):
        raise RuntimeError("%s k=%d seed=%d duplicate support rows" % (ds, shots, seed))
    tasks = {
        str(int(task)): list(map(int, classes))
        for task, classes in indices["task_novel_classes"].items()
        if int(task) > 0
    }
    return {
        "schema": "ojcs-support-map-v2",
        "dataset": ds,
        "shots": int(shots),
        "seed": int(seed),
        "support_by_class": support,
        "task_novel_classes": tasks,
        "reconstruction_error": err,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", default="cifar100,cub200,miniimagenet")
    parser.add_argument("--shots", default="1,3,5,10,15,20")
    parser.add_argument("--seeds", default="1-20")
    parser.add_argument(
        "--out-dir",
        default=str(ROOT / "experiments/ojcs_extensions_20260810/support_maps"),
    )
    args = parser.parse_args()
    datasets = tuple(x.strip() for x in args.datasets.split(",") if x.strip())
    shots_all = tuple(int(x) for x in args.shots.split(",") if x.strip())
    seeds = seed_range(args.seeds)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    runs = []
    for ds in datasets:
        train_raw, _test, _labels = portable.load_features(SPECS[ds]["feature_cache"])
        train_cpu = F.normalize(train_raw.float(), dim=-1)
        for shots in shots_all:
            for seed in seeds:
                payload = build_map(ds, shots, seed, train_cpu)
                path = out_dir / ("support_%s_k%d_seed%d.json" % (ds, shots, seed))
                with open(path, "w") as handle:
                    json.dump(payload, handle, indent=1, allow_nan=False)
                five_exact = None
                if shots == 5 and seed <= 20:
                    old = canonical_five_shot(ds, seed)
                    if old.is_file():
                        prior = json.load(open(old))
                        five_exact = (
                            payload["support_by_class"] == {
                                str(k): v for k, v in prior["support_by_class"].items()
                            }
                            and payload["task_novel_classes"] == {
                                str(k): v for k, v in prior["task_novel_classes"].items()
                            }
                        )
                        if not five_exact:
                            raise RuntimeError(
                                "%s seed=%d regenerated five-shot map drift" % (ds, seed)
                            )
                runs.append(
                    {
                        "dataset": ds,
                        "shots": shots,
                        "seed": seed,
                        "path": path.name,
                        "sha256": sha256_file(path),
                        "rows": sum(len(v) for v in payload["support_by_class"].values()),
                        "reconstruction_error": payload["reconstruction_error"],
                        "canonical_five_shot_exact": five_exact,
                    }
                )
                print(
                    "%-13s k=%-2d seed=%-2d rows=%-4d err=%.1e%s" %
                    (
                        ds,
                        shots,
                        seed,
                        runs[-1]["rows"],
                        payload["reconstruction_error"],
                        " five-shot-exact" if five_exact else "",
                    ),
                    flush=True,
                )

    summary = {
        "schema": "ojcs-support-map-campaign-v2",
        "information_boundary": (
            "support indices only; no query feature, prediction, or target metric read"
        ),
        "datasets": list(datasets),
        "shots": list(shots_all),
        "seeds": list(seeds),
        "all_reconstruction_errors_within_1e-5": all(
            row["reconstruction_error"] <= 1e-5 for row in runs
        ),
        "all_available_five_shot_maps_exact": all(
            row["canonical_five_shot_exact"] is not False for row in runs
        ),
        "runs": runs,
    }
    summary_path = out_dir / "summary.json"
    with open(summary_path, "w") as handle:
        json.dump(summary, handle, indent=1, allow_nan=False)
    print("wrote %s" % summary_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
