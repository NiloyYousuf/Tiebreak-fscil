#!/usr/bin/env python3
"""Evaluate a base-only-derived scalar novel bias on the exact target rows."""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from core import DEV, ROOT, SPECS, Bundle, frozen
from multiscore_anchors import (
    ANCHORS,
    target_anchor_scores,
    target_shared_lda_metric,
)
from run_exact_bimc_eval import precise_metric, summarize_precise
from run_exact_multiscore import parse_seeds, validate_support_manifest


METRICS = ("avg", "final", "base_final", "novel_final", "harm_avg", "pd")


def bias_prediction(
    scores: torch.Tensor,
    ids: torch.Tensor,
    is_base: torch.Tensor,
    bias: float,
) -> torch.Tensor:
    """Apply the scalar rule in difference space with stable class-order ties."""

    if not bool((~is_base).any()):
        return ids[scores.argmax(1)]
    base_positions = is_base.nonzero(as_tuple=True)[0]
    novel_positions = (~is_base).nonzero(as_tuple=True)[0]
    base_value, base_local = scores[:, is_base].double().max(1)
    novel_value, novel_local = scores[:, ~is_base].double().max(1)
    base_column = base_positions[base_local]
    novel_column = novel_positions[novel_local]
    threshold = base_value - novel_value
    choose_novel = (float(bias) > threshold) | (
        (float(bias) == threshold) & (novel_column < base_column)
    )
    column = torch.where(choose_novel, novel_column, base_column)
    return ids[column]


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=1) + "\n")
    temporary.replace(path)


@torch.no_grad()
def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=("cifar100", "cub200", "miniimagenet"))
    parser.add_argument("--bias-dir", required=True)
    parser.add_argument("--support-map-dir", required=True)
    parser.add_argument(
        "--reference-canonical",
        "--reference-primary",
        dest="reference_canonical",
        required=True,
        help="fresh canonical ep06 result used for exact unchanged-arm parity",
    )
    parser.add_argument("--seeds", default="1-20")
    parser.add_argument("--shots", type=int, default=5)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.shots < 1:
        parser.error("shots must be positive")
    seeds = parse_seeds(args.seeds)
    dataset = args.dataset
    started = time.time()

    biases, derivations = {}, {}
    for anchor in ANCHORS:
        path = Path(args.bias_dir) / (dataset + "_" + anchor + ".json")
        payload = json.loads(path.read_text())
        if (
            payload.get("schema") != "tiebreak_global-novel-bias-derivation-v1"
            or payload.get("dataset") != dataset
            or payload.get("anchor") != anchor
            or payload.get("target_accuracy_opened") is not False
            or not payload.get("all_pass")
        ):
            raise RuntimeError("invalid bias derivation %s" % path)
        biases[anchor] = float(payload["public_config"]["novel_bias"])
        derivations[anchor] = str(path.resolve())

    reference_path = Path(args.reference_canonical)
    reference = json.loads(reference_path.read_text())
    if (
        reference.get("dataset") != dataset
        or reference.get("completed_seeds") != list(range(1, 21))
        or not reference.get("integrity", {}).get("all_pass")
    ):
        raise RuntimeError("invalid fresh canonical reference %s" % reference_path)

    spec = SPECS[dataset]
    cfg = frozen.ref.setup_cfg(
        str(ROOT / spec["data_cfg"]), str(ROOT / "configs/trainers/bimc.yaml")
    )
    cfg.defrost()
    cfg.SEED = int(seeds[0])
    cfg.DATASET.NUM_INC_SHOT = int(args.shots)
    cfg.TRAINER.BiMC.USING_ENSEMBLE = True
    cfg.DEVICE.GPU_ID = "0"
    cfg.freeze()
    frozen.ref.set_seed(int(seeds[0]))
    random.seed(int(seeds[0]))
    dm_zero = frozen.ref.DatasetManager(cfg)
    train_targets = torch.as_tensor(
        np.asarray(dm_zero.train_targets), device=DEV
    ).long()

    bundle = Bundle(dataset, need_maps=False, fill_missing_pair=True)
    if bundle.train_f.shape[0] != train_targets.numel() or not torch.equal(
        bundle.tr_y, train_targets
    ):
        raise RuntimeError("feature/training-label order mismatch")
    cache = torch.load(
        ROOT / ("bimc_cache_%s.pt" % dataset),
        map_location="cpu",
        weights_only=False,
    )
    # Mirror the canonical evaluator's pair-cache load and independently verify
    # the shared method input, even though the scalar control does not consume
    # pairwise prompt axes.  Unchanged-arm parity is checked again below.
    pair = frozen.ref.load_pair(
        str(ROOT / spec["pair_cache"]), cache["text_features"]
    )
    if not torch.equal(pair, bundle.H_all):
        raise RuntimeError("TIEBREAK pair tensor differs from frozen legacy loader")
    feats_by_class, _ = frozen.ref.build_feature_maps(
        bundle.tr_y.detach().cpu().numpy(), bundle.train_f, DEV
    )
    num_base = int(cache["num_base"])
    lda_metric, lda_diagnostics = target_shared_lda_metric(feats_by_class, num_base)
    del lda_diagnostics

    rows = {
        key: []
        for anchor in ANCHORS
        for key in ("anchor_" + anchor, "bias_" + anchor)
    }
    integrity = {
        "support_manifest_exact": True,
        "session_zero_prediction_identity": True,
        "anchor_matches_fresh_canonical": True,
        "all_scores_finite": True,
        "support_manifests": [],
        "reference_canonical": str(reference_path.resolve()),
    }
    output = Path(args.out)
    for seed in seeds:
        cfg.defrost()
        cfg.SEED = int(seed)
        cfg.DATASET.NUM_INC_SHOT = int(args.shots)
        cfg.freeze()
        frozen.ref.set_seed(int(seed))
        random.seed(int(seed))
        dm = frozen.ref.DatasetManager(cfg)
        support_state = frozen.ref.build_seed_support_state(dm, bundle.train_f)
        integrity["support_manifests"].append(
            validate_support_manifest(
                Path(args.support_map_dir),
                dataset,
                int(args.shots),
                int(seed),
                bundle,
                support_state,
            )
        )
        metric_rows = {key: [] for key in rows}
        legacy_rows = {key: [] for key in rows}
        for task in range(dm.num_tasks):
            query, labels, exact_ensemble = frozen.ref.build_ensemble_scores(
                cache,
                dm,
                bundle.test_f,
                bundle.test_y,
                feats_by_class,
                support_state,
                task,
                cfg,
            )
            count = int(exact_ensemble.shape[1])
            ids = torch.arange(count, device=DEV)
            is_base = ids < num_base
            for anchor in ANCHORS:
                scores = target_anchor_scores(
                    anchor,
                    bundle,
                    cache,
                    query,
                    feats_by_class,
                    support_state,
                    count,
                    num_base,
                    exact_ensemble,
                    lda_metric,
                )
                if not bool(torch.isfinite(scores).all()):
                    integrity["all_scores_finite"] = False
                    raise RuntimeError("non-finite score for %s" % anchor)
                anchor_prediction = ids[scores.argmax(1)]
                shifted_prediction = bias_prediction(
                    scores, ids, is_base, biases[anchor]
                )
                if task == 0 and not torch.equal(
                    anchor_prediction, shifted_prediction
                ):
                    integrity["session_zero_prediction_identity"] = False
                    raise RuntimeError("bias changed the all-base session")
                for prefix, prediction in (
                    ("anchor_", anchor_prediction),
                    ("bias_", shifted_prediction),
                ):
                    key = prefix + anchor
                    metric_rows[key].append(
                        precise_metric(prediction, labels, num_base)
                    )
                    legacy_rows[key].append(
                        frozen.core.metric_row(
                            prediction, labels, num_base, task
                        )
                    )
        for anchor in ANCHORS:
            for prefix in ("anchor_", "bias_"):
                key = prefix + anchor
                rows[key].append(
                    summarize_precise(seed, metric_rows[key], legacy_rows[key])
                )
            expected = reference["arms"]["anchor_" + anchor]["per_seed"][
                int(seed) - 1
            ]
            observed = rows["anchor_" + anchor][-1]
            parity_differences = {
                metric: {
                    "observed": observed[metric],
                    "expected": expected[metric],
                    "delta": float(observed[metric]) - float(expected[metric]),
                }
                for metric in METRICS
                if observed[metric] != expected[metric]
            }
            if parity_differences:
                parity_differences["sessions"] = [
                    {
                        "session": index,
                        "observed": left,
                        "expected": right,
                        "delta": float(left) - float(right),
                    }
                    for index, (left, right) in enumerate(
                        zip(observed["sessions"], expected["sessions"])
                    )
                    if left != right
                ]
                integrity["anchor_matches_fresh_canonical"] = False
                raise RuntimeError(
                    "anchor parity failed for %s seed %d: %s"
                    % (anchor, seed, json.dumps(parity_differences, sort_keys=True))
                )
        atomic_json(
            output,
            {
                "schema": "tiebreak_global-novel-bias-eval-v1",
                "dataset": dataset,
                "shots": int(args.shots),
                "seeds": seeds,
                "completed_seeds": list(range(1, int(seed) + 1)),
                "biases": biases,
                "derivations": derivations,
                "arms": {
                    key: {
                        "config": (
                            {"novel_bias": biases[key[5:]]}
                            if key.startswith("bias_")
                            else {"unchanged_scorer": True}
                        ),
                        "per_seed": value,
                    }
                    for key, value in rows.items()
                },
                "integrity": {
                    **integrity,
                    "all_pass": all(
                        bool(integrity[key])
                        for key in (
                            "support_manifest_exact",
                            "session_zero_prediction_identity",
                            "anchor_matches_fresh_canonical",
                            "all_scores_finite",
                        )
                    ),
                },
                "runtime_seconds": time.time() - started,
            },
        )
        print(
            "dataset=%s seed=%d %s"
            % (
                dataset,
                seed,
                " ".join(
                    "%s=%+.4f"
                    % (
                        anchor,
                        rows["bias_" + anchor][-1]["avg"]
                        - rows["anchor_" + anchor][-1]["avg"],
                    )
                    for anchor in ANCHORS
                ),
            ),
            flush=True,
        )
    return 0


import os as _tiebreak_os
if _tiebreak_os.environ.get("TIEBREAK_ANCHORS"):  # code_v5: scorer list override
    ANCHORS = tuple(_tiebreak_os.environ["TIEBREAK_ANCHORS"].split(","))


if __name__ == "__main__":
    raise SystemExit(main())
