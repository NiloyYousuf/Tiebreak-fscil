#!/usr/bin/env python3
"""Measure compact TIEBREAK cost and audit query-batch invariance."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from variant_bridge import (
    CANONICAL,
    apply_variant,
    build_structure,
    validate_variant,
)


def apply_compact_tiebreak(scores, query, ids, structure, _means, _unused, is_base, config):
    """Keep this audit's call sites intact while routing through the bridge.

    The audit calls the rule six times with one fixed argument order to time
    it and to check chunk/order/duplicate invariance.  Rewriting all six
    risks changing what is being measured, so the structural arguments are
    collapsed into the Structure the bridge already builds.
    """
    return apply_variant(structure, scores, query, ids, is_base, config)
from core import DEV, ROOT, SPECS, Bundle, frozen
from multiscore_anchors import ANCHORS, target_anchor_scores, target_shared_lda_metric
from run_exact_multiscore import load_operating, validate_support_manifest


FLOAT32_BATCH_ATOL = 5e-5


def prediction_hash(values: torch.Tensor) -> str:
    return hashlib.sha256(values.detach().cpu().numpy().tobytes()).hexdigest()


def run_chunks(scores, query, ids, axes, means, variances, is_base, config):
    outputs = []
    start = 0
    pattern = (1, 7, 31, 257, 1024)
    pattern_index = 0
    while start < query.shape[0]:
        stop = min(start + pattern[pattern_index % len(pattern)], query.shape[0])
        outputs.append(
            apply_compact_tiebreak(
                scores[start:stop], query[start:stop], ids, axes, means, variances,
                is_base, config,
            )
        )
        start = stop
        pattern_index += 1
    return {
        "prediction": torch.cat([output.prediction_classes for output in outputs]),
        "shortlist": torch.cat([output.shortlist for output in outputs]),
        "standardized": torch.cat([output.standardized_anchor for output in outputs]),
        "correction": torch.cat([output.correction for output in outputs]),
    }


@torch.no_grad()
def evaluate_dataset(
    dataset: str,
    operating_dir: Path,
    support_dir: Path,
    repeats: int,
    variant: str = CANONICAL,
):
    operating, _, _ = load_operating(operating_dir, dataset, variant=variant)
    spec = SPECS[dataset]
    cfg = frozen.ref.setup_cfg(
        str(ROOT / spec["data_cfg"]), str(ROOT / "configs/trainers/bimc.yaml")
    )
    cfg.defrost()
    cfg.SEED = 1
    cfg.DATASET.NUM_INC_SHOT = 5
    cfg.TRAINER.BiMC.USING_ENSEMBLE = True
    cfg.DEVICE.GPU_ID = "0"
    cfg.freeze()
    frozen.ref.set_seed(1)
    random.seed(1)
    dm = frozen.ref.DatasetManager(cfg)
    train_targets_np = np.asarray(dm.train_targets)
    bundle = Bundle(dataset, need_maps=False, fill_missing_pair=True)
    cache = torch.load(
        ROOT / ("bimc_cache_%s.pt" % dataset), map_location="cpu", weights_only=False
    )
    pair = frozen.ref.load_pair(str(ROOT / spec["pair_cache"]), cache["text_features"])
    feats_by_class, _ = frozen.ref.build_feature_maps(
        train_targets_np, bundle.train_f, DEV
    )
    num_base = int(cache["num_base"])
    lda_metric, _ = target_shared_lda_metric(feats_by_class, num_base)
    support_state = frozen.ref.build_seed_support_state(dm, bundle.train_f)
    validate_support_manifest(
        support_dir, dataset, 5, 1, bundle, support_state
    )
    records = {name: [] for name in ANCHORS}
    all_predictions = {name: [] for name in ANCHORS}
    max_query_batch_correction_abs = 0.0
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
        class_map = {class_id: feats_by_class[class_id] for class_id in range(num_base)}
        for session in range(1, task + 1):
            for class_id in support_state["task_novel_classes"][session]:
                class_map[int(class_id)] = support_state["support_by_class"][int(class_id)]
        class_features = [class_map[class_id] for class_id in range(count)]
        axes = build_structure(
            variant,
            pair[:count, :count],
            class_features,
            text_names=bundle.text_names[:count],
            is_base=is_base,
        )
        means = variances = None
        for name in ANCHORS:
            scores = target_anchor_scores(
                name,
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
            config = operating[name]
            reference = apply_compact_tiebreak(
                scores, query, ids, axes, means, variances, is_base, config
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            timings = []
            for _ in range(repeats):
                started = time.perf_counter()
                timed = apply_compact_tiebreak(
                    scores, query, ids, axes, means, variances, is_base, config
                )
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                timings.append(time.perf_counter() - started)
            peak = (
                int(torch.cuda.max_memory_allocated())
                if torch.cuda.is_available()
                else 0
            )
            chunked = run_chunks(
                scores, query, ids, axes, means, variances, is_base, config
            )
            reversed_output = apply_compact_tiebreak(
                scores.flip(0), query.flip(0), ids, axes, means, variances, is_base, config
            )
            sample_count = min(64, query.shape[0])
            singleton_predictions = []
            singleton_correction = []
            for index in range(sample_count):
                singleton = apply_compact_tiebreak(
                    scores[index : index + 1],
                    query[index : index + 1],
                    ids,
                    axes,
                    means,
                    variances,
                    is_base,
                    config,
                )
                singleton_predictions.append(singleton.prediction_classes)
                singleton_correction.append(singleton.correction)
            singleton_prediction = torch.cat(singleton_predictions)
            singleton_values = torch.cat(singleton_correction)
            duplicate = apply_compact_tiebreak(
                torch.cat([scores[:sample_count], scores[:sample_count]]),
                torch.cat([query[:sample_count], query[:sample_count]]),
                ids,
                axes,
                means,
                variances,
                is_base,
                config,
            )
            gates = {
                "irregular_chunk_prediction_exact": bool(
                    torch.equal(chunked["prediction"], reference.prediction_classes)
                ),
                "irregular_chunk_shortlist_exact": bool(
                    torch.equal(chunked["shortlist"], reference.shortlist)
                ),
                "irregular_chunk_correction_max_abs": float(
                    (chunked["correction"] - reference.correction).abs().max()
                ),
                "reverse_prediction_exact": bool(
                    torch.equal(
                        reversed_output.prediction_classes.flip(0),
                        reference.prediction_classes,
                    )
                ),
                "reverse_correction_max_abs": float(
                    (reversed_output.correction.flip(0) - reference.correction)
                    .abs()
                    .max()
                ),
                "singleton_prediction_exact": bool(
                    torch.equal(
                        singleton_prediction, reference.prediction_classes[:sample_count]
                    )
                ),
                "singleton_correction_max_abs": float(
                    (singleton_values - reference.correction[:sample_count]).abs().max()
                ),
                "duplicate_prediction_exact": bool(
                    torch.equal(
                        duplicate.prediction_classes[:sample_count],
                        reference.prediction_classes[:sample_count],
                    )
                    and torch.equal(
                        duplicate.prediction_classes[sample_count:],
                        reference.prediction_classes[:sample_count],
                    )
                ),
                "duplicate_halves_correction_exact": bool(
                    torch.equal(
                        duplicate.correction[:sample_count],
                        duplicate.correction[sample_count:],
                    )
                ),
            }
            if not all(
                value is True
                for key, value in gates.items()
                if key.endswith("_exact")
            ):
                raise RuntimeError("prediction invariance failure")
            numeric_errors = {
                key: value
                for key, value in gates.items()
                if key.endswith("_max_abs")
            }
            max_numeric_error = max(numeric_errors.values())
            max_query_batch_correction_abs = max(
                max_query_batch_correction_abs, max_numeric_error
            )
            gates["float32_correction_atol"] = FLOAT32_BATCH_ATOL
            gates["correction_within_float32_atol"] = bool(
                max_numeric_error <= FLOAT32_BATCH_ATOL
            )
            if max_numeric_error > FLOAT32_BATCH_ATOL:
                raise RuntimeError(
                    "numeric query-batch invariance failure: "
                    "dataset=%s scorer=%s task=%d max_abs=%.9g atol=%.9g errors=%s"
                    % (
                        dataset,
                        name,
                        task,
                        max_numeric_error,
                        FLOAT32_BATCH_ATOL,
                        numeric_errors,
                    )
                )
            records[name].append(
                {
                    "task": task,
                    "queries": int(query.shape[0]),
                    "classes": count,
                    "K": min(int(config.K), count),
                    "runtime_seconds": timings,
                    "median_runtime_seconds": float(np.median(timings)),
                    "queries_per_second": int(query.shape[0]) / float(np.median(timings)),
                    "peak_cuda_bytes": peak,
                    "gates": gates,
                    "prediction_sha256": prediction_hash(reference.prediction_classes),
                }
            )
            all_predictions[name].append(reference.prediction_classes.cpu())
    return {
        "dataset": dataset,
        "retained_feature_state_bytes": bundle.retained_feature_state_bytes,
        "encoded_pair_tensor_bytes": bundle.encoded_pair_tensor_bytes,
        "asset_file_bytes": bundle.asset_file_bytes,
        "max_query_batch_correction_abs": max_query_batch_correction_abs,
        "float32_correction_atol": FLOAT32_BATCH_ATOL,
        "scorers": records,
        "prediction_sha256": {
            name: prediction_hash(torch.cat(values))
            for name, values in all_predictions.items()
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--operating-dir", required=True)
    parser.add_argument("--support-dir", required=True)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--variant",
        default=CANONICAL,
        help="TIEBREAK structure whose runtime and invariance are audited",
    )
    args = parser.parse_args()
    if args.repeats < 2:
        parser.error("--repeats must be at least two")
    try:
        variant = validate_variant(args.variant)
    except ValueError as error:
        parser.error(str(error))
    result = {
        "schema": "tiebreak_runtime-invariance-audit-v2",
        "variant": variant,
        "device": str(DEV),
        "repeats": int(args.repeats),
        "query_batch_prediction_exact": True,
        "float32_correction_atol": FLOAT32_BATCH_ATOL,
        "datasets": {},
        "all_pass": True,
    }
    for dataset in ("cifar100", "cub200", "miniimagenet"):
        result["datasets"][dataset] = evaluate_dataset(
            dataset,
            Path(args.operating_dir),
            Path(args.support_dir),
            int(args.repeats),
            variant=variant,
        )
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=1) + "\n")
    print("wrote %s" % output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
