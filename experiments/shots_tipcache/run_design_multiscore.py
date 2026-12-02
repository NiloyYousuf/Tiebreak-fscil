"""Evaluate predeclared TIEBREAK design controls on three representative scorers."""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from compact_tiebreak import CompactTIEBREAKConfig, apply_compact_tiebreak, pair_moments
from core import DEV, ROOT, SPECS, Bundle, frozen
from design_tiebreak import (
    DesignConfig,
    SPECS as DESIGN_SPECS,
    apply_design_tiebreak,
    design_axes,
    design_pair_moments,
)
from derive_design_multiscore import ANTISYMMETRIC_AXES, DESIGN_ANCHORS
from multiscore_anchors import target_anchor_scores, target_shared_lda_metric
from run_exact_bimc_eval import arm_payload, precise_metric, summarize_precise
from run_exact_multiscore import (
    _behavior_row,
    _empty_behavior,
    _finalize_behavior,
    _merge_behavior,
    _config_for_anchor,
    parse_seeds,
    validate_support_manifest,
)


def parse_names(text: str, allowed, label: str) -> tuple[str, ...]:
    values = tuple(part.strip() for part in text.split(",") if part.strip())
    if not values or len(values) != len(set(values)):
        raise ValueError("%s must be a non-empty set of unique names" % label)
    unknown = [name for name in values if name not in allowed]
    if unknown:
        raise ValueError(
            "unknown %s %s; expected members of %s"
            % (label, unknown, tuple(allowed))
        )
    return values


def load_operating(
    directory: Path,
    dataset: str,
    shots: int,
    anchor_names: tuple[str, ...],
    variant_names: tuple[str, ...],
) -> tuple[dict, dict]:
    operating = {}
    artifacts = {}
    for anchor in anchor_names:
        operating[anchor] = {}
        artifacts[anchor] = {}
        for variant in variant_names:
            path = directory / ("%s_%s_%s.json" % (dataset, anchor, variant))
            payload = json.loads(path.read_text())
            if payload.get("schema") != "tiebreak_design-multiscore-derivation-v1":
                raise RuntimeError("unexpected derivation schema: %s" % path)
            if (
                payload.get("dataset") != dataset
                or payload.get("anchor") != anchor
                or payload.get("variant") != variant
                or int(payload.get("shots", -1)) != int(shots)
            ):
                raise RuntimeError("derivation identity mismatch: %s" % path)
            if payload.get("anchor_parameters_selected") is not False:
                raise RuntimeError("anchor parameters changed: %s" % path)
            if set(payload.get("public_config", {})) != {"K", "eta"}:
                raise RuntimeError("design arm must expose exactly K and eta: %s" % path)
            if not payload.get("isolation_audit", {}).get("all_pseudo_sessions_included"):
                raise RuntimeError("pseudo-session omission: %s" % path)
            public = payload["public_config"]
            operating[anchor][variant] = DesignConfig(
                K=int(public["K"]), eta=float(public["eta"]), variant=variant
            )
            artifacts[anchor][variant] = str(path)
    return operating, artifacts


def anchor_key(name: str) -> str:
    return "anchor_" + name


def arm_key(name: str, variant: str) -> str:
    return "tiebreak_%s_%s" % (name, variant)


def checkpoint(
    path: Path,
    dataset: str,
    seeds: list[int],
    rows: dict,
    anchor_configs: dict,
    operating: dict,
    artifacts: dict,
    behavior: dict,
    diagnostics: dict,
    integrity: dict,
    runtime: float,
    shots: int,
    anchor_names: tuple[str, ...],
    variant_names: tuple[str, ...],
) -> None:
    arms = {}
    for name in anchor_names:
        arms[anchor_key(name)] = arm_payload(anchor_configs[name], rows[anchor_key(name)])
        for variant in variant_names:
            spec = DESIGN_SPECS[variant]
            config = operating[name][variant]
            key = arm_key(name, variant)
            arms[key] = arm_payload(
                {
                    "display_name": "%s + %s" % (anchor_configs[name]["display_name"], variant),
                    "K": int(config.K),
                    "eta": float(config.eta),
                    "variant": variant,
                    "question": spec.question,
                    "statistic": spec.statistic,
                    "axis": spec.axis,
                    "pair_roles": spec.pair_roles,
                    "secondary_axis": spec.secondary_axis,
                    "secondary_statistic": spec.secondary_statistic,
                    "fusion": spec.fusion,
                    "predictive_weight": spec.predictive_weight,
                    "selection_margin": spec.selection_margin,
                    "axis_selector": spec.axis_selector,
                    "aggregation": spec.aggregation,
                    "rival_temperature": spec.rival_temperature,
                    "confidence_scale": spec.confidence_scale,
                    "confidence_scope": spec.confidence_scope,
                    "rival_mix": spec.rival_mix,
                    "support_reliability": spec.support_reliability,
                    "semantic_temperature": spec.semantic_temperature,
                    "derivation_artifact": artifacts[name][variant],
                    "analysis_arm_not_deployable_knob": True,
                },
                rows[key],
            )
            arms[key]["behavior"] = behavior[key]
            arms[key]["diagnostics"] = diagnostics[key]
    payload = {
        "schema": "tiebreak_design-multiscore-exact-eval-v1",
        "dataset": dataset,
        "shots": int(shots),
        "seeds": seeds,
        "completed_seeds": [row["seed"] for row in rows[anchor_key(anchor_names[0])]],
        "protocol": (
            "selected unchanged frozen scorers; every design arm has "
            "independently base-derived K and eta; target rows matched within seed"
        ),
        "selected_anchors": list(anchor_names),
        "selected_variants": list(variant_names),
        "trained_comparators_run": False,
        "arms": arms,
        "integrity": integrity,
        "runtime_seconds": runtime,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=1) + "\n")
    temporary.replace(path)


@torch.no_grad()
def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=("cifar100", "cub200", "miniimagenet"))
    parser.add_argument("--seeds", default="1-20")
    parser.add_argument("--shots", type=int, default=5)
    parser.add_argument("--anchors", default=",".join(DESIGN_ANCHORS))
    parser.add_argument("--variants", default=",".join(DESIGN_SPECS))
    parser.add_argument("--operating-dir", required=True)
    parser.add_argument("--support-map-dir", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    seeds = parse_seeds(args.seeds)
    if args.shots < 1:
        parser.error("shots must be positive")
    try:
        anchor_names = parse_names(args.anchors, DESIGN_ANCHORS, "anchors")
        variant_names = parse_names(args.variants, DESIGN_SPECS, "variants")
    except ValueError as error:
        parser.error(str(error))
    if "canonical" not in variant_names:
        parser.error("variants must include canonical for implementation-parity auditing")
    if args.shots < 2 and "student_t" in variant_names:
        parser.error("separate-endpoint Student-t control requires at least two shots")
    dataset = args.dataset
    operating, artifacts = load_operating(
        Path(args.operating_dir), dataset, args.shots, anchor_names, variant_names
    )
    started = time.time()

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
    train_targets_np = np.asarray(dm_zero.train_targets)
    train_targets = torch.as_tensor(train_targets_np, device=DEV).long()
    bundle = Bundle(dataset, need_maps=False, fill_missing_pair=True)
    if bundle.train_f.shape[0] != train_targets.numel() or not torch.equal(
        bundle.tr_y, train_targets
    ):
        raise RuntimeError("feature/training-label identity mismatch")
    cache = torch.load(
        ROOT / ("bimc_cache_%s.pt" % dataset), map_location="cpu", weights_only=False
    )
    pair = frozen.ref.load_pair(str(ROOT / spec["pair_cache"]), cache["text_features"])
    if not torch.equal(pair, bundle.H_all):
        raise RuntimeError("pair tensor differs from the frozen legacy loader")
    feats_by_class, _ = frozen.ref.build_feature_maps(
        train_targets_np, bundle.train_f, DEV
    )
    num_base = int(cache["num_base"])
    lda_metric, lda_diagnostics = target_shared_lda_metric(feats_by_class, num_base)
    anchor_configs = {
        name: _config_for_anchor(name, cache, cfg, lda_diagnostics)
        for name in anchor_names
    }
    keys = [anchor_key(name) for name in anchor_names] + [
        arm_key(name, variant)
        for name in anchor_names
        for variant in variant_names
    ]
    rows = {key: [] for key in keys}
    behavior = {
        arm_key(name, variant): _empty_behavior()
        for name in anchor_names
        for variant in variant_names
    }
    diagnostics = {
        arm_key(name, variant): {
            "max_abs_prebound": 0.0,
            "max_abs_evidence": 0.0,
            "variance_floor_activations": 0,
        }
        for name in anchor_names
        for variant in variant_names
    }
    integrity = {
        "same_query_rows": True,
        "same_support_rows": True,
        "same_pair_tensor": True,
        "all_scores_finite": True,
        "support_manifest_exact": True,
        "support_manifests": [],
        "canonical_compact_parity": {
            "checked": False,
            "max_abs_correction": 0.0,
            "prediction_mismatches": 0,
            "pass": False,
        },
    }
    output_path = Path(args.out)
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
                args.shots,
                int(seed),
                bundle,
                support_state,
            )
        )
        metric_rows = {key: [] for key in keys}
        legacy_rows = {key: [] for key in keys}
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
            labelled = {
                class_id: feats_by_class[class_id] for class_id in range(num_base)
            }
            for session in range(1, task + 1):
                for class_id in support_state["task_novel_classes"][session]:
                    labelled[int(class_id)] = support_state["support_by_class"][int(class_id)]
            class_features = [labelled[class_id] for class_id in range(count)]
            structural = {}
            for variant in variant_names:
                design_spec = DESIGN_SPECS[variant]
                axes = design_axes(
                    pair[:count, :count], bundle.text_names[:count], design_spec.axis
                )
                moments = design_pair_moments(
                    axes,
                    class_features,
                    antisymmetric=design_spec.axis in ANTISYMMETRIC_AXES,
                )
                secondary_axes = None
                secondary_moments = None
                if design_spec.secondary_axis is not None:
                    secondary_axes = design_axes(
                        pair[:count, :count],
                        bundle.text_names[:count],
                        design_spec.secondary_axis,
                    )
                    secondary_moments = design_pair_moments(
                        secondary_axes,
                        class_features,
                        antisymmetric=(
                            design_spec.secondary_axis in ANTISYMMETRIC_AXES
                        ),
                    )
                structural[variant] = (
                    axes,
                    moments,
                    secondary_axes,
                    secondary_moments,
                )
            for name in anchor_names:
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
                anchor_prediction = ids[scores.argmax(1)]
                akey = anchor_key(name)
                metric_rows[akey].append(precise_metric(anchor_prediction, labels, num_base))
                legacy_rows[akey].append(
                    frozen.core.metric_row(anchor_prediction, labels, num_base, task)
                )
                for variant in variant_names:
                    key = arm_key(name, variant)
                    axes, moments, secondary_axes, secondary_moments = structural[variant]
                    output = apply_design_tiebreak(
                        scores,
                        query,
                        ids,
                        axes,
                        moments,
                        is_base,
                        operating[name][variant],
                        secondary_axes=secondary_axes,
                        secondary_moments=secondary_moments,
                    )
                    if not bool(torch.isfinite(output.corrected_scores).all()):
                        integrity["all_scores_finite"] = False
                        raise RuntimeError("non-finite design score: %s" % key)
                    metric_rows[key].append(
                        precise_metric(output.prediction_classes, labels, num_base)
                    )
                    legacy_rows[key].append(
                        frozen.core.metric_row(
                            output.prediction_classes, labels, num_base, task
                        )
                    )
                    _merge_behavior(
                        behavior[key],
                        _behavior_row(
                            task,
                            labels,
                            anchor_prediction,
                            output,
                            operating[name][variant].eta,
                            num_base,
                        ),
                    )
                    diagnostics[key]["max_abs_prebound"] = max(
                        diagnostics[key]["max_abs_prebound"], output.max_abs_prebound
                    )
                    diagnostics[key]["max_abs_evidence"] = max(
                        diagnostics[key]["max_abs_evidence"], output.max_abs_evidence
                    )
                    diagnostics[key]["variance_floor_activations"] += int(
                        moments.variance_floor_activations
                    )
                    if secondary_moments is not None:
                        diagnostics[key]["variance_floor_activations"] += int(
                            secondary_moments.variance_floor_activations
                        )
                    if variant == "canonical":
                        compact_means, compact_variances = pair_moments(
                            axes, class_features
                        )
                        compact = apply_compact_tiebreak(
                            scores,
                            query,
                            ids,
                            axes,
                            compact_means,
                            compact_variances,
                            is_base,
                            CompactTIEBREAKConfig(
                                K=operating[name][variant].K,
                                eta=operating[name][variant].eta,
                            ),
                        )
                        parity = integrity["canonical_compact_parity"]
                        parity["checked"] = True
                        parity["max_abs_correction"] = max(
                            parity["max_abs_correction"],
                            float((compact.correction - output.correction).abs().max().item()),
                        )
                        parity["prediction_mismatches"] += int(
                            (compact.prediction_classes != output.prediction_classes).sum()
                        )
        for name in anchor_names:
            akey = anchor_key(name)
            rows[akey].append(
                summarize_precise(seed, metric_rows[akey], legacy_rows[akey])
            )
            for variant in variant_names:
                key = arm_key(name, variant)
                rows[key].append(
                    summarize_precise(seed, metric_rows[key], legacy_rows[key])
                )
        checkpoint(
            output_path,
            dataset,
            seeds,
            rows,
            anchor_configs,
            operating,
            artifacts,
            {key: _finalize_behavior(value) for key, value in behavior.items()},
            diagnostics,
            integrity,
            time.time() - started,
            args.shots,
            anchor_names,
            variant_names,
        )
        print("dataset=%s seed=%d elapsed=%.1fs" % (dataset, seed, time.time() - started), flush=True)
    parity = integrity["canonical_compact_parity"]
    parity["pass"] = bool(
        parity["checked"]
        and parity["max_abs_correction"] <= 1e-6
        and parity["prediction_mismatches"] == 0
    )
    integrity["all_pass"] = bool(
        all(
            integrity[key]
            for key in (
                "same_query_rows",
                "same_support_rows",
                "same_pair_tensor",
                "all_scores_finite",
                "support_manifest_exact",
            )
        )
        and parity["pass"]
        and len(integrity["support_manifests"]) == len(seeds)
    )
    checkpoint(
        output_path,
        dataset,
        seeds,
        rows,
        anchor_configs,
        operating,
        artifacts,
        {key: _finalize_behavior(value) for key, value in behavior.items()},
        diagnostics,
        integrity,
        time.time() - started,
        args.shots,
        anchor_names,
        variant_names,
    )
    print("wrote %s" % output_path, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
