"""Evaluate gate-free TIEBREAK candidates on the direct frozen BiMC-Ens scorer."""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from compact_tiebreak import (CompactTIEBREAKConfig, apply_compact_tiebreak,
                          pair_moments)
from core import (DEV, ROOT, SPECS, Bundle, class_agreement, tiebreak_parts,
                  frozen, pair_stats, prompt_axis)
from run_exact_bimc_eval import (arm_payload, cfg_float, precise_metric,
                                 summarize_precise)
from variants import VARIANTS, config


ANCHOR = "anchor_bimc_exact"


def parse_seeds(text: str):
    values = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = (int(value) for value in part.split("-", 1))
            values.extend(range(lo, hi + 1))
        else:
            values.append(int(part))
    if not values or len(values) != len(set(values)):
        raise ValueError("seeds must be a non-empty set of unique integers")
    return values


def load_operating(path: str, dataset: str):
    payload = json.loads(Path(path).read_text())
    if payload.get("dataset") != dataset:
        raise RuntimeError("derivation dataset mismatch")
    if payload.get("schema") == "tiebreak_compact-derivation-v2":
        public = payload.get("public_config", {})
        if set(public) != {"K", "eta"}:
            raise RuntimeError("compact v2 derivation must expose exactly K and eta")
        if payload.get("decision_rule") != (
            "argmax over the corrected top-K anchor shortlist only"
        ):
            raise RuntimeError("compact v2 derivation decision-rule mismatch")
        if not payload.get("isolation_audit", {}).get("all_pseudo_sessions_included"):
            raise RuntimeError("compact v2 derivation omitted pseudo-sessions")
        counts = set(payload["isolation_audit"]["rows_by_K"].values())
        if len(counts) != 1:
            raise RuntimeError("compact v2 K candidates saw different rows")
        selected = payload["best"]["acc_selector"]
        return {
            "novel_only_pooled_clean": {
                "K": int(public["K"]),
                "nuD": 0.0,
                "etaN": float(public["eta"]),
                "etaB": 0.0,
                "derivation_accuracy": float(selected["accuracy"]),
                "derivation_improvement": float(selected["accuracy_improvement"]),
                "structure": payload["fixed_method"],
            }
        }, payload
    if payload.get("schema") != "tiebreak_gatefree-derivation-v1":
        raise RuntimeError("unexpected derivation schema")
    out = {}
    for name, record in payload["variants"].items():
        if name not in VARIANTS:
            raise RuntimeError("derivation contains unregistered variant %s" % name)
        best = record["best"]
        selected = best["acc_selector"]
        out[name] = {
            "K": best["K"],
            "nuD": float(best["nuD"]),
            "etaN": float(selected["etaN"]),
            "etaB": float(selected["etaB"]),
            "derivation_accuracy": float(selected["acc"]),
            "derivation_improvement": float(selected["acc_improvement"]),
            "structure": record["tiebreak_structure"],
        }
    return out, payload


def expanded_arms(dataset: str, operating: dict):
    """Add fixed one-factor removals around the derived gate-free parent."""
    arms = {}
    for name, op in operating.items():
        arms[name] = {
            "cfg": config(dataset, name, K=op["K"], nuD=op["nuD"]),
            "etaN": op["etaN"],
            "etaB": op["etaB"],
            "derivation": "independent labelled-base derivation",
            "derivation_accuracy": op["derivation_accuracy"],
            "derivation_improvement": op["derivation_improvement"],
        }
    parent = operating["full_gatefree"]
    fixed = {
        "fixed_no_agreement": {"agree": False},
        "fixed_no_reliability": {"rel": False},
        "fixed_no_shrinkage": {"nuD": 0.0},
        "fixed_shared_strength": {"roles": "shared"},
        "fixed_pooled_variance": {"stat": "lr_pooled"},
    }
    for name, overrides in fixed.items():
        cfg = config(
            dataset,
            "full_gatefree",
            K=parent["K"],
            nuD=overrides.pop("nuD", parent["nuD"]),
        )
        cfg.update(overrides)
        arms[name] = {
            "cfg": cfg,
            "etaN": parent["etaN"],
            "etaB": parent["etaB"],
            "derivation": "full_gatefree operating values held fixed",
            "parent": "full_gatefree",
        }
    return arms


def independently_derived_arms(dataset: str, operating: dict):
    arms = {}
    for name, op in operating.items():
        arms[name] = {
            "cfg": config(dataset, name, K=op["K"], nuD=op["nuD"]),
            "etaN": op["etaN"],
            "etaB": op["etaB"],
            "derivation": "independent labelled-base derivation",
            "derivation_accuracy": op["derivation_accuracy"],
            "derivation_improvement": op["derivation_improvement"],
        }
    return arms


def checkpoint(path: Path, dataset: str, seeds: list[int], anchor_cfg: dict,
               arms: dict, rows: dict, runtime: float, derivation_path: str):
    packed = {ANCHOR: arm_payload(anchor_cfg, rows[ANCHOR])}
    for name, spec in arms.items():
        if name == "compact_tiebreak":
            public_config = {
                "K": int(spec["cfg"]["K"]),
                "eta": float(spec["etaN"]),
                "implementation": "compact_tiebreak.apply_compact_tiebreak",
                "fixed_method": (
                    "raw antisymmetric axes; pooled population variance; "
                    "bounded half-log likelihood ratio; uniform novel-touching pairs"
                ),
                "derivation": spec["derivation"],
            }
        else:
            public_config = {
                **dict(spec["cfg"]),
                "etaN": spec["etaN"],
                "etaB": spec["etaB"],
                "derivation": spec["derivation"],
                **({"parent": spec["parent"]} if "parent" in spec else {}),
            }
        packed[name] = arm_payload(
            public_config,
            rows[name],
        )
    canonical = "compact_tiebreak" in arms
    payload = {
        "schema": (
            "tiebreak_compact-exact-eval-v1"
            if canonical else "tiebreak_gatefree-exact-eval-v1"
        ),
        "dataset": dataset,
        "seeds": seeds,
        "completed_seeds": [row["seed"] for row in rows[ANCHOR]],
        "protocol": (
            "direct frozen legacy BiMC-Ens score function; canonical compact "
            "TIEBREAK configured only by base-derived K and eta"
            if canonical else
            "direct frozen legacy BiMC-Ens score function; gate absent; TIEBREAK "
            "operating quantities derived from labelled base pseudo episodes only"
        ),
        "anchor_score_function": (
            "run_testfree_threebranch_cifar100_promptcmp.build_ensemble_scores"
        ),
        "derivation_artifact": derivation_path,
        "arms": packed,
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
    parser.add_argument("--operating", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--final-only", action="store_true")
    args = parser.parse_args()
    seeds = parse_seeds(args.seeds)
    operating, _ = load_operating(args.operating, args.dataset)
    if args.final_only:
        if len(operating) != 1:
            raise RuntimeError("--final-only requires exactly one derived structure")
        derived_arm = next(iter(independently_derived_arms(args.dataset, operating).values()))
        arms = {"compact_tiebreak": derived_arm}
    else:
        if "full_gatefree" not in operating:
            raise RuntimeError("full_gatefree is required as the fixed-ablation parent")
        arms = expanded_arms(args.dataset, operating)

    started = time.time()
    dataset = args.dataset
    spec = SPECS[dataset]
    cfg = frozen.ref.setup_cfg(
        str(ROOT / spec["data_cfg"]),
        str(ROOT / "configs/trainers/bimc.yaml"),
    )
    cfg.defrost()
    cfg.SEED = int(seeds[0])
    cfg.TRAINER.BiMC.USING_ENSEMBLE = True
    cfg.DEVICE.GPU_ID = "0"
    cfg.freeze()
    frozen.ref.set_seed(int(seeds[0]))
    random.seed(int(seeds[0]))
    dm0 = frozen.ref.DatasetManager(cfg)
    train_targets_np = np.asarray(dm0.train_targets)
    train_targets = torch.as_tensor(train_targets_np, device=DEV).long()

    bundle = Bundle(dataset, need_maps=False, fill_missing_pair=True)
    if bundle.train_f.shape[0] != train_targets.numel():
        raise RuntimeError("feature/training-label row-count mismatch")
    if not torch.equal(bundle.tr_y, train_targets):
        raise RuntimeError("ViT-L and canonical BiMC training-label order mismatch")
    cache = torch.load(
        ROOT / ("bimc_cache_%s.pt" % dataset),
        map_location="cpu",
        weights_only=False,
    )
    pair = frozen.ref.load_pair(str(ROOT / spec["pair_cache"]), cache["text_features"])
    if not torch.equal(pair, bundle.H_all):
        raise RuntimeError("TIEBREAK pair tensor differs from frozen legacy loader")
    feats_by_class, _ = frozen.ref.build_feature_maps(
        train_targets_np, bundle.train_f, DEV
    )
    num_base = int(cache["num_base"])
    anchor_cfg = {
        "immutable": True,
        "implementation": "frozen legacy BiMC-Ens build_ensemble_scores",
        "alpha": cfg_float(cfg.DATASET, "ENSEMBLE_ALPHA", cache.get("ensemble_alpha", 0.6)),
        "beta": float(cache["beta"]),
        "lambda_i": float(cache["lambda_i"]),
        "lambda_t": float(cache["lambda_t"]),
        "tau": float(cache["tau"]),
        "gamma_base": cfg_float(cfg.TRAINER.BiMC, "GAMMA_BASE", cache.get("gamma_base", 1.0)),
        "gamma_inc": cfg_float(cfg.TRAINER.BiMC, "GAMMA_INC", cache.get("gamma_inc", 1.0)),
    }

    rows = {name: [] for name in (ANCHOR, *arms)}
    output = Path(args.out)
    for seed in seeds:
        cfg.defrost()
        cfg.SEED = int(seed)
        cfg.freeze()
        frozen.ref.set_seed(int(seed))
        random.seed(int(seed))
        dm = frozen.ref.DatasetManager(cfg)
        support_state = frozen.ref.build_seed_support_state(dm, bundle.train_f)

        metric_rows = {name: [] for name in rows}
        legacy_rows = {name: [] for name in rows}
        behavior = {
            name: {
                "queries": 0,
                "changed": 0,
                "rescued": 0,
                "harmed": 0,
                **({"parity_max_abs": 0.0} if name == "compact_tiebreak" else {}),
            }
            for name in arms
        }
        for task in range(dm.num_tasks):
            query, labels, anchor_scores = frozen.ref.build_ensemble_scores(
                cache,
                dm,
                bundle.test_f,
                bundle.test_y,
                feats_by_class,
                support_state,
                task,
                cfg,
            )
            ids = torch.arange(anchor_scores.shape[1], device=DEV)
            anchor_pred = ids[anchor_scores.argmax(1)]
            metric_rows[ANCHOR].append(precise_metric(anchor_pred, labels, num_base))
            legacy_rows[ANCHOR].append(frozen.core.metric_row(anchor_pred, labels, num_base, task))

            lab_by_class = {int(c): feats_by_class[int(c)] for c in range(num_base)}
            for session in range(1, task + 1):
                for class_id in support_state["task_novel_classes"][session]:
                    lab_by_class[int(class_id)] = support_state["support_by_class"][int(class_id)]
            lab = [lab_by_class[int(class_id)] for class_id in ids.tolist()]
            if len(lab) != ids.numel():
                raise RuntimeError("seen-class/support-statistic order mismatch")

            H = pair[ids][:, ids]
            axis = prompt_axis(H, "antisym")
            edge, reliability = class_agreement(H, lab)
            is_base = ids < num_base
            compact_moments = pair_moments(axis, lab) if args.final_only else None
            stats = {}
            for nuD in sorted({float(spec["cfg"]["nuD"]) for spec in arms.values()}):
                mu, variance = pair_stats(ids, axis, lab, nuD, bundle.d)
                off = ~torch.eye(ids.numel(), dtype=torch.bool, device=DEV)
                stats[nuD] = (
                    {"mu": mu, "s2": variance, "e": edge, "rho": reliability},
                    float(variance[off].mean()),
                )

            for name, spec_arm in arms.items():
                dcfg = spec_arm["cfg"]
                stat, pooled = stats[float(dcfg["nuD"])]
                parts = tiebreak_parts(
                    anchor_scores,
                    query,
                    ids,
                    H,
                    axis,
                    stat,
                    dcfg,
                    0.0,
                    is_base,
                    pooled,
                )
                corrected = parts.score(spec_arm["etaN"], spec_arm["etaB"])
                prediction = ids[
                    parts.cols.gather(1, corrected.argmax(1, keepdim=True))
                ].squeeze(1)
                if name == "compact_tiebreak":
                    compact = apply_compact_tiebreak(
                        anchor_scores,
                        query,
                        ids,
                        axis,
                        compact_moments[0],
                        compact_moments[1],
                        is_base,
                        CompactTIEBREAKConfig(K=int(dcfg["K"]), eta=float(spec_arm["etaN"])),
                    )
                    if not torch.equal(compact.shortlist, parts.cols):
                        raise RuntimeError("canonical/generic shortlist parity failure")
                    if not torch.equal(compact.prediction_classes, prediction):
                        raise RuntimeError("canonical/generic prediction parity failure")
                    parity_delta = float(
                        (compact.corrected_scores - corrected).abs().max().item()
                    )
                    behavior[name]["parity_max_abs"] = max(
                        behavior[name]["parity_max_abs"], parity_delta
                    )
                    prediction = compact.prediction_classes
                metric_rows[name].append(precise_metric(prediction, labels, num_base))
                legacy_rows[name].append(frozen.core.metric_row(prediction, labels, num_base, task))
                changed = prediction != anchor_pred
                anchor_ok = anchor_pred == labels
                method_ok = prediction == labels
                record = behavior[name]
                record["queries"] += int(labels.numel())
                record["changed"] += int(changed.sum())
                record["rescued"] += int((changed & ~anchor_ok & method_ok).sum())
                record["harmed"] += int((changed & anchor_ok & ~method_ok).sum())

        rows[ANCHOR].append(summarize_precise(seed, metric_rows[ANCHOR], legacy_rows[ANCHOR]))
        for name in arms:
            rows[name].append(
                dict(
                    summarize_precise(seed, metric_rows[name], legacy_rows[name]),
                    behavior=behavior[name],
                )
            )
        checkpoint(
            output,
            dataset,
            seeds,
            anchor_cfg,
            arms,
            rows,
            time.time() - started,
            args.operating,
        )
        if args.final_only:
            selected_name = next(iter(arms))
            message = "dataset=%s seed=%d anchor=%.6f %s=%.6f elapsed=%.1fs" % (
                dataset,
                seed,
                rows[ANCHOR][-1]["avg"],
                selected_name,
                rows[selected_name][-1]["avg"],
                time.time() - started,
            )
        else:
            message = (
                "dataset=%s seed=%d anchor=%.6f full_gatefree=%.6f "
                "lean_shared=%.6f minimal=%.6f elapsed=%.1fs"
                % (
                    dataset,
                    seed,
                    rows[ANCHOR][-1]["avg"],
                    rows["full_gatefree"][-1]["avg"],
                    rows["lean_shared"][-1]["avg"],
                    rows["minimal"][-1]["avg"],
                    time.time() - started,
                )
            )
        print(message, flush=True)

    print("wrote %s" % output, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
